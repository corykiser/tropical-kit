//! Batch-local lower bounds for a finite table and tightly grouped offsets.

use crate::{Error, Matrix, Plan, Weight, kernels::wide_row, numeric::Bounds, plan::Table};

impl<T: Weight> Plan<T> {
    /// When source offsets have very little spread compared with the
    /// transition costs, most rows survive the pilot. Prefer the tiled
    /// full scan in that case. Estimates are never used as bounds.
    pub(crate) fn prefer_scan(&self, input: &[T]) -> bool {
        if input.len() < self.m || self.m < 32 || self.n < 32 {
            return false;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &input[..32] {
            if !v.valid_finite() {
                return false;
            }
            lo = lo.min(v.estimate());
            hi = hi.max(v.estimate());
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for j in 0..32 {
            let v = match &self.table {
                Table::Packed { b, .. } => b[0][j] as f64,
                Table::Full { b, .. } => b[0][j].estimate(),
                _ => return false,
            };
            if v.is_finite() {
                low = low.min(v);
                high = high.max(v);
            }
        }
        (hi - lo) * (self.m as f64) < 48. * (high - low)
    }

    pub(crate) fn try_columns(
        &self,
        input: &[T],
        y: &mut [T],
        w: &mut [u32],
    ) -> Result<bool, Error> {
        if self.m < 32 || self.n < 32 || input.len() / self.m < 8 {
            return Ok(false);
        }
        match &self.table {
            Table::Packed {
                b, finite: true, ..
            } => self.columns(input, y, w, b, |v| T::from_integer(v as i64)),
            Table::Full {
                b, finite: true, ..
            } => self.columns(input, y, w, b, |v| v),
            _ => Ok(false),
        }
    }

    fn columns<E: Copy>(
        &self,
        input: &[T],
        y: &mut [T],
        w: &mut [u32],
        b: &Matrix<E>,
        cast: impl Fn(E) -> T,
    ) -> Result<bool, Error> {
        // This sample only decides whether to try the certificate. A
        // failed prediction affects the running time, never the result.
        let mut low = T::MISSING;
        let mut high = -T::MISSING;
        for &v in &input[..self.m.min(32)] {
            if !v.valid_finite() {
                return Ok(false);
            }
            low = low.lesser(v);
            high = high.greater(v);
        }
        let mut min = T::MISSING;
        let mut max = -T::MISSING;
        for &v in &b[0][..32] {
            min = min.lesser(cast(v));
            max = max.greater(cast(v));
        }
        let span = high.estimate() - low.estimate();
        let scale = max.estimate() - min.estimate();
        if span * self.m as f64 > scale * 0.25 {
            if input.len() / self.m >= 32 && span * 6. <= scale {
                return self.panel(input, y, w, b, &cast);
            }
            return Ok(false);
        }

        let mut best = vec![T::MISSING; self.n];
        let mut runner = best.clone();
        let mut source = vec![0u32; self.n];
        for (k, row) in b.rows().enumerate() {
            update(row, &mut best, &mut runner, &mut source, k as u32, &cast);
        }
        let mut buffer = Vec::new();
        let mut unresolved = Vec::new();
        for (i, raw) in input.chunks_exact(self.m).enumerate() {
            self.prepare(raw, &mut buffer)?;
            let x = &buffer;
            let floor = x.iter().copied().fold(T::MISSING, |a, v| a.lesser(v));
            let start = i * self.n;
            let dest = &mut y[start..start + self.n];
            let mut parents = &mut [][..];
            if !w.is_empty() {
                parents = &mut w[start..start + self.n];
                parents.copy_from_slice(&source);
            }
            unresolved.clear();
            for j in 0..self.n {
                let v = x[source[j] as usize];
                if v != T::MISSING {
                    let z = v + best[j];
                    if z < floor + runner[j] {
                        dest[j] = self.objective.flip(z);
                        continue;
                    }
                }
                unresolved.push(j);
            }
            if unresolved.len() > self.n / 12 {
                y.fill(T::MISSING);
                w.fill(crate::NO_SOURCE);
                return Ok(false);
            }
            for &j in &unresolved {
                let mut cost = T::MISSING;
                let mut winner = crate::NO_SOURCE;
                for (k, &v) in x.iter().enumerate() {
                    if v == T::MISSING {
                        continue;
                    }
                    let z = v + cast(b[k][j]);
                    if z < cost {
                        cost = z;
                        winner = k as u32;
                    }
                }
                dest[j] = self.objective.flip(cost);
                if !parents.is_empty() {
                    parents[j] = winner;
                }
            }
        }
        Ok(true)
    }
    // A common upper bound for column j is min_k(max_i X[i,k] + B[k,j]).
    // Any edge with min_i X[i,k] + B[k,j] above that bound loses on
    // *every* query. Equality must stay open for the least source.
    fn panel<E: Copy>(
        &self,
        input: &[T],
        y: &mut [T],
        w: &mut [u32],
        b: &Matrix<E>,
        cast: &impl Fn(E) -> T,
    ) -> Result<bool, Error> {
        let q = input.len() / self.m;
        let mut panel = Vec::with_capacity(input.len());
        for k in 0..self.m {
            panel.extend(input.chunks_exact(self.m).map(|r| r[k]));
        }
        let (range, live) = Bounds::normalize(&mut panel, self.objective)?;
        self.bounds.check(range)?;
        if live != panel.len() {
            return Ok(false);
        }
        let mut lows = vec![T::MISSING; self.m];
        let mut ceiling = vec![T::MISSING; self.n];
        for ((low, row), x) in lows.iter_mut().zip(b.rows()).zip(panel.chunks_exact(q)) {
            *low = x.iter().copied().fold(T::MISSING, |a, v| a.lesser(v));
            let high = x.iter().copied().fold(-T::MISSING, |a, v| a.greater(v));
            for (d, &entry) in ceiling.iter_mut().zip(row) {
                *d = d.lesser(high + cast(entry));
            }
        }
        let trace = !w.is_empty();
        let mut values = vec![T::MISSING; q];
        let mut winners = vec![crate::NO_SOURCE; if trace { q } else { 0 }];
        for (j, &bound) in ceiling.iter().enumerate() {
            values.fill(T::MISSING);
            for (k, (&lower, row)) in lows.iter().zip(b.rows()).enumerate() {
                let edge = cast(row[j]);
                if lower + edge <= bound {
                    let x = &panel[k * q..(k + 1) * q];
                    if trace {
                        wide_row::<T, true, false>(x, edge, k as u32, &mut values, &mut winners)
                    } else {
                        wide_row::<T, false, false>(x, edge, k as u32, &mut values, &mut [])
                    }
                }
            }
            for i in 0..q {
                let idx = i * self.n + j;
                y[idx] = self.objective.flip(values[i]);
                if trace {
                    w[idx] = winners[i]
                }
            }
        }
        Ok(true)
    }
}

#[inline(never)]
fn update<T: Weight, E: Copy>(
    row: &[E],
    best: &mut [T],
    runner: &mut [T],
    source: &mut [u32],
    k: u32,
    cast: &impl Fn(E) -> T,
) {
    assert_eq!(row.len(), best.len());
    assert_eq!(row.len(), runner.len());
    assert_eq!(row.len(), source.len());
    for j in 0..row.len() {
        let v = cast(row[j]);
        let old = best[j];
        let id = source[j];
        runner[j] = runner[j].lesser(v.greater(old));
        source[j] = if v < old { k } else { id };
        best[j] = if v < old { v } else { old };
    }
}
