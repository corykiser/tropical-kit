//! Small finite panels. Compact the source indices for the whole output
//! row once. A fixed-width stripe then reduces the retained sources in
//! registers, with an exact check for any columns still above the cut.
use crate::{
    Error, Matrix, Plan, Weight,
    numeric::{Bounds, Lane},
    plan::Table,
};

const ROWS: usize = 1024;
const ALL: [usize; ROWS] = {
    let mut ids = [0; ROWS];
    let mut k = 0;
    while k < ROWS {
        ids[k] = k;
        k += 1;
    }
    ids
};

impl<T: Weight> Plan<T> {
    pub(crate) fn try_rows(&self, input: &[T], y: &mut [T], w: &mut [u32]) -> Result<bool, Error> {
        if self.m > ROWS || self.n % 16 != 0 || input.len() / self.m < 8 {
            return Ok(false);
        }
        // Wide, strided reads dominate a large table. Keep the row-wise
        // kernel for that case, and for tables with missing entries.
        match &self.table {
            Table::Full { finite: true, .. } if self.m <= 512 || size_of::<T>() == 4 => {}
            Table::Packed { finite: true, .. } => {}
            _ => return Ok(false),
        }
        let mut xs = input.to_vec();
        let (bounds, live) = Bounds::normalize(&mut xs, self.objective)?;
        self.bounds.check(bounds)?;
        if live != xs.len() {
            return Ok(false);
        }
        match &self.table {
            Table::Full {
                b,
                finite: true,
                minima,
                ..
            } => self.compact(&xs, (y, w), b, minima, |v| v, |v| v),
            Table::Packed {
                b,
                finite: true,
                minima,
                range,
            } if bounds.inside(*range) => {
                self.compact(
                    &xs,
                    (y, w),
                    b,
                    minima,
                    |v| v.wide() as i32,
                    |v| T::from_integer(i64::from(v)),
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
    fn compact<E: Lane>(
        &self,
        xs: &[T],
        out: (&mut [T], &mut [u32]),
        b: &Matrix<E>,
        minima: &[T],
        cast: impl Fn(T) -> E,
        back: impl Fn(E) -> T,
    ) {
        let (y, w) = out;
        let mut ids = vec![0usize; self.m];
        let mut lo = T::MISSING;
        let mut hi = -T::MISSING;
        let mut second = hi;
        // Estimate the cut on the first query only, ignoring an isolated
        // high outlier. Every query verifies the cut independently.
        for (&v, &d) in xs.iter().zip(minima) {
            let z = v + d;
            lo = lo.lesser(z);
            second = second.greater(hi.lesser(z));
            hi = hi.greater(z);
        }
        // Large tables make rescans of strided columns more expensive.
        let cut = if self.m > 256 {
            lo.pivot::<4>(second.greater(lo), self.m)
        } else {
            lo.pivot::<3>(second.greater(lo), self.m)
        };
        for (i, x) in xs.chunks_exact(self.m).enumerate() {
            let mut used = 0;
            for (k, (&v, &d)) in x.iter().zip(minima).enumerate() {
                ids[used] = k;
                used += usize::from(v + d <= cut);
            }
            let target = &mut y[i * self.n..(i + 1) * self.n];
            let parents = if w.is_empty() {
                &mut [][..]
            } else {
                &mut w[i * self.n..(i + 1) * self.n]
            };
            let all = &ALL[..self.m];
            let mut selected = if used == 0 { all } else { &ids[..used] };
            loop {
                if parents.is_empty() && size_of::<E>() == 4 && self.n % 64 == 0 {
                    picked::<_, _, false, 64>(b, selected, x, target, &mut [], &cast, &back)
                } else if parents.is_empty() {
                    picked::<_, _, false, 16>(b, selected, x, target, &mut [], &cast, &back)
                } else {
                    picked::<_, _, true, 16>(b, selected, x, target, parents, &cast, &back)
                }

                if selected.len() == self.m
                    || !target.iter().fold(false, |f, &z| f | (z > cut))
                    || repair(b, cut, x, target, parents, &back)
                {
                    break;
                }
                // If the score distribution changes partway through the
                // batch, bound the extra work with a contiguous full scan.
                selected = all;
            }
        }
        if self.objective == crate::Objective::Max {
            for v in y {
                *v = -*v;
            }
        }
    }
}

#[inline(never)]
fn picked<T: Weight, E: Lane, const TRACE: bool, const C: usize>(
    b: &Matrix<E>,
    ids: &[usize],
    x: &[T],
    y: &mut [T],
    w: &mut [u32],
    cast: &impl Fn(T) -> E,
    back: &impl Fn(E) -> T,
) {
    for j in (0..b.cols).step_by(C) {
        let mut best = [E::MISSING; C];
        let mut parent = [E::Witness::from(u32::MAX); C];
        for &k in ids {
            let offset = k * b.cols + j;
            let row: &[E; C] = b.data[offset..offset + C].try_into().unwrap();
            let cost = cast(x[k]);
            for c in 0..C {
                let z = cost + row[c];
                let prev = best[c];
                if TRACE {
                    parent[c] = if z < prev {
                        E::Witness::from(k as u32)
                    } else {
                        parent[c]
                    };
                    best[c] = if z < prev { z } else { prev };
                } else {
                    best[c] = prev.lesser(z);
                }
            }
        }
        for c in 0..C {
            y[j + c] = back(best[c]);
            if TRACE {
                w[j + c] = parent[c].into() as u32
            }
        }
    }
}

#[inline(never)]
fn repair<T: Weight, E: Lane>(
    b: &Matrix<E>,
    cut: T,
    x: &[T],
    y: &mut [T],
    w: &mut [u32],
    back: &impl Fn(E) -> T,
) -> bool {
    let mut budget = 1 + y.len() / 16;
    for (j, d) in y.iter_mut().enumerate() {
        if *d > cut {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            let mut best = T::MISSING;
            let mut from = 0;
            for (k, (&v, row)) in x.iter().zip(b.rows()).enumerate() {
                let z = v + back(row[j]);
                if z < best {
                    best = z;
                    from = k as u32
                }
            }
            *d = best;
            if !w.is_empty() {
                w[j] = from;
            }
        }
    }
    true
}
