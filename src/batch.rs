use crate::{
    Error, Matrix, Method, Objective, Plan, Product, Weight, Workspace, kernels,
    numeric::{Lane, cells},
    plan::Table,
};

/// Compute a min-plus product with witnesses. For repeated calls, reuse a [`Plan`].
pub fn min_plus<T: Weight>(a: &Matrix<T>, b: Matrix<T>) -> Result<Product<T>, Error> {
    Plan::new(b, Objective::Min)?.apply(a)
}
/// Compute a max-plus product with witnesses.
pub fn max_plus<T: Weight>(a: &Matrix<T>, b: Matrix<T>) -> Result<Product<T>, Error> {
    Plan::new(b, Objective::Max)?.apply(a)
}

impl<T: Weight> Matrix<T> {
    /// Multiply with a borrowed right matrix, returning the least winning
    /// source for each entry. Short finite batches can skip the plan copy.
    /// Reuse a [`Plan`] for repeated products with the same right side.
    ///
    /// ```
    /// use tropical_kit::{Matrix, Objective};
    /// let a = Matrix::try_from([[3_i64, 2]])?;
    /// let b = Matrix::try_from([[1, -1], [2, 2]])?;
    /// let out = a.product(&b, Objective::Max)?;
    /// assert_eq!(out.values[0], [4, 4]);
    /// assert_eq!(out.witnesses[0], [0, 1]);
    /// assert_eq!(out.values, a.product_scores(&b, Objective::Max)?);
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn product(&self, b: &Self, objective: Objective) -> Result<Product<T>, Error> {
        if let Some((values, w)) = self.short_batch::<true>(b, objective)? {
            return Ok(Product {
                values,
                witnesses: Matrix::new(self.rows, b.cols, w)?,
            });
        }
        Plan::new(b.clone(), objective)?.apply(self)
    }

    /// Multiply borrowed matrices and omit the predecessor matrix.
    pub fn product_scores(&self, b: &Self, objective: Objective) -> Result<Self, Error> {
        if let Some((values, _)) = self.short_batch::<false>(b, objective)? {
            return Ok(values);
        }
        Plan::new(b.clone(), objective)?.scores(self)
    }

    fn short_batch<const TRACE: bool>(
        &self,
        b: &Self,
        objective: Objective,
    ) -> Result<Option<(Self, Vec<u32>)>, Error> {
        if self.cols != b.rows {
            return Err(Error::Shape);
        }
        // A sufficient condition for every pairwise sum to stay finite.
        // Any failed certificate delegates to full validation and indexing.
        let safe = |data: &[T]| data.iter().fold(true, |ok, v| ok & v.half_range());
        if self.rows > 4 || !safe(&self.data) || !safe(&b.data) {
            return Ok(None);
        }
        let len = cells::<T>(self.rows, b.cols)?;
        let mut y = vec![objective.flip(T::MISSING); len];
        let mut w = vec![crate::NO_SOURCE; if TRACE { len } else { 0 }];
        if objective == Objective::Min {
            self.direct::<TRACE, false>(b, &mut y, &mut w);
        } else {
            self.direct::<TRACE, true>(b, &mut y, &mut w);
        }
        Ok(Some((Self::new(self.rows, b.cols, y)?, w)))
    }

    fn direct<const TRACE: bool, const MAX: bool>(&self, b: &Self, y: &mut [T], w: &mut [u32]) {
        for (k, row) in b.rows().enumerate() {
            for (i, x) in self.rows().enumerate() {
                let dest = i * b.cols..(i + 1) * b.cols;
                let parents = if TRACE {
                    &mut w[dest.clone()]
                } else {
                    &mut [][..]
                };
                kernels::wide_row::<T, TRACE, MAX>(row, x[k], k as u32, &mut y[dest], parents);
            }
        }
    }
}

impl<T: Weight> Plan<T> {
    /// Evaluate every row of a query matrix, in order. Empty batches are accepted.
    pub fn apply(&self, a: &Matrix<T>) -> Result<Product<T>, Error> {
        self.apply_parallel(a, 1)
    }
    /// Evaluate independent row chunks using the caller and up to `workers - 1`
    /// scoped threads. Results are deterministic.
    pub fn apply_parallel(&self, a: &Matrix<T>, workers: usize) -> Result<Product<T>, Error> {
        let (values, witnesses) = self.batch(a, workers, true)?;
        Ok(Product {
            values,
            witnesses: Matrix::new(a.rows, self.n, witnesses)?,
        })
    }
    /// Compute only scores. The dense path skips witness storage and comparisons
    /// for tie breaking. Other methods reuse one vector of scratch witnesses.
    pub fn scores(&self, a: &Matrix<T>) -> Result<Matrix<T>, Error> {
        self.scores_parallel(a, 1)
    }
    /// Parallel version of [`Plan::scores`].
    pub fn scores_parallel(&self, a: &Matrix<T>, workers: usize) -> Result<Matrix<T>, Error> {
        self.batch(a, workers, false).map(|(values, _)| values)
    }

    fn batch(
        &self,
        a: &Matrix<T>,
        workers: usize,
        trace: bool,
    ) -> Result<(Matrix<T>, Vec<u32>), Error> {
        if a.cols != self.m {
            return Err(Error::Shape);
        }
        if workers == 0 {
            return Err(Error::Empty);
        }
        let len = cells::<T>(a.rows, self.n)?;
        let mut y = vec![T::MISSING; len];
        let mut w = vec![crate::NO_SOURCE; if trace { len } else { 0 }];
        let count = workers.min(a.rows);
        if count <= 1 {
            self.run_chunk(a.as_slice(), &mut y, &mut w)?;
        } else {
            let rows = a.rows.div_ceil(count);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(count - 1);
                let (here, inputs) = a.data.split_at(rows * self.m);
                let (local, outputs) = y.split_at_mut(rows * self.n);
                let (witnesses, mut rest) = w.split_at_mut(if trace { local.len() } else { 0 });
                for (input, output) in inputs
                    .chunks(rows * self.m)
                    .zip(outputs.chunks_mut(rows * self.n))
                {
                    let (parents, next) = rest.split_at_mut(if trace { output.len() } else { 0 });
                    rest = next;
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || self.run_chunk(input, output, parents))
                            .map_err(|_| Error::Worker)?,
                    );
                }
                let result = self.run_chunk(here, local, witnesses);
                for thread in handles {
                    thread.join().map_err(|_| Error::Worker)??
                }
                result
            })?;
        }
        Ok((Matrix::new(a.rows, self.n, y)?, w))
    }
    fn run_chunk(&self, input: &[T], y: &mut [T], w: &mut [u32]) -> Result<(), Error> {
        let bounded = self.method == Method::Bounded;
        // Limit scratch to a fixed number of query vectors and resample
        // the workload when a long batch changes distribution.
        const PANEL: usize = 512;
        if bounded && input.len() / self.m > PANEL {
            for (i, part) in input.chunks(PANEL * self.m).enumerate() {
                let start = i * PANEL * self.n;
                let end = start + part.len() / self.m * self.n;
                let parents = if w.is_empty() {
                    &mut [][..]
                } else {
                    &mut w[start..end]
                };
                self.run_chunk(part, &mut y[start..end], parents)?;
            }
            return Ok(());
        }
        let mut scratch = Workspace::default();
        if bounded && self.try_columns(input, y, w)? {
            return Ok(());
        }
        if bounded && !self.prefer_scan(input) {
            if self.try_rows(input, y, w)? {
                return Ok(());
            }
            for (i, (x, dest)) in input
                .chunks_exact(self.m)
                .zip(y.chunks_exact_mut(self.n))
                .enumerate()
            {
                self.prepare(x, &mut scratch.x)?;
                let trace = !w.is_empty();
                let parents = if trace {
                    &mut w[i * self.n..(i + 1) * self.n]
                } else {
                    &mut [][..]
                };
                let dst = (&mut dest[..], parents);
                let x = &scratch.x;
                let s = &mut scratch.scratch;
                match &self.table {
                    Table::Packed {
                        b,
                        finite,
                        minima,
                        range,
                    } => {
                        if trace {
                            kernels::packed::<T, true>(b, *finite, minima, *range, x, dst, s);
                        } else {
                            kernels::packed::<T, false>(b, *finite, minima, *range, x, dst, s);
                        }
                    }
                    Table::Full {
                        b, finite, minima, ..
                    } => {
                        if trace {
                            kernels::bounded::<T, true>(b, *finite, minima, x, dst, s);
                        } else {
                            kernels::bounded::<T, false>(b, *finite, minima, x, dst, s);
                        }
                    }
                    _ => unreachable!(),
                }
                if self.objective == Objective::Max {
                    for v in dest {
                        *v = -*v;
                    }
                }
            }
            return Ok(());
        }
        if self.method == Method::Dense || bounded {
            // A panel of four queries shares each right-hand row, even when
            // the entire table is much larger than the last-level cache.
            let mut panel = Vec::new();
            let mut narrow = Vec::new();
            let mut packed = Vec::new();
            for (tile, rows) in input.chunks(self.m * 4).enumerate() {
                panel.clear();
                for x in rows.chunks_exact(self.m) {
                    self.prepare(x, &mut scratch.x)?;
                    panel.extend_from_slice(&scratch.x);
                }
                let start = tile * 4 * self.n;
                let end = start + rows.len() / self.m * self.n;
                let dest = &mut y[start..end];
                let parents = if w.is_empty() {
                    &mut [][..]
                } else {
                    &mut w[start..end]
                };
                match &self.table {
                    Table::Packed {
                        b, finite, range, ..
                    } if kernels::fits(&panel, *range) => {
                        narrow.clear();
                        narrow.resize(dest.len(), i32::MAX);
                        if *finite && self.n >= 16 && !panel.contains(&T::MISSING) {
                            packed.clear();
                            packed.extend(panel.iter().map(|v| v.wide() as i32));
                            if parents.is_empty() {
                                dense_tile::<i32, false>(b, &packed, &mut narrow, &mut [])
                            } else {
                                dense_tile::<i32, true>(b, &packed, &mut narrow, parents)
                            }
                        } else {
                            for (k, row) in b.rows().enumerate() {
                                for (i, x) in panel.chunks_exact(self.m).enumerate() {
                                    if x[k] == T::MISSING {
                                        continue;
                                    }
                                    let r = i * self.n..(i + 1) * self.n;
                                    let cost = x[k].wide() as i32;
                                    if parents.is_empty() {
                                        kernels::narrow_row::<false>(
                                            row,
                                            *finite,
                                            cost,
                                            k as u32,
                                            &mut narrow[r],
                                            &mut [],
                                        );
                                    } else {
                                        kernels::narrow_row::<true>(
                                            row,
                                            *finite,
                                            cost,
                                            k as u32,
                                            &mut narrow[r.clone()],
                                            &mut parents[r],
                                        );
                                    }
                                }
                            }
                        }
                        kernels::unpack(&narrow, dest);
                    }
                    Table::Full { b, finite, .. } if *finite || !T::INTEGER => {
                        if parents.is_empty() {
                            dense_tile::<T, false>(b, &panel, dest, &mut [])
                        } else {
                            dense_tile::<T, true>(b, &panel, dest, parents)
                        }
                    }
                    _ => {
                        self.single_rows(rows, dest, parents, &mut scratch)?;
                        continue;
                    }
                }
                if self.objective == Objective::Max {
                    for v in dest {
                        *v = -*v
                    }
                }
            }
            return Ok(());
        }
        self.single_rows(input, y, w, &mut scratch)
    }
    fn single_rows(
        &self,
        input: &[T],
        y: &mut [T],
        w: &mut [u32],
        scratch: &mut Workspace<T>,
    ) -> Result<(), Error> {
        for (i, x) in input.chunks_exact(self.m).enumerate() {
            let step = self.step_into(x, &[], scratch)?;
            let range = i * self.n..(i + 1) * self.n;
            y[range.clone()].copy_from_slice(&step.values);
            if !w.is_empty() {
                w[range].copy_from_slice(&step.witnesses)
            }
        }
        Ok(())
    }
}

fn dense_tile<T: Lane, const TRACE: bool>(
    b: &Matrix<T>,
    xs: &[T],
    out: &mut [T],
    parents: &mut [u32],
) {
    if !(TRACE && !T::INTEGER && size_of::<T>() == 4)
        && b.cols >= 16
        && (!T::INTEGER || !xs.contains(&T::MISSING))
    {
        if TRACE || T::INTEGER {
            for (i, x) in xs.chunks_exact(b.rows).enumerate() {
                let start = i * b.cols;
                let w = if TRACE {
                    &mut parents[start..]
                } else {
                    &mut [][..]
                };
                strips::<T, TRACE, 1>(b, x, &mut out[start..], w);
            }
        } else {
            let mut pair = Vec::with_capacity(2 * b.rows);
            let mut xs = xs.chunks_exact(2 * b.rows);
            let mut start = 0;
            for x in &mut xs {
                pair.clear();
                for k in 0..b.rows {
                    pair.extend_from_slice(&[x[k], x[k + b.rows]]);
                }
                strips::<T, false, 2>(b, &pair, &mut out[start..], &mut []);
                start += 2 * b.cols;
            }
            if !xs.remainder().is_empty() {
                strips::<T, false, 1>(b, xs.remainder(), &mut out[start..], &mut []);
            }
        }
        return;
    }
    for (k, row) in b.rows().enumerate() {
        for (i, x) in xs.chunks_exact(b.rows).enumerate() {
            if x[k] != T::MISSING {
                let r = i * b.cols..(i + 1) * b.cols;
                let w = if TRACE {
                    &mut parents[r.clone()]
                } else {
                    &mut [][..]
                };
                kernels::wide_row::<T, TRACE, false>(row, x[k], k as u32, &mut out[r], w);
            }
        }
    }
}

fn strips<T: Lane, const TRACE: bool, const R: usize>(
    b: &Matrix<T>,
    x: &[T],
    out: &mut [T],
    parents: &mut [u32],
) {
    let end = b.cols / 16 * 16;
    for j in (0..end).step_by(16) {
        let w = if TRACE {
            &mut parents[j..]
        } else {
            &mut [][..]
        };
        strip::<T, TRACE, R, 16>(b.cols, x, &b.data[j..], &mut out[j..], w);
    }
    if end != b.cols {
        for (k, row) in b.rows().enumerate() {
            for r in 0..R {
                let dest = r * b.cols + end..(r + 1) * b.cols;
                let w = if TRACE {
                    &mut parents[dest.clone()]
                } else {
                    &mut [][..]
                };
                kernels::wide_row::<T, TRACE, false>(
                    &row[end..],
                    x[k * R + r],
                    k as u32,
                    &mut out[dest],
                    w,
                );
            }
        }
    }
}

// Independent output lanes stay in registers for the whole reduction.
// Match the witness lane width to the score for vectorized comparisons.
#[inline(never)]
fn strip<T: Lane, const TRACE: bool, const R: usize, const C: usize>(
    n: usize,
    xs: &[T],
    b: &[T],
    y: &mut [T],
    w: &mut [u32],
) {
    let mut best = [[T::MISSING; C]; R];
    let mut winners = [[T::Witness::from(u32::MAX); C]; R];
    let mut offset = 0;
    for (k, x) in xs.chunks_exact(R).enumerate() {
        let row: &[T; C] = b[offset..offset + C].try_into().unwrap();
        for r in 0..R {
            for c in 0..C {
                let v = x[r] + row[c];
                let cur = best[r][c];
                if TRACE {
                    let old = winners[r][c];
                    winners[r][c] = if v < cur {
                        T::Witness::from(k as u32)
                    } else {
                        old
                    };
                    best[r][c] = if v < cur { v } else { cur };
                } else {
                    best[r][c] = cur.lesser(v);
                }
            }
        }
        offset += n;
    }
    for r in 0..R {
        y[n * r..n * r + C].copy_from_slice(&best[r]);
        if TRACE {
            for c in 0..C {
                w[n * r + c] = winners[r][c].into() as u32;
            }
        }
    }
}
