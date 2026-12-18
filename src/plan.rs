use crate::{
    Error, Matrix, NO_SOURCE, Objective, Weight,
    blocks::Blocks,
    exceptions::Exceptions,
    kernels,
    numeric::Bounds,
    rank::{Prices, Rank},
    shortlist::Shortlist,
};

/// Choice of execution kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Method {
    /// Select a kernel from the table shape, density and verified structure.
    Auto,
    /// Scan all reachable rows.
    Dense,
    /// Compressed outgoing and incoming edge lists.
    Sparse,
    /// Store the worst edge per row and only its exceptions. Useful for
    /// smoothed transition counts with many equally unlikely successors.
    /// Works on rectangular tables and supports missing edges.
    Exceptions,
    /// Eliminate rows using a pilot upper bound.
    Bounded,
    /// Keep four incoming edges per destination and a bound on the rest.
    /// Best for repeated queries whose live source scores have a small range.
    /// Uncertain outputs are checked by a scan with exact tie breaking.
    Shortlist,
    /// Verify adjacent inequalities and run SMAWK on live rows.
    Monge,
    /// Adaptive two-order search on a finite square integer table.
    Rank,
    /// Two supplied tropical factors. Construct with [`Plan::factorized`].
    Factorized,
}

/// A temporary replacement. Deletion uses `None` and lasts one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edit<T> {
    /// Source row.
    pub source: usize,
    /// Destination column.
    pub destination: usize,
    /// Replacement cost or reward.
    pub value: Option<T>,
}
/// One vector product, including the least winning source for each column.
#[derive(Debug, Clone, PartialEq)]
pub struct Step<T> {
    /// Costs or rewards, in destination order.
    pub values: Vec<T>,
    /// Zero-based sources or [`NO_SOURCE`].
    pub witnesses: Vec<u32>,
}
/// A batch product in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Product<T> {
    /// One result per query and destination.
    pub values: Matrix<T>,
    /// Least optimal sources or [`NO_SOURCE`].
    pub witnesses: Matrix<u32>,
}

/// Reusable buffers for [`Plan::step_into`]. A workspace can move between plans.
#[derive(Debug)]
pub struct Workspace<T> {
    pub(crate) x: Vec<T>,
    pub(crate) out: Step<T>,
    changes: Vec<(usize, usize, T)>,
    pub(crate) scratch: kernels::Scratch<T>,
}
impl<T> Default for Workspace<T> {
    fn default() -> Self {
        Self {
            x: vec![],
            out: Step {
                values: vec![],
                witnesses: vec![],
            },
            changes: vec![],
            scratch: kernels::Scratch::default(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Csr<T> {
    offsets: Vec<usize>,
    edges: Vec<(u32, T)>,
}
impl<T: Weight> Csr<T> {
    fn build(count: usize, edges: &[(usize, usize, T)], transpose: bool) -> Self {
        let mut offsets = vec![0; count + 1];
        let pair = |i, j| if transpose { (j, i) } else { (i, j) };
        for &(i, j, _) in edges {
            offsets[pair(i, j).0 + 1] += 1
        }
        for k in 0..count {
            offsets[k + 1] += offsets[k]
        }
        let mut cursor = offsets.clone();
        let mut packed = vec![(0, T::ZERO); edges.len()];
        for &(i, j, v) in edges {
            let (r, c) = pair(i, j);
            packed[cursor[r]] = (c as u32, v);
            cursor[r] += 1;
        }
        Self {
            offsets,
            edges: packed,
        }
    }
    fn row(&self, k: usize) -> &[(u32, T)] {
        &self.edges[self.offsets[k]..self.offsets[k + 1]]
    }
}
#[derive(Debug)]
pub(crate) enum Table<T> {
    Packed {
        b: Matrix<i32>,
        finite: bool,
        minima: Vec<T>,
        range: (i64, i64),
    },
    Toeplitz(Vec<T>),
    Exceptions(Exceptions<T>),
    Blocks(Blocks),
    Shortlist(Box<Shortlist<T>>),
    Factors {
        left: Matrix<T>,
        right: Matrix<T>,
    },
    Full {
        b: Matrix<T>,
        finite: bool,
        minima: Vec<T>,
        rank: Option<Box<Rank>>,
    },
    Sparse {
        outgoing: Csr<T>,
        incoming: Csr<T>,
    },
}

/// An immutable, thread-shareable transition index. All arithmetic is checked
/// before kernel entry against the extrema of the whole table.
#[derive(Debug)]
pub struct Plan<T> {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) objective: Objective,
    pub(crate) method: Method,
    pub(crate) table: Table<T>,
    pub(crate) bounds: Bounds<T>,
}
impl<T: Weight> Plan<T> {
    /// Preprocess a nonempty matrix with automatic method selection.
    pub fn new(b: Matrix<T>, objective: Objective) -> Result<Self, Error> {
        Self::with_method(b, objective, Method::Auto)
    }
    /// Request a specific kernel. Rank uses zero prices by default.
    pub fn with_method(b: Matrix<T>, objective: Objective, method: Method) -> Result<Self, Error> {
        Self::build(b, objective, method, Prices::Zero)
    }
    pub(crate) fn build(
        mut b: Matrix<T>,
        objective: Objective,
        mut method: Method,
        prices: Prices,
    ) -> Result<Self, Error> {
        if method == Method::Factorized {
            return Err(Error::Unsupported);
        }
        let (m, n) = b.shape();
        if m == 0 {
            return Err(Error::Shape);
        }
        let try_bounds = method == Method::Auto && m >= 64 && n >= 64;
        let mut minima = vec![];
        let (bounds, count) = if (method == Method::Bounded || try_bounds) && !T::INTEGER && n >= 64
        {
            Bounds::rows(&mut b.data, objective, n, &mut minima)?
        } else {
            Bounds::normalize(&mut b.data, objective)?
        };
        let finite = count == b.data.len();
        let automatic = method == Method::Auto;
        if method == Method::Auto {
            method = if count as u64 * 20 <= b.data.len() as u64 * 3 {
                Method::Sparse
            } else if finite && T::INTEGER && m.min(n) >= 16 && kernels::monge(&b) {
                Method::Monge
            } else if try_bounds && (finite || !T::INTEGER) {
                Method::Bounded
            } else {
                Method::Dense
            };
        } else if method == Method::Monge {
            if !finite || !T::INTEGER {
                return Err(Error::Unsupported);
            }
            if !kernels::monge(&b) {
                return Err(Error::NotMonge);
            }
        }
        if method == Method::Exceptions
            || (automatic
                && finite
                && matches!(method, Method::Bounded | Method::Dense)
                && m >= 48
                && n >= 48)
        {
            if let Some(index) = Exceptions::build(&b, automatic) {
                return Ok(Self {
                    m,
                    n,
                    objective,
                    method: Method::Exceptions,
                    bounds,
                    table: Table::Exceptions(index),
                });
            }
        }
        // Once the inequalities are verified, check whether every
        // diagonal is constant. Store just the left and top borders.
        if method == Method::Monge && (1..m).all(|i| b[i][1..] == b[i - 1][..n - 1]) {
            let d = (0..m)
                .rev()
                .map(|i| b[i][0])
                .chain(b[0][1..].iter().copied())
                .collect();
            return Ok(Self {
                m,
                n,
                objective,
                method,
                bounds,
                table: Table::Toeplitz(d),
            });
        }
        if method == Method::Sparse {
            let mut edges = Vec::with_capacity(count);
            for (idx, v) in b.data.into_iter().enumerate() {
                if v != T::MISSING {
                    edges.push((idx / n, idx % n, v))
                }
            }
            return Ok(Self::sparse(m, n, objective, &edges, bounds));
        }
        if method == Method::Shortlist {
            return Ok(Self {
                m,
                n,
                bounds,
                method,
                objective,
                table: Table::Shortlist(Box::new(Shortlist::new(b, finite))),
            });
        }
        let rank = if method == Method::Rank {
            if !finite || !T::INTEGER || m != n {
                return Err(Error::Unsupported);
            }
            Some(Box::new(Rank::new(&b, objective, prices)?))
        } else {
            None
        };
        if method != Method::Bounded {
            minima = vec![];
        }
        if matches!(method, Method::Dense | Method::Bounded) {
            if let Some(range) = bounds.packed_range() {
                let data = if finite {
                    b.data.into_iter().map(|v| v.wide() as i32).collect()
                } else {
                    b.data
                        .into_iter()
                        .map(|v| {
                            if v == T::MISSING {
                                i32::MAX
                            } else {
                                v.wide() as i32
                            }
                        })
                        .collect()
                };
                let packed = Matrix::new(m, n, data)?;
                // Reduce narrow entries directly. A completely empty row
                // must use the public sentinel when widened again.
                if method == Method::Bounded {
                    minima = packed
                        .rows()
                        .map(|row| match row.iter().copied().fold(i32::MAX, i32::min) {
                            i32::MAX => T::MISSING,
                            v => T::from_integer(i64::from(v)),
                        })
                        .collect();
                }
                return Ok(Self {
                    m,
                    n,
                    objective,
                    method,
                    bounds,
                    table: Table::Packed {
                        b: packed,
                        finite,
                        minima,
                        range,
                    },
                });
            }
        }
        if method == Method::Bounded && minima.is_empty() {
            minima = b
                .rows()
                .map(|row| row.iter().copied().fold(T::MISSING, |a, b| a.lesser(b)))
                .collect();
        }
        Ok(Self {
            m,
            n,
            objective,
            method,
            bounds,
            table: Table::Full {
                b,
                finite,
                minima,
                rank,
            },
        })
    }

    /// Construct a sparse index without allocating a dense table. Parallel
    /// edges compete by objective. An edit replaces all copies of one edge.
    ///
    /// ```
    /// use tropical_kit::{INF, NO_SOURCE, Objective, Plan};
    /// let arcs = [(0, 1, 7_i64), (1, 2, 4), (1, 2, 2)];
    /// let plan = Plan::from_edges(3, 4, Objective::Min, arcs)?;
    /// let result = plan.step(&[0, 1, INF])?;
    /// assert_eq!(result.values, [INF, 7, 3, INF]);
    /// assert_eq!(result.witnesses, [NO_SOURCE, 0, 1, NO_SOURCE]);
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn from_edges(
        m: usize,
        n: usize,
        objective: Objective,
        edges: impl IntoIterator<Item = (usize, usize, T)>,
    ) -> Result<Self, Error> {
        if m == 0 || n == 0 || m >= 1 << 30 || n >= 1 << 30 {
            return Err(Error::Shape);
        }
        let mut sorted = vec![];
        for (i, j, v) in edges {
            if i >= m || j >= n {
                return Err(Error::Index);
            }
            let v = objective.normalize(v)?;
            if v != T::MISSING {
                sorted.push((i, j, v))
            }
        }
        sorted.sort_unstable_by_key(|&(i, j, _)| (i, j));
        sorted.dedup_by(|new, old| {
            if new.0 != old.0 || new.1 != old.1 {
                return false;
            }
            if new.2 < old.2 {
                old.2 = new.2
            }
            true
        });
        let mut bounds = Bounds::new();
        for &(_, _, v) in &sorted {
            bounds.add(v)
        }
        Ok(Self::sparse(m, n, objective, &sorted, bounds))
    }
    fn sparse(
        m: usize,
        n: usize,
        objective: Objective,
        edges: &[(usize, usize, T)],
        bounds: Bounds<T>,
    ) -> Self {
        Self {
            m,
            n,
            objective,
            method: Method::Sparse,
            bounds,
            table: if let Some(blocks) = bounds
                .packed_range()
                .and_then(|range| Blocks::build(n, edges, range))
            {
                Table::Blocks(blocks)
            } else {
                Table::Sparse {
                    outgoing: Csr::build(m, edges, false),
                    incoming: Csr::build(n, edges, true),
                }
            },
        }
    }
    /// Source and destination counts.
    pub fn shape(&self) -> (usize, usize) {
        (self.m, self.n)
    }
    /// Objective in the caller's sign convention.
    pub fn objective(&self) -> Objective {
        self.objective
    }
    /// The selected kernel after resolving automatic selection.
    pub fn method(&self) -> Method {
        self.method
    }
    /// Sentinel for an absent edge or unreachable state.
    pub fn unreachable(&self) -> T {
        self.objective.flip(T::MISSING)
    }
    /// Compute one vector product.
    pub fn step(&self, x: &[T]) -> Result<Step<T>, Error> {
        self.step_edited(x, &[])
    }
    /// Apply a set of one-step replacements. Duplicate coordinates are errors.
    pub fn step_edited(&self, x: &[T], edits: &[Edit<T>]) -> Result<Step<T>, Error> {
        let mut w = Workspace::default();
        self.step_into(x, edits, &mut w)?;
        Ok(w.out)
    }
    pub(crate) fn prepare(&self, x: &[T], buffer: &mut Vec<T>) -> Result<(), Error> {
        if x.len() != self.m {
            return Err(Error::Shape);
        }
        buffer.clear();
        buffer.extend_from_slice(x);
        let (bounds, _) = Bounds::normalize(buffer, self.objective)?;
        self.bounds.check(bounds)
    }
    /// Reuse scratch and output buffers. The returned result borrows the workspace.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for an incorrect vector size, [`Error::Index`]
    /// for invalid edit coordinates and [`Error::DuplicateEdit`] for repeats.
    /// Invalid scores return [`Error::InvalidWeight`]. If finite sums may
    /// exceed the representable range, returns [`Error::Overflow`].
    ///
    /// ```
    /// use tropical_kit::{Matrix, Objective, Plan, Workspace};
    /// let plan = Plan::new(Matrix::try_from([[2, 0], [1, 3]])?, Objective::Max)?;
    /// let mut buffers = Workspace::default();
    /// for x in [[2_i64, 1], [0, 4]] {
    ///     let result = plan.step_into(&x, &[], &mut buffers)?;
    ///     assert_eq!(result, &plan.step(&x)?);
    /// }
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn step_into<'a>(
        &self,
        x: &[T],
        edits: &[Edit<T>],
        w: &'a mut Workspace<T>,
    ) -> Result<&'a Step<T>, Error> {
        self.prepare(x, &mut w.x)?;
        w.changes.clear();
        for e in edits {
            if e.source >= self.m || e.destination >= self.n {
                return Err(Error::Index);
            }
            let v = self
                .objective
                .normalize(e.value.unwrap_or(self.unreachable()))?;
            if w.x[e.source] != T::MISSING && v != T::MISSING {
                w.x[e.source].sum(v).ok_or(Error::Overflow)?;
            }
            w.changes.push((e.destination, e.source, v));
        }
        w.changes.sort_unstable_by_key(|&(j, k, _)| (j, k));
        if w.changes
            .windows(2)
            .any(|p| p[0].0 == p[1].0 && p[0].1 == p[1].1)
        {
            return Err(Error::DuplicateEdit);
        }
        let scan = self.method == Method::Bounded && self.prefer_scan(&w.x);
        let out = &mut w.out;
        out.values.resize(self.n, T::MISSING);
        out.values.fill(T::MISSING);
        out.witnesses.resize(self.n, NO_SOURCE);
        out.witnesses.fill(NO_SOURCE);
        match &self.table {
            Table::Packed {
                b,
                finite,
                minima,
                range,
            } => kernels::packed::<T, true>(
                b,
                *finite,
                if scan { &[] } else { minima },
                *range,
                &w.x,
                (&mut out.values, &mut out.witnesses),
                &mut w.scratch,
            ),
            Table::Shortlist(index) => index.step(&w.x, out, &mut w.scratch),
            Table::Blocks(index) => index.step(&w.x, out, &mut w.scratch),
            Table::Exceptions(index) => index.step(&w.x, out),
            Table::Toeplitz(d) => kernels::toeplitz(&w.x, d, out, &mut w.scratch),
            Table::Factors { left, right } => {
                crate::structured::factor_step(left, right, &w.x, out)
            }
            Table::Sparse { incoming, .. } if !w.x.contains(&T::MISSING) => {
                // With all sources live, reduce a whole incoming list in
                // registers. Sources are sorted, so a strict update settles ties.
                for j in 0..self.n {
                    let (mut best, mut winner) = (T::MISSING, NO_SOURCE);
                    for &(k, cost) in incoming.row(j) {
                        let z = w.x[k as usize] + cost;
                        if z < best {
                            best = z;
                            winner = k
                        }
                    }
                    out.values[j] = best;
                    out.witnesses[j] = winner;
                }
            }
            Table::Sparse { outgoing, .. } => {
                for (k, &v) in w.x.iter().enumerate() {
                    if v == T::MISSING {
                        continue;
                    }
                    for &(j, b) in outgoing.row(k) {
                        let j = j as usize;
                        let z = v + b;
                        let take = z < out.values[j];
                        let old = out.witnesses[j];
                        out.witnesses[j] = if take { k as u32 } else { old };
                        out.values[j] = if take { z } else { out.values[j] };
                    }
                }
            }
            Table::Full {
                b,
                finite,
                minima,
                rank,
            } => match self.method {
                Method::Monge => {
                    kernels::smawk(&w.x, out, &mut w.scratch, |k, j| b.data[k * self.n + j])
                }
                Method::Rank => rank
                    .as_ref()
                    .unwrap()
                    .query(b, &w.x, out, &mut w.scratch.rank),
                Method::Bounded if !scan => kernels::bounded::<T, true>(
                    b,
                    *finite,
                    minima,
                    &w.x,
                    (&mut out.values, &mut out.witnesses),
                    &mut w.scratch,
                ),
                _ => kernels::dense(b, *finite, &w.x, out),
            },
        }
        for group in w.changes.chunk_by(|a, b| a.0 == b.0) {
            self.repair(&w.x, out, group)
        }
        if self.objective == Objective::Max {
            for v in &mut out.values {
                *v = -*v
            }
        }
        Ok(out)
    }

    fn repair(&self, x: &[T], out: &mut Step<T>, changes: &[(usize, usize, T)]) {
        let j = changes[0].0;
        let winner = out.witnesses[j] as usize;
        // If the old optimum survives, only new candidates can beat it.
        let rescan = changes
            .iter()
            .any(|&(_, k, v)| k == winner && (v == T::MISSING || x[k] + v > out.values[j]));
        if rescan {
            out.values[j] = T::MISSING;
            out.witnesses[j] = NO_SOURCE;
            let mut next = 0;
            let mut visit = |k: usize, v: T| {
                while next < changes.len() && changes[next].1 < k {
                    next += 1
                }
                if next < changes.len() && changes[next].1 == k {
                    return;
                }
                if v != T::MISSING && x[k] != T::MISSING {
                    kernels::offer(out, j, k, x[k] + v)
                }
            };
            match &self.table {
                Table::Packed { b, .. } => {
                    for k in 0..self.m {
                        if b[k][j] != i32::MAX {
                            visit(k, T::from_integer(b[k][j] as i64))
                        }
                    }
                }
                Table::Shortlist(index) => {
                    for k in 0..self.m {
                        visit(k, index.b[k][j])
                    }
                }
                Table::Blocks(index) => index.incoming(j, &mut visit),
                Table::Exceptions(index) => {
                    for k in 0..self.m {
                        visit(k, index.entry(k, j))
                    }
                }
                Table::Toeplitz(d) => {
                    for k in 0..self.m {
                        visit(k, d[self.m - 1 - k + j])
                    }
                }
                Table::Factors { left, right } => {
                    for k in 0..self.m {
                        visit(k, crate::structured::entry(left, right, k, j))
                    }
                }
                Table::Full { b, .. } => {
                    for k in 0..self.m {
                        visit(k, b[k][j])
                    }
                }
                Table::Sparse { incoming, .. } => {
                    for &(k, v) in incoming.row(j) {
                        visit(k as usize, v)
                    }
                }
            }
        }
        for &(_, k, v) in changes {
            if v != T::MISSING && x[k] != T::MISSING {
                kernels::offer(out, j, k, x[k] + v)
            }
        }
    }
}
