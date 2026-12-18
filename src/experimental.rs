//! Exact min-plus products via implicit shifted row generators. Enabled by
//! the `experimental` feature and excluded from tuning and automatic selection.
//!
//! For a selected output row v, compute `z[k] = min_j (B[k,j] - v[j])` and
//! `p[i] = min_k (A[i,k] + z[k])`. Every path decomposes into the lower
//! bound `p[i] + v[j]` and two nonnegative residuals. Once any path lies in
//! the band, every optimum for that cell lies there too.

use crate::{Error, INF, Matrix, NO_SOURCE, Product, numeric::Bounds};

/// Options for [`generator_product`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Nonnegative band. Zero enumerates tight paths only.
    pub band: u64,
    /// Seed for deterministic cut selection.
    pub seed: u64,
    /// Soft threshold in work units (one n² pass or individual probes,
    /// charged as n² and 1 respectively). Checked between rounds.
    pub direct_cap: Option<u128>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            band: 0,
            seed: 7943,
            direct_cap: None,
        }
    }
}
/// Diagnostics. Work counters exclude constant factors and sorting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Selected generator rows in order, including progress repairs.
    pub selected: Vec<usize>,
    /// Number of descent iterations.
    pub inner: u64,
    /// Number of near-tight triples inspected.
    pub probes: u128,
    /// Quadratic passes, including cached row and column construction.
    pub passes: u64,
    /// Number of descent limits reached.
    pub cap_exits: usize,
    /// Cells completed by direct search.
    pub direct_cells: usize,
}
struct Search<'a> {
    a: &'a Matrix<i64>,
    b: &'a Matrix<i64>,
    n: usize,
    options: Options,
    stats: Stats,
    rows: Vec<Option<Vec<i128>>>,
    cols: Vec<Option<Vec<i128>>>,
    lower: Vec<i128>,
    remaining: Vec<usize>,
    left: usize,
    values: Vec<i64>,
    witnesses: Vec<u32>,
}
impl Search<'_> {
    fn best(&self, i: usize, j: usize) -> (i64, u32) {
        (0..self.n)
            .map(|k| (self.a[i][k] + self.b[k][j], k as u32))
            .min()
            .unwrap()
    }
    fn load_column(&mut self, j: usize) {
        if self.cols[j].is_none() {
            self.stats.passes += 1;
            self.cols[j] = Some((0..self.n).map(|i| self.best(i, j).0 as i128).collect());
        }
    }
    fn load_row(&mut self, i: usize) {
        if self.rows[i].is_none() {
            self.stats.passes += 1;
            self.rows[i] = Some((0..self.n).map(|j| self.best(i, j).0 as i128).collect());
        }
    }
    fn cut(&mut self) -> i128 {
        if self.options.band == 0 {
            return 0;
        }
        self.options.seed = self.options.seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.options.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % self.options.band) as i128
    }
    fn pick(&mut self, j: usize) -> usize {
        let n = self.n;
        let band = self.options.band as i128;
        self.load_column(j);
        let tau = 4 * band - self.cut();
        let q = self.cols[j].as_ref().unwrap();
        let mut active: Vec<_> = (0..n)
            .filter(|&i| {
                let floor = self.lower[i * n + j];
                floor == i128::MIN || q[i] - floor > tau
            })
            .collect();
        for _ in 0..=n {
            let r = active[0];
            self.load_row(r);
            self.stats.inner += 1;
            self.stats.passes += 2;
            let q = self.cols[j].as_ref().unwrap();
            let z: Vec<_> = (0..n)
                .map(|k| {
                    active
                        .iter()
                        .map(|&i| self.a[i][k] as i128 - q[i])
                        .min()
                        .unwrap()
                })
                .collect();
            let v = self.rows[r].as_ref().unwrap();
            let (gap, col, floor) = (0..n)
                .map(|c| {
                    let f = (0..n).map(|k| z[k] + self.b[k][c] as i128).min().unwrap();
                    (v[c] - q[r] - f, c, f)
                })
                .max()
                .unwrap();
            if gap <= 2 * band {
                return r;
            }
            self.load_column(col);
            let limit = floor + self.cut();
            let (y, q) = (
                self.cols[col].as_ref().unwrap(),
                self.cols[j].as_ref().unwrap(),
            );
            active.retain(|&i| y[i] - q[i] <= limit);
        }
        self.stats.cap_exits += 1;
        active[0]
    }
    fn chart(&mut self, r: usize) {
        self.load_row(r);
        self.stats.selected.push(r);
        self.stats.passes += 3;
        let n = self.n;
        let width = 4 * self.options.band as i128;
        let v = self.rows[r].as_ref().unwrap();
        let z: Vec<_> = self
            .b
            .rows()
            .map(|row| {
                row.iter()
                    .zip(v)
                    .map(|(&b, &u)| b as i128 - u)
                    .min()
                    .unwrap()
            })
            .collect();
        let p: Vec<_> = self
            .a
            .rows()
            .map(|row| {
                row.iter()
                    .zip(&z)
                    .map(|(&a, &u)| a as i128 + u)
                    .min()
                    .unwrap()
            })
            .collect();
        for (row, &offset) in self.lower.chunks_exact_mut(n).zip(&p) {
            for (cell, &u) in row.iter_mut().zip(v) {
                *cell = (*cell).max(offset + u)
            }
        }
        let mut costs = vec![];
        for (k, row) in self.b.rows().enumerate() {
            costs.clear();
            for (j, &b) in row.iter().enumerate() {
                let cost = b as i128 - z[k] - v[j];
                if cost <= width {
                    costs.push((cost, j))
                }
            }
            if costs.is_empty() {
                continue;
            }
            if width != 0 {
                costs.sort_unstable()
            }
            for (i, &offset) in p.iter().enumerate() {
                let a = self.a[i][k] as i128 + z[k] - offset;
                if a > width {
                    continue;
                }
                for &(cost, j) in &costs {
                    if a + cost > width {
                        break;
                    }
                    self.stats.probes += 1;
                    let pos = i * n + j;
                    if self.witnesses[pos] == NO_SOURCE {
                        self.remaining[j] -= 1;
                        self.left -= 1;
                    }
                    let pair = (self.a[i][k] + row[j], k as u32);
                    if pair < (self.values[pos], self.witnesses[pos]) {
                        (self.values[pos], self.witnesses[pos]) = pair;
                    }
                }
            }
        }
    }
}

/// Compute an exact product of two finite, equally sized square integer
/// matrices. Widening the band changes the work but never relaxes the result.
/// Large tie sets can make this slower than direct multiplication.
///
/// ```
/// use tropical_kit::{Matrix, experimental::{Options, generator_product}};
/// let a = Matrix::try_from([[0, 1], [2, 0]])?;
/// let b = Matrix::try_from([[4, 1], [3, 5]])?;
/// let (result, stats) = generator_product(&a, &b, Options::default())?;
/// assert_eq!(result.values.as_slice(), &[4, 1, 3, 3]);
/// assert!(!stats.selected.is_empty());
/// # Ok::<(), tropical_kit::Error>(())
/// ```
pub fn generator_product(
    a: &Matrix<i64>,
    b: &Matrix<i64>,
    options: Options,
) -> Result<(Product<i64>, Stats), Error> {
    let n = a.rows;
    if n == 0 || n != a.cols || b.shape() != a.shape() {
        return Err(Error::Shape);
    }
    let validate = |m: &Matrix<i64>| {
        let mut bounds = Bounds::new();
        for &x in m.as_slice() {
            if x.unsigned_abs() >= INF as u64 {
                return Err(Error::InvalidWeight);
            }
            bounds.add(x)
        }
        Ok(bounds)
    };
    validate(a)?.check(validate(b)?)?;
    let len = n * n;
    let mut s = Search {
        a,
        b,
        n,
        options,
        stats: Stats::default(),
        rows: vec![None; n],
        cols: vec![None; n],
        lower: vec![i128::MIN; len],
        remaining: vec![n; n],
        left: len,
        values: vec![INF; len],
        witnesses: vec![NO_SOURCE; len],
    };
    while s.left > 0 {
        if options
            .direct_cap
            .is_some_and(|cap| (s.stats.passes as u128) * (len as u128) + s.stats.probes >= cap)
        {
            break;
        }
        let j = s.remaining.iter().position(|&num| num != 0).unwrap();
        let r = s.pick(j);
        let old = s.left;
        s.chart(r);
        if old == s.left {
            // The selected row itself always has a tight path in every column.
            s.chart(
                (0..n)
                    .find(|&i| s.witnesses[i * n + j] == NO_SOURCE)
                    .unwrap(),
            );
        }
        debug_assert!(s.left < old);
    }
    if s.left > 0 {
        for pos in 0..len {
            if s.witnesses[pos] == NO_SOURCE {
                (s.values[pos], s.witnesses[pos]) = s.best(pos / n, pos % n);
                s.stats.direct_cells += 1;
            }
        }
    }
    Ok((
        Product {
            values: Matrix::new(n, n, s.values)?,
            witnesses: Matrix::new(n, n, s.witnesses)?,
        },
        s.stats,
    ))
}
