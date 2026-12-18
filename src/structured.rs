//! Matrix-free plans. Both variants use the same validation and edit repair
//! entry points as explicit tables.
use crate::{
    Error, Matrix, Method, Objective, Plan, Step, Weight, kernels::offer, numeric::Bounds,
    plan::Table,
};

impl Plan<i64> {
    /// Construct a Monge plan from the m+n-1 diagonals of a Toeplitz table.
    /// Entry (k,j) is `diagonals[m-1-k+j]`. The sequence must be finite and
    /// discretely convex for min, concave for max. Storage, verification and
    /// unedited queries all take O(m+n).
    ///
    /// ```
    /// use tropical_kit::{Plan, Objective};
    /// let plan = Plan::toeplitz(3, 3, vec![4, 1, 0, 1, 4], Objective::Min)?;
    /// assert_eq!(plan.step(&[0, 9, 9])?.values, [0, 1, 4]);
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn toeplitz(
        m: usize,
        n: usize,
        mut diagonals: Vec<i64>,
        objective: Objective,
    ) -> Result<Self, Error> {
        if m == 0 || n == 0 || m >= 1 << 30 || n >= 1 << 30 || diagonals.len() != m + n - 1 {
            return Err(Error::Shape);
        }
        let mut bounds = Bounds::new();
        for d in &mut diagonals {
            *d = objective.normalize(*d)?;
            if *d == crate::INF {
                return Err(Error::Unsupported);
            }
            bounds.add(*d);
        }
        if diagonals
            .windows(3)
            .any(|d| i128::from(d[0]) + i128::from(d[2]) < 2 * i128::from(d[1]))
        {
            return Err(Error::NotMonge);
        }
        Ok(Self {
            m,
            n,
            objective,
            method: Method::Monge,
            bounds,
            table: Table::Toeplitz(diagonals),
        })
    }

    /// Index the implicit table B = left ⊗ right, with factors of dimensions
    /// m×r and r×n. Construction and each unedited query take O((m+n)r).
    /// Missing entries are allowed. Intermediate ties prefer the least
    /// original source, independent of the ordering of the factors.
    ///
    /// ```
    /// use tropical_kit::{Plan, Matrix, Objective};
    /// let u = Matrix::try_from([[3, 0], [0, 2]])?;
    /// let v = Matrix::try_from([[1], [1]])?;
    /// let p = Plan::factorized(u, v, Objective::Min)?;
    /// assert_eq!(p.step(&[0, 0])?.witnesses, [0]);
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn factorized(
        mut left: Matrix<i64>,
        mut right: Matrix<i64>,
        objective: Objective,
    ) -> Result<Self, Error> {
        let (m, r) = left.shape();
        let n = right.cols;
        if m == 0 || right.rows != r {
            return Err(Error::Shape);
        }
        for v in left.data.iter_mut().chain(&mut right.data) {
            *v = objective.normalize(*v)?
        }
        let mut bounds = Bounds::new();
        for h in 0..r {
            let range = |vals: &mut dyn Iterator<Item = i64>| {
                vals.filter(|&x| x != crate::INF)
                    .fold(None, |range: Option<(i64, i64)>, x| {
                        Some(range.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))))
                    })
            };
            let a = range(&mut left.rows().map(|row| row[h]));
            let b = range(&mut right[h].iter().copied());
            if let (Some((lo, hi)), Some((low, high))) = (a, b) {
                for z in [lo as i128 + low as i128, hi as i128 + high as i128] {
                    if z.abs() >= crate::INF as i128 {
                        return Err(Error::Overflow);
                    }
                    bounds.add(z as i64);
                }
            }
        }
        Ok(Self {
            m,
            n,
            objective,
            method: Method::Factorized,
            bounds,
            table: Table::Factors { left, right },
        })
    }
}

pub(crate) fn factor_step<T: Weight>(
    left: &Matrix<T>,
    right: &Matrix<T>,
    x: &[T],
    out: &mut Step<T>,
) {
    for h in 0..left.cols {
        // x+left may overflow in isolation. Only its order is needed.
        let best = x
            .iter()
            .zip(left.rows())
            .enumerate()
            .filter(|(_, (v, row))| **v != T::MISSING && row[h] != T::MISSING)
            .map(|(k, (&v, row))| (v.wide() + row[h].wide(), k))
            .min();
        if let Some((_, k)) = best {
            for (j, &v) in right[h].iter().enumerate() {
                if v != T::MISSING {
                    offer(out, j, k, x[k] + (left[k][h] + v))
                }
            }
        }
    }
}
pub(crate) fn entry<T: Weight>(left: &Matrix<T>, right: &Matrix<T>, k: usize, j: usize) -> T {
    let mut best = T::MISSING;
    for (h, &u) in left[k].iter().enumerate() {
        let v = right[h][j];
        if u != T::MISSING && v != T::MISSING && u + v < best {
            best = u + v
        }
    }
    best
}
