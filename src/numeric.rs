use std::{
    fmt,
    ops::{Add, Index, Neg},
};

/// Unreachable min-plus integer score. Max-plus uses its negative.
pub const INF: i64 = i64::MAX;
/// Unreachable min-plus score for `i32`. Max-plus uses its negative.
#[cfg(feature = "precision32")]
pub const INF32: i32 = i32::MAX;
/// Witness for an unreachable cell.
pub const NO_SOURCE: u32 = u32::MAX;

/// Failures from validation, execution or kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A dimension is invalid or a backing buffer has the wrong length.
    Shape,
    /// An edge, edit or endpoint lies outside the plan.
    Index,
    /// NaN, wrong-signed infinity or a reserved integer.
    InvalidWeight,
    /// A finite sum could overflow or collide with a sentinel.
    Overflow,
    /// The requested method cannot accept these weights or dimensions.
    Unsupported,
    /// An adjacent Monge inequality failed.
    NotMonge,
    /// Two edits refer to the same cell in one step.
    DuplicateEdit,
    /// A count that must be positive was zero.
    Empty,
    /// A tuning candidate disagreed with the reference.
    Disagreement,
    /// A worker could not be started or joined.
    Worker,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Shape => "incompatible dimensions or buffer length",
            Self::Index => "index outside the plan",
            Self::InvalidWeight => "NaN, wrong infinity or reserved integer",
            Self::Overflow => "possible overflow or sentinel collision",
            Self::Unsupported => "kernel prerequisites not met",
            Self::NotMonge => "matrix violates the ordered cost inequality",
            Self::DuplicateEdit => "duplicate coordinate in edit list",
            Self::Empty => "expected a positive count",
            Self::Disagreement => "tuning candidate produced a different answer",
            Self::Worker => "parallel worker failed",
        })
    }
}
impl std::error::Error for Error {}

/// The optimization direction. Ties always prefer the smaller source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Minimize additive cost.
    Min,
    /// Maximize additive reward.
    Max,
}

mod private {
    pub trait Number: Copy + PartialOrd + std::ops::Add<Output = Self> {
        type Witness: Copy + From<u32> + Into<u64>;
        type Key: Copy + Ord + Default;
        const MAX_KEY: Self::Key;
        const ZERO: Self;
        const MISSING: Self;
        const INTEGER: bool;
        fn valid_finite(self) -> bool;
        fn half_range(self) -> bool;
        fn lesser(self, other: Self) -> Self;
        fn greater(self, other: Self) -> Self;
        fn invert(self) -> Self;
        fn pivot<const WIDTH: usize>(self, high: Self, count: usize) -> Self;
        fn estimate(self) -> f64;
        fn key(self) -> Self::Key;
        fn from_key(key: Self::Key) -> Self;
        fn sum(self, rhs: Self) -> Option<Self>;
        fn wide(self) -> i128;
        fn from_integer(x: i64) -> Self;
    }
    // Equal-width scores and indices let the register kernels select
    // a value and its witness with the same vector comparison.
    macro_rules! comparison {
        () => {
            #[inline(always)]
            fn lesser(self, other: Self) -> Self {
                self.min(other)
            }
            #[inline(always)]
            fn greater(self, other: Self) -> Self {
                self.max(other)
            }
            fn estimate(self) -> f64 {
                self as f64
            }
        };
    }

    macro_rules! integer {
        ($ty:ty,$bits:ty) => {
            impl Number for $ty {
                type Witness = $bits;
                type Key = $ty;
                const MAX_KEY: Self::Key = <$ty>::MAX;
                comparison!();
                const ZERO: Self = 0;
                const MISSING: Self = <$ty>::MAX;
                const INTEGER: bool = true;
                fn pivot<const WIDTH: usize>(self, high: Self, count: usize) -> Self {
                    let gap = high as i128 - self as i128;
                    (self as i128 + gap * WIDTH as i128 / count.isqrt().max(WIDTH) as i128) as Self
                }
                #[inline(always)]
                fn half_range(self) -> bool {
                    self.unsigned_abs() as u64 <= <$ty>::MAX as u64 / 2
                }
                fn key(self) -> Self::Key {
                    self
                }
                fn from_key(key: Self::Key) -> Self {
                    key
                }
                #[inline(always)]
                fn invert(self) -> Self {
                    self.wrapping_neg()
                }
                fn from_integer(x: i64) -> Self {
                    x as Self
                }
                fn valid_finite(self) -> bool {
                    (self.unsigned_abs() as u64) < <$ty>::MAX as u64
                }
                fn sum(self, rhs: Self) -> Option<Self> {
                    self.checked_add(rhs).filter(|x| x.valid_finite())
                }
                fn wide(self) -> i128 {
                    self as i128
                }
            }
        };
    }
    // Reverse all magnitude bits on negatives. The signed integer order
    // now places every NaN outside the interval between the infinities.
    // The transform is its own inverse.
    macro_rules! float {
        ($ty:ty,$signed:ty,$bits:ty) => {
            impl Number for $ty {
                type Witness = $bits;
                type Key = $signed;
                const MAX_KEY: Self::Key = <$signed>::MAX;
                comparison!();
                const ZERO: Self = 0.;
                const MISSING: Self = <$ty>::INFINITY;
                const INTEGER: bool = false;
                fn pivot<const WIDTH: usize>(self, high: Self, count: usize) -> Self {
                    let t = (WIDTH as f64 / (count as f64).sqrt()).min(1.);
                    (((1. - t) * self as f64 + t * high as f64) as Self).clamp(self, high)
                }
                #[inline(always)]
                fn half_range(self) -> bool {
                    self.abs() <= <$ty>::MAX / 2.
                }
                fn key(self) -> Self::Key {
                    let bits = self.to_bits() as $signed;
                    bits ^ ((bits >> (<$signed>::BITS - 1)) & <$signed>::MAX)
                }
                fn from_key(key: Self::Key) -> Self {
                    let bits = key;
                    let raw = bits ^ ((bits >> (<$signed>::BITS - 1)) & <$signed>::MAX);
                    Self::from_bits(raw as $bits)
                }
                #[inline(always)]
                fn invert(self) -> Self {
                    -self
                }
                fn from_integer(_: i64) -> Self {
                    unreachable!("integer-only kernel")
                }
                fn valid_finite(self) -> bool {
                    self.is_finite()
                }
                fn sum(self, rhs: Self) -> Option<Self> {
                    let v = self + rhs;
                    v.is_finite().then_some(v)
                }
                fn wide(self) -> i128 {
                    unreachable!("integer-only kernel")
                }
            }
        };
    }
    integer!(i64, u64);
    float!(f64, i64, u64);
    integer!(i32, u32);
    #[cfg(feature = "precision32")]
    float!(f32, i32, u32);
}

pub(crate) use private::Number as Lane;

/// Sealed score type. Supports `i64`, `f64`, and with `precision32` also `i32` and `f32`.
pub trait Weight:
    private::Number
    + fmt::Debug
    + PartialOrd
    + Add<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
}
impl Weight for i64 {}
impl Weight for f64 {}
#[cfg(feature = "precision32")]
impl Weight for i32 {}
#[cfg(feature = "precision32")]
impl Weight for f32 {}

impl Objective {
    pub(crate) fn flip<T: Weight>(self, v: T) -> T {
        if self == Self::Min { v } else { -v }
    }
    pub(crate) fn normalize<T: Weight>(self, v: T) -> Result<T, Error> {
        if v == self.flip(T::MISSING) {
            Ok(T::MISSING)
        } else if v.valid_finite() {
            Ok(self.flip(v))
        } else {
            Err(Error::InvalidWeight)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds<T>(T, T);
impl<T: Weight> Bounds<T> {
    pub fn new() -> Self {
        Self(T::ZERO, T::ZERO)
    }
    #[inline]
    pub fn add(&mut self, v: T) {
        if v < self.0 {
            self.0 = v
        }
        if v != T::MISSING && v > self.1 {
            self.1 = v
        }
    }
    /// Normalize finite buffers in independent lanes. Exceptional values
    /// take a separate validation pass, including a wrapped i64::MIN.
    pub fn normalize(data: &mut [T], objective: Objective) -> Result<(Self, usize), Error> {
        if objective == Objective::Min {
            Self::scan::<false>(data)
        } else {
            Self::scan::<true>(data)
        }
    }
    #[inline(never)]
    fn scan<const FLIP: bool>(data: &mut [T]) -> Result<(Self, usize), Error> {
        let mut lo = [T::Key::default(); 16];
        let mut hi = [T::Key::default(); 16];
        let mut blocks = data.chunks_exact_mut(16);
        for block in &mut blocks {
            for j in 0..16 {
                let v = if FLIP { block[j].invert() } else { block[j] };
                if FLIP {
                    block[j] = v;
                }
                let k = v.key();
                lo[j] = lo[j].min(k);
                hi[j] = hi[j].max(k);
            }
        }
        let mut bounds = Self(
            T::from_key(*lo.iter().min().unwrap()),
            T::from_key(*hi.iter().max().unwrap()),
        );
        let mut exceptional = !bounds.0.valid_finite() || !bounds.1.valid_finite();
        for v in blocks.into_remainder() {
            if FLIP {
                *v = v.invert();
            }
            exceptional |= !v.valid_finite();
            bounds.add(*v);
        }
        if exceptional {
            return Self::validate_missing(data);
        }
        Ok((bounds, data.len()))
    }
    pub fn rows(
        data: &mut [T],
        objective: Objective,
        n: usize,
        minima: &mut Vec<T>,
    ) -> Result<(Self, usize), Error> {
        minima.reserve(data.len() / n);
        if objective == Objective::Min {
            Self::grouped::<false>(data, n, minima)
        } else {
            Self::grouped::<true>(data, n, minima)
        }
    }
    #[inline(never)]
    fn grouped<const FLIP: bool>(
        data: &mut [T],
        n: usize,
        minima: &mut Vec<T>,
    ) -> Result<(Self, usize), Error> {
        const C: usize = 16;
        let mut low = T::Key::default();
        let mut hi = [T::Key::default(); C];
        for row in data.chunks_exact_mut(n) {
            let mut lo = [T::MAX_KEY; C];
            let mut blocks = row.chunks_exact_mut(C);
            for block in &mut blocks {
                for j in 0..C {
                    let v = if FLIP { block[j].invert() } else { block[j] };
                    if FLIP {
                        block[j] = v;
                    }
                    let k = v.key();
                    lo[j] = lo[j].min(k);
                    hi[j] = hi[j].max(k);
                }
            }
            let mut min = *lo.iter().min().unwrap();
            for v in blocks.into_remainder() {
                if FLIP {
                    *v = v.invert();
                }
                min = min.min(v.key());
                hi[0] = hi[0].max(v.key());
            }
            low = low.min(min);
            minima.push(T::from_key(min));
        }
        let bounds = Self(T::from_key(low), T::from_key(*hi.iter().max().unwrap()));
        if !bounds.0.valid_finite() || !bounds.1.valid_finite() {
            return Self::validate_missing(data);
        }
        Ok((bounds, data.len()))
    }
    #[cold]
    fn validate_missing(data: &[T]) -> Result<(Self, usize), Error> {
        let mut bounds = Self::new();
        let mut count = 0;
        for &v in data {
            if v != T::MISSING {
                if !v.valid_finite() {
                    return Err(Error::InvalidWeight);
                }
                bounds.add(v);
                count += 1;
            }
        }
        Ok((bounds, count))
    }

    pub fn inside(self, (lo, hi): (i64, i64)) -> bool {
        self.0.wide() >= i128::from(lo) && self.1.wide() <= i128::from(hi)
    }

    pub fn packed_range(self) -> Option<(i64, i64)> {
        if !T::INTEGER {
            return None;
        }
        let lo = self.0.wide();
        let hi = self.1.wide();
        if lo < i32::MIN as i128 || hi >= i32::MAX as i128 {
            return None;
        }
        // A public i32 result has a symmetric finite range. Internal
        // packing of an i64 result only needs one positive sentinel.
        let min = if size_of::<T>() == 4 {
            1 - i32::MAX as i64
        } else {
            i32::MIN as i64
        };
        Some((min - lo as i64, i32::MAX as i64 - 1 - hi as i64))
    }
    pub fn check(self, b: Self) -> Result<(), Error> {
        self.0
            .sum(b.0)
            .and_then(|_| self.1.sum(b.1))
            .ok_or(Error::Overflow)?;
        Ok(())
    }
}
pub(crate) fn cells<T>(rows: usize, cols: usize) -> Result<usize, Error> {
    if cols == 0 || cols >= 1 << 30 || rows >= 1 << 30 {
        return Err(Error::Shape);
    }
    rows.checked_mul(cols)
        .filter(|&n| n <= isize::MAX as usize / size_of::<T>().max(1))
        .ok_or(Error::Shape)
}

/// Contiguous row-major matrix. Zero rows are permitted for empty batches.
/// Use `matrix[i][j]` to index an element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix<T> {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<T>,
}
impl<T> Matrix<T> {
    /// Take ownership of a row-major buffer, validating its exact length.
    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, Error> {
        if cells::<T>(rows, cols)? != data.len() {
            return Err(Error::Shape);
        }
        Ok(Self { rows, cols, data })
    }
    /// Number of rows and columns.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    /// Borrow all entries in row-major order.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    /// Iterate over contiguous rows.
    pub fn rows(&self) -> std::slice::ChunksExact<'_, T> {
        self.data.chunks_exact(self.cols)
    }
    /// Recover the backing buffer.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }
}
impl<T, const M: usize, const N: usize> TryFrom<[[T; N]; M]> for Matrix<T> {
    type Error = Error;
    fn try_from(value: [[T; N]; M]) -> Result<Self, Error> {
        Self::new(M, N, Vec::from(value).into_flattened())
    }
}
impl<T> Index<usize> for Matrix<T> {
    type Output = [T];
    fn index(&self, i: usize) -> &[T] {
        assert!(i < self.rows, "row out of bounds");
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
}
