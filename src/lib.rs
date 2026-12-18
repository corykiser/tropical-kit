//! Tropical matrix products and sequence decoding.
//!
//! Each row is a source, each column a destination. A [`Plan`] owns a fixed
//! transition matrix and can be queried concurrently. Use [`INF`] for absent
//! min-plus integer edges, `-INF` for max-plus, and signed infinity for floats.
//!
//! ```
//! use tropical_kit::{Matrix, Objective, Plan};
//! let b = Matrix::try_from([[3, 1, 7], [4, 9, 0], [1, 5, 5]])?;
//! let plan = Plan::new(b, Objective::Min)?;
//! let step = plan.step(&[0_i64, 3, -1])?;
//! assert_eq!(step.values, [0, 1, 3]);
//! assert_eq!(step.witnesses, [2, 0, 1]);
//! # Ok::<(), tropical_kit::Error>(())
//! ```
//!
//! # Choosing an API
//!
//! - [`Matrix::product`] and [`Matrix::product_scores`] borrow both matrices.
//!   [`min_plus`] and [`max_plus`] take ownership of the right matrix.
//! - [`Plan::new`] selects an exact kernel for repeated queries. Try
//!   [`Method::Shortlist`] for a small range of source scores and
//!   [`Method::Exceptions`] when most edges have the worst score in their row.
//! - [`Plan::apply_parallel`] partitions batches across scoped workers.
//! - [`Plan::step_into`] reuses a [`Workspace`] for streaming queries.
//! - [`Plan::from_edges`], [`Plan::toeplitz`] and [`Plan::factorized`] avoid
//!   constructing dense tables. [`Plan::ranked`] indexes a fixed integer table.
//! - [`Plan::decode`] returns an optimal path. [`Plan::stream`] supports
//!   incremental updates and [`Plan::decode_checkpointed`] reduces trace memory.
//!
//! # Numerical contract
//!
//! The default types are `i64` and `f64`. Enable `precision32` for `i32` and
//! `f32`. Finite integer magnitudes must be smaller than the type's positive
//! maximum. [`INF`] is the `i64` sentinel and `INF32` is its `i32` counterpart.
//! Floating-point inputs reject NaN and wrong-signed infinity.
//! A plan checks extrema of each
//! query and the whole base table before evaluating any edits. Even a
//! losing path can therefore cause [`Error::Overflow`]. Each edit replaces
//! all parallel edges at one coordinate for one query only.
//!
//! Ties prefer the least source and then the least optimal final state.
//! Unreachable entries carry [`NO_SOURCE`]. The plan itself is immutable.
//! Use one stream or workspace per concurrent evaluation.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod batch;
mod blocks;
mod columns;
mod decode;
mod exceptions;
#[cfg(feature = "experimental")]
pub mod experimental;
mod kernels;
mod numeric;
mod panel;
mod plan;
mod rank;
mod shortlist;
mod small;
mod structured;
mod tune;

pub use batch::{max_plus, min_plus};
pub use decode::{Decoded, Frame, Stream};
#[cfg(feature = "precision32")]
pub use numeric::INF32;
pub use numeric::{Error, INF, Matrix, NO_SOURCE, Objective, Weight};
pub use plan::{Edit, Method, Plan, Product, Step, Workspace};
pub use rank::Prices;
pub use tune::{Timing, Tuning, tune};
