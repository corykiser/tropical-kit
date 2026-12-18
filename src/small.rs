//! Short dense vectors. A complete output row fits in a few independent
//! registers, so there is no reason to spill the current winners per source.

use crate::{Matrix, NO_SOURCE, Objective, Weight};

pub(crate) fn reduce<T: Weight>(
    b: &Matrix<i32>,
    x: &[T],
    objective: Objective,
    range: (i64, i64),
    dest: &mut [T],
    w: &mut [u32],
) -> bool {
    match b.cols {
        2..=4 => scan::<T, 4>(b, x, objective, range, dest, w),
        5..=8 => scan::<T, 8>(b, x, objective, range, dest, w),
        9..=12 => scan::<T, 12>(b, x, objective, range, dest, w),
        13..=16 => scan::<T, 16>(b, x, objective, range, dest, w),
        17..=20 => scan::<T, 20>(b, x, objective, range, dest, w),
        21..=24 => scan::<T, 24>(b, x, objective, range, dest, w),
        25..=28 => scan::<T, 28>(b, x, objective, range, dest, w),
        29..=32 => scan::<T, 32>(b, x, objective, range, dest, w),
        _ => false,
    }
}
#[inline(never)]
fn scan<T: Weight, const C: usize>(
    b: &Matrix<i32>,
    x: &[T],
    objective: Objective,
    (lo, hi): (i64, i64),
    dest: &mut [T],
    w: &mut [u32],
) -> bool {
    let mut y = [i32::MAX; C];
    let mut parents = [NO_SOURCE; C];
    let n = b.cols;
    let mut tail = [0; C];
    tail[..n].copy_from_slice(&b[b.rows - 1]);
    for (k, &v) in x.iter().enumerate() {
        let v = objective.flip(v);
        if v == T::MISSING {
            continue;
        }
        let cost = v.wide() as i64;
        if cost < lo || cost > hi {
            return false;
        }
        // For earlier rows extra lanes read the next row within the
        // validated slice. They never contribute to the n visible outputs.
        let row: &[i32; C] = if k == b.rows - 1 {
            &tail
        } else {
            b.data[k * n..k * n + C].try_into().unwrap()
        };
        for j in 0..C {
            let z = cost as i32 + row[j];
            let old = parents[j];
            parents[j] = if z < y[j] { k as u32 } else { old };
            y[j] = y[j].min(z);
        }
    }
    w.copy_from_slice(&parents[..n]);
    for (dst, &value) in dest.iter_mut().zip(&y) {
        *dst = objective.flip(if value == i32::MAX {
            T::MISSING
        } else {
            T::from_integer(i64::from(value))
        });
    }
    true
}
