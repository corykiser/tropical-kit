use crate::{Matrix, Step, Weight, rank};

#[derive(Debug)]
pub(crate) struct Scratch<T> {
    narrow: Vec<i32>,
    pub lower: Vec<T>,
    pub live: Vec<usize>,
    reduced: Vec<usize>,
    pub rank: rank::Scratch,
}
impl<T> Default for Scratch<T> {
    fn default() -> Self {
        Self {
            narrow: vec![],
            lower: vec![],
            live: vec![],
            reduced: vec![],
            rank: rank::Scratch::default(),
        }
    }
}

#[inline]
pub(crate) fn offer<T: Weight>(out: &mut Step<T>, j: usize, k: usize, z: T) {
    if z < out.values[j] || (z == out.values[j] && (k as u32) < out.witnesses[j]) {
        out.values[j] = z;
        out.witnesses[j] = k as u32;
    }
}

#[inline(never)]
pub(crate) fn wide_row<T: crate::numeric::Lane, const TRACE: bool, const MAX: bool>(
    row: &[T],
    cost: T,
    k: u32,
    y: &mut [T],
    w: &mut [u32],
) {
    assert_eq!(row.len(), y.len());
    if TRACE {
        assert_eq!(row.len(), w.len());
    }
    for j in 0..row.len() {
        let z = cost + row[j];
        let current = y[j];
        if TRACE {
            let old = w[j];
            let take = if MAX { z > current } else { z < current };
            w[j] = if take { k } else { old };
            y[j] = if take { z } else { current };
        } else if MAX {
            y[j] = current.greater(z);
        } else {
            y[j] = current.lesser(z);
        }
    }
}
#[inline]
fn relax<T: Weight>(row: &[T], finite: bool, cost: T, k: u32, out: &mut Step<T>) {
    let y = &mut out.values[..];
    let w = &mut out.witnesses[..];
    if finite || !T::INTEGER {
        wide_row::<T, true, false>(row, cost, k, y, w);
    } else {
        assert_eq!(row.len(), y.len());
        assert_eq!(row.len(), w.len());
        for j in 0..row.len() {
            if row[j] == T::MISSING {
                continue;
            }
            let z = cost + row[j];
            if z < y[j] {
                y[j] = z;
                w[j] = k
            }
        }
    }
}
pub(crate) fn dense<T: Weight>(b: &Matrix<T>, finite: bool, x: &[T], out: &mut Step<T>) {
    for (k, (&v, row)) in x.iter().zip(b.rows()).enumerate() {
        if v != T::MISSING {
            relax(row, finite, v, k as u32, out)
        }
    }
}

// Late rows can tie an earlier pilot with a larger source index.
#[inline(never)]
fn late_row<T: Copy + std::ops::Add<Output = T> + PartialOrd>(
    row: &[T],
    cost: T,
    k: u32,
    y: &mut [T],
    w: &mut [u32],
) {
    assert_eq!(row.len(), y.len());
    assert_eq!(row.len(), w.len());
    for j in 0..row.len() {
        let z = cost + row[j];
        let old = y[j];
        let prev = w[j];
        let take = (z < old) | ((z == old) & (k < prev));
        y[j] = if take { z } else { old };
        w[j] = if take { k } else { prev };
    }
}

/// The pivot is only a performance heuristic. Each omitted row has
/// a certified lower bound strictly above every incumbent value.
fn visit<T: Weight, L: Copy>(
    x: &[T],
    minima: &[T],
    lower: &mut Vec<T>,
    y: &mut [L],
    mut relax: impl FnMut(usize, bool, &[usize], &mut [L]),
    score: impl Fn(L) -> T,
) {
    if minima.is_empty() || x.len() < 32 {
        for (k, &v) in x.iter().enumerate() {
            if v != T::MISSING {
                relax(k, false, &[], y);
            }
        }
        return;
    }
    let mut lo = T::MISSING;
    let mut hi = -T::MISSING;
    let mut second = hi;
    lower.resize(x.len(), T::MISSING);
    for ((d, &v), &b) in lower.iter_mut().zip(x).zip(minima) {
        if v == T::MISSING || b == T::MISSING {
            *d = T::MISSING;
        } else {
            *d = v + b;
            lo = lo.lesser(*d);
            second = second.greater(hi.lesser(*d));
            hi = hi.greater(*d);
        }
    }
    if lo == T::MISSING {
        return;
    }
    // Do not let a single expensive source set the pilot width.
    let pivot = lo.pivot::<3>(second.greater(lo), x.len());
    for (k, &floor) in lower.iter().enumerate() {
        if floor <= pivot {
            relax(k, false, &[], y);
        }
    }
    let ceiling = y
        .iter()
        .copied()
        .map(&score)
        .fold(-T::MISSING, |a, b| a.greater(b));
    if ceiling > pivot {
        // A few difficult columns should not force a second full scan.
        // Late rows have lower bounds above the pivot, so any column
        // already at or below it is final, including its tie break.
        let mut columns = [0usize; 16];
        let limit = (y.len() / 48).clamp(1, columns.len());
        let mut count = 0;
        for (j, &v) in y.iter().enumerate() {
            if score(v) > pivot {
                if count == limit {
                    count = 0;
                    break;
                }
                columns[count] = j;
                count += 1;
            }
        }
        for (k, &floor) in lower.iter().enumerate() {
            if floor > pivot && floor <= ceiling && floor != T::MISSING {
                relax(k, true, &columns[..count], y);
            }
        }
    }
}

pub(crate) fn bounded<T: Weight, const TRACE: bool>(
    b: &Matrix<T>,
    finite: bool,
    minima: &[T],
    x: &[T],
    (y, w): (&mut [T], &mut [u32]),
    scratch: &mut Scratch<T>,
) {
    visit(
        x,
        minima,
        &mut scratch.lower,
        y,
        |k, late, columns, y| {
            let row = &b[k];
            let cost = x[k];
            if !columns.is_empty() {
                for &j in columns {
                    if row[j] == T::MISSING {
                        continue;
                    }
                    let z = cost + row[j];
                    if z < y[j] || (TRACE && z == y[j] && (k as u32) < w[j]) {
                        y[j] = z;
                        if TRACE {
                            w[j] = k as u32;
                        }
                    }
                }
            } else if finite && TRACE && late {
                late_row(row, cost, k as u32, y, w);
            } else if finite || (!T::INTEGER && (!TRACE || !late)) {
                wide_row::<T, TRACE, false>(row, cost, k as u32, y, w);
            } else {
                for j in 0..row.len() {
                    let edge = row[j];
                    if edge == T::MISSING {
                        continue;
                    }
                    let z = cost + edge;
                    if z < y[j] || (TRACE && z == y[j] && (k as u32) < w[j]) {
                        y[j] = z;
                        if TRACE {
                            w[j] = k as u32;
                        }
                    }
                }
            }
        },
        |v| v,
    );
}

pub(crate) fn monge<T: Weight>(b: &Matrix<T>) -> bool {
    (1..b.rows).all(|i| {
        let (a, d) = (&b[i - 1], &b[i]);
        (1..b.cols).all(|j| a[j - 1].wide() + d[j].wide() <= a[j].wide() + d[j - 1].wide())
    })
}

/// For a convex diagonal table, compare each group to one source
/// on either side. The maximum disadvantage of the left competitor
/// over j <= k occurs at j = k. The right competitor covers j >= k.
pub(crate) fn toeplitz<T: Weight>(x: &[T], d: &[T], out: &mut Step<T>, s: &mut Scratch<T>) {
    const B: usize = 16;
    let n = out.values.len();
    let mid = x.len() - 1;
    let edge = |k: usize, j: usize| d[mid - k + j];
    if x.len() < B * 4 || n < 2 * B {
        return smawk(x, out, s, edge);
    }
    let a = d[mid].greater(d[mid + 2 * B - 1]);
    let b = d[mid].greater(d[mid - (2 * B - 1)]);
    let min_of = |block: &[T]| block.iter().copied().fold(T::MISSING, |u, v| u.lesser(v));
    let mut prev = T::MISSING;
    let mut here = min_of(&x[..B]);
    s.live.resize(x.len(), 0);
    let mut used = 0;
    for (g, block) in x.chunks(B).enumerate() {
        let next = x
            .get((g + 1) * B..)
            .map_or(T::MISSING, |r| min_of(&r[..B.min(r.len())]));
        let ceiling = if prev == T::MISSING || next == T::MISSING {
            T::MISSING
        } else {
            (prev + a).greater(next + b)
        };
        for (i, &v) in block.iter().enumerate() {
            s.live[used] = g * B + i;
            used += usize::from(v != T::MISSING && v + d[mid] <= ceiling);
        }
        prev = here;
        here = next;
    }
    if used == 0 {
        return;
    }
    let rows = &s.live[..used];
    if used > n / 3 {
        s.reduced.resize(2 * n, 0);
        search(&|k, j| x[k] + edge(k, j), 1, rows, out, &mut s.reduced);
        return;
    }
    const STRIDE: usize = 16;
    s.reduced.resize(2 * (n / STRIDE), 0);
    search(&|k, j| x[k] + edge(k, j), STRIDE, rows, out, &mut s.reduced);
    let mut lo = 0;
    let end = n / STRIDE * STRIDE;
    for j in (0..end).step_by(STRIDE) {
        let last = out.witnesses[j + STRIDE - 1] as usize;
        let mut best = [T::MISSING; STRIDE];
        let mut winner = [0u64; STRIDE];
        loop {
            let k = rows[lo];
            let v = x[k];
            let base = mid - k + j;
            let costs = &d[base..base + STRIDE];
            for c in 0..STRIDE {
                let z = v + costs[c];
                let old = winner[c];
                winner[c] = if z < best[c] { k as u64 } else { old };
                best[c] = best[c].lesser(z);
            }
            if k == last {
                break;
            }
            lo += 1;
        }
        out.values[j..j + STRIDE].copy_from_slice(&best);
        for (w, source) in out.witnesses[j..j + STRIDE].iter_mut().zip(winner) {
            *w = source as u32;
        }
    }
    for &k in &rows[lo..] {
        for j in end..n {
            offer(out, j, k, x[k] + edge(k, j));
        }
    }
}

pub(crate) fn smawk<T: Weight>(
    x: &[T],
    out: &mut Step<T>,
    s: &mut Scratch<T>,
    edge: impl Fn(usize, usize) -> T,
) {
    let n = out.values.len();
    s.live.clear();
    s.live.extend((0..x.len()).filter(|&k| x[k] != T::MISSING));
    if s.live.is_empty() {
        return;
    }
    // At depth d the destinations are (2i+1) * stride - 1. Their counts
    // form a geometric series, so one contiguous arena suffices.
    s.reduced.resize(2 * n, 0);
    search(&|k, j| x[k] + edge(k, j), 1, &s.live, out, &mut s.reduced);
}
fn search<T: Weight>(
    at: &impl Fn(usize, usize) -> T,
    stride: usize,
    rows: &[usize],
    out: &mut Step<T>,
    arena: &mut [usize],
) {
    let count = out.values.len() / stride;
    if count == 0 {
        return;
    }
    let (reduced, rest) = arena.split_at_mut(count);
    let mut len = 0;
    for &k in rows {
        while len > 0 {
            let j = len * stride - 1;
            if at(reduced[len - 1], j) <= at(k, j) {
                break;
            }
            len -= 1;
        }
        if len < count {
            reduced[len] = k;
            len += 1
        }
    }
    let rows = &reduced[..len];
    search(at, 2 * stride, rows, out, rest);
    let mut lo = 0;
    for i in (0..count).step_by(2) {
        let j = (i + 1) * stride - 1;
        let last = if i + 1 < count {
            out.witnesses[j + stride] as usize
        } else {
            rows[len - 1]
        };
        // The previous and next odd winners bracket this even winner.
        let mut winner = rows[lo];
        let mut best = at(winner, j);
        while rows[lo] != last {
            lo += 1;
            let k = rows[lo];
            let z = at(k, j);
            if z < best {
                winner = k;
                best = z
            }
        }
        out.values[j] = best;
        out.witnesses[j] = winner as u32;
    }
}

// Packing is lossless. If a query lies outside the precomputed safe range,
// widen edge operands before adding. Only unreachable lanes can wrap in
// the narrow path and those lanes are always masked out.
pub(crate) fn packed<T: Weight, const TRACE: bool>(
    b: &Matrix<i32>,
    finite: bool,
    minima: &[T],
    range: (i64, i64),
    x: &[T],
    (dest, w): (&mut [T], &mut [u32]),
    s: &mut Scratch<T>,
) {
    if TRACE
        && finite
        && minima.is_empty()
        && crate::small::reduce(b, x, crate::Objective::Min, range, dest, w)
    {
        return;
    }
    if !fits(x, range) {
        for (k, &cost) in x.iter().enumerate() {
            if cost == T::MISSING {
                continue;
            }
            for (j, &v) in b[k].iter().enumerate() {
                if v != i32::MAX {
                    let z = cost + T::from_integer(v as i64);
                    if z < dest[j] {
                        dest[j] = z;
                        if TRACE {
                            w[j] = k as u32;
                        }
                    }
                }
            }
        }
        return;
    }
    let y = &mut s.narrow;
    y.resize(b.cols, i32::MAX);
    y.fill(i32::MAX);
    visit(
        x,
        minima,
        &mut s.lower,
        y,
        |k, late, columns, y| {
            let cost = x[k].wide() as i32;
            let row = &b[k];
            if !columns.is_empty() {
                for &j in columns {
                    if row[j] == i32::MAX {
                        continue;
                    }
                    let z = cost + row[j];
                    if z < y[j] || (TRACE && z == y[j] && (k as u32) < w[j]) {
                        y[j] = z;
                        if TRACE {
                            w[j] = k as u32;
                        }
                    }
                }
            } else if finite && TRACE && late {
                late_row(row, cost, k as u32, y, w);
            } else if TRACE && late {
                for j in 0..row.len() {
                    if row[j] == i32::MAX {
                        continue;
                    }
                    let z = cost + row[j];
                    if z < y[j] || (z == y[j] && (k as u32) < w[j]) {
                        y[j] = z;
                        w[j] = k as u32;
                    }
                }
            } else {
                narrow_row::<TRACE>(row, finite, cost, k as u32, y, w);
            }
        },
        |v| {
            if v == i32::MAX {
                T::MISSING
            } else {
                T::from_integer(v as i64)
            }
        },
    );
    unpack(y, dest);
}

pub(crate) fn fits<T: Weight>(x: &[T], (lo, hi): (i64, i64)) -> bool {
    x.iter()
        .all(|&v| v == T::MISSING || (lo..=hi).contains(&(v.wide() as i64)))
}

pub(crate) fn unpack<T: Weight>(packed: &[i32], out: &mut [T]) {
    for (dst, &v) in out.iter_mut().zip(packed) {
        *dst = if v == i32::MAX {
            T::MISSING
        } else {
            T::from_integer(v as i64)
        };
    }
}

#[inline]
pub(crate) fn narrow_row<const TRACE: bool>(
    row: &[i32],
    finite: bool,
    cost: i32,
    k: u32,
    y: &mut [i32],
    w: &mut [u32],
) {
    if finite {
        scan::<TRACE, true>(row, cost, k, y, w)
    } else {
        scan::<TRACE, false>(row, cost, k, y, w)
    }
}

// Keeping this loop separate lets LLVM vectorize it without alias checks
// against the surrounding sort, scratch buffers and row iterator.
#[inline(never)]
fn scan<const TRACE: bool, const FINITE: bool>(
    row: &[i32],
    cost: i32,
    k: u32,
    y: &mut [i32],
    w: &mut [u32],
) {
    assert_eq!(row.len(), y.len());
    if TRACE {
        assert_eq!(row.len(), w.len())
    }
    for j in 0..row.len() {
        let z = cost.wrapping_add(row[j]);
        let z = if FINITE || row[j] != i32::MAX {
            z
        } else {
            i32::MAX
        };
        if TRACE {
            let mask = ((z < y[j]) as u32).wrapping_neg();
            w[j] = (k & mask) | (w[j] & !mask);
        }
        y[j] = y[j].min(z);
    }
}
