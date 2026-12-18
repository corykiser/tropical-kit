//! Adaptive dominance search. Only comparisons use reweighted coordinates.
use crate::{Error, INF, Matrix, Method, Objective, Plan, Step, Weight, kernels::offer};

/// Row offsets used to order the rank search. Prices affect work, never scores.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Prices {
    /// Use the original edge order.
    #[default]
    Zero,
    /// Infer offsets with alternating quantiles.
    Quantile,
    /// One finite price per source in the user's objective.
    Explicit(Vec<i64>),
}
impl Plan<i64> {
    /// Build a rank index. Requires a finite square matrix.
    pub fn ranked(b: Matrix<i64>, objective: Objective, prices: Prices) -> Result<Self, Error> {
        Self::build(b, objective, Method::Rank, prices)
    }
}

fn fit<T: Weight>(b: &Matrix<T>) -> Vec<i128> {
    let n = b.rows;
    let h = (n.ilog2() as usize + usize::from(!n.is_power_of_two())) | 1;
    let mid = (n - 1) / 2 + 1;
    let width = (mid - 1).min(n - mid) / h.div_ceil(2);
    let mut p = vec![0; n];
    if width == 0 {
        return p;
    }
    let scale = width as i128;
    for (train, target) in [(1..mid, mid..n), (mid..n, 1..mid)] {
        let mut old: Vec<_> = (0..width).collect();
        let mut values: Vec<i128> = old
            .iter()
            .map(|&j| train.clone().take(width).map(|i| b[i][j].wide()).sum())
            .collect();
        let mut work = Vec::with_capacity(width);
        for t in 1..=h {
            let start = t.div_ceil(2) * width;
            let new: Vec<_> = if t == h {
                std::iter::once(0).chain(target.clone()).collect()
            } else if t % 2 == 1 {
                train.clone().skip(start).take(width).collect()
            } else {
                (start..start + width).collect()
            };
            let r = (width - 1) >> t;
            values = new
                .iter()
                .map(|&u| {
                    work.clear();
                    work.extend(old.iter().zip(&values).map(|(&v, &z)| {
                        let (i, j) = if t % 2 == 1 { (u, v) } else { (v, u) };
                        scale * b[i][j].wide() - z
                    }));
                    *work.select_nth_unstable(r).1
                })
                .collect();
            old = new;
        }
        for (&i, &v) in old.iter().zip(&values) {
            p[i] = (v - values[0] + scale / 2).div_euclid(scale);
        }
    }
    p
}

pub(crate) trait Id: Copy + Default {
    fn pack(i: usize) -> Self;
    fn get(self) -> usize;
}
macro_rules! id {
    ($ty:ty) => {
        impl Id for $ty {
            fn pack(i: usize) -> Self {
                debug_assert!(i <= Self::MAX as usize);
                i as Self
            }
            fn get(self) -> usize {
                self as usize
            }
        }
    };
}
id!(u16);
id!(u32);

#[derive(Debug)]
pub(crate) enum Rank {
    Small(Index<u16>),
    Large(Index<u32>),
}
#[derive(Debug)]
pub(crate) struct Index<I> {
    heads: Vec<(usize, i64, i128)>,
    price: Vec<i128>,
    floor: Vec<i128>,
    by_col: Vec<I>,
    by_state: Vec<(I, I)>,
    counts: Vec<I>,
}
#[derive(Default, Debug)]
pub(crate) struct Scratch {
    order: Vec<(i128, usize)>,
    position: Vec<usize>,
    front: Vec<usize>,
    hist: Vec<usize>,
    tail: Vec<usize>,
}
impl Rank {
    pub fn new<T: Weight>(b: &Matrix<T>, obj: Objective, prices: Prices) -> Result<Self, Error> {
        let price = match prices {
            Prices::Zero => vec![0; b.rows],
            Prices::Quantile => fit(b),
            Prices::Explicit(p) => {
                if p.len() != b.rows {
                    return Err(Error::Shape);
                }
                if p.iter().any(|x| x.unsigned_abs() >= INF as u64) {
                    return Err(Error::InvalidWeight);
                }
                p.into_iter().map(|v| obj.flip(v) as i128).collect()
            }
        };
        Ok(if b.rows <= u16::MAX as usize {
            Self::Small(Index::new(b, price))
        } else {
            Self::Large(Index::new(b, price))
        })
    }
    pub fn query<T: Weight>(&self, b: &Matrix<T>, x: &[T], out: &mut Step<T>, s: &mut Scratch) {
        match self {
            Self::Small(i) => i.query(b, x, out, s),
            Self::Large(i) => i.query(b, x, out, s),
        }
    }
}
impl<I: Id> Index<I> {
    fn new<T: Weight>(b: &Matrix<T>, price: Vec<i128>) -> Self {
        let n = b.rows;
        let mut heads = Vec::with_capacity(n);
        let mut floor = Vec::with_capacity(n);
        let mut by_col = Vec::with_capacity(n * n);
        let mut keys = Vec::with_capacity(n);
        for (j, _) in b[0].iter().enumerate() {
            keys.clear();
            keys.extend((0..n).map(|k| (b[k][j].wide() - price[k], k)));
            keys.sort_unstable();
            floor.push(keys[0].0);
            let k = keys[0].1;
            heads.push((
                k,
                b[k][j].wide() as i64,
                keys.get(1).map_or(i128::MAX / 2, |pair| pair.0),
            ));
            by_col.extend(keys.iter().map(|&(_, k)| I::pack(k)));
        }
        let mut by_state = vec![(I::default(), I::default()); n * n];
        let mut counts = vec![I::default(); (n + 1) * n];
        for r in 0..n {
            counts.copy_within(r * n..(r + 1) * n, (r + 1) * n);
            for j in 0..n {
                let k = by_col[j * n + r].get();
                let count = &mut counts[(r + 1) * n + k];
                by_state[k * n + count.get()] = (I::pack(r), I::pack(j));
                *count = I::pack(count.get() + 1);
            }
        }
        Self {
            heads,
            price,
            floor,
            by_col,
            by_state,
            counts,
        }
    }
    fn query<T: Weight>(&self, b: &Matrix<T>, x: &[T], out: &mut Step<T>, s: &mut Scratch) {
        let n = x.len();
        let Scratch {
            order,
            position,
            front,
            hist,
            tail,
        } = s;
        let Some(min) = x
            .iter()
            .zip(&self.price)
            .filter(|(v, _)| **v != T::MISSING)
            .map(|(&v, &p)| v.wide() + p)
            .min()
        else {
            return;
        };
        // Short, budgeted scan. Never prune equality, even for equal prices.
        let mut probes = 0;
        let mut done = true;
        'columns: for (j, &(k, raw, second)) in self.heads.iter().enumerate() {
            // Two cheapest reduced edges suffice to certify a unique
            // optimum when the query offsets are nearly constant.
            if x[k] != T::MISSING {
                let value = x[k] + T::from_integer(raw);
                if min + second > value.wide() {
                    out.values[j] = value;
                    out.witnesses[j] = k as u32;
                    continue;
                }
            }
            for &id in &self.by_col[j * n..(j + 1) * n] {
                probes += 1;
                if probes > 8 * (j + 1) + 32 {
                    done = false;
                    break 'columns;
                }
                let k = id.get();
                let v = b[k][j];
                if min + v.wide() - self.price[k] > out.values[j].wide() {
                    break;
                }
                if x[k] != T::MISSING {
                    offer(out, j, k, x[k] + v)
                }
            }
        }
        if done {
            return;
        }
        order.clear();
        order.extend(
            (0..n)
                .filter(|&k| x[k] != T::MISSING)
                .map(|k| (x[k].wide() + self.price[k], k)),
        );
        order.sort_unstable();
        let live = order.len();
        position.resize(n, live);
        position.fill(live);
        for (i, &(_, k)) in order.iter().enumerate() {
            position[k] = i
        }
        front.resize(n, 0);
        hist.resize(n + 1, 0);
        tail.resize(n + 1, 0);
        let first = order[0].1;
        for &(r, j) in &self.by_state[first * n..(first + 1) * n] {
            let j = j.get();
            front[j] = r.get();
            out.values[j] = x[first] + b[first][j];
            out.witnesses[j] = first as u32;
        }
        let mut start = 1;
        while start < live {
            let end = (2 * start).min(live);
            hist.fill(0);
            let mut limit = 0;
            for (j, r) in front.iter_mut().enumerate() {
                if order[start].0 + self.floor[j] > out.values[j].wide() {
                    *r = 0
                }
                hist[*r] += 1;
                limit = limit.max(*r);
            }
            if limit == 0 {
                break;
            }
            let mut active = 0;
            tail[limit] = 0;
            for r in (0..limit).rev() {
                active += hist[r + 1];
                tail[r] = tail[r + 1] + active;
            }
            // Choose a crossing of the increasing inverse-list work and
            // decreasing column work. Either side of the cut is exhaustive.
            let paid = |r: usize| {
                order[start..end]
                    .iter()
                    .map(|&(_, k)| self.counts[r * n + k].get())
                    .sum::<usize>()
            };
            let (mut lo, mut hi) = (0, limit);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if paid(mid) >= tail[mid] {
                    hi = mid
                } else {
                    lo = mid + 1
                }
            }
            let mut cut = lo;
            if cut > 0 && paid(cut - 1) + tail[cut - 1] < paid(cut) + tail[cut] {
                cut -= 1
            }
            // Visit states in offset order. A better rank now dominates any
            // later state behind it within the shallow scan.
            // Deep states may have an earlier offset than a shallow offer,
            // so preserve the pre-phase front for that scan.
            hist[..n].copy_from_slice(front);
            for &(_, k) in &order[start..end] {
                let count = self.counts[cut * n + k].get();
                for &(r, j) in &self.by_state[k * n..k * n + count] {
                    let (r, j) = (r.get(), j.get());
                    if r < front[j] {
                        front[j] = r;
                        offer(out, j, k, x[k] + b[k][j])
                    }
                }
            }
            for j in 0..n {
                for r in cut..hist[j] {
                    let k = self.by_col[j * n + r].get();
                    if (start..end).contains(&position[k]) {
                        front[j] = front[j].min(r);
                        offer(out, j, k, x[k] + b[k][j]);
                    }
                }
            }
            start = end;
        }
    }
}
