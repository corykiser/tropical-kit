//! A fixed number of cheapest edges per column. The first unlisted
//! cost certifies the remaining sources without sorting the whole table.

use crate::{Matrix, NO_SOURCE, Step, Weight, kernels};

const KEEP: usize = 4;

#[derive(Debug)]
pub(crate) struct Shortlist<T> {
    pub b: Matrix<T>,
    first: Vec<(T, T, u32)>,
    costs: Vec<[T; KEEP]>,
    sources: Vec<[u32; KEEP]>,
    cutoff: Vec<T>,
    minima: Vec<T>,
    finite: bool,
}

impl<T: Weight> Shortlist<T> {
    pub fn new(b: Matrix<T>, finite: bool) -> Self {
        let mut costs = vec![[T::MISSING; KEEP]; b.cols];
        let mut sources = vec![[NO_SOURCE; KEEP]; b.cols];
        let mut cutoff = vec![T::MISSING; b.cols];
        let mut minima = Vec::with_capacity(b.rows);
        for (k, row) in b.rows().enumerate() {
            minima.push(row.iter().copied().fold(T::MISSING, |a, b| a.lesser(b)));
            for (j, &v) in row.iter().enumerate() {
                if v >= cutoff[j] {
                    continue;
                }
                let list = &mut costs[j];
                if v >= list[KEEP - 1] {
                    cutoff[j] = v;
                    continue;
                }
                cutoff[j] = list[KEEP - 1];
                let ids = &mut sources[j];
                let mut i = KEEP - 1;
                while i > 0 && v < list[i - 1] {
                    list[i] = list[i - 1];
                    ids[i] = ids[i - 1];
                    i -= 1;
                }
                list[i] = v;
                ids[i] = k as u32;
            }
        }
        // The common case touches only this compact prefix.
        let first = costs
            .iter()
            .zip(&sources)
            .map(|(v, k)| (v[0], v[1], k[0]))
            .collect();
        Self {
            b,
            first,
            costs,
            sources,
            cutoff,
            minima,
            finite,
        }
    }

    pub fn step(&self, x: &[T], out: &mut Step<T>, scratch: &mut kernels::Scratch<T>) {
        let min = x.iter().copied().fold(T::MISSING, |a, v| a.lesser(v));
        if min == T::MISSING {
            return;
        }
        let left = &mut scratch.live;
        left.clear();
        for (j, &(value, next, k)) in self.first.iter().enumerate() {
            if k == NO_SOURCE {
                continue;
            }
            let v = x[k as usize];
            if v != T::MISSING {
                let z = v + value;
                out.values[j] = z;
                out.witnesses[j] = k;
                if next == T::MISSING || z < min + next {
                    continue;
                }
            }
            for pos in 1..KEEP {
                let k = self.sources[j][pos];
                if k == NO_SOURCE {
                    break;
                }
                let v = x[k as usize];
                if v != T::MISSING {
                    kernels::offer(out, j, k as usize, v + self.costs[j][pos]);
                }
            }
            let cut = self.cutoff[j];
            if cut != T::MISSING && min + cut <= out.values[j] {
                left.push(j);
                if left.len() > 2 + self.b.cols / 128 {
                    out.values.fill(T::MISSING);
                    out.witnesses.fill(NO_SOURCE);
                    return kernels::bounded::<T, true>(
                        &self.b,
                        self.finite,
                        &self.minima,
                        x,
                        (&mut out.values, &mut out.witnesses),
                        scratch,
                    );
                }
            }
        }
        for &j in left.iter() {
            for (k, (&v, row)) in x.iter().zip(self.b.rows()).enumerate() {
                if v != T::MISSING && row[j] != T::MISSING {
                    kernels::offer(out, j, k, v + row[j]);
                }
            }
        }
    }
}
