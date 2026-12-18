//! A source's worst outgoing cost can serve as a default for every column.
//! Store only the better edges and revisit only potentially competitive rows.

use crate::{Matrix, NO_SOURCE, Step, Weight};

#[derive(Debug)]
pub(crate) struct Exceptions<T> {
    base: Vec<T>,
    floor: Vec<T>,
    offsets: Vec<usize>,
    edges: Vec<(u32, T)>,
}
impl<T: Weight> Exceptions<T> {
    pub fn build(b: &Matrix<T>, automatic: bool) -> Option<Self> {
        if automatic {
            // Avoid a full second pass on continuously distributed weights.
            // The sample only forecasts storage. Verify the actual count too.
            let mut pairs = 0;
            for i in 0..8 {
                let row = &b[i * (b.rows / 8)];
                pairs += row[..16].chunks_exact(2).filter(|p| p[0] == p[1]).count();
            }
            if pairs < 32 {
                return None;
            }
        }
        let mut base = Vec::with_capacity(b.rows);
        let mut floor = Vec::with_capacity(b.rows);
        let mut offsets = Vec::with_capacity(b.rows + 1);
        let mut edges = Vec::new();
        offsets.push(0);
        for row in b.rows() {
            let d = row.iter().copied().fold(-T::MISSING, |a, z| a.greater(z));
            let mut lo = d;
            for (j, &v) in row.iter().enumerate() {
                if v.key() != d.key() {
                    edges.push((j as u32, v));
                    lo = lo.lesser(v);
                }
            }
            if automatic && edges.len() > b.data.len() / 5 {
                return None;
            }
            offsets.push(edges.len());
            base.push(d);
            floor.push(lo);
        }
        Some(Self {
            base,
            floor,
            offsets,
            edges,
        })
    }
    fn row(&self, k: usize) -> &[(u32, T)] {
        &self.edges[self.offsets[k]..self.offsets[k + 1]]
    }
    pub fn entry(&self, k: usize, j: usize) -> T {
        let row = self.row(k);
        row.binary_search_by_key(&(j as u32), |e| e.0)
            .map_or(self.base[k], |p| row[p].1)
    }
    pub fn step(&self, x: &[T], out: &mut Step<T>) {
        let mut winner = NO_SOURCE;
        let mut shared = T::MISSING;
        for (k, (&v, &d)) in x.iter().zip(&self.base).enumerate() {
            if v == T::MISSING || d == T::MISSING {
                continue;
            }
            let z = v + d;
            if z < shared {
                shared = z;
                winner = k as u32;
            }
        }
        out.values.fill(shared);
        out.witnesses.fill(winner);
        for (k, (&v, &lower)) in x.iter().zip(&self.floor).enumerate() {
            if v == T::MISSING || lower == T::MISSING || v + lower > shared {
                continue;
            }
            for &(j, b) in self.row(k) {
                let j = j as usize;
                let z = v + b;
                let prev = out.witnesses[j];
                let cur = out.values[j];
                // Also replace our own synthetic default with the true edge
                // on a rounded tie, including a difference in signed zero.
                let take = (z < cur) | ((z == cur) & (k as u32 <= prev));
                out.values[j] = if take { z } else { cur };
                out.witnesses[j] = if take { k as u32 } else { prev };
            }
        }
    }
}
