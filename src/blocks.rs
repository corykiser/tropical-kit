//! Some sparse transition graphs are disjoint unions of small complete
//! bipartite graphs. After sorting by destination range, each one is an
//! independent dense problem. No graph assumption is made at query time.

use crate::{Matrix, NO_SOURCE, Objective, Step, Weight, kernels::Scratch, small};

#[derive(Debug)]
pub(crate) struct Blocks {
    groups: Vec<Group>,
    range: (i64, i64),
}
#[derive(Debug)]
struct Group {
    start: usize,
    sources: Vec<usize>,
    costs: Matrix<i32>,
}
impl Blocks {
    /// Input is deduplicated and sorted by (source, destination). Group
    /// only complete, identical or disjoint intervals. Gaps are allowed.
    pub fn build<T: Weight>(
        n: usize,
        edges: &[(usize, usize, T)],
        range: (i64, i64),
    ) -> Option<Self> {
        if n < 8 || edges.len() / n < 3 {
            return None;
        }
        let mut bins = vec![Vec::new(); n];
        for row in edges.chunk_by(|p, q| p.0 == q.0) {
            let start = row[0].1;
            if row.len() > 32 || row.last()?.1 - start + 1 != row.len() {
                return None;
            }
            bins[start].push(row);
        }
        let mut groups = vec![];
        let mut end = 0;
        for (start, rows) in bins.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let cols = rows[0].len();
            if start < end || rows.iter().any(|row| row.len() != cols) {
                return None;
            }
            end = start + cols;
            let sources = rows.iter().map(|row| row[0].0).collect();
            let costs = Matrix::new(
                rows.len(),
                cols,
                rows.iter()
                    .flat_map(|row| row.iter().map(|v| v.2.wide() as i32))
                    .collect(),
            )
            .ok()?;
            groups.push(Group {
                start,
                sources,
                costs,
            });
        }
        Some(Self { groups, range })
    }
    pub fn step<T: Weight>(&self, x: &[T], out: &mut Step<T>, s: &mut Scratch<T>) {
        for g in &self.groups {
            let xs = &mut s.lower;
            xs.clear();
            xs.extend(g.sources.iter().map(|&k| x[k]));
            let r = g.start..g.start + g.costs.cols;
            let y = &mut out.values[r.clone()];
            let w = &mut out.witnesses[r];
            if small::reduce(&g.costs, xs, Objective::Min, self.range, y, w) {
                for k in w {
                    if *k != NO_SOURCE {
                        *k = g.sources[*k as usize] as u32;
                    }
                }
            } else {
                // Widen for offsets outside the 32-bit certificate.
                for ((&k, &v), row) in g.sources.iter().zip(xs.iter()).zip(g.costs.rows()) {
                    if v == T::MISSING {
                        continue;
                    }
                    for (j, &edge) in row.iter().enumerate() {
                        let z = v + T::from_integer(i64::from(edge));
                        if z < y[j] {
                            y[j] = z;
                            w[j] = k as u32;
                        }
                    }
                }
            }
        }
    }
    pub fn incoming<T: Weight>(&self, j: usize, mut visit: impl FnMut(usize, T)) {
        let pos = self.groups.partition_point(|g| g.start + g.costs.cols <= j);
        if let Some(g) = self.groups.get(pos).filter(|g| g.start <= j) {
            for (&k, row) in g.sources.iter().zip(g.costs.rows()) {
                visit(k, T::from_integer(i64::from(row[j - g.start])));
            }
        }
    }
}
