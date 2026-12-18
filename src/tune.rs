use crate::{Error, Matrix, Method, Objective, Plan, Weight, Workspace};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

/// One measured candidate. Estimates exclude the tuning process itself.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// Resolved kernel.
    pub method: Method,
    /// Construction time, including the snapshot.
    pub setup: Duration,
    /// Median time per query for warmed, reusable buffers.
    pub query: Duration,
    /// Setup plus the expected number of queries.
    pub predicted: Duration,
}
/// The fastest estimated plan and all candidate timings.
#[derive(Debug)]
pub struct Tuning<T> {
    /// Reuse this plan directly.
    pub plan: Plan<T>,
    /// Timings in measurement order.
    pub timings: Vec<Timing>,
}

/// Time dense, automatic, bounded, shortlist and optionally rank queries.
/// Each candidate must agree with dense on every score and witness. Use
/// representative vectors drawn from the intended workload. Requesting rank
/// on a non-square, non-integer or incomplete table returns an error.
pub fn tune<T: Weight>(
    b: &Matrix<T>,
    objective: Objective,
    samples: &Matrix<T>,
    expected_queries: u32,
    include_rank: bool,
) -> Result<Tuning<T>, Error> {
    if expected_queries == 0 || samples.rows == 0 {
        return Err(Error::Empty);
    }
    if samples.cols != b.rows {
        return Err(Error::Shape);
    }
    let mut winner = None;
    let mut best = Duration::MAX;
    let mut timings: Vec<Timing> = Vec::new();
    let mut reference = None;
    for method in [
        Method::Dense,
        Method::Auto,
        Method::Bounded,
        Method::Shortlist,
        Method::Rank,
    ] {
        if (method == Method::Rank && !include_rank) || timings.iter().any(|t| t.method == method) {
            continue;
        }
        let start = Instant::now();
        let plan = Plan::with_method(b.clone(), objective, method)?;
        let setup = start.elapsed();
        if method == Method::Auto && plan.method() == Method::Dense {
            continue;
        }
        let mut scratch = Workspace::default();
        let actual: Vec<_> = samples
            .rows()
            .map(|x| plan.step_into(x, &[], &mut scratch).cloned())
            .collect::<Result<_, _>>()?;
        if let Some(want) = &reference {
            if want != &actual {
                return Err(Error::Disagreement);
            }
        } else {
            reference = Some(actual)
        }
        let mut times = [Duration::ZERO; 5];
        for time in &mut times {
            let start = Instant::now();
            for row in samples.rows() {
                black_box(plan.step_into(black_box(row), &[], &mut scratch)?);
            }
            *time = start.elapsed();
        }
        times.sort_unstable();
        let query = times[2] / samples.rows as u32;
        let predicted = setup.saturating_add(query.saturating_mul(expected_queries));
        timings.push(Timing {
            method: plan.method(),
            setup,
            query,
            predicted,
        });
        if winner.is_none() || predicted < best {
            winner = Some(plan);
            best = predicted
        }
    }
    Ok(Tuning {
        plan: winner.unwrap(),
        timings,
    })
}
