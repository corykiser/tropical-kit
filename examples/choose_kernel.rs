//! Calibrate on flat offsets and check the chosen method on held-out queries.
use tropical_kit::{Error, Matrix, Method, Objective, Plan, tune};

fn main() -> Result<(), Error> {
    let n = 512;
    let mut state = 712_u64;
    let mut data = |rows, scale| {
        Matrix::new(
            rows,
            n,
            (0..rows * n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 32) as i64 % scale
                })
                .collect(),
        )
    };
    let b = data(n, 1_000_000)?;
    let sample = data(16, 100)?;
    let held_out = data(16, 100)?;
    let tuning = tune(&b, Objective::Min, &sample, 10_000, true)?;
    println!("Kernel     Setup       Warm query    Projected total");
    for t in tuning.timings {
        println!(
            "{:10} {:11.3?} {:13.3?} {:.3?}",
            format!("{:?}", t.method),
            t.setup,
            t.query,
            t.predicted
        );
    }
    let reference = Plan::with_method(b, Objective::Min, Method::Dense)?.apply(&held_out)?;
    assert_eq!(reference, tuning.plan.apply_parallel(&held_out, 2)?);
    println!("Selected {:?}", tuning.plan.method());
    Ok(())
}
