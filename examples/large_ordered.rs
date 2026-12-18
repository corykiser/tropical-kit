//! Exact Viterbi decoding over 100,000 ordered positions without an n² table.
use tropical_kit::{Error, Frame, INF, Objective, Plan};
fn main() -> Result<(), Error> {
    let n = 100_000;
    let diagonals = (0..2 * n - 1)
        .map(|i| (i as i64 + 1 - n as i64).pow(2))
        .collect();
    let p = Plan::toeplitz(n, n, diagonals, Objective::Min)?;
    let mut initial = vec![INF; n];
    initial[n / 2] = 0;
    let observations = [50007, 50011, 50015, 50024, 50031, 50028, 50023, 50018];
    let rows: Vec<Vec<_>> = observations
        .iter()
        .map(|&obs| (0..n).map(|j| (j as i64 - obs).pow(2)).collect())
        .collect();
    let frames: Vec<_> = rows.iter().map(|row| Frame::new(row)).collect();
    let best = p.decode_checkpointed(&initial, &frames, 3, None)?;
    assert_eq!(best.scores, p.forward(&initial, frames)?);
    println!("Positions {:?}   Cost {}", best.path, best.score.unwrap());
    Ok(())
}
