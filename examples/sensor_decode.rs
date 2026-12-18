//! Online inference of motor state from quiet, vibration and alarm readings.
use tropical_kit::{Error, Frame, Matrix, Objective, Plan};

fn main() -> Result<(), Error> {
    let names = ["normal", "loaded", "stalled"];
    let transitions = [
        [0.91_f64, 0.08, 0.01],
        [0.15, 0.80, 0.05],
        [0.05, 0.20, 0.75],
    ];
    let likelihood = [
        [0.94_f64, 0.05, 0.01],
        [0.22, 0.69, 0.09],
        [0.03, 0.12, 0.85],
    ];
    let prior = [0.9_f64, 0.09, 0.01];
    let readings = [0, 0, 1, 1, 2, 2, 1];
    let plan = Plan::new(
        Matrix::try_from(transitions.map(|row| row.map(f64::ln)))?,
        Objective::Max,
    )?;
    // The first observation belongs to the initial state.
    let initial =
        std::array::from_fn::<_, 3, _>(|i| prior[i].ln() + likelihood[i][readings[0]].ln());
    let mut stream = plan.stream(&initial)?;
    for &obs in &readings[1..] {
        let costs = likelihood.map(|row| row[obs].ln());
        stream.advance(Frame::new(&costs))?;
    }
    let result = stream.result(None)?;
    let score = result.score.unwrap();
    let mut joint = prior[result.path[0]] * likelihood[result.path[0]][readings[0]];
    for (edge, &obs) in result.path.windows(2).zip(&readings[1..]) {
        joint *= transitions[edge[0]][edge[1]] * likelihood[edge[1]][obs];
    }
    assert!((joint - score.exp()).abs() < 1e-12 * joint);
    println!(
        "{}",
        result
            .path
            .iter()
            .map(|&j| names[j])
            .collect::<Vec<_>>()
            .join(" → ")
    );
    println!("Log joint probability {score:.5}");
    Ok(())
}
