//! Synthetic shift scheduling. Unmet orders cost $8 per ton.
use tropical_kit::{Error, INF, Matrix, Objective, Plan};

fn main() -> Result<(), Error> {
    let modes = ["Base", "Balanced", "Chips"];
    let output = [[1700, 500], [1300, 850], [900, 1200]];
    let operating = [2900, 3100, 3300];
    let change = [[0, 900, 1800], [900, 0, 1250], [1900, 1250, 0]];
    let orders = [
        [1500, 720],
        [1550, 600],
        [900, 1070],
        [900, 1140],
        [1270, 780],
        [1560, 600],
    ];
    let mut days = orders.map(|order| {
        std::array::from_fn::<_, 3, _>(|j| {
            operating[j]
                + 8 * (0..2)
                    .map(|i| (order[i] - output[j][i]).max(0))
                    .sum::<i64>()
        })
    });
    let plan = Plan::new(Matrix::try_from(change)?, Objective::Min)?;
    for label in ["Normal operations", "Maintenance on day three"] {
        let result = plan.decode(&[0, INF, INF], days, None)?;
        let best = (0..3_usize.pow(days.len() as u32))
            .filter_map(|mut code| {
                let mut last = 0;
                let mut cost = 0;
                for day in days {
                    let next = code % 3;
                    code /= 3;
                    if day[next] == INF {
                        return None;
                    }
                    cost += change[last][next] + day[next];
                    last = next;
                }
                Some(cost)
            })
            .min();
        assert_eq!(result.score, best);
        let schedule = result.path[1..]
            .iter()
            .map(|&j| modes[j])
            .collect::<Vec<_>>()
            .join(" → ");
        println!("{label}   ${}   {schedule}", best.unwrap());
        days[2][2] = INF;
    }
    Ok(())
}
