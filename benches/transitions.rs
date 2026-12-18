//! Reproducible, dependency-free benchmark. CSV on stdout.
use std::{hint::black_box, time::Instant};
use tropical_kit::{Frame, INF, Matrix, Method, Objective::Min, Plan, Step, Workspace};

const QUERIES: usize = 32;
const TRIALS: usize = 7;
fn inputs(case: &str, n: usize) -> (Matrix<i64>, Matrix<i64>) {
    let mut state = 78940 + n as u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) % 1_000_000) as i64
    };
    let mut b = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let v = next();
            b.push(match case {
                "ordered" => (i as i64 - j as i64).pow(2),
                "sparse" if (j + 17 * i) % n >= 8 => INF,
                _ => v,
            });
        }
    }
    let x = (0..QUERIES * n)
        .map(|_| {
            if case == "flat" {
                next() / 10000
            } else {
                next()
            }
        })
        .collect();
    (
        Matrix::new(n, n, b).unwrap(),
        Matrix::new(QUERIES, n, x).unwrap(),
    )
}
fn digest(mut hash: u64, answer: &Step<i64>) -> u64 {
    for (&z, &k) in answer.values.iter().zip(&answer.witnesses) {
        hash = (hash ^ z as u64).wrapping_mul(1099511628211);
        hash = (hash ^ k as u64).wrapping_mul(1099511628211);
    }
    hash
}
fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}
struct Run {
    name: &'static str,
    plan: Plan<i64>,
    scratch: Workspace<i64>,
    build: f64,
    times: Vec<f64>,
}
fn compare(case: &str, n: usize, methods: &[(&'static str, Method)], quick: bool) {
    let (b, x) = inputs(case, n);
    let mut runs = vec![];
    let mut reference = vec![];
    let mut hash = 0;
    for &(name, method) in methods {
        let mut builds = vec![];
        let mut stored = None;
        for _ in 0..3 {
            drop(stored.take());
            let start = Instant::now();
            let p = if name == "toeplitz" {
                let d = (0..2 * n - 1)
                    .map(|q| (q as i64 + 1 - n as i64).pow(2))
                    .collect();
                Plan::toeplitz(n, n, d, Min).unwrap()
            } else {
                Plan::with_method(b.clone(), Min, method).unwrap()
            };
            builds.push(start.elapsed().as_secs_f64() * 1000.);
            stored = Some(p);
        }
        let plan = stored.unwrap();
        let mut scratch = Workspace::default();
        for (i, row) in x.rows().enumerate() {
            let answer = plan.step_into(row, &[], &mut scratch).unwrap();
            if runs.is_empty() {
                hash = digest(hash, answer);
                reference.push(answer.clone());
            } else {
                assert_eq!(answer, &reference[i])
            }
        }
        runs.push(Run {
            name,
            plan,
            scratch,
            build: median(&builds),
            times: vec![],
        });
    }
    let count = runs.len();
    for t in 0..if quick { 3 } else { TRIALS } {
        for i in 0..count {
            let run = &mut runs[(i + t) % count];
            let start = Instant::now();
            for row in x.rows() {
                black_box(
                    run.plan
                        .step_into(black_box(row), &[], &mut run.scratch)
                        .unwrap(),
                );
            }
            run.times
                .push(start.elapsed().as_secs_f64() * 1e6 / QUERIES as f64);
        }
    }
    for run in runs {
        println!(
            "{case},{n},{},{:.5},{:.4},{hash:016x},{}",
            run.name,
            run.build,
            median(&run.times),
            run.times
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
                .join(",")
        );
    }
}
fn sequences(n: usize, quick: bool) {
    let (b, x) = inputs("random", n);
    let initial = vec![0; n];
    let frames: Vec<_> = x.rows().map(Frame::new).collect();
    let reference = Plan::new(b.clone(), Min)
        .unwrap()
        .decode(&initial, x.rows(), None)
        .unwrap();
    for method in [Method::Dense, Method::Bounded, Method::Rank] {
        let mut trials = vec![];
        for _ in 0..if quick { 3 } else { TRIALS } {
            let start = Instant::now();
            let p = Plan::with_method(b.clone(), Min, method).unwrap();
            let result = p
                .decode_frames(&initial, frames.iter().copied(), None)
                .unwrap();
            trials.push(start.elapsed().as_secs_f64() * 1000.);
            assert_eq!(result, reference);
        }
        eprintln!(
            "build + {QUERIES} frames, n={n} {method:?} median {:.3} ms  {trials:.4?}",
            median(&trials)
        );
    }
}
fn main() {
    use Method::*;
    let quick = std::env::args().any(|arg| arg == "--quick") || cfg!(debug_assertions);
    let sizes: &[usize] = if quick {
        &[64, 256]
    } else {
        &[128, 512, 1024, 2048]
    };
    if !quick {
        // Stabilize frequency scaling before the smallest measured case.
        let (b, x) = inputs("random", 512);
        let plan = Plan::with_method(b, Min, Dense).unwrap();
        let start = Instant::now();
        let mut w = Workspace::default();
        while start.elapsed().as_millis() < 250 {
            for row in x.rows() {
                black_box(plan.step_into(row, &[], &mut w).unwrap());
            }
        }
    }
    let trials = if quick { 3 } else { TRIALS };
    println!(
        "case,n,method,setup_ms,step_us,checksum,{}",
        (1..=trials)
            .map(|i| format!("trial_{i}_us"))
            .collect::<Vec<_>>()
            .join(",")
    );
    for &n in sizes {
        let general = [
            ("dense", Dense),
            ("bounded", Bounded),
            ("shortlist", Shortlist),
            ("rank", Rank),
        ];
        compare("random", n, &general, quick);
        compare("flat", n, &general, quick);
        compare(
            "ordered",
            n,
            &[("dense", Dense), ("monge", Monge), ("toeplitz", Monge)],
            quick,
        );
        compare("sparse", n, &[("dense", Dense), ("sparse", Sparse)], quick);
        if n <= 1024 {
            sequences(n, quick)
        }
    }
}
