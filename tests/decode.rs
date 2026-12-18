use tropical_kit::{Decoded, Edit, Error, Frame, INF, Matrix, Method::*, Objective::*, Plan};

fn brute(
    b: &Matrix<i64>,
    initial: &[i64],
    frames: &[Frame<'_, i64>],
    sign: i64,
    end: Option<usize>,
) -> (Option<i64>, Vec<usize>) {
    let n = initial.len();
    let mut best = None;
    let mut path = Vec::new();
    // Increasing integers enumerate paths lexicographically from the *end*.
    'paths: for mut code in 0..n.pow(frames.len() as u32 + 1) {
        let mut i = code % n;
        if initial[i] == sign * INF {
            continue;
        }
        let mut z = initial[i];
        let mut p = vec![i];
        for frame in frames {
            code /= n;
            let j = code % n;
            let value = frame
                .edits
                .iter()
                .find(|e| e.source == i && e.destination == j)
                .map_or(b[i][j], |e| e.value.unwrap_or(sign * INF));
            if value == sign * INF || frame.emissions[j] == sign * INF {
                continue 'paths;
            }
            z += value + frame.emissions[j];
            p.push(j);
            i = j;
        }
        if end.is_some_and(|e| e != i) {
            continue;
        }
        if best.is_none_or(|old| sign * z < sign * old) {
            best = Some(z);
            path = p
        }
    }
    (best, path)
}

#[test]
fn brute_force_paths() {
    let mut seed = 58430_u64;
    let mut sample = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 9) as i64 - 4
    };
    for (obj, sign) in [(Min, 1), (Max, -1)] {
        let initial = [sign * INF, 0, -2, 1];
        for case in 0..20 {
            let b = Matrix::new(
                4,
                4,
                (0..16)
                    .map(|_| if case == 0 { 0 } else { sample() })
                    .collect(),
            )
            .unwrap();
            let mut rows: Vec<_> = (0..4)
                .map(|_| [sample(), sample(), sample(), sample()])
                .collect();
            rows[2][1] = sign * INF;
            let edits = [(0, 0, Some(-10)), (1, 3, None), (3, 0, Some(12))].map(
                |(source, destination, value)| Edit {
                    source,
                    destination,
                    value,
                },
            );
            let frames: Vec<_> = rows
                .iter()
                .enumerate()
                .map(|(t, row)| Frame {
                    emissions: row,
                    edits: edits.get(t).map_or(&[][..], std::slice::from_ref),
                })
                .collect();
            let end = if case % 2 == 0 { Some(case % 4) } else { None };
            let (score, path) = brute(&b, &initial, &frames, sign, end);
            for method in [Dense, Sparse, Bounded, Rank] {
                let plan = Plan::with_method(b.clone(), obj, method).unwrap();
                let decoded = plan
                    .decode_frames(&initial, frames.iter().copied(), end)
                    .unwrap();
                assert_eq!(decoded.score, score);
                assert_eq!(decoded.path, path);
                assert_eq!(
                    plan.forward(&initial, frames.iter().copied()).unwrap(),
                    decoded.scores
                );
                for block in [1, 2, 3, 4, 10] {
                    assert_eq!(
                        plan.decode_checkpointed(&initial, &frames, block, end)
                            .unwrap(),
                        decoded
                    );
                }
                let mut stream = plan.stream(&initial).unwrap();
                for (i, &frame) in frames.iter().enumerate() {
                    stream.advance(frame).unwrap();
                    if i == 1 {
                        let state = stream.result(None).unwrap();
                        assert_eq!(
                            (state.score, state.path),
                            brute(&b, &initial, &frames[..2], sign, None)
                        );
                    }
                }
                assert_eq!(stream.result(end).unwrap(), decoded);
            }
        }
    }
}
#[test]
fn infeasible_and_zero_length() {
    let p = Plan::from_edges(3, 3, Min, [(0, 1, 2_i64), (0, 0, 0)]).unwrap();
    let init = [0; 3];
    assert_eq!(p.decode(&init, [[0; 3]; 0], None).unwrap().path, [0]);
    assert_eq!(
        p.decode_checkpointed(&init, &[], 1, Some(2)).unwrap().path,
        [2]
    );
    assert_eq!(p.decode(&init, [[0; 3]], Some(1)).unwrap().path, [0, 1]);
    let f = Frame::new(&[INF, 0, 0]);
    let failed = Decoded {
        score: None,
        path: vec![],
        scores: vec![INF, 2, INF],
    };
    assert_eq!(p.decode_frames(&init, [f], Some(2)).unwrap(), failed);
    assert_eq!(
        p.decode_checkpointed(&init, &[f], 7, Some(2)).unwrap(),
        failed
    );
    assert_eq!(
        p.decode_checkpointed(&init, &[f], 0, None),
        Err(Error::Empty)
    );
    assert!(p.decode(&[INF; 3], [[0; 3]], None).unwrap().path.is_empty());
    assert_eq!(p.stream(&init).unwrap().result(Some(3)), Err(Error::Index));
    assert!(
        Plan::from_edges(1, 2, Min, [(0, 0, 0_i64)])
            .unwrap()
            .stream(&[0])
            .is_err()
    );
}
#[test]
fn atomic_retry() {
    for (mode, s) in [(Min, 1), (Max, -1)] {
        let p = Plan::new(Matrix::try_from([[0, 0], [0, 0]]).unwrap(), mode).unwrap();
        let mut stream = p.stream(&[s * (INF - 2); 2]).unwrap();
        let initial = stream.result(None).unwrap();
        assert_eq!(
            stream.advance(Frame::new(&[0, s * 2])),
            Err(Error::Overflow)
        );
        assert_eq!(stream.advance(Frame::new(&[1])), Err(Error::Shape));
        assert_eq!(stream.steps(), 0);
        assert_eq!(stream.result(None).unwrap(), initial);
        stream.advance(Frame::new(&[-s * 3, 0])).unwrap();
        assert_eq!(stream.steps(), 1);
        assert_eq!(stream.result(None).unwrap().score, Some(s * (INF - 5)));
    }
}
#[test]
fn log_likelihood_and_plant_schedule() {
    let b = [[0.8_f64, 0.2], [0.3, 0.7]].map(|r| r.map(f64::ln));
    let p = Plan::new(Matrix::try_from(b).unwrap(), Max).unwrap();
    let e = [[0.2_f64, 0.8], [0.3, 0.7], [0.4, 0.6]].map(|r| r.map(f64::ln));
    let result = p.decode(&[0.5_f64.ln(); 2], e, None).unwrap();
    assert_eq!(result.path, [1, 1, 1, 1]);
    assert!(
        (result.score.unwrap() - (0.5_f64 * 0.7 * 0.8 * 0.7 * 0.7 * 0.7 * 0.6).ln()).abs() < 1e-12
    );
    let p = Plan::new(
        Matrix::try_from([[0, 900, 1800], [900, 0, 1250], [1900, 1250, 0]]).unwrap(),
        Min,
    )
    .unwrap();
    let result = p
        .decode(
            &[0, INF, INF],
            [
                [4660, 4700, 8100],
                [3700, 5100, 8500],
                [7460, 4860, INF],
                [8020, 5420, 3300],
                [5140, 3100, 6260],
                [3700, 5180, 8580],
            ],
            None,
        )
        .unwrap();
    assert_eq!(result.score, Some(27240));
    assert_eq!(result.path, [0, 0, 0, 1, 1, 1, 0]);
}

#[test]
fn short_rows_fall_back_atomically_and_can_resume() {
    for (objective, sign) in [(Min, 1), (Max, -1)] {
        for n in 2..=33 {
            let table = Matrix::new(
                n,
                n,
                (0..n * n)
                    .map(|p| sign * ((p * 113 + p / 17) % 17) as i64)
                    .collect(),
            )
            .unwrap();
            let p = Plan::with_method(table.clone(), objective, Dense).unwrap();
            let reference = Plan::with_method(table, objective, Exceptions).unwrap();
            let initial: Vec<_> = (0..n)
                .map(|k| {
                    if k % 3 == 0 {
                        sign * INF
                    } else {
                        (k % 4) as i64
                    }
                })
                .collect();
            let mut stream = p.stream(&initial).unwrap();
            let mut oracle = reference.stream(&initial).unwrap();
            for t in 0..9 {
                let emissions: Vec<_> = (0..n)
                    .map(|j| {
                        if j == n / 2 && t % 2 == 0 {
                            sign * INF
                        } else {
                            sign * (match t {
                                2 => 1 << 44,
                                4 => -(1 << 44),
                                _ => 0,
                            } + j as i64)
                        }
                    })
                    .collect();
                assert_eq!(
                    stream.advance(Frame::new(&emissions)).unwrap(),
                    oracle.advance(Frame::new(&emissions)).unwrap()
                );
                assert_eq!(stream.result(None), oracle.result(None));
                let old = stream.result(None).unwrap();
                let mut bad = vec![0; n];
                bad[n - 1] = i64::MIN;
                assert_eq!(stream.advance(Frame::new(&bad)), Err(Error::InvalidWeight));
                assert_eq!(stream.steps(), t + 1);
                assert_eq!(stream.result(None).unwrap(), old);
            }
            assert_eq!(
                p.decode(&vec![sign * (INF - 2); n], [vec![0; n]], None),
                Err(Error::Overflow)
            );
        }
    }
}
