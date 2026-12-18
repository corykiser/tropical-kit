use tropical_kit::{
    Edit, Error, INF, Matrix,
    Method::*,
    NO_SOURCE,
    Objective::{self, *},
    Plan, Prices, Step, Workspace, max_plus, min_plus,
};

fn missing(mode: Objective) -> i64 {
    if mode == Min { INF } else { -INF }
}
fn direct(b: &Matrix<i64>, x: &[i64], mode: Objective) -> Step<i64> {
    let inf = missing(mode);
    let mut y = Step {
        values: vec![],
        witnesses: vec![],
    };
    for j in 0..b.shape().1 {
        let winner = (0..x.len())
            .filter(|&i| x[i] != inf && b[i][j] != inf)
            .map(|i| (i128::from(x[i]) + i128::from(b[i][j]), i as u32))
            .min_by_key(|&(z, k)| (if mode == Min { z } else { -z }, k));
        let (v, k) = winner.unwrap_or((inf.into(), NO_SOURCE));
        y.values.push(v.try_into().unwrap());
        y.witnesses.push(k);
    }
    y
}

#[test]
fn all_two_state_products() {
    for mode in [Min, Max] {
        let digits = [-1, 0, 1, missing(mode)];
        let rows: Vec<_> = digits
            .iter()
            .flat_map(|&a| digits.map(|b| [a, b]))
            .collect();
        let a = Matrix::new(rows.len(), 2, rows.clone().into_flattened()).unwrap();
        for &u in &rows {
            for &v in &rows {
                let b = Matrix::try_from([u, v]).unwrap();
                let expected: Vec<_> = rows.iter().map(|x| direct(&b, x, mode)).collect();
                for method in [Dense, Sparse, Bounded, Auto, Rank, Monge] {
                    if matches!(method, Rank | Monge) && b.as_slice().contains(&missing(mode)) {
                        continue;
                    }
                    let plan = match Plan::with_method(b.clone(), mode, method) {
                        Err(Error::NotMonge) if method == Monge => continue,
                        result => result.unwrap(),
                    };
                    let r = plan.apply(&a).unwrap();
                    assert_eq!(r.values, plan.scores(&a).unwrap());
                    for (i, e) in expected.iter().enumerate() {
                        assert_eq!(r.values[i], e.values);
                        assert_eq!(r.witnesses[i], e.witnesses);
                    }
                }
            }
        }
    }
}

fn random(seed: &mut u64) -> i64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as i64
}

#[test]
fn rectangular_batches_and_reuse() {
    let mut seed = 7359;
    let mut scratch = Workspace::default();
    for (m, n) in [
        (1, 1),
        (1, 50),
        (55, 1),
        (5, 6),
        (47, 53),
        (65, 65),
        (129, 129),
    ] {
        for mode in [Min, Max] {
            for holes in [false, true] {
                let inf = missing(mode);
                let b = Matrix::new(
                    m,
                    n,
                    (0..m * n)
                        .map(|i| {
                            if holes && (i % n == 0 || random(&mut seed) % 8 == 0) {
                                inf
                            } else {
                                random(&mut seed) % 61 - 30
                            }
                        })
                        .collect(),
                )
                .unwrap();
                let a = Matrix::new(
                    11,
                    m,
                    (0..11 * m)
                        .map(|i| {
                            if i < m || random(&mut seed) % 13 == 0 {
                                inf
                            } else {
                                random(&mut seed) % 67 - 31
                            }
                        })
                        .collect(),
                )
                .unwrap();
                let reference: Vec<_> = a.rows().map(|x| direct(&b, x, mode)).collect();
                for method in [Auto, Dense, Sparse, Bounded] {
                    let p = Plan::with_method(b.clone(), mode, method).unwrap();
                    let product = p.apply(&a).unwrap();
                    assert_eq!(product, p.apply_parallel(&a, 3).unwrap());
                    assert_eq!(product.values, p.scores_parallel(&a, 2).unwrap());
                    for (i, (x, want)) in a.rows().zip(&reference).enumerate() {
                        assert_eq!(&product.values[i], want.values);
                        assert_eq!(&product.witnesses[i], want.witnesses);
                        assert_eq!(p.step_into(x, &[], &mut scratch).unwrap(), want);
                    }
                    let convert = |v| {
                        if v == inf {
                            if mode == Min {
                                f64::INFINITY
                            } else {
                                f64::NEG_INFINITY
                            }
                        } else {
                            v as f64 / 4.
                        }
                    };
                    let fp = Plan::with_method(
                        Matrix::new(m, n, b.as_slice().iter().copied().map(convert).collect())
                            .unwrap(),
                        mode,
                        method,
                    )
                    .unwrap();
                    let af =
                        Matrix::new(11, m, a.as_slice().iter().copied().map(convert).collect())
                            .unwrap();
                    let got = fp.apply(&af).unwrap();
                    assert_eq!(got.witnesses, product.witnesses);
                    assert_eq!(
                        got.values.into_vec(),
                        product
                            .values
                            .into_vec()
                            .into_iter()
                            .map(convert)
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}
#[test]
fn rank_pricing_and_adversarial_ties() {
    let mut seed = 8723;
    for mode in [Min, Max] {
        for n in [1, 8, 17, 67, 128, 239] {
            for scale in [0, 1, 1000, INF / 4] {
                let mut value = || match random(&mut seed) % 5 {
                    0 => -scale,
                    1 => scale,
                    _ => 0,
                };
                let b = Matrix::new(n, n, (0..n * n).map(|_| value()).collect()).unwrap();
                let xs: Vec<Vec<_>> = (0..8)
                    .map(|t| {
                        (0..n)
                            .map(|i| {
                                if t == 0 || (t + i) % 5 == 0 {
                                    missing(mode)
                                } else {
                                    value() * 2
                                }
                            })
                            .collect()
                    })
                    .collect();
                for prices in [
                    Prices::Zero,
                    Prices::Quantile,
                    Prices::Explicit(
                        (0..n)
                            .map(|i| if i % 2 == 0 { INF - 1 } else { 1 - INF })
                            .collect(),
                    ),
                ] {
                    let p = Plan::ranked(b.clone(), mode, prices).unwrap();
                    for x in &xs {
                        assert_eq!(p.step(x).unwrap(), direct(&b, x, mode))
                    }
                }
            }
        }
    }
}
#[test]
fn ordered_and_disabled() {
    let mut seed = 101;
    for (m, n) in [(1, 50), (55, 1), (17, 18), (319, 431), (258, 17), (99, 128)] {
        for mode in [Min, Max] {
            let sign = if mode == Min { 1 } else { -1 };
            let b = Matrix::new(
                m,
                n,
                (0..m * n)
                    .map(|i| sign * (i64::try_from(i / n).unwrap() - (i % n) as i64).pow(2))
                    .collect(),
            )
            .unwrap();
            if m.min(n) >= 16 {
                assert_eq!(Plan::new(b.clone(), mode).unwrap().method(), Monge)
            }
            let p = Plan::with_method(b.clone(), mode, Monge).unwrap();
            for t in 0..12 {
                let x: Vec<_> = (0..m)
                    .map(|i| {
                        if t == 0 || (i + t) % 3 == 0 {
                            missing(mode)
                        } else {
                            random(&mut seed) % 81 - 40
                        }
                    })
                    .collect();
                assert_eq!(p.step(&x).unwrap(), direct(&b, &x, mode));
            }
        }
    }
    let b = Matrix::try_from([[INF - 3, INF - 2], [INF - 2, INF - 3]]).unwrap();
    assert_eq!(
        Plan::with_method(b, Min, Monge)
            .unwrap()
            .step(&[0, 0])
            .unwrap()
            .witnesses,
        [0, 1]
    );
}
#[test]
fn sparse_and_parallel_edges() {
    let p = Plan::from_edges(4, 3, Min, [(2, 1, 2_i64), (1, 1, 3), (1, 1, 2), (3, 2, -8)]).unwrap();
    let x = [0; 4];
    let old = p.step(&x).unwrap();
    assert_eq!(old.values, [INF, 2, -8]);
    assert_eq!(old.witnesses, [NO_SOURCE, 1, 3]);
    let edits =
        [(1, 1, None), (0, 0, Some(-2)), (3, 2, Some(1))].map(|(source, destination, value)| {
            Edit {
                source,
                destination,
                value,
            }
        });
    let step = p.step_edited(&x, &edits).unwrap();
    assert_eq!(step.values, [-2, 2, 1]);
    assert_eq!(step.witnesses, [0, 2, 3]);
    assert_eq!(p.step(&x).unwrap(), old);
    let big = Plan::from_edges(50_000, 50_000, Max, [(3, 6, 5_i64), (3, 6, 3)]).unwrap();
    assert_eq!(big.step(&vec![0; 50_000]).unwrap().values[6], 5);
    let empty = Plan::<i64>::from_edges(3, 2, Max, []).unwrap();
    assert_eq!(empty.step(&[0; 3]).unwrap().values, [-INF; 2]);
}

#[test]
fn edits_match_reconstruction() {
    let mut seed = 51;
    for mode in [Min, Max] {
        let n = 35;
        let b = Matrix::new(n, n, (0..n * n).map(|_| random(&mut seed) % 7).collect()).unwrap();
        for method in [Dense, Bounded, Rank, Sparse] {
            let p = Plan::with_method(b.clone(), mode, method).unwrap();
            for _ in 0..50 {
                let x: Vec<_> = (0..n).map(|_| random(&mut seed) % 5).collect();
                let mut flat = b.clone().into_vec();
                let mut edits = vec![];
                for (i, v) in flat.iter_mut().enumerate() {
                    if random(&mut seed) % 6 == 0 {
                        let value =
                            (random(&mut seed) % 3 != 0).then(|| random(&mut seed) % 14 - 5);
                        edits.push(Edit {
                            source: i / n,
                            destination: i % n,
                            value,
                        });
                        *v = value.unwrap_or(missing(mode));
                    }
                }
                edits.reverse();
                assert_eq!(
                    p.step_edited(&x, &edits).unwrap(),
                    direct(&Matrix::new(n, n, flat).unwrap(), &x, mode)
                );
            }
        }
    }
}
#[test]
fn guards_and_shapes() {
    for mode in [Min, Max] {
        let inf = missing(mode);
        let p = Plan::new(Matrix::try_from([[2, inf], [inf, -2]]).unwrap(), mode).unwrap();
        assert_eq!(p.step(&[INF - 3, 0]).unwrap().values[0], INF - 1);
        for bad in [INF - 2, 2 - INF] {
            assert_eq!(p.step(&[bad, 0]), Err(Error::Overflow))
        }
        for bad in [i64::MIN, -inf] {
            assert_eq!(p.step(&[bad, 0]), Err(Error::InvalidWeight))
        }
        assert_eq!(p.step(&[inf, 9]).unwrap().values, [inf, 7]);
        assert_eq!(p.step(&[]), Err(Error::Shape));
        let e = Edit {
            source: 0,
            destination: 1,
            value: Some(3),
        };
        assert_eq!(p.step_edited(&[INF - 3, 0], &[e]), Err(Error::Overflow));
        assert_eq!(p.step_edited(&[0, 0], &[e, e]), Err(Error::DuplicateEdit));
        let fp = Plan::new(Matrix::try_from([[1e308]]).unwrap(), mode).unwrap();
        assert_eq!(fp.step(&[1e308]), Err(Error::Overflow));
        for bad in [f64::NAN, -fp.unreachable()] {
            assert_eq!(fp.step(&[bad]), Err(Error::InvalidWeight))
        }
        assert_eq!(fp.step(&[fp.unreachable()]).unwrap().witnesses, [NO_SOURCE]);
    }
    assert_eq!(Matrix::new(2, 3, vec![0; 5]), Err(Error::Shape));
    assert!(Plan::<i64>::from_edges(1, 1, Min, [(1, 0, 3)]).is_err());
    let b = Matrix::try_from([[9_i64, 1], [1, 2]]).unwrap();
    assert!(matches!(
        Plan::with_method(b.clone(), Min, Monge),
        Err(Error::NotMonge)
    ));
    assert!(Plan::ranked(b.clone(), Min, Prices::Explicit(vec![0])).is_err());
    assert!(Plan::with_method(Matrix::try_from([[0.5]]).unwrap(), Max, Rank).is_err());
    let a = Matrix::new(0, 2, vec![]).unwrap();
    assert_eq!(min_plus(&a, b.clone()).unwrap().values.shape(), (0, 2));
    assert_eq!(max_plus(&a, b).unwrap().witnesses.shape(), (0, 2));
}

#[test]
fn tuning_accounts_for_construction() {
    let b = Matrix::try_from([[2_i64, 1], [1, 3]]).unwrap();
    let xs = Matrix::try_from([[2, 1], [4, 3]]).unwrap();
    let choice = tropical_kit::tune(&b, Min, &xs, 100, true).unwrap();
    let best = choice.timings.iter().min_by_key(|t| t.predicted).unwrap();
    assert_eq!(best.method, choice.plan.method());
    assert_eq!(best.predicted, best.setup + 100 * best.query);
    assert_eq!(choice.plan.step(&[0, 0]).unwrap().values, [1, 1]);
    assert!(tropical_kit::tune(&b, Min, &Matrix::new(0, 2, vec![]).unwrap(), 5, true).is_err());
}

#[test]
fn packing_boundaries_and_wide_fallback() {
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        let inf = missing(mode);
        let m = i32::MAX as i64;
        let rows = Matrix::try_from([
            [0, 0, 0],
            [1, -1, inf],
            [m, -m, 0],
            [m + 1, -m - 1, -1],
            [3 * m, inf, 2 * m],
            [inf, inf, inf],
            [1, 0, 1],
        ])
        .unwrap();
        for top in [m - 1, m, m + 1, 5 * m] {
            let b = Matrix::try_from([
                [sign * top, inf, 0],
                [0, sign * (-m - 1), inf],
                [inf, inf, sign * top],
            ])
            .unwrap();
            for method in [Dense, Bounded] {
                let p = Plan::with_method(b.clone(), mode, method).unwrap();
                let batch = p.apply_parallel(&rows, 2).unwrap();
                assert_eq!(p.scores(&rows).unwrap(), batch.values);
                for (i, x) in rows.rows().enumerate() {
                    let expected = direct(&b, x, mode);
                    assert_eq!(p.step(x).unwrap(), expected);
                    assert_eq!(batch.values[i], expected.values);
                    assert_eq!(batch.witnesses[i], expected.witnesses);
                }
            }
        }
    }
}

#[test]
fn shared_rank_concurrent_queries() {
    let n = 117;
    let mut seed = 8972;
    let b = Matrix::new(
        n,
        n,
        (0..n * n).map(|_| random(&mut seed) * 1_000_000).collect(),
    )
    .unwrap();
    let xs = Matrix::new(
        23,
        n,
        (0..23 * n)
            .map(|i| {
                if i % 5 == 0 {
                    INF
                } else {
                    random(&mut seed) * 1_000_000
                }
            })
            .collect(),
    )
    .unwrap();
    let plan = Plan::ranked(b.clone(), Min, Prices::Quantile).unwrap();
    let results = plan.apply_parallel(&xs, 4).unwrap();
    for (i, x) in xs.rows().enumerate() {
        let expected = direct(&b, x, Min);
        assert_eq!(results.values[i], expected.values);
        assert_eq!(results.witnesses[i], expected.witnesses);
    }
}

#[test]
fn binary64_rounding_changes_ties_and_pruning() {
    // At this magnitude adding 1 rounds back to the previous even number.
    // An optimization must preserve the lower index in the rounded tie.
    for (objective, sign) in [(Min, 1.), (Max, -1.)] {
        let mut cells = vec![10.; 96];
        cells[..3].copy_from_slice(&[1., 0., -2.]);
        cells[3..6].copy_from_slice(&[0., 1., -1.]);
        let b = Matrix::new(32, 3, cells.into_iter().map(|z| z * sign).collect()).unwrap();
        let x = [sign * 9_007_199_254_740_992.; 32];
        for method in [Dense, Sparse, Bounded] {
            let p = Plan::with_method(b.clone(), objective, method).unwrap();
            let result = p.step(&x).unwrap();
            assert_eq!(result.witnesses, [0, 0, 0]);
            assert_eq!(result.values, [x[0], x[0], x[0] - sign * 2.]);
            let replace = Edit {
                source: 0,
                destination: 0,
                value: Some(sign * 3.),
            };
            assert_eq!(p.step_edited(&x, &[replace]).unwrap().witnesses, [1, 0, 0]);
        }
        assert!(Plan::with_method(b, objective, Monge).is_err());
    }
}

#[test]
fn malformed_requests_are_rejected() {
    assert!(Matrix::<i64>::new(0, 0, vec![]).is_err());
    assert!(Matrix::<i64>::new(0, 1 << 30, vec![]).is_err());
    assert!(Plan::<i64>::new(Matrix::new(0, 1, vec![]).unwrap(), Min).is_err());
    let b = Matrix::try_from([[0_i64, 1]]).unwrap();
    let p = Plan::new(b.clone(), Min).unwrap();
    let bad = Edit {
        source: 1,
        destination: 0,
        value: None,
    };
    assert_eq!(p.step_edited(&[0], &[bad]), Err(Error::Index));
    assert_eq!(p.apply(&b), Err(Error::Shape));
    assert_eq!(
        p.apply_parallel(&Matrix::try_from([[1]]).unwrap(), 0),
        Err(Error::Empty)
    );
    assert!(Plan::with_method(b.clone(), Min, Rank).is_err());
    assert!(Plan::with_method(b, Min, Factorized).is_err());
    let bad_rank = Matrix::try_from([[INF]]).unwrap();
    assert!(Plan::ranked(bad_rank, Min, Prices::Zero).is_err());
    assert!(
        Plan::ranked(
            Matrix::try_from([[0]]).unwrap(),
            Min,
            Prices::Explicit(vec![i64::MIN])
        )
        .is_err()
    );
    let floats = Plan::new(Matrix::try_from([[1.0]]).unwrap(), Min).unwrap();
    let nan = Edit {
        source: 0,
        destination: 0,
        value: Some(f64::NAN),
    };
    assert_eq!(
        floats.step_edited(&[0.0], &[nan]),
        Err(Error::InvalidWeight)
    );
}

#[test]
fn sparse_disjoint_and_overlapping_intervals() {
    let (m, n) = (200, 81);
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        for overlap in [false, true] {
            let spans = [(1, 1), (3, 9), (15, 18), (35, 12), (49, 32)];
            let mut b = vec![sign * INF; m * n];
            let mut arcs = vec![];
            for k in 0..m {
                let (mut first, len) = spans[k % spans.len()];
                if overlap && k == 2 {
                    first -= 1;
                }
                if k % 19 == 5 {
                    continue;
                }
                for j in first..first + len {
                    let v = sign * ((k * 3 + j) % 13) as i64;
                    b[k * n + j] = v;
                    arcs.push((k, j, v));
                    arcs.push((k, j, v + sign * 3));
                }
            }
            let b = Matrix::new(m, n, b).unwrap();
            let p = Plan::from_edges(m, n, mode, arcs.into_iter().rev()).unwrap();
            let q = Plan::with_method(b.clone(), mode, Sparse).unwrap();
            for shift in [0, 1 << 38, -3, 4] {
                let x: Vec<_> = (0..m)
                    .map(|k| {
                        if (shift == 4 && k % 5 == 2) || k % 9 == 6 {
                            sign * INF
                        } else {
                            shift + (k % 7) as i64
                        }
                    })
                    .collect();
                let step = direct(&b, &x, mode);
                assert_eq!(step, p.step(&x).unwrap());
                assert_eq!(step, q.step(&x).unwrap());
                let mut edits = vec![];
                let mut v = b.clone().into_vec();
                for j in [0, 1, 7, 11, 12, 17, 35, 68, 80] {
                    let k = step.witnesses[j] as usize;
                    let (k, value) = if k >= m {
                        (0, Some(-sign * 10))
                    } else {
                        (k, None)
                    };
                    edits.push(Edit {
                        source: k,
                        destination: j,
                        value,
                    });
                    v[k * n + j] = value.unwrap_or(sign * INF);
                }
                let want = direct(&Matrix::new(m, n, v).unwrap(), &x, mode);
                assert_eq!(p.step_edited(&x, &edits).unwrap(), want);
            }
        }
    }
}

#[test]
fn parallel_batch_checks_each_chunk_and_the_remainder() {
    let plan = Plan::new(Matrix::try_from([[2_i64, 3], [5, 1]]).unwrap(), Min).unwrap();
    for rows in [0, 1, 2, 3, 4, 5, 7, 10, 11] {
        let mut data: Vec<_> = (0..rows * 2).map(|i| i as i64 - 9).collect();
        let a = Matrix::new(rows, 2, data.clone()).unwrap();
        let want = plan.apply(&a).unwrap();
        for workers in [1, 2, 3, 4, 8] {
            assert_eq!(plan.apply_parallel(&a, workers).unwrap(), want);
            assert_eq!(plan.scores_parallel(&a, workers).unwrap(), want.values);
        }
        for i in 0..rows {
            let prev = data[2 * i + 1];
            data[2 * i + 1] = i64::MIN;
            let a = Matrix::new(rows, 2, data.clone()).unwrap();
            assert_eq!(plan.apply_parallel(&a, 4), Err(Error::InvalidWeight));
            assert_eq!(plan.scores_parallel(&a, 4), Err(Error::InvalidWeight));
            data[2 * i + 1] = prev;
        }
    }
}
