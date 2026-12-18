use tropical_kit::{Edit, Error, INF, Matrix, Method, Objective::*, Plan};

#[test]
fn factors_match_explicit_with_edits() {
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        for (m, r, n) in [(1, 1, 1), (17, 4, 31), (50, 6, 50), (7, 19, 3)] {
            let inf = sign * INF;
            let u = Matrix::new(
                m,
                r,
                (0..m * r)
                    .map(|i| {
                        if i % 9 == 0 {
                            inf
                        } else {
                            (i * 13 % 5) as i64 - 3
                        }
                    })
                    .collect(),
            )
            .unwrap();
            let v = Matrix::new(
                r,
                n,
                (0..r * n)
                    .map(|i| {
                        if i % 7 == 0 {
                            inf
                        } else {
                            (i * 7 % 11) as i64 - 3
                        }
                    })
                    .collect(),
            )
            .unwrap();
            let b = Plan::with_method(v.clone(), mode, Method::Dense)
                .unwrap()
                .scores(&u)
                .unwrap();
            let dense = Plan::with_method(b, mode, Method::Dense).unwrap();
            let plan = Plan::factorized(u, v, mode).unwrap();
            for t in 0..20 {
                let x: Vec<_> = (0..m)
                    .map(|i| {
                        if (i + t) % 13 == 0 {
                            inf
                        } else {
                            ((i + t) % 5) as i64
                        }
                    })
                    .collect();
                let base = dense.step(&x).unwrap();
                assert_eq!(plan.step(&x).unwrap(), base);
                let edits: Vec<_> = base
                    .witnesses
                    .iter()
                    .enumerate()
                    .map(|(j, &k)| Edit {
                        source: (k as usize).min(m - 1),
                        destination: j,
                        value: if j % 3 == 0 { Some(0) } else { None },
                    })
                    .collect();
                assert_eq!(plan.step_edited(&x, &edits), dense.step_edited(&x, &edits));
            }
        }
    }
}
#[test]
fn factor_extremes() {
    let p = Plan::factorized(
        Matrix::try_from([[INF - 2]]).unwrap(),
        Matrix::try_from([[2 - INF]]).unwrap(),
        Min,
    )
    .unwrap();
    assert_eq!(p.step(&[INF - 1]).unwrap().values, [INF - 1]);
    assert!(matches!(
        Plan::factorized(
            Matrix::try_from([[INF - 2]]).unwrap(),
            Matrix::try_from([[2]]).unwrap(),
            Min
        ),
        Err(Error::Overflow)
    ));
    let n = 100_000;
    let p = Plan::factorized(
        Matrix::new(n, 1, vec![1; n]).unwrap(),
        Matrix::new(1, n, vec![1; n]).unwrap(),
        Max,
    )
    .unwrap();
    assert_eq!(p.step(&vec![0; n]).unwrap().witnesses, vec![0; n]);
}
#[test]
fn toeplitz_matches_dense() {
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        for (m, n) in [(1, 50), (50, 1), (10, 11), (128, 128), (317, 251)] {
            let costs: Vec<_> = (0..m + n - 1)
                .map(|q| sign * (q as i64 + 1 - m as i64).pow(2))
                .collect();
            let b = Matrix::new(
                m,
                n,
                (0..m * n)
                    .map(|idx| costs[m - 1 - idx / n + idx % n])
                    .collect(),
            )
            .unwrap();
            let p = Plan::toeplitz(m, n, costs, mode).unwrap();
            let dense = Plan::with_method(b, mode, Method::Dense).unwrap();
            let x: Vec<_> = (0..m)
                .map(|k| {
                    if k % 5 == 1 {
                        sign * INF
                    } else {
                        k as i64 % 11
                    }
                })
                .collect();
            assert_eq!(p.step(&x), dense.step(&x));
            let e = [Edit {
                source: 0,
                destination: 0,
                value: None,
            }];
            assert_eq!(p.step_edited(&x, &e), dense.step_edited(&x, &e));
        }
    }
    assert!(matches!(
        Plan::toeplitz(2, 2, vec![0, 1, 0], Min),
        Err(Error::NotMonge)
    ));
    let n = 100_000;
    let d = (0..2 * n - 1)
        .map(|i| (i as i64 + 1 - n as i64).abs())
        .collect();
    let p = Plan::toeplitz(n, n, d, Min).unwrap();
    assert!(
        p.step(&vec![0; n])
            .unwrap()
            .witnesses
            .iter()
            .copied()
            .eq(0..n as u32)
    );
}

#[test]
fn non_toeplitz_monge_and_price_shifts() {
    let (m, n) = (89, 127);
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        let b = Matrix::new(
            m,
            n,
            (0..m * n)
                .map(|idx| {
                    let k = (idx / n) as i64;
                    let j = (idx % n) as i64;
                    sign * ((k - j).pow(2) - 3 * k * j + 7 * (k % 13) - 9 * (j % 31))
                })
                .collect(),
        )
        .unwrap();
        let p = Plan::new(b.clone(), mode).unwrap();
        assert_eq!(p.method(), Method::Monge);
        let dense = Plan::with_method(b, mode, Method::Dense).unwrap();
        for t in 0..24 {
            let x: Vec<_> = (0..m)
                .map(|k| {
                    if (k + t) % 13 == 0 {
                        sign * INF
                    } else {
                        ((k * 31 + t * 311) % 1200) as i64
                    }
                })
                .collect();
            assert_eq!(p.step(&x), dense.step(&x));
        }
    }
}

#[test]
fn neighboring_blocks_keep_all_possible_winners() {
    let mut seed = 0xdeadbeef_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as i64
    };
    for (mode, sign) in [(Min, 1), (Max, -1)] {
        for (m, n) in [
            (64, 32),
            (65, 33),
            (126, 259),
            (127, 63),
            (192, 192),
            (1024, 47),
            (79, 601),
        ] {
            for drift in [-1200, 0, 79, 800] {
                let mut slope = drift;
                let mut z = 0;
                // Nondecreasing first differences include linear sections.
                let d: Vec<_> = (0..m + n - 1)
                    .map(|_| {
                        z += slope;
                        if drift != 79 {
                            slope += next() % 4;
                        }
                        sign * z
                    })
                    .collect();
                let dense =
                    Matrix::new(m, n, (0..m * n).map(|p| d[m - 1 - p / n + p % n]).collect())
                        .unwrap();
                let reference = Plan::with_method(dense, mode, Method::Dense).unwrap();
                let plan = Plan::toeplitz(m, n, d, mode).unwrap();
                for variant in 0..8 {
                    let x: Vec<_> = (0..m)
                        .map(|k| {
                            sign * match variant {
                                0 => 0,
                                1 => INF,
                                2 if k != 5 => INF,
                                3 if k / 16 % 3 == 0 => INF,
                                4 if k % 7 == 0 => INF,
                                5 if k % 16 == 8 => -1_000_000,
                                6 => (k as i64) * drift,
                                _ => next() % 9_000_000,
                            }
                        })
                        .collect();
                    let a = plan.step(&x).unwrap();
                    assert_eq!(a, reference.step(&x).unwrap());
                    if a.witnesses[n / 2] != u32::MAX {
                        let e = [Edit {
                            source: a.witnesses[n / 2] as usize,
                            destination: n / 2,
                            value: None,
                        }];
                        assert_eq!(plan.step_edited(&x, &e), reference.step_edited(&x, &e));
                    }
                }
            }
        }
    }
}
