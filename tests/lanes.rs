//! Exercise complete, partial and consecutive vector blocks against plain loops.
use tropical_kit::{Error, INF, Matrix, Method, NO_SOURCE, Objective, Plan, Weight};

fn verify<T: Weight>(a: &Matrix<T>, b: &Matrix<T>, direction: Objective, missing: T) {
    let mut scores = vec![];
    let mut winners = vec![];
    for x in a.rows() {
        for (j, _) in b[0].iter().enumerate() {
            let (mut y, mut w) = (missing, NO_SOURCE);
            for (k, &v) in x.iter().enumerate() {
                if v == missing || b[k][j] == missing {
                    continue;
                }
                let z = v + b[k][j];
                if if direction == Objective::Min {
                    z < y
                } else {
                    z > y
                } {
                    y = z;
                    w = k as u32;
                }
            }
            scores.push(y);
            winners.push(w);
        }
    }
    let once = a.product(b, direction).unwrap();
    assert_eq!(once.values.as_slice(), scores);
    assert_eq!(once.witnesses.as_slice(), winners);
    assert_eq!(a.product_scores(b, direction).unwrap(), once.values);
    for method in [
        Method::Auto,
        Method::Dense,
        Method::Bounded,
        Method::Exceptions,
        Method::Shortlist,
    ] {
        let plan = Plan::with_method(b.clone(), direction, method).unwrap();
        let p = plan.apply(a).unwrap();
        assert_eq!(p.values.as_slice(), scores);
        assert_eq!(p.witnesses.as_slice(), winners);
        assert_eq!(plan.scores(a).unwrap(), p.values);
        for (i, x) in a.rows().enumerate() {
            let v = plan.step(x).unwrap();
            assert_eq!(v.values, p.values[i]);
            assert_eq!(v.witnesses, p.witnesses[i]);
        }
    }
}

#[test]
fn exact_winners_at_block_boundaries() {
    let mut seed = 719u64;
    for direction in [Objective::Min, Objective::Max] {
        let sign = if direction == Objective::Min { 1 } else { -1 };
        for &(m, k, n) in &[
            (1, 3, 17),
            (2, 5, 16),
            (3, 32, 31),
            (5, 15, 32),
            (7, 16, 65),
            (9, 33, 15),
            (13, 65, 129),
            (3, 71, 256),
            (1, 257, 127),
            (8, 129, 129),
        ] {
            for holes in [false, true] {
                let mut value = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if holes && seed % 17 == 0 {
                        sign * INF
                    } else {
                        ((seed >> 48) as i64 % 23) - 11
                    }
                };
                let a: Vec<_> = (0..m * k).map(|_| value()).collect();
                let b: Vec<_> = (0..k * n).map(|_| value()).collect();
                for scale in [1, 1 << 48] {
                    let ints = |&v: &i64| if v == sign * INF { v } else { v * scale };
                    verify(
                        &Matrix::new(m, k, a.iter().map(ints).collect()).unwrap(),
                        &Matrix::new(k, n, b.iter().map(ints).collect()).unwrap(),
                        direction,
                        sign * INF,
                    );
                }
                let absent = sign as f64 * f64::INFINITY;
                let real = |&v: &i64| match v {
                    1 => f64::from_bits(1),
                    -1 => -0.0,
                    2 => 2f64.powi(54),
                    _ if v == sign * INF => absent,
                    _ => v as f64 / 7.,
                };
                verify(
                    &Matrix::new(m, k, a.iter().map(real).collect()).unwrap(),
                    &Matrix::new(k, n, b.iter().map(real).collect()).unwrap(),
                    direction,
                    absent,
                );
            }
        }
    }
}

#[test]
fn every_lane_checks_nan_infinity_and_forbidden_integers() {
    for direction in [Objective::Min, Objective::Max] {
        let sign = if direction == Objective::Min { 1 } else { -1 };
        let n = 37;
        let pi = Plan::new(Matrix::new(n, 1, vec![1i64; n]).unwrap(), direction).unwrap();
        let pf = Plan::new(Matrix::new(n, 1, vec![1f64; n]).unwrap(), direction).unwrap();
        for j in 0..n {
            for invalid in [i64::MIN, -sign * INF] {
                let mut v = vec![1; n];
                v[j] = invalid;
                assert_eq!(pi.step(&v), Err(Error::InvalidWeight));
                assert_eq!(
                    Plan::new(Matrix::new(1, n, v).unwrap(), direction).unwrap_err(),
                    Error::InvalidWeight
                );
            }
            for invalid in [
                f64::NAN,
                -f64::NAN,
                f64::from_bits(0x7ff0_0000_0000_0001),
                f64::from_bits(0xfff0_0000_0000_0001),
                -sign as f64 * f64::INFINITY,
            ] {
                let mut v = vec![1.; n];
                v[j] = invalid;
                assert_eq!(pf.step(&v), Err(Error::InvalidWeight));
                assert_eq!(
                    Plan::new(Matrix::new(1, n, v).unwrap(), direction).unwrap_err(),
                    Error::InvalidWeight
                );
            }
            for s in [-1., 1.] {
                let mut v = vec![0.; n];
                v[j] = s * f64::MAX;
                let p = Plan::new(Matrix::new(1, n, v).unwrap(), direction).unwrap();
                assert_eq!(p.step(&[s * f64::MAX]), Err(Error::Overflow));
                assert!(p.step(&[-s * f64::MAX]).is_ok());
            }
        }
    }
}

#[cfg(feature = "precision32")]
#[test]
fn native_32_bit_weights_preserve_their_own_limits() {
    use tropical_kit::INF32;
    let (m, k, n) = (9, 129, 133);
    for (objective, sign) in [(Objective::Min, 1), (Objective::Max, -1)] {
        for holes in [true, false] {
            let make = |i: usize| {
                if holes && i % 23 == 4 {
                    sign * INF32
                } else {
                    ((i * 193 + i / 29) % 91) as i32 - 45
                }
            };
            let a: Vec<_> = (0..m * k).map(make).collect();
            let b: Vec<_> = (0..k * n).map(make).collect();
            let abs = sign as f32 * f32::INFINITY;
            let f = |&v: &i32| {
                if v == sign * INF32 {
                    abs
                } else if v == 2 {
                    (1 << 24) as f32
                } else {
                    v as f32 / 11.
                }
            };
            verify(
                &Matrix::new(m, k, a.iter().map(f).collect()).unwrap(),
                &Matrix::new(k, n, b.iter().map(f).collect()).unwrap(),
                objective,
                abs,
            );
            verify(
                &Matrix::new(m, k, a).unwrap(),
                &Matrix::new(k, n, b).unwrap(),
                objective,
                sign * INF32,
            );
        }
        let p = Plan::new(Matrix::new(17, 17, vec![sign; 17 * 17]).unwrap(), objective).unwrap();
        for input in [i32::MIN, -sign * INF32] {
            assert_eq!(p.step(&[input; 17]), Err(Error::InvalidWeight));
        }
        for amount in [sign, -sign] {
            let p = Plan::new(
                Matrix::new(17, 17, vec![amount; 17 * 17]).unwrap(),
                objective,
            )
            .unwrap();
            let initial = [amount * (INF32 - 1); 17];
            assert_eq!(p.decode(&initial, [[0; 17]], None), Err(Error::Overflow));
            assert_eq!(p.step(&initial), Err(Error::Overflow));
            assert!(
                p.decode(&[amount * (INF32 - 2); 17], [[0; 17]], None)
                    .is_ok()
            );
        }
        let v = Plan::new(
            Matrix::new(17, 17, vec![sign as f32 * f32::MAX; 17 * 17]).unwrap(),
            objective,
        )
        .unwrap();
        for invalid in [f32::NAN, -f32::NAN, -sign as f32 * f32::INFINITY] {
            assert_eq!(v.step(&[invalid; 17]), Err(Error::InvalidWeight));
        }
        assert_eq!(v.step(&[sign as f32 * f32::MAX; 17]), Err(Error::Overflow));
    }
}

#[test]
fn column_bounds_fall_back_on_rounded_ties_or_disabled_leaders() {
    // The first batch has a few ambiguous columns. The second switches
    // distributions midway and must discard its tentative answers.
    let (m, k, n) = (9, 128, 99);
    for (direction, sign) in [(Objective::Min, 1.), (Objective::Max, -1.)] {
        let b = Matrix::new(
            k,
            n,
            (0..k * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    let leader = c * 37 % k;
                    sign * if r == leader {
                        0.
                    } else if c % 25 == 3 && r == (leader + 3) % k {
                        0.25
                    } else {
                        100_000. + (r + c * 13) as f64
                    }
                })
                .collect(),
        )
        .unwrap();
        for variant in 0..3 {
            let x = Matrix::new(
                m,
                k,
                (0..m * k)
                    .map(|i| {
                        let (r, c) = (i / k, i % k);
                        sign * match (variant, r) {
                            (1, 6) => {
                                if c % 2 == 0 {
                                    f64::INFINITY
                                } else {
                                    0.
                                }
                            }
                            (2, 7) => 2f64.powi(80),
                            (_, 5) if c == 0 => f64::INFINITY,
                            _ => (i % 7) as f64 / 5.,
                        }
                    })
                    .collect(),
            )
            .unwrap();
            verify(&x, &b, direction, sign * f64::INFINITY);
        }
    }
}

#[test]
fn rare_destination_can_reverse_a_pilot_and_tie_an_earlier_source() {
    for (direction, sign) in [(Objective::Min, 1), (Objective::Max, -1)] {
        for scale in [1i64, 1 << 40] {
            let n = 128;
            // Every row has minimum zero. Source 0 is outside the pilot
            // but ties source 1 on the one expensive column.
            let b = Matrix::new(
                n,
                n,
                (0..n * n)
                    .map(|q| {
                        let (k, j) = (q / n, q % n);
                        let v = if j == n - 1 {
                            match k {
                                0 => 30,
                                1 => 100,
                                _ => 200,
                            }
                        } else if k == 1 || j == k {
                            0
                        } else {
                            1 + (q % 7) as i64
                        };
                        v * sign * scale
                    })
                    .collect(),
            )
            .unwrap();
            let a = Matrix::new(
                8,
                n,
                (0..8 * n)
                    .map(|q| {
                        let v = match q % n {
                            0 => 70,
                            1 => 0,
                            _ => 99,
                        };
                        v * sign * scale
                    })
                    .collect(),
            )
            .unwrap();
            verify(&a, &b, direction, sign * INF);
            let p = Plan::new(b, direction).unwrap();
            assert_eq!(p.step(&a[0]).unwrap().witnesses[n - 1], 0);
        }
    }
}

#[test]
fn exception_defaults_update_exactly_after_temporary_deletions() {
    use tropical_kit::Edit;
    let n = 80;
    for (direction, sign) in [(Objective::Min, 1), (Objective::Max, -1)] {
        let b = Matrix::new(
            n,
            n,
            (0..n * n)
                .map(|p| {
                    let (k, j) = (p / n, p % n);
                    let discount = if (k * 13 + j * 7) % 37 == 4 {
                        1 + (j % 11) as i64
                    } else {
                        0
                    };
                    sign * (k as i64 * 3 - discount)
                })
                .collect(),
        )
        .unwrap();
        let x: Vec<_> = (0..n).map(|k| -sign * 3 * k as i64).collect();
        let p = Plan::new(b.clone(), direction).unwrap();
        assert_eq!(p.method(), Method::Exceptions);
        let before = p.step(&x).unwrap();
        let mut changed = b.clone().into_vec();
        let mut edits = vec![];
        for j in 0..n {
            let source = before.witnesses[j] as usize;
            let value = if j % 3 == 0 { None } else { Some(sign * 999) };
            edits.push(Edit {
                source,
                destination: j,
                value,
            });
            changed[source * n + j] = value.unwrap_or(sign * INF);
        }
        let reference = Plan::with_method(
            Matrix::new(n, n, changed).unwrap(),
            direction,
            Method::Dense,
        )
        .unwrap();
        assert_eq!(p.step_edited(&x, &edits), reference.step(&x));
        assert_eq!(p.step(&x).unwrap(), before);
    }
}

#[test]
fn one_column_certificate_for_many_queries() {
    // The first row has moderate spread. Later rows exercise changes
    // in scale, rounded ties and a failed certificate on the final panel.
    for (objective, sign) in [(Objective::Min, 1_i64), (Objective::Max, -1)] {
        let (q, m, n) = (515, 32, 35);
        let b: Vec<_> = (0..m * n)
            .map(|idx| sign * ((idx * 7919 % 37003) as i64 - 18000))
            .collect();
        let a: Vec<_> = (0..q * m)
            .map(|idx| sign * ((idx * 97 % 1501) as i64 - 750))
            .collect();
        for mul in [1, 1_i64 << 34] {
            let table = Matrix::new(m, n, b.iter().map(|v| v * mul).collect()).unwrap();
            let mut x: Vec<_> = a.iter().map(|v| v * mul).collect();
            x[13 * m] = sign * mul * 22000;
            verify(
                &Matrix::new(q, m, x.clone()).unwrap(),
                &table,
                objective,
                sign * INF,
            );
            x[514 * m + 1] = sign * INF;
            verify(
                &Matrix::new(q, m, x).unwrap(),
                &table,
                objective,
                sign * INF,
            );
        }
        let table = Matrix::new(m, n, b.iter().map(|&v| v as f64 / 7.).collect()).unwrap();
        let mut x: Vec<_> = a.iter().map(|&v| v as f64 / 7.).collect();
        x[513 * m..514 * m].fill(2_f64.powi(85));
        verify(
            &Matrix::new(q, m, x).unwrap(),
            &table,
            objective,
            (sign as f64) * f64::INFINITY,
        );
    }
}

#[test]
fn finite_panels_verify_the_cut_for_each_row() {
    for (objective, sign) in [(Objective::Min, 1_i64), (Objective::Max, -1)] {
        for (q, m, n) in [(9, 64, 64), (11, 79, 80), (8, 256, 48)] {
            let x: Vec<_> = (0..q * m)
                .map(|p| {
                    let shift = match p / m {
                        1 => 1_000_000,
                        2 => -1_000_000,
                        4 if p % m != m / 2 => 300_000,
                        _ => 0,
                    };
                    sign * (shift + (p * 719 % 101) as i64 - 50)
                })
                .collect();
            let b: Vec<_> = (0..m * n)
                .map(|p| {
                    let (k, j) = (p / n, p % n);
                    sign * if j == n - 1 || (j > 32 && j % 17 == 0) {
                        9_000 - (k % 11) as i64
                    } else {
                        (p * 397 % 107) as i64 - 53
                    }
                })
                .collect();
            for scale in [1, 1 << 36] {
                let a = Matrix::new(q, m, x.iter().map(|&v| v * scale).collect()).unwrap();
                let table = Matrix::new(m, n, b.iter().map(|&v| v * scale).collect()).unwrap();
                verify(&a, &table, objective, sign * INF);
            }
            let to_f64 = |&v: &i64| v as f64 / 37.;
            let mut a: Vec<_> = x.iter().map(to_f64).collect();
            a[m * 3..m * 4].fill(2_f64.powi(74));
            let a = Matrix::new(q, m, a).unwrap();
            let table = Matrix::new(m, n, b.iter().map(to_f64).collect()).unwrap();
            verify(&a, &table, objective, sign as f64 * f64::INFINITY);
            #[cfg(feature = "precision32")]
            {
                let ints = |&v: &i64| v as i32;
                verify(
                    &Matrix::new(q, m, x.iter().map(ints).collect()).unwrap(),
                    &Matrix::new(m, n, b.iter().map(ints).collect()).unwrap(),
                    objective,
                    sign as i32 * tropical_kit::INF32,
                );
                let float = |&v: &f64| v as f32;
                verify(
                    &Matrix::new(q, m, a.as_slice().iter().map(float).collect()).unwrap(),
                    &Matrix::new(m, n, table.as_slice().iter().map(float).collect()).unwrap(),
                    objective,
                    sign as f32 * f32::INFINITY,
                );
            }
        }
    }
}

#[cfg(feature = "precision32")]
#[test]
fn invalid_32_bit_keys_in_every_lane_and_tail() {
    let (m, n) = (67, 69);
    for (objective, sign) in [(Objective::Min, 1_i32), (Objective::Max, -1)] {
        for j in (0..17).chain(n - 6..n) {
            for invalid in [
                f32::NAN,
                -f32::NAN,
                f32::from_bits(0x7f80_0001),
                f32::from_bits(0xff80_0001),
                -sign as f32 * f32::INFINITY,
            ] {
                let mut v = vec![0.; m * n];
                v[(m - 1) * n + j] = invalid;
                assert_eq!(
                    Plan::new(Matrix::new(m, n, v).unwrap(), objective).unwrap_err(),
                    Error::InvalidWeight
                );
            }
            for invalid in [i32::MIN, -sign * tropical_kit::INF32] {
                let mut v = vec![0; m * n];
                v[(m - 1) * n + j] = invalid;
                assert_eq!(
                    Plan::new(Matrix::new(m, n, v).unwrap(), objective).unwrap_err(),
                    Error::InvalidWeight
                );
            }
        }
    }
}
