#![cfg(feature = "experimental")]
use tropical_kit::{
    Error, INF, Matrix,
    experimental::{Options, generator_product},
    min_plus,
};
#[test]
fn implicit_and_direct_paths_agree() {
    let mut seed = 12_u64;
    for n in 1..=18 {
        let mut random = || {
            Matrix::new(
                n,
                n,
                (0..n * n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((seed >> 32) % 11) as i64 - 5
                    })
                    .collect(),
            )
            .unwrap()
        };
        let (a, b) = (random(), random());
        let want = min_plus(&a, b.clone()).unwrap();
        for (band, direct_cap) in [
            (0, None),
            (1, None),
            (5, None),
            (u64::MAX, None),
            (0, Some(0)),
            (0, Some(1)),
        ] {
            let opt = Options {
                band,
                direct_cap,
                ..Default::default()
            };
            let (result, stats) = generator_product(&a, &b, opt).unwrap();
            assert_eq!(result, want);
            if direct_cap == Some(0) {
                assert_eq!(stats.direct_cells, n * n)
            } else {
                assert!(!stats.selected.is_empty())
            }
        }
    }
}
#[test]
fn generators_use_wide_intermediates() {
    let v = INF / 2 - 1;
    let b = Matrix::try_from([[v, -v], [-v, v]]).unwrap();
    let (p, _) = generator_product(&b, &b, Options::default()).unwrap();
    assert_eq!(p, min_plus(&b, b.clone()).unwrap());
    let bad = Matrix::try_from([[INF]]).unwrap();
    assert_eq!(
        generator_product(&bad, &bad, Options::default()),
        Err(Error::InvalidWeight)
    );
}
