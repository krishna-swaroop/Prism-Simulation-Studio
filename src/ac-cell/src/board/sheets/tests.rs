use super::compose;

#[test]
fn two_sub_layers_compose_as_capacitors_in_series() {
    // 0.1 mm of er 3 and 0.3 mm of er 4.5: by hand, C/A = ε₀ / (0.1/3 +
    // 0.3/4.5) mm = ε₀ / 0.1 mm, so er = 0.4 / 0.1 = 4.0; the loss is the
    // energy-weighted mean (1/3 · 0.01 + 2/3 · 0.02).
    let (er, td) = compose(&[(0.1e-3, 3.0, 0.01), (0.3e-3, 4.5, 0.02)]).unwrap_or_default();
    assert!((er - 4.0).abs() < 1e-12, "{er}");
    assert!((td - (0.01 / 3.0 + 0.04 / 3.0)).abs() < 1e-12, "{td}");
    // a stack of one is itself; no thickness is none
    assert_eq!(compose(&[(1e-4, 4.3, 0.02)]), Some((4.3, 0.02)));
    assert_eq!(compose(&[]), None);
}
