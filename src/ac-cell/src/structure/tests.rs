use super::*;
use crate::copper::Pad;
use board_model::poly::Region;

const MM: f64 = 1e6;

fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![
        [x0 * MM, y0 * MM],
        [x1 * MM, y0 * MM],
        [x1 * MM, y1 * MM],
        [x0 * MM, y1 * MM],
    ]
}

fn layer(slice: &str, net: &str, copper: Region, pads: Vec<Pad>) -> Layer {
    Layer {
        slice: slice.into(),
        net: net.into(),
        copper,
        pads,
    }
}

#[test]
fn a_coarse_cell_emits_each_cavity_once() {
    // pads split the root on the top layer; below it a solid plane, a
    // plane with a hole and a solid plane follow by synchronisation
    let pad = |x: f64| Pad {
        centre: [x * MM, x * MM],
        r: 0.5 * 0.3 * MM,
    };
    let full = || vec![vec![square(0.0, 0.0, 1.5, 1.5)]];
    let mut hole = square(0.6, 0.6, 0.9, 0.9);
    hole.reverse();
    let holed = vec![vec![square(0.0, 0.0, 1.5, 1.5), hole]];
    let layers = [
        layer("copper.front", "GND", full(), vec![pad(0.4), pad(1.1)]),
        layer("copper.in1", "GND", full(), Vec::new()),
        layer("copper.in2", "GND", holed, Vec::new()),
        layer("copper.in3", "GND", full(), Vec::new()),
    ];
    let mut cells = crate::cells::build(&layers, 1, None).unwrap();
    crate::cells::conductances(&mut cells, 1).unwrap();
    assert_eq!(cells.coarse.len(), 1);
    let s = build(&cells, &layers, &[], 1).unwrap();
    let total = |pair: [usize; 2]| -> (f64, usize) {
        let v: Vec<&Shunt> = s.shunts.iter().filter(|x| x.layers == pair).collect();
        (v.iter().map(|x| x.area).sum::<f64>() * 1e6, v.len())
    };
    // the top cavity at the four leaves, the run's two at the coarse cell
    let (a01, n01) = total([0, 1]);
    assert_eq!(n01, 4);
    assert!((a01 - 2.25).abs() < 1e-6, "{a01}");
    for pair in [[1, 2], [2, 3]] {
        let (a, n) = total(pair);
        assert_eq!(n, 1, "{pair:?}");
        assert!((a - (2.25 - 0.09)).abs() < 1e-6, "{pair:?} {a}");
    }
    // the coarse cell's planes are one node with their leaves'
    let n = |k: usize, l: usize| s.node[&(k, l)];
    assert!((1..4).all(|k| n(k, 2) == n(0, 2)));
}
