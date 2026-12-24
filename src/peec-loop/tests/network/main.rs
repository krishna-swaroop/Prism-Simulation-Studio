//! A strip-pair busbar, a rectangular wire loop and a 45° strip against closed
//! forms, plus the solve's own checks.

#![allow(clippy::unwrap_used, clippy::panic, reason = "tests")]

mod sheet;

use peec_loop::multiport::{Multiport, Termination};
use peec_loop::network::{Branch, Network};
use peec_loop::{Axis, Bar, MU0, evaluate};
use sheet::{Sheet, barrel, merge};
use sim_numerics::Complex64;

const SIGMA: f64 = 5.8e7;

/// The impedance at the network's one port.
fn z_at(net: &Network, f: f64) -> Complex64 {
    let solved = Multiport::prepare(net, &[]).unwrap().solve(f).unwrap();
    let one = Complex64::new(1.0, 0.0);
    1.0 / solved.terminate(&[Termination::Source(one)]).unwrap().i[0]
}

fn l_at(net: &Network, f: f64) -> f64 {
    z_at(net, f).im / (std::f64::consts::TAU * f)
}

#[test]
fn one_bar_between_a_port_is_its_partial_self_inductance() {
    let bar = Bar::new([0.0, 0.0, 0.0], [1e-2, 1e-3, 35e-6], Axis::X).unwrap();
    let net = Network {
        nodes: 2,
        branches: vec![Branch {
            element: Some(bar.into()),
            nodes: [0, 1],
            r: 1e-3,
        }],
        ports: vec![[0, 1]],
    };
    let z = z_at(&net, 1e6);
    let lp = evaluate(&bar.into(), &bar.into()).unwrap().value;
    assert!((z.im / (std::f64::consts::TAU * 1e6) / lp - 1.0).abs() < 1e-12);
    assert!((z.re - 1e-3).abs() < 1e-15);
}

/// A strip pair of width `w`, spacing `d`, length `len`: port across the
/// near end, the far end shorted (both ends' columns merged).
fn strip_pair(w: f64, d: f64, len: f64, pitch: f64) -> Network {
    let mut net = Network::default();
    let mut ends = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
    for (k, z) in [0.0, d].into_iter().enumerate() {
        let s = Sheet::covering(z, (35e-6, SIGMA), ([0.0, 0.0], [len, w]), pitch, &|_| true);
        let placed = s.add_to(&mut net).unwrap();
        ends[k][0] = placed.select(&|c| c[0] < pitch);
        ends[k][1] = placed.select(&|c| c[0] > len - pitch);
    }
    let near = [
        merge(&mut net, &ends[0][0]).unwrap(),
        merge(&mut net, &ends[1][0]).unwrap(),
    ];
    let mut far = ends[0][1].clone();
    far.extend(&ends[1][1]);
    let _ = merge(&mut net, &far);
    net.ports.push(near);
    net
}

#[test]
fn strip_pair_per_length_matches_the_uniform_current_formula() {
    // w/d = 20; per length from two lengths, so the ends cancel
    let (w, d, pitch) = (2e-3, 1e-4, 0.25e-3);
    let f = 1.0; // resistive current distribution: uniform across the width
    let l1 = l_at(&strip_pair(w, d, 6e-3, pitch), f);
    let l2 = l_at(&strip_pair(w, d, 12e-3, pitch), f);
    let per = (l2 - l1) / 6e-3;
    // tests/pi_oracles/inductance.py strip_pair_inductance_per_length
    let ln11 = w.ln() - 1.5;
    let ln12 = (0.5 * (w * w - d * d) * (w * w + d * d).ln() - 1.5 * w * w
        + 2.0 * w * d * (w / d).atan()
        + d * d * d.ln())
        / (w * w);
    let oracle = MU0 / std::f64::consts::PI * (ln12 - ln11);
    assert!((per / oracle - 1.0).abs() < 0.02, "{per:e} vs {oracle:e}");
}

#[test]
fn rectangular_loop_of_wire_matches_grover() {
    // sides a × b of square bars (side c), port at the middle of side a
    let (a, b, c) = (20e-3, 10e-3, 0.5e-3);
    let h = c / 2.0;
    let bx = |x0: f64, x1: f64, y: f64| {
        Bar::new([x0, y - h, -h], [x1, y + h, h], Axis::X)
            .unwrap()
            .into()
    };
    let by = |x: f64, y0: f64, y1: f64| {
        Bar::new([x - h, y0, -h], [x + h, y1, h], Axis::Y)
            .unwrap()
            .into()
    };
    // nodes: 0 (0,0) 1 (a,0) 2 (a,b) 3 (0,b), 4/5 the port's two sides at (a/2, 0)
    let br = |element, nodes| Branch {
        element: Some(element),
        nodes,
        r: 0.0,
    };
    let net = Network {
        nodes: 6,
        branches: vec![
            br(bx(0.0, a / 2.0, 0.0), [0, 4]),
            br(bx(a / 2.0, a, 0.0), [5, 1]),
            br(by(a, 0.0, b), [1, 2]),
            br(bx(0.0, a, b), [3, 2]),
            br(by(0.0, 0.0, b), [0, 3]),
        ],
        ports: vec![[5, 4]],
    };
    let l = l_at(&net, 1e6);
    // round wire of the bar's geometric mean distance (0.44705 c = r e^-1/4), internal included
    let r = 0.447_05 * c * 0.25_f64.exp();
    let val =
        a * (2.0 * a / r).ln() + b * (2.0 * b / r).ln() - a * (a / b).asinh() - b * (b / a).asinh()
            + 2.0 * a.hypot(b)
            - 2.0 * (a + b);
    let grover = MU0 / std::f64::consts::PI * val + MU0 * (a + b) / (4.0 * std::f64::consts::PI);
    assert!((l / grover - 1.0).abs() < 0.01, "{l:e} vs {grover:e}");
}

/// A strip of width `w` and length `len` along `dir` (unit), port between
/// its two end caps (each merged), on a grid of `pitch`.
fn strip(w: f64, len: f64, dir: [f64; 2], pitch: f64) -> Network {
    let mut net = Network::default();
    let inside = |p: [f64; 2]| {
        let s = p[0] * dir[0] + p[1] * dir[1];
        let n = -p[0] * dir[1] + p[1] * dir[0];
        (0.0..=len).contains(&s) && n.abs() <= w / 2.0
    };
    let lo = [-len - w, -len - w];
    let hi = [len + w, len + w];
    let s = Sheet::covering(0.0, (35e-6, SIGMA), (lo, hi), pitch, &inside);
    let placed = s.add_to(&mut net).unwrap();
    let cap = |at: f64| placed.within([at * dir[0], at * dir[1]], w / 2.0 + pitch);
    let a = merge(&mut net, &cap(pitch)).unwrap();
    let b = merge(&mut net, &cap(len - pitch)).unwrap();
    net.ports.push([a, b]);
    net
}

#[test]
fn a_45_degree_strip_has_the_inductance_of_an_aligned_one() {
    let (w, len, pitch) = (1e-3, 10e-3, 0.1e-3);
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let aligned = l_at(&strip(w, len, [1.0, 0.0], pitch), 1e6);
    let diagonal = l_at(&strip(w, len, [s, s], pitch), 1e6);
    assert!(
        (diagonal / aligned - 1.0).abs() < 0.02,
        "{diagonal:e} vs {aligned:e}"
    );
}

#[test]
fn graded_planes_give_the_two_via_closed_form() {
    // two plated vias (thin-wall tubes) 10 mm apart joining planes h apart,
    // the port in one barrel; infinite planes: L = μ0 h / π · ln(d / r).
    // The plates meet each barrel at its wall, as a plated via meets them
    // (and as the cell and DC engines join them). A solid via whose current
    // spread over its cross-section into the plates would add μ0 h / 8π
    // each; a plated one carries none.
    let (h, d, r, size) = (0.27e-3, 10e-3, 0.15e-3, 40e-3);
    let mut net = Network {
        nodes: 2,
        ..Network::default()
    };
    let vias = [[-d / 2.0, 0.0], [d / 2.0, 0.0]];
    let mut feet = Vec::new();
    for z in [0.0, -h] {
        let s = Sheet::graded(
            z,
            (35e-6, SIGMA),
            (([-size / 2.0; 2], [size / 2.0; 2]), (2e-3, 0.025e-3)),
            &vias,
            &|_| true,
        );
        let placed = s.add_to(&mut net).unwrap();
        feet.push(vias.map(|v| merge(&mut net, &placed.within(v, r)).unwrap()));
    }
    // via a: top → port node 0, port node 1 → bottom; via b: top → bottom
    barrel(
        &mut net,
        vias[0],
        ([0.0, -h / 2.0], [feet[0][0], 0]),
        (r, r),
        SIGMA,
    )
    .unwrap();
    barrel(
        &mut net,
        vias[0],
        ([-h / 2.0, -h], [1, feet[1][0]]),
        (r, r),
        SIGMA,
    )
    .unwrap();
    barrel(
        &mut net,
        vias[1],
        ([0.0, -h], [feet[0][1], feet[1][1]]),
        (r, r),
        SIGMA,
    )
    .unwrap();
    for b in &mut net.branches {
        b.r = 0.0;
    }
    net.ports.push([0, 1]);
    let l = l_at(&net, 1e8);
    let closed = MU0 * h / std::f64::consts::PI * (d / r).ln();
    // finite plates read a little high: 40 mm +1.1 %, 80 mm −0.5 %
    assert!((l / closed - 1.0).abs() < 0.02, "{l:e} vs {closed:e}");
}
