//! Closed planes with the field of what they lack ([`ac_pdn::sheet`]) on
//! whole boards, against closed forms and 3D field solves in solid copper.

use ac_pdn::assembly::{Gap, MlPost};
use ac_pdn::board::{Model, plain};
use ac_pdn::kernel::curve::{Curve, Pt};
use ac_pdn::kernel::shape::{Conductor, Role, Shape, Solid};
use ac_pdn::rail::{Outcome, meeting, run_from_dc, run_sheet};
use ac_pdn::sheet::plan::Sizes;
use pi_board::material::{Dielectric, Stack};
use sim_numerics::matrix::CMatrix;
use std::f64::consts::TAU;
use std::path::Path;

fn board(name: &str, parts: &[&str]) -> Result<Model, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/compare")
        .join(name)
        .join("board.prism");
    let bytes = std::fs::read(p).unwrap_or_default();
    let parts: Vec<String> = parts.iter().map(|x| (*x).to_string()).collect();
    plain(&bytes, ("VDD", "GND"), &parts)
}

/// The barrels of the field solves are the drill, without plating outside it.
fn drilled(mut m: Model, r: f64) -> Model {
    m.posts.iter_mut().for_each(|p| p.r = r);
    m.stitches.iter_mut().for_each(|s| s.post.r = r);
    for s in m.zones.iter_mut().flat_map(|z| &mut z.path.sides) {
        s.feet.iter_mut().for_each(|f| f.r = r);
    }
    m
}

fn solve(m: &Model, freqs: &[f64]) -> Result<Outcome, String> {
    let sizes = Sizes {
        focus: Vec::new(),
        largest: 1.5e-3,
        edge: 0.15e-3,
        away: 0.3,
        across: 3.0,
        margin: 3e-3,
        steps: 1,
    };
    run_sheet(m, (sizes, 4e-3, 2), freqs)
}

/// From direct current up.
fn from_dc(name: &str, parts: &[&str], freqs: &[f64]) -> Result<Outcome, String> {
    let sizes = Sizes {
        focus: Vec::new(),
        largest: 1.5e-3,
        edge: 0.15e-3,
        away: 0.3,
        across: 3.0,
        margin: 3e-3,
        steps: 1,
    };
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/compare")
        .join(name)
        .join("board.prism");
    let names: Vec<String> = parts.iter().map(|x| (*x).to_string()).collect();
    let bytes = std::fs::read(p).unwrap_or_default();
    let copper = ac_pdn::steady::circuit(&bytes, ("VDD", "GND"), &names, None)?;
    let copper = copper.ok_or("no way")?;
    let m = board(name, parts)?;
    let slow = ac_pdn::slow::Slow::new(&copper, TAU * meeting(&m)?[1], 2)?;
    run_from_dc(&m, (sizes, 4e-3, 2), (&slow, freqs))
}

/// Inductance (pH) and resistance (mΩ) seen at `i` with `short` shorted.
fn seen(z: &CMatrix, (i, short): (usize, usize), f: f64) -> (f64, f64) {
    let s = z.get(i, i) - z.get(i, short) * z.get(short, i) / z.get(short, short);
    (s.im / (TAU * f) * 1e12, s.re * 1e3)
}

/// 100 × 80 mm, 0.1 mm of er 4.3 between copper planes. Two nets that any
/// layer joined would be an inductor.
#[test]
fn a_plane_pair_is_its_capacitance_at_low_frequency() -> Result<(), String> {
    let r = solve(&board("cmp-plane-pair", &["U1", "U2"])?, &[1e5, 1e6])?;
    let closed = 8.854_187_812_8e-12 * 4.3 * 0.1 * 0.08 / 100e-6 * 1e9;
    for (z, f) in r.z.iter().zip([1e5, 1e6]) {
        let c = -1.0 / (TAU * f * z.get(0, 0).im) * 1e9;
        assert!((c / closed - 1.0).abs() < 5e-3, "{c} nF, {closed} nF");
    }
    Ok(())
}

/// The same planes' first mode: 713.8 MHz and Q 22.5 from the poles of a field
/// solve in 3D. Loss sets the height there, and is not small beside what the
/// fields leave.
#[test]
fn a_plane_pair_rings_as_a_field_solve_says() -> Result<(), String> {
    let fs: Vec<f64> = (0..81).map(|k| 690e6 + 0.6e6 * f64::from(k)).collect();
    let r = solve(&board("cmp-plane-pair", &["U1", "U2"])?, &fs)?;
    let size: Vec<f64> = r.z.iter().map(|z| z.get(1, 0).norm()).collect();
    let most = size.iter().copied().fold(0.0, f64::max);
    let on = |k: &usize| size[*k] > most / 2f64.sqrt();
    let half: Vec<usize> = (0..size.len()).filter(on).collect();
    let top = fs[size.iter().position(|&s| s >= most).unwrap_or(0)];
    let q = top / (fs[half[half.len() - 1]] - fs[half[0]]);
    assert!((top / 713.8e6 - 1.0).abs() < 0.01, "{} MHz", top / 1e6);
    assert!((q / 22.5 - 1.0).abs() < 0.08, "Q {q}");
    Ok(())
}

/// Seven planes of two nets whose outlines and clearances differ, so that
/// layers run out beside each other: every net stays apart.
#[test]
fn a_deep_stack_joins_no_nets() -> Result<(), String> {
    let r = solve(&board("cmp-u4-a", &["U1", "U4", "R1"])?, &[1e6])?;
    let z = r.z[0].get(0, 0);
    assert!(z.im < -1000.0 && z.im > -2000.0, "{z}");
    Ok(())
}

/// Two parts 16 mm apart and between them ten vias whose clearances merge
/// into a slot of 8.25 mm: 3853.5 pH, 38.2 mΩ.
#[test]
fn a_slot_on_the_way_agrees_with_a_field_solve() -> Result<(), String> {
    let m = drilled(board("cmp-far-slot", &["U1", "C1"])?, 0.1e-3);
    let (l, r) = seen(&solve(&m, &[60e6])?.z[0], (0, 1), 60e6);
    assert!((l / 3853.5 - 1.0).abs() < 0.015, "{l} pH");
    assert!((r / 38.2 - 1.0).abs() < 0.08, "{r} mΩ");
    Ok(())
}

/// Pads, barrels and seven planes: 426 and 415 pH.
#[test]
fn a_loop_through_a_deep_stack_agrees_with_a_field_solve() -> Result<(), String> {
    let m = drilled(board("cmp-u4-a", &["U1", "U4", "R1"])?, 0.15e-3);
    let r = solve(&m, &[60e6])?;
    for (i, field) in [(0, 426.0), (1, 415.0)] {
        let (l, _) = seen(&r.z[0], (i, 2), 60e6);
        assert!((l / field - 1.0).abs() < 0.04, "part {i}: {l} pH");
    }
    Ok(())
}

/// Down to 100 Hz the planes hold their charge, and a loop has the
/// resistance of steady flow, less than at high frequency, and more
/// inductance.
#[test]
fn a_loop_goes_over_to_steady_flow() -> Result<(), String> {
    let freqs = [1e2, 1e4, 1e6, 60e6];
    let r = from_dc("cmp-far-slot", &["U1", "C1"], &freqs)?;
    let seen: Vec<_> =
        r.z.iter()
            .zip(freqs)
            .map(|(z, f)| seen(z, (0, 1), f))
            .collect();
    assert!(
        seen.windows(2)
            .all(|w| w[0].0 >= w[1].0 * 0.999 && w[0].1 <= w[1].1 * 1.001),
        "{seen:?}"
    );
    let c = |k: usize| -1.0 / (TAU * freqs[k] * r.z[k].get(0, 0).im);
    assert!((c(0) / c(1) - 1.0).abs() < 0.02, "{} {}", c(0), c(1));
    let field = solve(&board("cmp-far-slot", &["U1", "C1"])?, &[60e6])?;
    let same = r.z[3].get(0, 1) - field.z[0].get(0, 1);
    assert!(same.norm() < 1e-4, "{same}");
    Ok(())
}

/// A track `w` wide over a plane, `h` between them, by what 2 mm more of it
/// add: inductance (pH/mm) and resistance (mΩ/mm).
fn track(w: f64, h: f64, t: [f64; 2], f: f64) -> Result<(f64, f64), String> {
    loss_per_length(&track_model(w, h, t), f)
}

fn track_model(w: f64, h: f64, t: [f64; 2]) -> Model {
    let rect = |lo: Pt, hi: Pt| {
        let p = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]];
        let side = |k: usize| Curve::Line {
            a: p[k],
            b: p[(k + 1) % 4],
        };
        Conductor::new(vec![Solid {
            shape: Shape::new(vec![(0..4).map(side).collect()]),
            role: Role::Add,
            group: 0,
        }])
    };
    let post = |x: f64| MlPost {
        upper: 0,
        lower: 1,
        centre: [x, 0.0],
        r: 0.05e-3,
    };
    Model {
        planes: vec![
            ("F.Cu".into(), "VDD".into()),
            ("In1.Cu".into(), "GND".into()),
        ],
        conductors: vec![
            rect([-0.5e-3, -0.5 * w], [4.5e-3, 0.5 * w]),
            rect([-2e-3, -2e-3], [6e-3, 2e-3]),
        ],
        gaps: vec![Gap {
            upper: 0,
            lower: 1,
            stack: Stack {
                h,
                er: 4.3,
                tand: 0.0,
                sigma: 5.8e7,
                thickness: t.map(Some),
                dielectric: Dielectric::Constant,
                layers: Vec::new(),
            },
        }],
        posts: [0.0, 2e-3, 4e-3].map(post).to_vec(),
        chains: (0..3).map(|k| vec![(k, 1.0)]).collect(),
        parts: (0..3).map(|k| (format!("{k}"), vec![k])).collect(),
        stitches: Vec::new(),
        strips: std::collections::BTreeMap::new(),
        columns: Vec::new(),
        openings: Vec::new(),
        zones: Vec::new(),
        tracks: Vec::new(),
        bare: Vec::new(),
    }
}

fn loss_per_length(m: &Model, f: f64) -> Result<(f64, f64), String> {
    let z = &solve(m, &[f])?.z[0];
    let own = |i: usize, j: usize| z.get(i, i) + z.get(j, j) - z.get(i, j) - z.get(j, i);
    let more = own(0, 2) - own(0, 1);
    Ok((more.im / (TAU * f) * 1e12 / 2.0, more.re * 1e3 / 2.0))
}

/// Against fine filaments through the whole cross-section in 2D. At the lower
/// frequency current is half as deep as the foil and as wide as the narrow
/// track's edges, which reads its loss a little low.
#[test]
fn a_track_loses_what_its_cross_section_does() -> Result<(), String> {
    let t = [35e-6, 15e-6];
    for (w, f, l, r, near) in [
        (0.2e-3, 14.465e6, 305.2, 4.93, 0.15),
        (0.6e-3, 14.465e6, 155.8, 2.28, 0.09),
        (0.2e-3, 231.44e6, 281.4, 17.04, 0.05),
        (0.6e-3, 231.44e6, 144.4, 8.20, 0.05),
    ] {
        let (own, lost) = track(w, 0.1e-3, t, f)?;
        let what = format!("{w:e} at {f:e}: {own:.1} pH/mm, {lost:.2} mΩ/mm");
        assert!((own / l - 1.0).abs() < 0.06, "{what} for {l}");
        assert!((lost / r - 1.0).abs() < near, "{what} for {r}");
    }
    Ok(())
}

/// A layer between the two that has copper far away only changes nothing.
#[test]
fn a_layer_without_copper_is_not_there() -> Result<(), String> {
    let (h, t) = (0.4e-3, [35e-6, 15e-6]);
    let bare = track_model(1e-3, h, t);
    let mut with = track_model(1e-3, h, t);
    let (upper, foil) = (0.15e-3, 30e-6);
    let part = |h: f64, t: [f64; 2], (a, b): (usize, usize)| {
        let mut stack = bare.gaps[0].stack.clone();
        (stack.h, stack.thickness) = (h, t.map(Some));
        Gap {
            upper: a,
            lower: b,
            stack,
        }
    };
    with.gaps = vec![
        part(upper, [t[0], foil], (0, 1)),
        part(h - upper - foil, [foil, t[1]], (1, 2)),
    ];
    with.planes.insert(1, ("In0.Cu".into(), "GND".into()));
    let (lo, hi) = ([5.7e-3, 1.7e-3], [5.9e-3, 1.9e-3]);
    let p = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]];
    let side = |k: usize| Curve::Line {
        a: p[k],
        b: p[(k + 1) % 4],
    };
    let far = Conductor::new(vec![Solid {
        shape: Shape::new(vec![(0..4).map(side).collect()]),
        role: Role::Add,
        group: 0,
    }]);
    with.conductors.insert(1, far);
    with.posts.iter_mut().for_each(|p| p.lower = 2);
    for f in [14.465e6, 60e6] {
        let (one, two) = (loss_per_length(&bare, f)?, loss_per_length(&with, f)?);
        assert!((two.0 / one.0 - 1.0).abs() < 0.01, "{one:?} {two:?}");
        assert!((two.1 / one.1 - 1.0).abs() < 0.02, "{one:?} {two:?}");
    }
    Ok(())
}

/// The same of a foil thinner than the skin is deep, whose two faces share its
/// copper: it loses at least what it does at direct current.
#[test]
fn a_thin_track_loses_what_its_cross_section_does() -> Result<(), String> {
    let t = [15e-6; 2];
    for (w, f, l, r) in [
        (0.2e-3, 3.6e6, 334.2, 7.17),
        (0.2e-3, 14.46e6, 313.8, 8.03),
        (0.6e-3, 7.2e6, 157.9, 3.06),
        (0.6e-3, 14.46e6, 155.0, 3.23),
    ] {
        let (own, lost) = track(w, 0.1e-3, t, f)?;
        let what = format!("{w:e} at {f:e}: {own:.1} pH/mm, {lost:.2} mΩ/mm");
        assert!((own / l - 1.0).abs() < 0.13, "{what} for {l}");
        assert!((lost / r - 1.0).abs() < 0.11, "{what} for {r}");
    }
    Ok(())
}
