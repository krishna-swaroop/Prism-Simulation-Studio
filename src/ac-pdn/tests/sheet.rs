//! Closed planes with the field of what they lack ([`ac_pdn::sheet`]) on
//! whole boards, against closed forms and 3D field solves in solid copper.

use ac_pdn::board::{Model, plain};
use ac_pdn::rail::{Outcome, meeting, run_from_dc, run_sheet};
use ac_pdn::sheet::plan::Sizes;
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
