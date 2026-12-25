//! Whole boards from their bundles: the plane pair against the closed-form
//! cavity and an independent 3D field solve, and a stack of seven planes
//! against a finer mesh of itself.

use ac_pdn::board::{Model, model};
use ac_pdn::rail::{Outcome, Settings, run};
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
    model(&bytes, ("VDD", "GND"), &parts)
}

fn solve(m: &Model, h_mm: f64, near_mm: f64, freqs: &[f64]) -> Result<Outcome, String> {
    let s = Settings {
        h: h_mm * 1e-3,
        h_near: near_mm * 1e-3,
        threads: 2,
    };
    run(m, s, freqs)
}

/// Inductance seen at `i` with `short` shorted, pH.
fn loop_ph(z: &CMatrix, (i, short): (usize, usize), f: f64) -> f64 {
    let s = z.get(i, i) - z.get(i, short) * z.get(short, i) / z.get(short, short);
    s.im / (TAU * f) * 1e12
}

/// 100 × 80 mm, 0.1 mm of er 4.3, tan δ 0.02 between copper planes.
#[test]
fn the_plane_pair_has_its_capacitance_and_first_mode() -> Result<(), String> {
    let m = board("cmp-plane-pair", &["U1", "U2"])?;
    let low = solve(&m, 4.0, 0.5, &[1e6])?;
    // C = ε₀ εr A / h, and εr's loss tangent as the angle
    let z = low.z[0].get(0, 0);
    let c = -1.0 / (TAU * 1e6 * z.im) * 1e9;
    let closed = 8.854_187_812_8e-12 * 4.3 * 0.1 * 0.08 / 100e-6 * 1e9;
    assert!((c / closed - 1.0).abs() < 5e-3, "{c} nF, {closed} nF");
    // The first mode and its Q, from the poles of a 3D field solve of the
    // same planes (three mesh and order variants, equal to 0.1 MHz): 713.8
    // MHz, Q 22.5. |Z21| is within 3 dB of its peak over f / Q.
    let fs: Vec<f64> = (0..81).map(|k| 690e6 + 0.6e6 * f64::from(k)).collect();
    let r = solve(&m, 4.0, 0.5, &fs)?;
    let mag: Vec<f64> = r.z.iter().map(|z| z.get(1, 0).norm()).collect();
    let top = (0..mag.len())
        .max_by(|&a, &b| mag[a].total_cmp(&mag[b]))
        .unwrap_or(0);
    assert!((fs[top] - 713.8e6).abs() < 6e6, "{} MHz", fs[top] / 1e6);
    let half: Vec<usize> = (0..mag.len())
        .filter(|&k| mag[k] > mag[top] / 2f64.sqrt())
        .collect();
    let q = fs[top] / (fs[half[half.len() - 1]] - fs[half[0]]);
    assert!((q / 22.5 - 1.0).abs() < 0.08, "Q {q}");
    Ok(())
}

#[test]
fn a_seven_plane_stack_has_converged_at_its_working_mesh() -> Result<(), String> {
    let m = board("cmp-u4-a", &["U1", "U4", "R1"])?;
    assert_eq!(m.planes.len(), 7);
    let coarse = solve(&m, 0.7, 0.35, &[60e6])?;
    let fine = solve(&m, 0.25, 0.12, &[60e6])?;
    assert!(coarse.worst_circle > 1.0 - 1e-9);
    for i in [0, 1] {
        let (a, b) = (
            loop_ph(&coarse.z[0], (i, 2), 60e6),
            loop_ph(&fine.z[0], (i, 2), 60e6),
        );
        assert!((a / b - 1.0).abs() < 0.01, "part {i}: {a} pH, {b} pH");
    }
    Ok(())
}

#[test]
fn a_net_without_a_plane_is_named() {
    let p =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/compare/cmp-u4-a/board.prism");
    let bytes = std::fs::read(p).unwrap_or_default();
    let e = model(&bytes, ("GND", "NOT_A_NET"), &["U1".to_string()]).err();
    assert!(e.is_some_and(|e| e.contains("NOT_A_NET")));
}

/// 99 vias with a 1.05 mm hole in each of two planes 0.8 mm apart, and rows
/// of vias whose holes merge into slots. Most of the field passes under the
/// single holes, so they add far less than the copper they take away.
#[test]
fn holes_narrower_than_the_plane_spacing_hardly_block_the_planes() -> Result<(), String> {
    let mut m = board("cmp-swiss-cheese", &["U1", "U2"])?;
    m.zones.clear();
    let single = m.columns.iter().map(|c| c.discs.len()).sum::<usize>();
    assert!(single > 100, "{single}");
    let coarse = loop_ph(&solve(&m, 0.8, 0.4, &[60e6])?.z[0], (0, 1), 60e6);
    let fine = loop_ph(&solve(&m, 0.4, 0.2, &[60e6])?.z[0], (0, 1), 60e6);
    assert!((coarse / fine - 1.0).abs() < 0.01, "{coarse} pH, {fine} pH");
    // the same planes, the single holes filled
    m.columns.clear();
    assert_eq!(m.openings.len(), 16);
    let solid = loop_ph(&solve(&m, 0.4, 0.2, &[60e6])?.z[0], (0, 1), 60e6);
    let added = fine / solid - 1.0;
    assert!(added > 0.02 && added < 0.15, "{added}");
    // and the slots
    m.openings.clear();
    let bare = loop_ph(&solve(&m, 0.4, 0.2, &[60e6])?.z[0], (0, 1), 60e6);
    let added = solid / bare - 1.0;
    assert!(added > 0.02 && added < 0.25, "{added}");
    Ok(())
}

/// At direct current a hole blocks its plane. The same planes with every hole
/// cut out have 3.53 mΩ; filled with copper they had 2.80 mΩ.
#[test]
fn holes_block_the_planes_at_low_frequency() -> Result<(), String> {
    let mut m = board("cmp-swiss-cheese", &["U1", "U2"])?;
    m.zones.clear();
    let z = &solve(&m, 0.4, 0.1, &[1e3])?.z[0];
    let r = (z.get(0, 0) - z.get(0, 1) * z.get(1, 0) / z.get(1, 1)).re * 1e3;
    assert!((r / 3.53 - 1.0).abs() < 0.04, "{r} mΩ");
    assert!(loop_ph(z, (0, 1), 1e3) > 0.0);
    Ok(())
}

/// Two planes 1 mm apart, two parts 16 mm apart and between them ten vias
/// whose clearances merge into a slot of 8.25 mm. A 3D field solve in solid
/// copper: 3853.5 pH, of which the slot is 87.9 pH. An open slot in the
/// cavity model adds 151 pH.
#[test]
fn a_slot_adds_what_a_field_solve_says() -> Result<(), String> {
    let mut m = board("cmp-far-slot", &["U1", "C1"])?;
    assert_eq!(m.openings.len(), 2);
    m.posts.iter_mut().for_each(|p| p.r = 0.1e-3);
    m.stitches.iter_mut().for_each(|s| s.post.r = 0.1e-3);
    for s in m.zones.iter_mut().flat_map(|z| &mut z.path.sides) {
        s.feet.iter_mut().for_each(|f| f.r = 0.1e-3);
    }
    let with = |m: &Model, h: f64| -> Result<f64, String> {
        Ok(loop_ph(&solve(m, h, 0.12, &[60e6])?.z[0], (0, 1), 60e6))
    };
    let (coarse, fine) = (with(&m, 1.0)?, with(&m, 0.4)?);
    assert!((coarse / fine - 1.0).abs() < 2e-3, "{coarse} pH, {fine} pH");
    assert!((fine / 3853.5 - 1.0).abs() < 0.01, "{fine} pH");
    m.openings.clear();
    let slot = fine - with(&m, 0.4)?;
    assert!((slot / 87.9 - 1.0).abs() < 0.15, "{slot} pH");
    Ok(())
}

/// A hatched pour: hundreds of openings that overlap from plane to plane
/// neither join into one system nor refine the whole mesh.
#[test]
fn a_hatched_pour_stays_small() -> Result<(), String> {
    let mut m = board("cmp-kicad-pours", &["U2", "C1"])?;
    assert!(m.openings.len() > 500, "{}", m.openings.len());
    let with = solve(&m, 0.5, 0.15, &[1e8])?;
    m.openings.clear();
    let without = solve(&m, 0.5, 0.15, &[1e8])?;
    assert!(
        with.unknowns < 2 * without.unknowns,
        "{} {}",
        with.unknowns,
        without.unknowns
    );
    Ok(())
}

/// Pads, barrels and planes together, against a 3D field solve of the same
/// loops in solid copper (0.1 % between two meshes): 426 and 415 pH, 13.7 and
/// 13.4 mΩ.
#[test]
fn a_whole_loop_from_pad_to_pad_agrees_with_a_field_solve() -> Result<(), String> {
    let mut m = board("cmp-u4-a", &["U1", "U4", "R1"])?;
    assert_eq!((m.zones.len(), m.bare.len()), (3, 0));
    // the field solve's barrels are the drill, without plating outside it
    m.posts.iter_mut().for_each(|p| p.r = 0.15e-3);
    m.stitches.iter_mut().for_each(|s| s.post.r = 0.15e-3);
    for s in m.zones.iter_mut().flat_map(|z| &mut z.path.sides) {
        s.feet.iter_mut().for_each(|f| f.r = 0.15e-3);
    }
    let r = solve(&m, 0.5, 0.25, &[60e6])?;
    for (i, field, loss) in [(0, 426.0, 13.7), (1, 415.0, 13.4)] {
        let l = loop_ph(&r.z[0], (i, 2), 60e6);
        assert!((l / field - 1.0).abs() < 0.04, "part {i}: {l} pH");
        let z = &r.z[0];
        let m = (z.get(i, i) - z.get(i, 2) * z.get(2, i) / z.get(2, 2)).re * 1e3;
        assert!((m / loss - 1.0).abs() < 0.08, "part {i}: {m} mΩ");
    }
    Ok(())
}
