//! The checks over a whole bundle, printed for reading.
//!
//! ```text
//! cargo test -p dc-grid --release --test checks board -- --ignored --nocapture
//! ```

#![allow(clippy::expect_used, reason = "integration test crate")]

use dc_grid::checks::budget::{SideBudget, budget};
use dc_grid::checks::fixes::{FixOptions, fixes};
use dc_grid::checks::hotspots::{HotspotOptions, TopPeaks, hotspots};
use dc_grid::checks::limits::Limits;
use dc_grid::checks::verdict::verdicts;
use dc_grid::checks::vias::{HoleCheck, ViaGroupOptions, hole_checks, parallel_groups};
use dc_grid::engine::{self, Observer, Run};
use prism_bundle::EngineBundle;
use serde_json::json;
use sim_contracts::SimSetup;

struct Silent;

impl Observer for Silent {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

/// 20 V at 5 A from U1 to U2, returning through the ground plane.
fn setup() -> SimSetup {
    serde_json::from_value(json!({
        "schema": "prism.sim.setup",
        "version": "a0",
        "name": "usb-pd",
        "bundle": {"board_id": "main"},
        "rails": [{"id": "vbus", "net": "main:VBUS", "voltage_v": 20.0}],
        "terminals": [
            {"id": "in", "positive": ["main:U1.1"], "reference": ["main:U1.2"]},
            {"id": "out", "positive": ["main:U2.1"], "reference": ["main:U2.2"]}
        ],
        "sources": [{"id": "input", "rail": "vbus", "terminal": "in"}],
        "loads": [{"id": "output", "rail": "vbus", "terminal": "out",
                   "current_a": 5.0, "distribution": "uniform"}],
        "converters": [],
        "probes": [],
        "analyses": [{"id": "dc", "kind": "dc-drop", "rails": ["vbus"],
                      "settings": {"mesh": {"adaptive": true},
                                   "vias": {"pad_to_barrel": "annular-ring"}}}]
    }))
    .expect("setup")
}

fn solve(setup: &SimSetup) -> Run {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/compare/cmp-usb-pd/board.prism"
    );
    let bytes = std::fs::read(path).expect("bundle");
    let reader = EngineBundle::open(&bytes).expect("reader");
    let geometry = reader.geometry().expect("geometry");
    let analysis = setup.analysis("dc").expect("analysis");
    engine::run(setup, analysis, &geometry, &mut Silent).expect("run")
}

fn print_side(name: &str, side: &SideBudget) {
    println!(
        "{name}: {:.4} mV, {:?}, unaccounted {:.1e} mV",
        1e3 * side.mean_drop_v,
        side.basis,
        1e3 * side.unaccounted_v
    );
    let line = |what: String, volts: f64, share: f64| {
        if share > 1e-6 {
            println!("  {what:32} {:9.4} mV {:5.1} %", 1e3 * volts, 100.0 * share);
        }
    };
    for c in &side.copper {
        line(format!("{} {}", c.net, c.layer), c.volts_v, c.share);
    }
    for v in &side.vias {
        line(format!("hole {}", v.hole), v.volts_v, v.share);
    }
    for s in &side.series {
        line(s.element.clone(), s.volts_v, s.share);
    }
}

#[test]
#[ignore = "prints a report of a whole board"]
fn usb_pd_board_reads_sensibly() {
    let setup = setup();
    let run = solve(&setup);
    // Limits made up for the exercise, on both sides of the results.
    let limits = Limits {
        min_load_voltage: [("output".to_owned(), 19.95)].into(),
        max_drop: [("vbus".to_owned(), 0.005)].into(),
        max_via_current_a_default: Some(3.0),
        ..Limits::default()
    };
    println!("{} fragments", run.mesh.fragments.len());
    for w in &run.warnings {
        println!("warning {}: {}", w.code, w.message);
    }
    for v in verdicts(&run, &setup, &limits).expect("verdicts") {
        println!("{v:#?}");
    }

    let budget = budget(&run, &setup, "output").expect("budget");
    print_side("supply", &budget.supply);
    let back = budget.return_side.as_ref().expect("return");
    print_side("return", back);
    let drop = verdicts(&run, &setup, &limits).expect("verdicts")[0].drop_v;
    let sum = budget.supply.volts_sum() + back.volts_sum();
    assert!((sum - drop).abs() <= 1e-6 * drop, "{sum} against {drop}");

    let hotspot = HotspotOptions {
        top: Some(TopPeaks {
            count: 6,
            floor: 0.5,
        }),
        skip_under_contacts: false,
    };
    for s in hotspots(&run, &limits, &hotspot).expect("hotspots") {
        // The whole path carries 5 A.
        assert!(s.current_a > 0.1 && s.current_a < 5.001, "{}", s.current_a);
        println!(
            "hot {} {}: peak {:.1} mean {:.1} A/mm2 at ({:.2}, {:.2}) mm, {:.3} mm2, {:.2} A, width about {:.2} mm, {:?}",
            s.net,
            s.layer,
            1e-6 * s.peak_density_a_per_m2,
            1e-6 * s.mean_density_a_per_m2,
            1e3 * s.peak_at_m[0],
            1e3 * s.peak_at_m[1],
            1e6 * s.area_m2,
            s.current_a,
            1e3 * s.width_estimate_m,
            s.verdict
        );
    }
    let holes = hole_checks(&run, &limits).expect("holes");
    let carrying = |h: &&HoleCheck| h.current_a.is_some_and(|i| i > 1e-6);
    println!("{} holes; those carrying current:", holes.len());
    for h in holes.iter().filter(carrying) {
        println!(
            "hole {} {} {:?}: {:?} A, {:?}",
            h.hole, h.net, h.layers, h.current_a, h.current.verdict
        );
    }
    let via_groups = ViaGroupOptions {
        max_distance_m: 2e-3,
        overload_multiple: 1.5,
    };
    for g in parallel_groups(&run, &via_groups).expect("groups") {
        println!(
            "group {} {:?}: {} holes, {:.3} A",
            g.net,
            g.layers,
            g.holes.len(),
            g.total_current_a
        );
    }
    let options = FixOptions {
        widen_factor: 1.5,
        hotspot,
        via_groups,
    };
    let plan = fixes(&run, &setup, &limits, &options).expect("fixes");
    println!(
        "worst load {} at {:.3} mV",
        plan.load,
        1e3 * plan.worst_pin_drop_v
    );
    for f in plan.fixes.iter().take(6) {
        println!(
            "fix {:+.4} mV (of {:.4}) {:?} {} {:?} {:?}",
            1e3 * f.predicted_change_v,
            1e3 * f.share_v,
            f.side,
            f.net,
            f.layers,
            f.change
        );
    }
}
