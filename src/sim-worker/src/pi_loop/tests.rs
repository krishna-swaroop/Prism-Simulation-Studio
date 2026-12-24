//! The engine on a synthetic converter: U1 with its input and return pads,
//! capacitors either side of it, and a return plane underneath.

use super::*;
use board_model::model::{
    Barrel, BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane,
};
use board_model::poly;
use peec_loop::hotloop::{Part, PartClass};
use sim_contracts::SimSetup;
use std::collections::BTreeMap;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
    Rect {
        min_x: x0 * 1e6,
        min_y: y0 * 1e6,
        max_x: x1 * 1e6,
        max_y: y1 * 1e6,
    }
}

fn plane(slice: &str, net: &str, copper: &[Rect], pads: &[(String, Rect)]) -> Plane {
    let raw = copper.iter().map(|r| vec![r.ring()]).collect();
    let copper = poly::union(&raw).unwrap();
    let contact = |(key, area): &(String, Rect)| Contact {
        kind: ContactKind::Pad(key.clone()),
        region: vec![vec![area.ring()]],
        bounds: *area,
    };
    Plane {
        slice_key: slice.into(),
        net_key: net.into(),
        bounds: poly::region_bounds(&copper).unwrap(),
        copper,
        contacts: pads.iter().map(contact).collect(),
        operations: Vec::new(),
    }
}

fn via(hole: u32, at: [f64; 2]) -> Barrel {
    let r = 0.1;
    let area = rect(at[0] - r, at[1] - r, at[0] + r, at[1] + r);
    Barrel {
        hole,
        net_key: "GND".into(),
        slices: vec!["top".into(), "in1".into()],
        radius_m: r * 1e-3,
        wall: Some(Contact {
            kind: ContactKind::Via(hole),
            region: vec![vec![area.ring()]],
            bounds: area,
        }),
        ..Barrel::default()
    }
}

/// Capacitors centred `reach` mm left and right of U1, their return pads on
/// one top pour with the vias `vias`; the plane below only `solid`.
fn copper(reach: [f64; 2], vias: &[[f64; 2]], solid: bool) -> BoardModel {
    let cap = |name: &str, x: f64| {
        let pad = |y: f64| rect(x - 0.3, y - 0.3, x + 0.3, y + 0.3);
        [
            (format!("{name}.1"), pad(1.3)),
            (format!("{name}.2"), pad(-1.3)),
        ]
    };
    let [hot1, ret1] = cap("C1", -reach[0]);
    let [hot2, ret2] = cap("C2", reach[1]);
    let hot = [("U1.1".to_owned(), rect(-0.2, 0.3, 0.2, 0.7)), hot1, hot2];
    let ret = [("U1.3".to_owned(), rect(-0.2, -0.7, 0.2, -0.3)), ret1, ret2];
    let wide = |y0: f64, y1: f64| rect(-reach[0] - 1.0, y0, reach[1] + 1.0, y1);
    let mut planes = vec![
        plane("top", "VIN", &[wide(0.2, 1.8)], &hot),
        plane("top", "GND", &[wide(-2.6, -0.2)], &ret),
        plane("top", "SW", &[rect(1.0, -0.1, 1.4, 0.1)], &[]),
    ];
    if solid {
        planes.push(plane("in1", "GND", &[rect(-8.0, -5.0, 8.0, 5.0)], &[]));
    }
    let slice = |key: &str, depth: f64| ConductorSlice {
        key: key.into(),
        thickness_m: Some(35e-6),
        mid_depth_m: depth,
    };
    BoardModel {
        conductors: vec![slice("top", 17.5e-6), slice("in1", 152.5e-6)],
        planes,
        barrels: (1..).zip(vias).map(|(k, at)| via(k, *at)).collect(),
    }
}

const PARTS: &[(&str, &[(&str, &str)])] = &[
    ("U1", &[("1", "VIN"), ("2", "SW"), ("3", "GND")]),
    ("L1", &[("1", "SW"), ("2", "VOUT")]),
    ("C1", &[("1", "VIN"), ("2", "GND")]),
    ("C2", &[("1", "VIN"), ("2", "GND")]),
];

fn board(model: BoardModel, free: &[&str]) -> Board {
    let part = |&(name, pads): &(&str, &[(&str, &str)])| {
        let pads = pads.iter().map(|&(p, n)| (p.into(), n.into())).collect();
        let class = PartClass::of_refdes(name);
        (name.to_owned(), Part { class, pads })
    };
    let mut board = Board::of(PARTS.iter().map(part).collect(), free);
    board.place(model);
    board
}

fn ask() -> Ask {
    Ask {
        id: "u1".into(),
        part: "U1".into(),
        input_net: "VIN".into(),
        output_net: "VOUT".into(),
        return_net: "GND".into(),
        input_v: 12.0,
        output_v: 3.3,
        switching_hz: Some(1e6),
        limit_h: None,
    }
}

fn setup() -> SimSetup {
    let text = r#"{"schema": "prism.sim.setup", "version": "a0", "name": "t",
        "bundle": {"board_id": "main"}, "analyses": [],
        "provenance": {"converters/u1/switching_hz": {"source": "assumed"},
        "converters/u1/max_loop_inductance_h": {"source": "assumed"}}}"#;
    serde_json::from_str(text).unwrap()
}

fn analysis(extra: &str) -> LoopInductanceAnalysis {
    let text = format!(r#"{{"id": "l", "kind": "loop-inductance", "converters": ["u1"]{extra}}}"#);
    serde_json::from_str(&text).unwrap()
}

/// The findings of the board and the solved loop, with `others` as the
/// copper of the nets outside the loop and `z` as the capacitors' models.
fn judged(
    board: &Board,
    others: BoardModel,
    z: Option<[Complex64; 2]>,
) -> (Vec<Finding>, Vec<ViaSite>, sim_contracts::ConverterLoop) {
    judged_against(board, others, z, None)
}

/// [`judged`] with the tree's limit for the loop's inductance (H).
fn judged_against(
    board: &Board,
    others: BoardModel,
    z: Option<[Complex64; 2]>,
    limit_h: Option<f64>,
) -> (Vec<Finding>, Vec<ViaSite>, sim_contracts::ConverterLoop) {
    let sheet = ["top", "in1"].map(|k| (k.to_owned(), 4.9e-4));
    let request = Request {
        a: analysis(""),
        margin_nm: 2e6,
        budget: 2000,
        defaults: sim_contracts::Defaults::default(),
    };
    let electrics = Electrics::of(BTreeMap::from(sheet));
    let cx = Context {
        setup: &setup(),
        board,
        request: &request,
        electrics: &electrics,
        switches: &[],
    };
    let around = Around {
        models: &|seats, _, f| {
            for seat in seats {
                let k = usize::from(seat.part == "C2");
                seat.z = z.map(|z| vec![z[k]; f.len()]);
            }
            Ok(())
        },
        sites: &|hot, d, frame| vias::free_places(board, hot, (d, frame), (others.clone(), 0.15e6)),
    };
    let ask = Ask { limit_h, ..ask() };
    let (id, hot) = loops(board, &ask).unwrap().remove(0);
    let Ok(case) = cx.case(&around, (id, &ask, hot)) else {
        panic!("the loop solves");
    };
    let (found, plan) = findings::of(&cx, &case);
    let report = report::converter(board, &case, Vec::new());
    let mut sites: Vec<Option<ViaSite>> = case.sites.into_iter().map(Some).collect();
    let planned = plan.iter().filter_map(|&k| sites[k].take()).collect();
    (found, planned, report)
}

fn of_kind<'a>(found: &'a [Finding], kind: &str) -> Option<&'a Finding> {
    found.iter().find(|f| f.kind == kind)
}

const NEAR: [[f64; 2]; 3] = [[-1.2, -2.0], [4.0, -2.0], [0.0, -1.2]];

#[test]
fn a_good_layout_is_reported_without_findings_about_it() {
    let model = copper([1.2, 1.2], &[[-1.2, -2.0], [1.2, -2.0], [0.0, -1.2]], true);
    let (found, _, l) = judged(&board(model, &[]), BoardModel::default(), None);
    for kind in ["idle-capacitor", "far-capacitor", "no-plane-under-loop"] {
        assert!(of_kind(&found, kind).is_none(), "{kind}: {found:?}");
    }
    assert_eq!(
        (l.topology.as_str(), l.hot_net.as_str()),
        ("buck", "main:VIN")
    );
    let f: Vec<f64> = l.impedance.iter().map(|z| z.f_hz).collect();
    assert_eq!(f, [0.0, 1e6, 1e7, 1e8]);
    assert!(
        l.impedance
            .windows(2)
            .all(|w| w[1].inductance_h < w[0].inductance_h)
    );
    assert!(!l.shares_with_parts && l.capacitors.len() == 2);
    let share = l.capacitors[0].shares.last().unwrap().percent;
    assert!((share - 50.0).abs() < 3.0, "{share}");
}

#[test]
fn a_loop_is_judged_only_against_a_limit_the_tree_gives() {
    let model = || copper([1.2, 1.2], &[[-1.2, -2.0], [1.2, -2.0], [0.0, -1.2]], true);
    let against = |limit| judged_against(&board(model(), &[]), BoardModel::default(), None, limit);
    let (found, _, open) = against(None);
    assert_eq!(open.verdict.as_deref(), Some("unjudged"));
    assert!(open.limit_h.is_none() && of_kind(&found, "loop-over-limit").is_none());
    let now = open.impedance.last().unwrap().inductance_h;

    // exactly at the limit is within it
    let (found, _, met) = against(Some(now));
    assert_eq!(met.verdict.as_deref(), Some("pass"));
    assert!(of_kind(&found, "loop-over-limit").is_none());

    let (found, _, over) = against(Some(0.8 * now));
    assert_eq!(over.verdict.as_deref(), Some("fail"));
    assert_eq!(over.limit_h, Some(0.8 * now));
    let f = of_kind(&found, "loop-over-limit").unwrap();
    assert_eq!((f.severity.as_str(), f.value), ("fail", Some(now)));
    assert!((f.margin_pct.unwrap() + 25.0).abs() < 1e-6);
    // it rests on both assumed facts, the other findings on the frequency
    assert_eq!(f.assumptions.as_ref().unwrap().len(), 2);
    let others = found.iter().filter(|f| f.kind != "loop-over-limit");
    assert!(
        others
            .into_iter()
            .all(|f| f.assumptions.as_ref().unwrap().len() == 1)
    );
}

#[test]
fn few_return_vias_are_found_and_placed_clear_of_other_copper() {
    // three separate lands, each with one via at its far end
    let mut model = copper([1.2, 1.2], &[[-1.2, -2.4], [0.0, -2.4], [1.2, -2.4]], true);
    let land = |x: f64, w: f64, y: f64| rect(x - w, -2.6, x + w, y);
    let lands = [
        land(-1.2, 0.5, -0.9),
        land(0.0, 0.5, -0.2),
        land(1.2, 0.5, -0.9),
    ];
    let top = &mut model.planes[1];
    top.copper = lands.iter().map(|r| vec![r.ring()]).collect();
    let track = rect(-3.0, -2.1, 3.0, -2.0);
    let mut signal = plane("in1", "SIG", &[track], &[]);
    signal.operations.push(OperationShape {
        index: 1,
        region: vec![vec![track.ring()]],
        bounds: track,
        hole: None,
        zone_fill: false,
    });
    let others = BoardModel {
        planes: vec![signal],
        ..BoardModel::default()
    };
    let (found, plan, _) = judged(&board(model, &[]), others, None);
    let vias = of_kind(&found, "few-return-vias").unwrap();
    let fix = &vias.fixes[0];
    assert!(fix.value.unwrap() < 0.95 * vias.value.unwrap() && !fix.estimate);
    assert_eq!(
        vias.assumptions.as_deref(),
        Some(["converters/u1/switching_hz".to_owned()].as_slice())
    );
    assert!(!plan.is_empty());
    for site in &plan {
        let clear = 0.1e6 + 0.1e6 + 0.15e6;
        let y = site.site.at[1];
        let gap = (y - track.max_y).max(track.min_y - y);
        assert!(gap >= clear - 1.0, "{:?}", site.site.at);
    }
}

#[test]
fn a_free_place_nearer_the_switches_is_offered() {
    let model = copper([4.0, 1.2], &NEAR, true);
    let (found, _, l) = judged(&board(model, &["C2"]), BoardModel::default(), None);
    let far = of_kind(&found, "far-capacitor").unwrap();
    assert_eq!(far.objects, ["main:C1", "main:C2"]);
    assert_eq!(far.loop_id.as_deref(), Some("u1"));
    assert_eq!(far.fixes[0].kind, "move-capacitor");
    assert!(far.fixes[0].value.unwrap() < far.value.unwrap());
    // an unpopulated footprint is no part of the loop
    assert_eq!(l.capacitors.len(), 1);
    assert!(l.capacitors[0].if_removed_h.is_none());
}

#[test]
fn a_better_capacitor_further_out_is_exchanged() {
    let w = std::f64::consts::TAU * 1e8;
    let z = |l: f64| Complex64::new(0.005, w * l);
    let model = copper([1.2, 4.0], &NEAR, true);
    let on = board(model, &[]);
    let (found, _, l) = judged(&on, BoardModel::default(), Some([z(2e-9), z(0.2e-9)]));
    let far = of_kind(&found, "far-capacitor").unwrap();
    assert_eq!(far.fixes[0].kind, "swap-capacitor");
    assert!(l.shares_with_parts);
    let (found, ..) = judged(&on, BoardModel::default(), Some([z(0.2e-9), z(2e-9)]));
    assert!(of_kind(&found, "far-capacitor").is_none());
}

#[test]
fn a_loop_over_no_plane_says_what_a_plane_brings() {
    let model = copper([1.2, 1.2], &[], false);
    let (found, _, _) = judged(&board(model, &[]), BoardModel::default(), None);
    let open = of_kind(&found, "no-plane-under-loop").unwrap();
    assert!(open.fixes[0].estimate);
    let ratio = open.fixes[0].value.unwrap() / open.value.unwrap();
    assert!((0.1..0.7).contains(&ratio), "{ratio}");
}

#[test]
fn the_return_net_is_the_trees_or_an_error() {
    let on = board(copper([1.2, 1.2], &[], true), &[]);
    let net = |pins: &[&str]| {
        let pins: Vec<String> = pins.iter().map(|p| (*p).to_owned()).collect();
        on.return_net("u1", &pins).map_err(|f| f.code)
    };
    assert_eq!(net(&["main:U1.3"]), Ok("GND".to_owned()));
    assert_eq!(net(&[]), Err("no-return"));
    assert_eq!(net(&["main:U1.3", "main:U1.1"]), Err("no-return"));
    assert_eq!(net(&["main:U1.9"]), Err("no-return"));
}

#[test]
fn an_unclear_converter_does_not_stop_the_others() {
    let one = |id: &str| match id {
        "u1" => Ok(ask()),
        _ => Err(Failure::new("no-return", format!("{id}: no return pins"))),
    };
    let run = |named: &[&str]| {
        let named: Vec<String> = named.iter().map(|n| (*n).to_owned()).collect();
        let mut findings = Vec::new();
        let asked = asks(&named, one, &mut findings).map(|a| a.len());
        (asked.map_err(|f| f.message), findings)
    };
    let (asked, findings) = run(&["u2", "u1"]);
    assert_eq!(asked, Ok(1));
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].loop_id.as_deref(), Some("u2"));
    assert_eq!(run(&["u2", "u3"]).0, Err("u2: no return pins".to_owned()));
}

#[test]
fn frequencies_follow_the_switching_frequency() {
    let with = |hz: Option<f64>, extra: &str| {
        let ask = Ask {
            switching_hz: hz,
            ..ask()
        };
        frequencies(&analysis(extra), &ask).map_err(|f| f.code)
    };
    assert_eq!(with(Some(5e5), ""), Ok((vec![0.0, 5e5, 5e6, 5e7], 1)));
    assert_eq!(with(None, ""), Ok((vec![0.0, 1e5, 1e6, 1e7], 1)));
    let list = r#", "frequencies": {"kind": "list", "values_hz": [1e7, 0, 1e6]}"#;
    assert_eq!(with(Some(2e6), list), Ok((vec![0.0, 1e6, 1e7], 1)));
    let zero = r#", "frequencies": {"kind": "list", "values_hz": [0]}"#;
    assert_eq!(with(None, zero), Err("bad-frequencies"));
}
