//! Two closed-form checks, against the committed oracle fixtures
//! (`fixtures/oracles/thermal`, written by `tests/pi_oracles/thermal_cases.py`).
//! The expected values come from the fixtures; these tests only build the
//! geometry the fixtures describe and read the mesh's coverage through the
//! coverage rules.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_model::poly::Region;
use board_thermal::board::ThermalBoard;
use board_thermal::mesh::{Neighbours, ThermalMesh};
use board_thermal::rules;
use board_thermal::stack::RowKind;
use dc_grid::cutcell::Side;
use dc_grid::grid;
use dc_grid::refine::Refinement;
use support::{Fixture, close, rect, region_of, row};

/// Relative tolerance.
const TOLERANCE: f64 = 1e-9;

fn kind_of(name: &str) -> RowKind {
    match name {
        "conductor" => RowKind::Conductor,
        "dielectric" => RowKind::Dielectric,
        "solder_mask" => RowKind::SolderMask,
        other => panic!("unknown row kind {other}"),
    }
}

/// The copper of a conductor row whose middle cell (of a 3 x 3 board of
/// `cell`-sized cells) is a fraction `f` copper: full plane for 1, nothing
/// for 0, otherwise a stripe of width `f * cell` through the middle column.
fn column_copper(f: f64, cell: f64) -> Region {
    if f >= 1.0 {
        region_of(&[rect(0.0, 0.0, 3.0 * cell, 3.0 * cell)])
    } else if f <= 0.0 {
        Vec::new()
    } else {
        let x0 = cell * (1.5 - f / 2.0);
        region_of(&[rect(x0, 0.0, x0 + f * cell, 3.0 * cell)])
    }
}

#[test]
fn column_series_resistance_is_sum_t_over_k() {
    let fx = Fixture::read("layered-column");
    let cell_m = fx.number("cell");
    let cell = (cell_m * 1e9).round();
    let kinds = fx.strings("row_kind");
    let thickness = fx.list("row_thickness");
    let fraction = fx.list("row_copper_fraction");
    let k_row = fx.list("row_k");
    let (k_cu, k_resin) = (fx.number("k_copper"), fx.number("k_resin"));
    let mut board = ThermalBoard {
        outline: region_of(&[rect(0.0, 0.0, 3.0 * cell, 3.0 * cell)]),
        ..ThermalBoard::default()
    };
    for (i, kind) in kinds.iter().enumerate() {
        board.rows.push(row(
            &format!("row.{i}"),
            kind_of(kind),
            thickness[i].expect("t"),
        ));
        board
            .copper
            .push(fraction[i].map_or_else(Vec::new, |f| column_copper(f, cell)));
    }
    let lattice = grid::descriptor(0.0, 0.0, 3.0 * cell_m, 3.0 * cell_m, cell_m);
    let mesh = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
    let middle = Neighbours::new(&mesh).find((0, 1, 1)).expect("middle cell");
    let area = mesh.cells[middle].area_m2;
    assert!(close(area, fx.column("area_m2"), 1e-15));
    // k_z per row from the mesh's own coverage of the middle cell.
    let rows: Vec<(f64, f64)> = (0..board.rows.len())
        .map(|i| {
            let k = match board.rows[i].kind {
                RowKind::Conductor => {
                    let f = mesh.area_fraction(i, middle);
                    assert!(
                        (f - fraction[i].expect("f")).abs() < 1e-12,
                        "row {i}: f = {f}"
                    );
                    rules::conductor_kz(f, k_cu, k_resin)
                }
                _ => k_row[i].expect("k"),
            };
            (board.rows[i].thickness_m, k)
        })
        .collect();
    let (top, bottom) = (rows[0], rows[rows.len() - 1]);
    let mut resistance = 1.0 / rules::half_row_conductance(area, top.0, top.1)
        + 1.0 / rules::half_row_conductance(area, bottom.0, bottom.1);
    for pair in rows.windows(2) {
        resistance += 1.0 / rules::vertical_conductance(area, pair[0], pair[1]);
    }
    let expected = fx.column("resistance_k_per_w");
    println!(
        "column {resistance:.12e} K/W, oracle {expected:.12e} K/W, relative error {:.2e}",
        (resistance - expected).abs() / expected
    );
    assert!(
        close(resistance, expected, TOLERANCE),
        "column {resistance} K/W, oracle {expected} K/W"
    );
}

/// Resistance of a chain of cells from the outer side `first` of `cells[0]`
/// to the far side of the last, through the in-plane face rule; `along`
/// is the cell size along the chain and `width` across it.
fn chain_resistance(
    mesh: &ThermalMesh,
    cells: &[usize],
    (forward, t, along, width): (Side, f64, f64, f64),
    (k_cu, k_diel): (f64, f64),
) -> f64 {
    let k = |cell: usize, side: Side| {
        rules::face_conductivity(mesh.face_coverage(0, cell, side), k_cu, k_diel)
    };
    let back = forward.opposite();
    let half = along / 2.0;
    let mut r = half / (t * width * k(cells[0], back));
    for pair in cells.windows(2) {
        let g = rules::in_plane_conductance(
            t,
            width,
            (half, k(pair[0], forward)),
            (half, k(pair[1], back)),
        );
        r += 1.0 / g;
    }
    r + half / (t * width * k(cells[cells.len() - 1], forward))
}

#[test]
fn parallel_traces_conduct_by_face_coverage() {
    let fx = Fixture::read("parallel-traces");
    let cell_m = fx.number("cell");
    let cell = (cell_m * 1e9).round();
    let dims = fx.list("grid");
    let (nx, ny) = (dims[0].expect("nx") as i64, dims[1].expect("ny") as i64);
    let offsets = fx.list("trace_offset");
    let widths = fx.list("trace_width");
    let t = fx.number("thickness");
    let k = (fx.number("k_copper"), fx.number("k_dielectric"));
    let length = nx as f64 * cell;
    let mut traces = Vec::new();
    for j in 0..ny {
        for (offset, width) in offsets.iter().zip(&widths) {
            let y0 = j as f64 * cell + (offset.expect("o") * 1e9).round();
            traces.push(rect(
                0.0,
                y0,
                length,
                y0 + (width.expect("w") * 1e9).round(),
            ));
        }
    }
    let board = support::one_layer(
        region_of(&[rect(0.0, 0.0, length, ny as f64 * cell)]),
        region_of(&traces),
    );
    let lattice = grid::descriptor(0.0, 0.0, nx as f64 * cell_m, ny as f64 * cell_m, cell_m);
    let mesh = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
    let near = Neighbours::new(&mesh);
    let at = |ix: i64, iy: i64| near.find((0, ix, iy)).expect("cell");
    let coverage = fx.column("coverage");
    for i in 0..mesh.cells.len() {
        assert!(close(mesh.face_coverage(0, i, Side::Left), coverage, 1e-12));
        assert!(close(
            mesh.face_coverage(0, i, Side::Right),
            coverage,
            1e-12
        ));
        assert_eq!(mesh.face_coverage(0, i, Side::Low), 0.0);
        assert_eq!(mesh.face_coverage(0, i, Side::High), 0.0);
    }
    for iy in 0..ny {
        let row: Vec<usize> = (0..nx).map(|ix| at(ix, iy)).collect();
        let r = chain_resistance(&mesh, &row, (Side::Right, t, cell_m, cell_m), k);
        let k_eff = nx as f64 * cell_m / (r * t * cell_m);
        let expected = fx.column("k_along_w_per_mk");
        println!(
            "along row {iy}: {k_eff:.12e} W/mK, oracle {expected:.12e}, relative error {:.2e}",
            (k_eff - expected).abs() / expected
        );
        assert!(
            close(k_eff, expected, TOLERANCE),
            "along: {k_eff} vs {expected}"
        );
    }
    for ix in 0..nx {
        let column: Vec<usize> = (0..ny).map(|iy| at(ix, iy)).collect();
        let r = chain_resistance(&mesh, &column, (Side::High, t, cell_m, cell_m), k);
        let k_eff = ny as f64 * cell_m / (r * t * cell_m);
        let expected = fx.column("k_across_w_per_mk");
        println!(
            "across column {ix}: {k_eff:.12e} W/mK, oracle {expected:.12e}, relative error {:.2e}",
            (k_eff - expected).abs() / expected
        );
        assert!(
            close(k_eff, expected, TOLERANCE),
            "across: {k_eff} vs {expected}"
        );
    }
}
