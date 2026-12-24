//! An independent check of the thermal engine: the board as uniform voxels.
//!
//! It shares the engine's board (outlines, copper polygons, holes) and
//! nothing of its method: no quadtree, no copper share of a cell or a face,
//! no lumped barrels. A voxel is what its centre is in, copper or laminate; a
//! hole's plating is conducting voxels round the drill through every row, and
//! so also touches the laminate; the seven-point system is solved by
//! conjugate gradients. It converges to the same boundary value problem as
//! the pitch and the rows go to zero, slowly, and is only for checking.

#![allow(dead_code, reason = "each test crate uses a different subset")]

use board_model::NM_PER_M;
use board_model::poly::{self, Rect, Region};
use board_thermal::board::{ThermalBarrel, ThermalBoard};
use board_thermal::materials::SliceMaterials;
use board_thermal::model::{Inputs, Model};
use board_thermal::mounts::{self, Spot};
use board_thermal::network::Face;
use board_thermal::parts::{Heat, Part};
use board_thermal::stack::RowKind;
use board_thermal::{components, environment, materials, model, parts, settings, steady};
use sim_contracts::SimSetup;

/// The grid's first voxel starts these shares of a pitch off the board's
/// corner, one solve each. A 0.2 mm gap is two or three voxels wide as the grid
/// happens to fall, which moves a peak by several per cent; over the
/// positions that averages out. None is zero: boards are drawn on round
/// numbers, and copper edges exactly through voxel centres leave it to rounding
/// whether a trace is one voxel wide or three, or broken.
const SHIFTS: [[f64; 2]; 4] = [[0.07, 0.32], [0.32, 0.82], [0.57, 0.07], [0.82, 0.57]];
/// A warm-up's first step, as a share of the first time asked for, and each
/// next one as a share of the time passed.
const FIRST_STEP: f64 = 0.05;
const STEP_GROWTH: f64 = 0.4;
/// Side of a block of the coarse correction, m.
const BLOCK_M: f64 = 2e-3;

pub struct Case<'a> {
    /// The board with its rows as the voxels should have them.
    pub board: &'a ThermalBoard,
    pub pitch_m: f64,
    /// Conductivity of copper and of everything else, W/(m K).
    pub copper_k: f64,
    pub base_k: &'a dyn Fn(usize) -> f64,
    /// Heat capacity of copper and of everything else, J/(m^3 K).
    pub copper_rho_c: f64,
    pub base_rho_c: &'a dyn Fn(usize) -> f64,
    pub plating_m: f64,
    /// Coefficient of both faces, W/(m^2 K).
    pub h: f64,
    /// Power, W, spread over the copper of `region` (nm) on `row`.
    pub heat: &'a [(usize, Region, f64)],
    /// What is held at ambient, each with its contact resistance, K/W.
    pub held: &'a [(Vec<Spot>, f64)],
}

struct Grid {
    nx: usize,
    ny: usize,
    nz: usize,
    p: f64,
    origin: [f64; 2],
}

impl Grid {
    fn at(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iy * self.nx + ix) * self.nz + iz
    }
    fn centre(&self, i: usize, axis: usize) -> f64 {
        self.origin[axis] + (i as f64 + 0.5) * self.p
    }
}

/// Which columns' centres `region` holds, by even-odd scan lines.
fn inside(g: &Grid, region: &Region) -> Vec<bool> {
    let mut out = vec![false; g.nx * g.ny];
    let edges: Vec<[[f64; 2]; 2]> = region
        .iter()
        .flatten()
        .flat_map(|ring| (0..ring.len()).map(move |i| [ring[i], ring[(i + 1) % ring.len()]]))
        .map(|e| e.map(|p| [p[0] / NM_PER_M, p[1] / NM_PER_M]))
        .collect();
    let mut on_line: Vec<Vec<f64>> = vec![Vec::new(); g.ny];
    for [a, b] in edges {
        let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
        let first = ((lo - g.origin[1]) / g.p - 0.5).ceil().max(0.0) as usize;
        for (iy, line) in on_line.iter_mut().enumerate().skip(first) {
            let y = g.centre(iy, 1);
            if y >= hi {
                break;
            }
            line.push(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
        }
    }
    for (iy, line) in on_line.iter_mut().enumerate() {
        line.sort_by(f64::total_cmp);
        for pair in line.as_chunks::<2>().0 {
            let first = ((pair[0] - g.origin[0]) / g.p - 0.5).ceil().max(0.0) as usize;
            for ix in first..g.nx {
                if g.centre(ix, 0) >= pair[1] {
                    break;
                }
                out[iy * g.nx + ix] = true;
            }
        }
    }
    out
}

/// The seven-point system: conductances to the next voxel in x, y and z, and
/// the diagonal.
struct System {
    g: Grid,
    gx: Vec<f64>,
    gy: Vec<f64>,
    gz: Vec<f64>,
    diagonal: Vec<f64>,
    /// Elimination of each column's tridiagonal block.
    pivot: Vec<f64>,
}

fn series(la: f64, ka: f64, lb: f64, kb: f64) -> f64 {
    if ka > 0.0 && kb > 0.0 {
        1.0 / (la / ka + lb / kb)
    } else {
        0.0
    }
}

/// Conductivity in the plane and through it; zero off the board.
fn conductivity(case: &Case<'_>, g: &Grid) -> (Vec<f64>, Vec<f64>) {
    let on = inside(g, &case.board.outline);
    let mut k = vec![0.0; on.len() * g.nz];
    for iz in 0..g.nz {
        let copper = inside(g, &case.board.copper[iz]);
        for (column, on) in on.iter().enumerate() {
            if *on {
                let metal = case.board.rows[iz].kind == RowKind::Conductor && copper[column];
                k[column * g.nz + iz] = if metal {
                    case.copper_k
                } else {
                    (case.base_k)(iz)
                };
            }
        }
    }
    let mut through = k.clone();
    for barrel in &case.board.barrels {
        plate(case, g, barrel, &mut through);
    }
    (k, through)
}

/// Adds a hole's plating to the voxels round its drill, its exact section
/// shared among them.
fn plate(case: &Case<'_>, g: &Grid, b: &ThermalBarrel, through: &mut [f64]) {
    let t = b.plating_m.unwrap_or(case.plating_m);
    let outer = b.radius_m + t.max(g.p);
    let mut ring = Vec::new();
    let index = |v: f64, axis: usize| ((v - g.origin[axis]) / g.p).max(0.0) as usize;
    let [x, y] = b.center_m;
    for iy in index(y - outer, 1)..=index(y + outer, 1).min(g.ny - 1) {
        for ix in index(x - outer, 0)..=index(x + outer, 0).min(g.nx - 1) {
            let r = (g.centre(ix, 0) - x).hypot(g.centre(iy, 1) - y);
            // A wide drill is cut out of the board: nothing of its own there.
            let solid = through[g.at(ix, iy, b.rows[0].0)] > 0.0;
            if solid && r >= b.radius_m && r < outer {
                ring.push((ix, iy));
            }
        }
    }
    let section = std::f64::consts::PI * ((b.radius_m + t).powi(2) - b.radius_m.powi(2));
    let added = case.copper_k * section / (ring.len() as f64 * g.p * g.p);
    let (first, last) = (b.rows[0].0, b.rows[b.rows.len() - 1].0);
    for (ix, iy) in ring {
        for iz in first..=last {
            through[g.at(ix, iy, iz)] += added;
        }
    }
}

/// The pivots of each column's own elimination, for the preconditioner.
fn pivots(g: &Grid, gz: &[f64], diagonal: &mut [f64]) -> Vec<f64> {
    // Off the board: a voxel of its own.
    diagonal.iter_mut().for_each(|d| {
        if *d <= 0.0 {
            *d = 1.0;
        }
    });
    let mut pivot = diagonal.to_vec();
    for i in 0..pivot.len() {
        if i % g.nz > 0 {
            pivot[i] -= gz[i - 1] * gz[i - 1] / pivot[i - 1];
        }
    }
    pivot
}

/// What is beyond each outer voxel, and each one something presses on: the
/// voxel and the conductance outside it, W/K.
fn beyond(case: &Case<'_>, g: &Grid) -> Vec<(usize, f64)> {
    let mut covered = [vec![false; g.nx * g.ny], vec![false; g.nx * g.ny]];
    let mut out = Vec::new();
    for (spots, resistance) in case.held {
        let first = out.len();
        for spot in spots {
            let on = inside(g, &spot.region);
            for (column, _) in on.iter().enumerate().filter(|c| *c.1) {
                covered[usize::from(spot.face == Face::Bottom)][column] = true;
                out.push((column * g.nz + spot.row, 0.0));
            }
        }
        let each = 1.0 / (resistance * (out.len() - first) as f64);
        out[first..].iter_mut().for_each(|t| t.1 = each);
    }
    let air = case.h * g.p * g.p;
    for (covered, row) in covered.iter().zip([0, g.nz - 1]) {
        let open = covered.iter().enumerate().filter(|c| !c.1);
        out.extend(open.map(|(column, _)| (column * g.nz + row, air)));
    }
    out
}

fn assemble(case: &Case<'_>, g: Grid) -> System {
    let (k, through) = conductivity(case, &g);
    let dz: Vec<f64> = case.board.rows.iter().map(|r| r.thickness_m).collect();
    let n = k.len();
    let (mut gx, mut gy, mut gz) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut diagonal = vec![0.0; n];
    let area = g.p * g.p;
    for iy in 0..g.ny {
        for ix in 0..g.nx {
            for iz in 0..g.nz {
                let i = g.at(ix, iy, iz);
                let mut join = |to: usize, slot: &mut f64, c: f64| {
                    *slot = c;
                    diagonal[i] += c;
                    diagonal[to] += c;
                };
                if ix + 1 < g.nx {
                    let j = g.at(ix + 1, iy, iz);
                    let c = g.p * dz[iz] * series(0.5 * g.p, k[i], 0.5 * g.p, k[j]);
                    join(j, &mut gx[i], c);
                }
                if iy + 1 < g.ny {
                    let j = g.at(ix, iy + 1, iz);
                    let c = g.p * dz[iz] * series(0.5 * g.p, k[i], 0.5 * g.p, k[j]);
                    join(j, &mut gy[i], c);
                }
                if iz + 1 < g.nz {
                    let c =
                        area * series(0.5 * dz[iz], through[i], 0.5 * dz[iz + 1], through[i + 1]);
                    join(i + 1, &mut gz[i], c);
                }
            }
        }
    }
    for (i, c) in beyond(case, &g) {
        diagonal[i] += series(0.5 * dz[i % g.nz], through[i] * area, 1.0, c);
    }
    let pivot = pivots(&g, &gz, &mut diagonal);
    System {
        g,
        gx,
        gy,
        gz,
        diagonal,
        pivot,
    }
}

/// Runs `f(first row of columns, chunk)` over `out` on every core.
fn each_line(out: &mut [f64], line: usize, f: &(dyn Fn(usize, &mut [f64]) + Sync)) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let lines = (out.len() / line).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (k, chunk) in out.chunks_mut(lines * line).enumerate() {
            scope.spawn(move || f(k * lines * line, chunk));
        }
    });
}

impl System {
    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        let (nz, line) = (self.g.nz, self.g.nx * self.g.nz);
        each_line(out, line, &|first, chunk| {
            for (o, v) in chunk.iter_mut().enumerate() {
                let i = first + o;
                let mut sum = self.diagonal[i] * x[i];
                for (step, c) in [(nz, &self.gx), (line, &self.gy), (1, &self.gz)] {
                    if c[i] > 0.0 {
                        sum -= c[i] * x[i + step];
                    }
                    if i >= step && c[i - step] > 0.0 {
                        sum -= c[i - step] * x[i - step];
                    }
                }
                *v = sum;
            }
        });
    }

    /// Each column solved by itself.
    fn columns(&self, r: &[f64], out: &mut [f64]) {
        let (nz, line) = (self.g.nz, self.g.nx * self.g.nz);
        each_line(out, line, &|first, chunk| {
            for (c, z) in chunk.chunks_mut(nz).enumerate() {
                let i = first + c * nz;
                z[0] = r[i];
                for k in 1..nz {
                    z[k] = r[i + k] + self.gz[i + k - 1] / self.pivot[i + k - 1] * z[k - 1];
                }
                z[nz - 1] /= self.pivot[i + nz - 1];
                for k in (0..nz - 1).rev() {
                    z[k] = (z[k] + self.gz[i + k] * z[k + 1]) / self.pivot[i + k];
                }
            }
        });
    }
}

/// Whole blocks of columns moved together: what conjugate gradients alone
/// would take thousands of steps to settle.
struct Coarse {
    block: Vec<usize>,
    /// Dense Cholesky factor, row by row.
    lower: Vec<Vec<f64>>,
}

impl Coarse {
    fn new(s: &System) -> Self {
        let g = &s.g;
        let per = (BLOCK_M / g.p).round().max(1.0) as usize;
        let bx = g.nx.div_ceil(per);
        let block: Vec<usize> = (0..g.nx * g.ny)
            .map(|c| (c / g.nx / per) * bx + c % g.nx / per)
            .collect();
        let n = bx * g.ny.div_ceil(per);
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..s.diagonal.len() {
            let b = block[i / g.nz];
            a[b][b] += s.diagonal[i];
            for (step, c) in [(g.nz, &s.gx), (g.nx * g.nz, &s.gy), (1, &s.gz)] {
                if c[i] > 0.0 {
                    let d = block[(i + step) / g.nz];
                    a[b][d] -= c[i];
                    a[d][b] -= c[i];
                }
            }
        }
        for i in 0..n {
            for j in 0..=i {
                let sum: f64 = (0..j).map(|k| a[i][k] * a[j][k]).sum();
                a[i][j] = if i == j {
                    (a[i][i] - sum).sqrt()
                } else {
                    (a[i][j] - sum) / a[j][j]
                };
            }
        }
        Self { block, lower: a }
    }

    fn add(&self, r: &[f64], nz: usize, out: &mut [f64]) {
        let l = &self.lower;
        let mut v = vec![0.0; l.len()];
        r.iter()
            .enumerate()
            .for_each(|(i, r)| v[self.block[i / nz]] += r);
        for i in 0..v.len() {
            let sum: f64 = (0..i).map(|k| l[i][k] * v[k]).sum();
            v[i] = (v[i] - sum) / l[i][i];
        }
        for i in (0..v.len()).rev() {
            let sum: f64 = (i + 1..v.len()).map(|k| l[k][i] * v[k]).sum();
            v[i] = (v[i] - sum) / l[i][i];
        }
        out.iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o += v[self.block[i / nz]]);
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn solve(s: &System, heat: &[f64]) -> Vec<f64> {
    let coarse = Coarse::new(s);
    let precondition = |r: &[f64], z: &mut Vec<f64>| {
        s.columns(r, z);
        coarse.add(r, s.g.nz, z);
    };
    let mut x = vec![0.0; heat.len()];
    let mut r = heat.to_vec();
    let mut z = vec![0.0; heat.len()];
    precondition(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let start = rz;
    let mut ap = vec![0.0; heat.len()];
    for step in 0.. {
        assert!(step < 20_000, "conjugate gradients did not settle");
        s.multiply(&p, &mut ap);
        let a = rz / dot(&p, &ap);
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += a * p);
        r.iter_mut().zip(&ap).for_each(|(r, k)| *r -= a * k);
        precondition(&r, &mut z);
        let next = dot(&r, &z);
        if next < 1e-16 * start {
            break;
        }
        p.iter_mut()
            .zip(&z)
            .for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    x
}

/// The voxels of `case` with the heat into each, W.
fn problem(case: &Case<'_>, shift: [f64; 2]) -> (System, Vec<f64>) {
    let b = poly::region_bounds(&case.board.outline).expect("outline");
    let p = case.pitch_m;
    let cells = |a: f64, b: f64, shift: f64| ((b - a) / NM_PER_M / p + shift).ceil() as usize;
    let g = Grid {
        nx: cells(b.min_x, b.max_x, shift[0]),
        ny: cells(b.min_y, b.max_y, shift[1]),
        nz: case.board.rows.len(),
        p,
        origin: [
            b.min_x / NM_PER_M - shift[0] * p,
            b.min_y / NM_PER_M - shift[1] * p,
        ],
    };
    let mut heat = vec![0.0; g.nx * g.ny * g.nz];
    for (row, region, watts) in case.heat {
        let metal = poly::intersect(region, &case.board.copper[*row]).expect("pads");
        let on = inside(&g, &metal);
        let count = on.iter().filter(|o| **o).count() as f64;
        for (column, _) in on.iter().enumerate().filter(|c| *c.1) {
            heat[column * g.nz + row] += watts / count;
        }
    }
    (assemble(case, g), heat)
}

/// The highest rise on each copper row (zero on others), K.
fn peaks(case: &Case<'_>, shift: [f64; 2]) -> Vec<f64> {
    let (s, heat) = problem(case, shift);
    highest(case, &s, &solve(&s, &heat))
}

/// The highest of `t` on each copper row (zero on others).
fn highest(case: &Case<'_>, s: &System, t: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; s.g.nz];
    for (i, t) in t.iter().enumerate() {
        let row = i % s.g.nz;
        if case.board.rows[row].kind == RowKind::Conductor {
            out[row] = out[row].max(*t);
        }
    }
    out
}

/// Each voxel's heat capacity, J/K.
fn masses(case: &Case<'_>, s: &System) -> Vec<f64> {
    let g = &s.g;
    let on = inside(g, &case.board.outline);
    let mut out = vec![0.0; s.diagonal.len()];
    for (iz, row) in case.board.rows.iter().enumerate() {
        let copper = inside(g, &case.board.copper[iz]);
        for column in (0..on.len()).filter(|&c| on[c]) {
            let metal = row.kind == RowKind::Conductor && copper[column];
            let rho_c = if metal {
                case.copper_rho_c
            } else {
                (case.base_rho_c)(iz)
            };
            out[column * g.nz + iz] = rho_c * g.p * g.p * row.thickness_m;
        }
    }
    out
}

/// The highest rise on copper at each of `times_s` after the heat goes on, K:
/// a second-order, strongly damped Runge-Kutta scheme of two stages whose
/// steps grow with the time passed.
fn warm_up(case: &Case<'_>, shift: [f64; 2], times_s: &[f64]) -> Vec<f64> {
    let gamma = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
    let (mut s, heat) = problem(case, shift);
    let mass = masses(case, &s);
    let still = s.diagonal.clone();
    let mut t = vec![0.0; heat.len()];
    let mut out = Vec::new();
    let mut now = 0.0;
    for &end in times_s {
        let from = now;
        while now < end - 1e-9 * end {
            let step = (STEP_GROWTH * now).max(FIRST_STEP * times_s[0]);
            // An even number of equal steps to the end, once it is near.
            let left = end - now;
            let step = left / (left / step).ceil();
            let weight: Vec<f64> = mass.iter().map(|m| m / (gamma * step)).collect();
            for (i, d) in s.diagonal.iter_mut().enumerate() {
                *d = still[i] + weight[i];
            }
            s.pivot = pivots(&s.g, &s.gz, &mut s.diagonal);
            // Each stage: (M / (g h) + K) T' = M / (g h) T + q.
            let stage = |from: &[f64]| -> Vec<f64> {
                let mut residual = vec![0.0; heat.len()];
                s.multiply(from, &mut residual);
                for (i, r) in residual.iter_mut().enumerate() {
                    *r = heat[i] + weight[i] * from[i] - *r;
                }
                let moved = solve(&s, &residual);
                from.iter().zip(moved).map(|(a, b)| a + b).collect()
            };
            let first = stage(&t);
            let slope = (1.0 - gamma) / gamma;
            let onward: Vec<f64> = t
                .iter()
                .zip(&first)
                .map(|(t, f)| t + slope * (f - t))
                .collect();
            t = stage(&onward);
            now += step;
        }
        assert!(now > from);
        out.push(highest(case, &s, &t).into_iter().fold(0.0, f64::max));
    }
    out
}

/// A piece of a setup's board that both solvers can be given: the parts'
/// heat alone (no copper loss), the materials as the engine resolves them.
pub struct Piece {
    board: ThermalBoard,
    materials: SliceMaterials,
    parts: Vec<Part>,
}

impl Piece {
    /// The board of `bundle`, cut to `window` (min x, min y, max x, max y, m)
    /// when given; its cut edges are adiabatic.
    pub fn new(bundle: &[u8], setup: &SimSetup, window: Option<[f64; 4]>) -> Self {
        let bundle = prism_bundle::EngineBundle::open(bundle).expect("bundle");
        let geometry = bundle.geometry().expect("geometry");
        let mut board = ThermalBoard::from_geometry(&geometry, 1e3).expect("board");
        let materials = materials::resolve(&mut board, setup, None).expect("materials");
        if let Some(window) = window {
            crop(&mut board, window);
        }
        let heat = Heat {
            setup,
            overrides: &[],
        };
        let tree = heat.at(None);
        let parts = heat.parts(&board, &tree, &mut Vec::new()).expect("parts");
        Self {
            board,
            materials,
            parts,
        }
    }

    /// The highest rise by the engine's own mesh and refinement, K, with its
    /// cells and passes; the laminate's outermost row and each next one's
    /// growth as given.
    pub fn engine(&self, setup: &SimSetup, (first_m, growth): (f64, f64)) -> (f64, usize, usize) {
        let given = setup.thermal_environment.as_ref().expect("environment");
        let settings = settings::resolve(None).expect("settings");
        let around = environment::resolve(given, &self.board, [None; 2], &mut Vec::new());
        let around = around.expect("environment");
        let board = self.board.split_graded(first_m, growth);
        let materials = self.materials.on(&board);
        let sources = parts::sources(&self.parts);
        let inputs = Inputs {
            board: &board,
            materials: &materials,
            sources: &sources,
            given,
        };
        let watts: Vec<f64> = self.parts.iter().filter_map(|p| p.power_w).collect();
        let mut solve = |model: &Model| {
            let net = &model.net.network;
            let heat_w = parts::node_heat(net.nodes, &model.placed, &watts);
            let steady =
                steady::solve_with(net, &around, &heat_w, (None, &mut None), &settings.steady)?;
            Ok((steady, heat_w))
        };
        let made = model::refine(&inputs, &settings, &around, &mut solve).expect("engine");
        assert!(made.converged);
        let top = made.model.hottest(&made.steady.temperature_c).1;
        let cells = made.model.mesh.cells.len();
        (top - given.ambient_c, cells, made.passes.len())
    }

    /// The highest rise by voxels of `pitch_m` in the plane and laminate rows
    /// of `row_m` at most, both faces at the coefficient `h` and the setup's
    /// mounts held at ambient, K: the mean over the grid positions, and half
    /// their spread.
    pub fn voxels(&self, setup: &SimSetup, h: f64, size: (f64, f64)) -> (f64, f64) {
        let tops = self.with_case(setup, h, size, &|case| {
            SHIFTS.map(|shift| peaks(case, shift).into_iter().fold(0.0, f64::max))
        });
        let low = tops.iter().copied().fold(f64::MAX, f64::min);
        let high = tops.iter().copied().fold(0.0, f64::max);
        (
            tops.iter().sum::<f64>() / tops.len() as f64,
            0.5 * (high - low),
        )
    }

    /// As [`Self::voxels`] at each of `times_s` after the heat goes on, at the
    /// first `positions` of the grid's.
    pub fn voxels_over_time(
        &self,
        (setup, h): (&SimSetup, f64),
        size: (f64, f64),
        (times_s, positions): (&[f64], usize),
    ) -> Vec<f64> {
        let runs = self.with_case(setup, h, size, &|case| {
            let shifts = SHIFTS.iter().take(positions);
            shifts
                .map(|&shift| warm_up(case, shift, times_s))
                .collect::<Vec<_>>()
        });
        let mean = |i: usize| runs.iter().map(|r| r[i]).sum::<f64>() / runs.len() as f64;
        (0..times_s.len()).map(mean).collect()
    }

    /// `run` on this piece as voxels.
    fn with_case<T>(
        &self,
        setup: &SimSetup,
        h: f64,
        (pitch_m, row_m): (f64, f64),
        run: &dyn Fn(&Case<'_>) -> T,
    ) -> T {
        let board = self.board.split_graded(row_m, 1.0);
        let materials = self.materials.on(&board);
        let heat: Vec<(usize, Region, f64)> = self
            .parts
            .iter()
            .filter_map(|part| {
                let pads = &board.pads[&part.refdes];
                let row = components::footprint(pads)?.0;
                let on = pads.iter().filter(|p| p.0 == row);
                Some((row, on.flat_map(|p| p.2.clone()).collect(), part.power_w?))
            })
            .collect();
        let mounts = setup.thermal_environment.as_ref();
        let mounts = mounts.and_then(|e| e.mounts.as_ref());
        let held: Vec<(Vec<Spot>, f64)> = mounts
            .into_iter()
            .flatten()
            .map(|m| {
                (
                    mounts::spots(m, &board).expect("spots"),
                    m.resistance_k_per_w,
                )
            })
            .collect();
        let case = Case {
            board: &board,
            pitch_m,
            copper_k: materials.copper_k,
            base_k: &|row| materials.base[row].k_z,
            copper_rho_c: materials.copper_rho_c,
            base_rho_c: &|row| materials.base[row].rho_c,
            plating_m: materials.plating_m,
            h,
            heat: &heat,
            held: &held,
        };
        run(&case)
    }
}

fn crop(board: &mut ThermalBoard, window: [f64; 4]) {
    let [min_x, min_y, max_x, max_y] = window.map(|v| v * NM_PER_M);
    let window = Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    };
    let cut = |region: &mut Region| *region = poly::clip_rect(region, &window).expect("clip");
    cut(&mut board.outline);
    board.copper.iter_mut().for_each(cut);
    board.nets.iter_mut().for_each(|n| cut(&mut n.2));
    board.barrels.retain(|b| {
        let [x, y] = b.center_m.map(|v| v * NM_PER_M);
        min_x < x && x < max_x && min_y < y && y < max_y
    });
    for pads in board.pads.values_mut() {
        pads.iter_mut().for_each(|p| cut(&mut p.2));
        pads.retain(|p| !p.2.is_empty());
    }
    board.pads.retain(|_, pads| !pads.is_empty());
}
