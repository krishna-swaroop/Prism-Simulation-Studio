//! From a part's pads to the planes: the series impedance the cavity model
//! leaves out.
//!
//! The first plane is thick against the skin depth where inductance matters,
//! so it divides the space. Above it are the pads, their tracks and the tops
//! of the barrels; the plane is a mirror. Below it is the cavity, which the
//! plane model already has with the clearance closed. The two meet at the
//! clearance hole of each crossing barrel.
//!
//! - Unknown above: currents on the faces of the copper and the barrels'
//!   walls, on a grid of the copper's own edges, each with its image.
//! - Unknown in the holes: the normal flux `b`. It makes the scalar
//!   potentials of the two sides meet, `(1/2π) ∫ [1/R + Σₙ 1/Rₙ] b + t b =
//!   Δψ` with the images `Rₙ` of the closed cavity below, `t` the plane's
//!   thickness and `Δψ` the jump the closed plane leaves. No net flux passes
//!   a hole, whose edges are conductors.
//! - The currents minimise the magnetic energy under current conservation,
//!   each crossing barrel's total given; the energy is the inductance matrix
//!   between the crossing barrels, which adds to that of their posts.
//!
//! The part drives a uniform sheet of current across the gap from each of its
//! pads to the nearest pad of the other net. Copper loss is the skin effect
//! of the same currents: on the copper above, on the plane's top, and on both
//! faces of the cavity what the flux through the holes changes. Pad
//! capacitance and the field of neighbouring parts are left out.

use crate::kernel::curve::{Curve, Pt, dist};
use crate::kernel::cut::par_map_items;
use crate::kernel::shape::Conductor;
use crate::material::{through_impedance, wall_impedance};
use crate::policy::{COPPER_SIGMA, MU0};
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use sim_numerics::Complex64;
use std::collections::BTreeMap;

/// A barrel under the part.
#[derive(Clone, Copy, Debug)]
pub struct Foot {
    pub centre: Pt,
    pub r: f64,
    /// Clearance radius in the first plane and radius of the barrel's land
    /// in it; `None`: the barrel lands on the plane.
    pub hole: Option<(f64, f64)>,
}

/// The copper of one side of the part.
#[derive(Debug)]
pub struct Terminal {
    pub copper: Conductor,
    /// Boxes of its pads, m.
    pub pads: Vec<[Pt; 2]>,
    pub feet: Vec<Foot>,
}

/// What lies between a part and the first plane, m.
#[derive(Debug)]
pub struct PadPath {
    /// The side whose barrels cross the first plane, then the other.
    pub sides: [Terminal; 2],
    /// From the pads' copper to the first plane.
    pub height: f64,
    /// The cavity under the first plane.
    pub cavity: f64,
    /// Copper thickness of the pads and of the first plane.
    pub thickness: [f64; 2],
}

/// The path's impedance between its crossing barrels, in the order of the
/// crossing side's feet.
#[derive(Clone, Debug)]
pub struct PathZ {
    pub n: usize,
    /// H, row-major.
    pub inductance: Vec<f64>,
    /// Squares of copper face by what the current there meets, as [`Loss`].
    pub squares: [Vec<f64>; 4],
    thickness: [f64; 2],
}

impl PathZ {
    /// `Z(ω)`, row-major.
    #[must_use]
    pub fn at(&self, w: f64) -> Vec<Complex64> {
        let own = wall_impedance(self.thickness[0], COPPER_SIGMA, w);
        let face = [
            own,
            wall_impedance(crate::policy::PLATING_M, COPPER_SIGMA, w),
            wall_impedance(self.thickness[1], COPPER_SIGMA, w),
            through_impedance(self.thickness[0], COPPER_SIGMA, w),
        ];
        (0..self.n * self.n)
            .map(|i| {
                Complex64::new(0.0, w * self.inductance[i])
                    + face
                        .iter()
                        .zip(&self.squares)
                        .map(|(z, s)| z * s[i])
                        .sum::<Complex64>()
            })
            .collect()
    }
}

/// What the current of a face meets: the copper above the plane, a barrel's
/// plating, the plane, and the current on its copper's other face.
enum Loss {
    Copper,
    Barrel,
    Plane,
    Other,
}

/// Grid steps across the smallest pad.
const ACROSS: f64 = 8.0;
/// Most strips of current; past it the grid is coarser.
const MOST: usize = 5000;
/// A round barrel as a square of the same inductance: side over diameter.
const SQUARE: f64 = 0.8472;
const GAUSS: [f64; 2] = [0.211_324_865_405_187_1, 0.788_675_134_594_812_9];
const MM: f64 = 1e3;

/// A flat rectangle of uniform current, mm.
#[derive(Clone, Copy, Debug)]
struct Strip {
    /// Axis of the current and of the normal.
    along: usize,
    normal: usize,
    /// Position on the normal axis.
    at: f64,
    /// Corners on the two other axes, in order.
    lo: [f64; 2],
    hi: [f64; 2],
    /// Along an edge of the copper, where current crowds.
    rim: bool,
}

impl Strip {
    fn axes(&self) -> [usize; 2] {
        match self.normal {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        }
    }

    fn width(&self) -> f64 {
        let k = usize::from(self.axes()[0] == self.along);
        self.hi[k] - self.lo[k]
    }

    fn length(&self) -> f64 {
        self.area() / self.width()
    }

    fn area(&self) -> f64 {
        (self.hi[0] - self.lo[0]) * (self.hi[1] - self.lo[1])
    }

    /// Its loss over that of its mean current, in foil `t` thick. Round the
    /// edge of a plate the current is `A / √(w² − 1)` with `dz/dw = (2t/π)
    /// √(w² − 1)`: on a face from `w = 1` on, over half the wall from 0 to 1.
    fn uneven(&self, t: f64) -> f64 {
        use std::f64::consts::PI;
        if !self.rim {
            return 1.0;
        }
        if self.normal != 2 {
            return PI * PI / 8.0;
        }
        let root = |w: f64| (w * w - 1.0).sqrt();
        let wide = |w: f64| w * root(w) - w.acosh();
        // as wide as the strip
        let (mut lo, mut hi) = (1.0, 2.0);
        let all = PI * self.width() / t;
        while wide(hi) < all {
            hi *= 2.0;
        }
        for _ in 0..60 {
            let w = 0.5 * (lo + hi);
            if wide(w) < all { lo = w } else { hi = w }
        }
        let w = 0.5 * (lo + hi);
        w.acosh() * wide(w) / (2.0 * (w - 1.0) * (w - 1.0))
    }

    /// The Gauss points of its face.
    fn points(&self) -> [[f64; 3]; 4] {
        let [a, b] = self.axes();
        std::array::from_fn(|k| {
            let mut p = [0.0; 3];
            p[self.normal] = self.at;
            p[a] = self.lo[0] + GAUSS[k % 2] * (self.hi[0] - self.lo[0]);
            p[b] = self.lo[1] + GAUSS[k / 2] * (self.hi[1] - self.lo[1]);
            p
        })
    }

    /// `Σ ± f(u, v)` over the corners seen from `p`, and the normal offset.
    fn corners(&self, p: [f64; 3], f: impl Fn(f64, f64, f64) -> f64) -> f64 {
        let [a, b] = self.axes();
        let z = p[self.normal] - self.at;
        let (u, v) = (
            [self.lo[0] - p[a], self.hi[0] - p[a]],
            [self.lo[1] - p[b], self.hi[1] - p[b]],
        );
        f(u[1], v[1], z) - f(u[0], v[1], z) - f(u[1], v[0], z) + f(u[0], v[0], z)
    }

    /// `∫ 1/R` over the face at `p`.
    fn potential(&self, p: [f64; 3]) -> f64 {
        self.corners(p, |u, v, z| {
            let r = (u * u + v * v + z * z).sqrt();
            let atan = if z == 0.0 {
                0.0
            } else {
                z * (u * v / (z * r)).atan()
            };
            u * (v + r).max(TINY).ln() + v * (u + r).max(TINY).ln() - atan
        })
    }

    /// `∇ ∫ 1/R` over the face at `p`.
    fn gradient(&self, p: [f64; 3]) -> [f64; 3] {
        let [a, b] = self.axes();
        let r = |u: f64, v: f64, z: f64| (u * u + v * v + z * z).sqrt();
        let mut g = [0.0; 3];
        g[a] = -self.corners(p, |u, v, z| (v + r(u, v, z)).max(TINY).ln());
        g[b] = -self.corners(p, |u, v, z| (u + r(u, v, z)).max(TINY).ln());
        g[self.normal] = -self.corners(p, |u, v, z| {
            if z == 0.0 {
                0.0
            } else {
                (u * v / (z * r(u, v, z))).atan()
            }
        });
        g
    }

    /// The field `H` at `p` of unit current through the strip, 1/mm.
    fn field(&self, p: [f64; 3]) -> [f64; 3] {
        let g = self.gradient(p);
        // grad(1/R) × K / 4π
        let (i, j) = ((self.along + 1) % 3, (self.along + 2) % 3);
        let c = 1.0 / (4.0 * std::f64::consts::PI * self.width());
        let mut h = [0.0; 3];
        h[i] = g[j] * c;
        h[j] = -g[i] * c;
        h
    }
}

const TINY: f64 = 1e-30;

/// Nodes and strips of the copper above the plane.
#[derive(Default)]
struct Net {
    nodes: BTreeMap<(u8, usize, usize), usize>,
    count: usize,
    /// From node (`None`: the plane) to node, its normal, what it is on.
    strips: BTreeMap<(Option<usize>, usize, usize, u8), Strip>,
}

/// Faces of the grid copper.
const TOP: u8 = 0;
const BOTTOM: u8 = 1;
/// What a strip lies on, for its loss.
const ON_PAD: u8 = 0;
const ON_BARREL: u8 = 1;

impl Net {
    fn node(&mut self, k: (u8, usize, usize)) -> usize {
        *self.nodes.entry(k).or_insert_with(|| {
            self.count += 1;
            self.count - 1
        })
    }

    /// Adds a strip, or widens the one already between the two nodes there.
    fn add(&mut self, (from, to): (Option<usize>, usize), on: u8, s: Strip) {
        // two faces can meet at one edge: their normals keep them apart
        self.strips
            .entry((from, to, s.normal, on))
            .and_modify(|e| {
                for k in 0..2 {
                    e.lo[k] = e.lo[k].min(s.lo[k]);
                    e.hi[k] = e.hi[k].max(s.hi[k]);
                }
            })
            .or_insert(s);
    }
}

struct Grid {
    x: [Vec<f64>; 2],
}

impl Grid {
    /// Lines at every mark, evenly `step` apart between them.
    fn new(marks: [Vec<f64>; 2], step: f64) -> Self {
        Self {
            x: marks.map(|mut m| {
                m.sort_by(f64::total_cmp);
                let mut kept: Vec<f64> = Vec::new();
                for v in m {
                    if kept.last().is_none_or(|l| v - l > 0.3 * step) {
                        kept.push(v);
                    }
                }
                let mut out = vec![kept[0]];
                for w in kept.windows(2) {
                    let n = ((w[1] - w[0]) / step).round().max(1.0);
                    out.extend((1..=n as usize).map(|k| w[0] + (w[1] - w[0]) * k as f64 / n));
                }
                out
            }),
        }
    }

    fn mid(&self, axis: usize, i: usize) -> f64 {
        0.5 * (self.x[axis][i] + self.x[axis][i + 1])
    }

    fn cells(&self) -> [usize; 2] {
        [self.x[0].len() - 1, self.x[1].len() - 1]
    }

    /// Cells whose middle satisfies `f`, column by column.
    fn mask(&self, f: impl Fn(Pt) -> bool) -> Vec<bool> {
        let [nx, ny] = self.cells();
        (0..nx * ny)
            .map(|k| f([self.mid(0, k / ny), self.mid(1, k % ny)]))
            .collect()
    }

    /// Half strips along the four sides of every cell of `mask`.
    /// `whole` is all of the copper, the barrels' too.
    fn sheet(&self, net: &mut Net, face: u8, (mask, whole): (&[bool], &[bool]), z: f64) {
        let [nx, ny] = self.cells();
        let bare = |c: [usize; 2], across: usize, side: usize| {
            let mut o = c.map(|x| x as isize);
            o[across] += if side == 0 { -1 } else { 1 };
            let inside = o[0] >= 0 && o[1] >= 0 && o[0] < nx as isize && o[1] < ny as isize;
            !(inside && whole[o[0] as usize * ny + o[1] as usize])
        };
        for k in (0..mask.len()).filter(|&k| mask[k]) {
            let c = [k / ny, k % ny];
            for along in 0..2 {
                let across = 1 - along;
                for side in 0..2 {
                    let mut p = c;
                    p[across] += side;
                    let mut q = p;
                    q[along] += 1;
                    let (a, b) = (net.node((face, p[0], p[1])), net.node((face, q[0], q[1])));
                    let edge = self.x[across][p[across]];
                    let mid = self.mid(across, c[across]);
                    let mut lo = [0.0; 2];
                    let mut hi = [0.0; 2];
                    lo[along] = self.x[along][c[along]];
                    hi[along] = self.x[along][c[along] + 1];
                    lo[across] = edge.min(mid);
                    hi[across] = edge.max(mid);
                    let s = Strip {
                        along,
                        normal: 2,
                        at: z,
                        lo,
                        hi,
                        rim: bare(c, across, side),
                    };
                    net.add((Some(a), b), ON_PAD, s);
                }
            }
        }
    }

    /// Strips up the walls round `mask`, from `lower(node)` to the node of
    /// `face` above it.
    fn wall(
        &self,
        net: &mut Net,
        mask: &[bool],
        (lower, face, on): (&dyn Fn(&mut Net, usize, usize) -> Option<usize>, u8, u8),
        z: [f64; 2],
    ) {
        let [nx, ny] = self.cells();
        let has = |i: isize, j: isize| {
            i >= 0
                && j >= 0
                && (i as usize) < nx
                && (j as usize) < ny
                && mask[i as usize * ny + j as usize]
        };
        for k in (0..mask.len()).filter(|&k| mask[k]) {
            let c = [k / ny, k % ny];
            for normal in 0..2 {
                let across = 1 - normal;
                for side in 0..2 {
                    let mut o = [c[0] as isize, c[1] as isize];
                    o[normal] += if side == 0 { -1 } else { 1 };
                    if has(o[0], o[1]) {
                        continue;
                    }
                    if on == ON_PAD {
                        // along the wall, its halves with the faces they meet
                        let mut p = c;
                        p[normal] += side;
                        let mut q = p;
                        q[across] += 1;
                        let mid = 0.5 * (z[0] + z[1]);
                        for (f, half) in [(BOTTOM, [z[0], mid]), (TOP, [mid, z[1]])] {
                            let (a, b) = (net.node((f, p[0], p[1])), net.node((f, q[0], q[1])));
                            let s = Strip {
                                along: across,
                                normal,
                                at: self.x[normal][p[normal]],
                                lo: [self.x[across][c[across]], half[0]],
                                hi: [self.x[across][c[across] + 1], half[1]],
                                rim: true,
                            };
                            net.add((Some(a), b), on, s);
                        }
                    }
                    for end in 0..2 {
                        let mut p = c;
                        p[normal] += side;
                        p[across] += end;
                        let edge = self.x[across][p[across]];
                        let mid = self.mid(across, c[across]);
                        let s = Strip {
                            along: 2,
                            normal,
                            at: self.x[normal][p[normal]],
                            lo: [edge.min(mid), z[0]],
                            hi: [edge.max(mid), z[1]],
                            rim: false,
                        };
                        let up = net.node((face, p[0], p[1]));
                        let down = lower(net, p[0], p[1]);
                        net.add((down, up), on, s);
                    }
                }
            }
        }
    }
}

/// Cells of `mask` joined side to side with one of `seeds`.
fn joined(mask: &[bool], seeds: &[bool], ny: usize) -> Vec<bool> {
    let mut out: Vec<bool> = mask.iter().zip(seeds).map(|(a, b)| *a && *b).collect();
    let mut queue: Vec<usize> = (0..out.len()).filter(|&k| out[k]).collect();
    while let Some(k) = queue.pop() {
        let j = k % ny;
        let near = [
            k.checked_sub(ny),
            (k + ny < mask.len()).then_some(k + ny),
            (j > 0).then(|| k - 1),
            (j + 1 < ny).then(|| k + 1),
        ];
        for n in near.into_iter().flatten() {
            if mask[n] && !out[n] {
                out[n] = true;
                queue.push(n);
            }
        }
    }
    out
}

/// A straight part of a sheet from pad to pad, mm.
#[derive(Clone, Copy, Debug)]
struct Leg {
    axis: usize,
    /// Where it starts and ends along the axis.
    ends: [f64; 2],
    across: [f64; 2],
    /// Half of the pad it starts on and of the one it ends on; `None`: it goes
    /// on from, or into, the other leg.
    pads: [Option<f64>; 2],
}

/// The sheet between two pad boxes: straight across the gap where they face
/// each other, and for pads at a slant round one corner, as wide as each pad.
fn bridge(a: &[Pt; 2], b: &[Pt; 2]) -> Vec<Leg> {
    let between = |k: usize| {
        if a[1][k] <= b[0][k] {
            Some([a[1][k], b[0][k]])
        } else if b[1][k] <= a[0][k] {
            Some([a[0][k], b[1][k]])
        } else {
            None
        }
    };
    let half = |p: &[Pt; 2], k: usize| 0.5 * (p[1][k] - p[0][k]);
    let middle = |p: &[Pt; 2], k: usize| 0.5 * (p[0][k] + p[1][k]);
    let span = |p: &[Pt; 2], k: usize| [p[0][k], p[1][k]];
    match (between(0), between(1)) {
        (Some(x), Some(y)) => {
            let k = usize::from((x[1] - x[0]).abs() < (y[1] - y[0]).abs());
            let (out, back) = if k == 0 { (x, y) } else { (y, x) };
            vec![
                Leg {
                    axis: k,
                    ends: [out[0], middle(b, k)],
                    across: span(a, 1 - k),
                    pads: [Some(half(a, k)), None],
                },
                Leg {
                    axis: 1 - k,
                    ends: [middle(a, 1 - k), back[1]],
                    across: span(b, k),
                    pads: [None, Some(half(b, 1 - k))],
                },
            ]
        }
        (None, None) => Vec::new(),
        (x, y) => {
            let k = usize::from(x.is_none());
            let o = 1 - k;
            let one = |ends| Leg {
                axis: k,
                ends,
                across: [a[0][o].max(b[0][o]), a[1][o].min(b[1][o])],
                pads: [a, b].map(|p| Some(half(p, k))),
            };
            x.or(y).map(one).into_iter().collect()
        }
    }
}

/// Every path's own answer or what it lacks ([`PadPath::solve`]), those of one
/// shape solved once.
pub fn solve_all(paths: &[&PadPath], threads: usize) -> Vec<Result<PathZ, String>> {
    let shapes: Vec<Vec<i64>> = par_map_items(paths, threads, &|p| p.shape());
    let mut first: BTreeMap<&[i64], usize> = BTreeMap::new();
    let of: Vec<usize> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| *first.entry(s).or_insert(i))
        .collect();
    let jobs: Vec<usize> = (0..paths.len()).filter(|&i| of[i] == i).collect();
    let each = threads.div_ceil(jobs.len().max(1));
    let solved = par_map_items(&jobs, threads, &|&i| paths[i].solve(each));
    let known: BTreeMap<usize, Result<PathZ, String>> = jobs.into_iter().zip(solved).collect();
    of.iter().map(|i| known[i].clone()).collect()
}

struct Geometry {
    grid: Grid,
    /// Copper of each side.
    copper: [Vec<bool>; 2],
    /// Per barrel, its cells: the crossing side's, then the other's.
    barrels: Vec<Vec<bool>>,
}

impl PadPath {
    /// What the solution depends on, wherever the part lies: dimensions in
    /// steps of 0.1 µm, and the copper on its grid.
    fn shape(&self) -> Vec<i64> {
        let units = |x: f64| (x * 1e4).round() as i64;
        let g = self.fitted();
        let mut out = vec![
            units(self.height * MM),
            units(self.cavity * MM),
            units(self.thickness[0] * MM),
            units(self.thickness[1] * MM),
        ];
        let o = [g.grid.x[0][0], g.grid.x[1][0]];
        for s in &self.sides {
            out.extend([s.pads.len() as i64, s.feet.len() as i64]);
            for p in s.pads.iter().flatten() {
                out.extend((0..2).map(|k| units(p[k] * MM - o[k])));
            }
            for f in &s.feet {
                out.extend((0..2).map(|k| units(f.centre[k] * MM - o[k])));
                let (r, l) = f.hole.unwrap_or((0.0, 0.0));
                out.extend([f.r, r, l].map(|x| units(x * MM)));
            }
        }
        for x in &g.grid.x {
            out.push(x.len() as i64);
        }
        for mask in &g.copper {
            let bits = mask
                .chunks(32)
                .map(|c| c.iter().fold(0i64, |n, b| 2 * n + i64::from(u8::from(*b))));
            out.extend(bits);
        }
        out
    }

    /// Solves the path.
    ///
    /// # Errors
    /// Pads that no copper of the path joins to their barrels, or a system
    /// that does not factor.
    pub fn solve(&self, threads: usize) -> Result<PathZ, String> {
        let g = self.fitted();
        System::new(self, &g)?.solve(self, &g, threads)
    }

    /// The finest grid within [`MOST`].
    fn fitted(&self) -> Geometry {
        let smallest = self
            .sides
            .iter()
            .flat_map(|s| &s.pads)
            .map(|p| (p[1][0] - p[0][0]).min(p[1][1] - p[0][1]) * MM)
            .fold(f64::INFINITY, f64::min);
        let mut step = smallest / ACROSS;
        loop {
            let g = self.geometry(step);
            let cells: usize = g
                .copper
                .iter()
                .map(|m| m.iter().filter(|x| **x).count())
                .sum();
            // two faces of two strips a cell
            if 4 * cells <= MOST || step > smallest {
                return g;
            }
            step *= 1.25;
        }
    }

    /// Where the copper's own edges run along the grid, a track's above all:
    /// between lines its width would be a whole number of cells.
    fn edges(&self, marks: &mut [Vec<f64>; 2]) {
        for k in 0..2 {
            let ends = marks[k].iter().copied();
            let (lo, hi) = ends.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                (a.min(x), b.max(x))
            });
            for c in self.sides.iter().flat_map(|s| s.copper.curves()) {
                let Curve::Line { a, b } = c else { continue };
                let (at, run) = (a[k] * MM, (a[1 - k] - b[1 - k]).abs() * MM);
                if (a[k] - b[k]).abs() * MM < 1e-4 && run > 0.05 && lo < at && at < hi {
                    marks[k].push(at);
                }
            }
        }
    }

    fn geometry(&self, step: f64) -> Geometry {
        let mm = |p: Pt| p.map(|x| x * MM);
        let mut marks = [Vec::new(), Vec::new()];
        let mut lands = [Vec::new(), Vec::new()];
        for s in &self.sides {
            for p in &s.pads {
                for q in p {
                    (0..2).for_each(|k| marks[k].push(q[k] * MM));
                }
            }
            for f in &s.feet {
                let e = SQUARE * f.r * MM;
                for k in 0..2 {
                    // room for the land round it
                    lands[k].extend([f.centre[k] * MM - 2.0 * e, f.centre[k] * MM + 2.0 * e]);
                    marks[k].extend([f.centre[k] * MM - e, f.centre[k] * MM + e]);
                }
            }
        }
        self.edges(&mut marks);
        for (m, l) in marks.iter_mut().zip(lands) {
            let ends = |v: &[f64]| {
                (
                    v.iter().copied().fold(f64::INFINITY, f64::min),
                    v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            };
            let (a, b) = (ends(m), ends(&l));
            m.extend([a.0.min(b.0), a.1.max(b.1)]);
        }
        let grid = Grid::new(marks, step);
        let ny = grid.cells()[1];
        let copper = [0, 1].map(|k: usize| {
            let s = &self.sides[k];
            let mask = grid.mask(|p| s.copper.contains(p.map(|x| x / MM)));
            let pads = grid.mask(|p| {
                s.pads.iter().any(|b| {
                    let (lo, hi) = (mm(b[0]), mm(b[1]));
                    (0..2).all(|k| lo[k] < p[k] && p[k] < hi[k])
                })
            });
            joined(&mask, &pads, ny)
        });
        let barrels = self
            .sides
            .iter()
            .flat_map(|s| &s.feet)
            .map(|f| {
                let (c, e) = (mm(f.centre), SQUARE * f.r * MM);
                grid.mask(|p| (0..2).all(|k| (p[k] - c[k]).abs() < e))
            })
            .collect();
        Geometry {
            grid,
            copper,
            barrels,
        }
    }
}

/// A strip of a leg, the joints at its ends and the sign of its current.
type Part = ([Option<usize>; 2], Strip, f64);

impl Leg {
    /// Its strips over the pads' copper, a strip for each half of a cell
    /// across.
    fn parts(&self, g: &Geometry, net: &Net, z: f64) -> Vec<Part> {
        let (axis, other) = (self.axis, 1 - self.axis);
        let lines = &g.grid.x[axis];
        let off = |i: usize, at: f64| (lines[i] - at).abs();
        let first = self.ends.map(|at| {
            let nearest = |&i: &usize, &j: &usize| off(i, at).total_cmp(&off(j, at));
            (0..lines.len()).min_by(nearest).unwrap_or(0)
        });
        // current leaves a pad's copper at the first node there is from its
        // edge inwards: a round pad's starts behind its box
        let node = |k: usize, line: usize| {
            let Some(deep) = self.pads[k] else {
                return Some((None, self.ends[k]));
            };
            let up = self.ends[k] >= self.ends[1 - k];
            let inwards = (0..lines.len()).map_while(|n| {
                if up {
                    Some(first[k] + n).filter(|i| *i < lines.len())
                } else {
                    first[k].checked_sub(n)
                }
            });
            inwards
                .take_while(|&i| off(i, self.ends[k]) <= deep)
                .find_map(|i| {
                    let mut p = [0; 2];
                    (p[axis], p[other]) = (i, line);
                    let n = net.nodes.get(&(TOP, p[0], p[1])).copied();
                    n.map(|n| (Some(n), lines[i]))
                })
        };
        let forward = if self.ends[1] > self.ends[0] {
            1.0
        } else {
            -1.0
        };
        let mut out = Vec::new();
        for j in 0..g.grid.cells()[other] {
            let mid = g.grid.mid(other, j);
            if !(self.across[0] < mid && mid < self.across[1]) {
                continue;
            }
            for line in [j, j + 1] {
                let (Some((from, a)), Some((to, b))) = (node(0, line), node(1, line)) else {
                    continue;
                };
                let edge = g.grid.x[other][line];
                let (mut lo, mut hi) = ([0.0; 2], [0.0; 2]);
                (lo[axis], hi[axis]) = (a.min(b), a.max(b));
                (lo[other], hi[other]) = (edge.min(mid), edge.max(mid));
                let s = Strip {
                    along: axis,
                    normal: 2,
                    at: z,
                    lo,
                    hi,
                    rim: false,
                };
                out.push(([from, to], s, forward));
            }
        }
        out
    }
}

/// The strips, their joints and the drives.
struct System {
    strips: Vec<Strip>,
    kinds: Vec<u8>,
    /// Per joint, `(unknown, sign)` of what leaves it; the joints of the crossing barrels first.
    joints: Vec<Vec<(usize, f64)>>,
    /// The drives: strips `from..` carry fixed shares of one unknown each.
    drives: Vec<Vec<(usize, f64)>>,
    crossing: usize,
}

impl System {
    fn new(path: &PadPath, g: &Geometry) -> Result<Self, String> {
        let (zb, zt) = (path.height * MM, (path.height + path.thickness[0]) * MM);
        let mut net = Net::default();
        let crossing = path.sides[0].feet.len();
        // a node of its own for the foot of each crossing barrel
        for i in 0..crossing {
            net.node((2, i, 0));
        }
        for k in 0..2 {
            let own = if k == 0 {
                0..crossing
            } else {
                crossing..g.barrels.len()
            };
            let c = &g.copper[k];
            if !c.iter().any(|x| *x) {
                return Err("a pad has no copper of its net under it".into());
            }
            let inside: Vec<bool> = (0..c.len())
                .map(|i| own.clone().any(|b| g.barrels[b][i]))
                .collect();
            let open: Vec<bool> = c.iter().zip(&inside).map(|(a, b)| *a && !b).collect();
            g.grid.sheet(&mut net, TOP, (c, c), zt);
            g.grid.sheet(&mut net, BOTTOM, (&open, c), zb);
            let down = |n: &mut Net, i: usize, j: usize| Some(n.node((BOTTOM, i, j)));
            g.grid.wall(&mut net, c, (&down, TOP, ON_PAD), [zb, zt]);
            for b in own {
                let foot = move |_: &mut Net, _: usize, _: usize| (b < crossing).then_some(b);
                let held: Vec<bool> = g.barrels[b].iter().zip(c).map(|(a, b)| *a && *b).collect();
                g.grid
                    .wall(&mut net, &held, (&foot, BOTTOM, ON_BARREL), [0.0, zb]);
            }
        }
        let mut out = Self {
            joints: vec![Vec::new(); net.count],
            strips: Vec::new(),
            kinds: Vec::new(),
            drives: Vec::new(),
            crossing,
        };
        for (&(from, to, _, on), s) in &net.strips {
            let e = out.strips.len();
            if let Some(from) = from {
                out.joints[from].push((e, 1.0));
            }
            out.joints[to].push((e, -1.0));
            out.strips.push(*s);
            out.kinds.push(on);
        }
        if out.joints[..crossing].iter().any(Vec::is_empty) {
            return Err("a barrel is not in the copper of its pad".into());
        }
        out.drive(path, g, &net, zt)?;
        Ok(out)
    }

    /// One uniform sheet from each pad of the crossing side to the nearest
    /// pad of the other.
    fn drive(&mut self, path: &PadPath, g: &Geometry, net: &Net, z: f64) -> Result<(), String> {
        let branches = self.strips.len();
        let boxes = |k: usize| -> Vec<[Pt; 2]> {
            path.sides[k]
                .pads
                .iter()
                .map(|p| p.map(|q| q.map(|x| x * MM)))
                .collect()
        };
        let others = boxes(1);
        for a in boxes(0) {
            let long = |legs: &Vec<Leg>| -> f64 {
                legs.iter().map(|l| (l.ends[1] - l.ends[0]).abs()).sum()
            };
            let all = others.iter().map(|b| bridge(&a, b));
            let best = all
                .filter(|l| !l.is_empty())
                .min_by(|p, q| long(p).total_cmp(&long(q)));
            let legs: Vec<Vec<_>> = best
                .into_iter()
                .flatten()
                .map(|leg| leg.parts(g, net, z))
                .collect();
            if legs.is_empty() || legs.iter().any(Vec::is_empty) {
                continue;
            }
            let unknown = branches + self.drives.len();
            let mut shares = Vec::new();
            for parts in legs {
                let total: f64 = parts.iter().map(|p| p.1.width()).sum();
                for ([from, to], s, forward) in parts {
                    let share = s.width() / total;
                    for (node, sign) in [(from, 1.0), (to, -1.0)] {
                        if let Some(n) = node {
                            self.joints[n].push((unknown, sign * share));
                        }
                    }
                    shares.push((self.strips.len(), forward * share));
                    self.strips.push(s);
                    self.kinds.push(ON_PAD);
                }
            }
            self.drives.push(shares);
        }
        if self.drives.is_empty() {
            return Err("no pad of one net faces a pad of the other".into());
        }
        Ok(())
    }

    /// Columns over the strips folded onto the unknowns.
    fn fold(&self, row: &[f64]) -> Vec<f64> {
        let nb = row.len() - self.drives.iter().map(Vec::len).sum::<usize>();
        let mut out = row[..nb].to_vec();
        out.extend(
            self.drives
                .iter()
                .map(|d| d.iter().map(|&(e, s)| s * row[e]).sum::<f64>()),
        );
        out
    }

    fn solve(&self, path: &PadPath, g: &Geometry, threads: usize) -> Result<PathZ, String> {
        let m = self.inductances(threads);
        let holes = Aperture::new(path, &self.strips);
        let n = m.nrows();
        // the holes: f = F x + P i at the crossing currents i
        let f: Vec<Vec<f64>> = holes.jump.iter().map(|r| self.fold(r)).collect();
        let e = holes.jump.len();
        let fm = Mat::from_fn(e, n, |i, j| f[i][j]);
        let pm = Mat::from_fn(e, self.crossing, |i, j| holes.below[i][j]);
        let solved = if e > 0 {
            let l = holes
                .stiffness
                .llt(Side::Lower)
                .map_err(|_| "a clearance hole's flux system does not factor")?;
            Some((l.solve(&fm), l.solve(&pm)))
        } else {
            None
        };
        let mu = MU0 * 1e12 * 1e-3; // pH/mm
        let (mut a, mut cross) = (m.clone(), Mat::<f64>::zeros(n, self.crossing));
        let mut own = Mat::<f64>::zeros(self.crossing, self.crossing);
        if let Some((gf, gp)) = &solved {
            a += faer::Scale(mu) * (fm.transpose() * gf);
            cross = faer::Scale(mu) * (fm.transpose() * gp);
            own = faer::Scale(mu) * (pm.transpose() * gp);
        }
        // least xᵀ A x + 2 xᵀ C i with B x = i at the crossing joints, 0 elsewhere
        let l = a
            .llt(Side::Lower)
            .map_err(|_| "the pad path's inductances do not factor")?;
        let mut b = Mat::<f64>::zeros(n, self.joints.len());
        for (j, row) in self.joints.iter().enumerate() {
            for &(k, s) in row {
                b[(k, j)] += s;
            }
        }
        let used: Vec<usize> = (0..self.joints.len())
            .filter(|&j| !self.joints[j].is_empty())
            .collect();
        let bu = Mat::from_fn(n, used.len(), |i, j| b[(i, used[j])]);
        let (ab, ac) = (l.solve(&bu), l.solve(&cross));
        let schur = bu.transpose() * &ab;
        let given = Mat::from_fn(used.len(), self.crossing, |i, j| {
            f64::from(u8::from(used[i] == j))
        });
        let lam = schur
            .llt(Side::Lower)
            .map_err(|_| "a pad is not joined to its barrel")?
            .solve(&(given + bu.transpose() * &ac));
        let x = &ab * lam - ac;
        let energy =
            x.transpose() * (&a * &x) + x.transpose() * &cross + cross.transpose() * &x + own;
        let k = self.crossing;
        let flux = holes.flux(solved.as_ref().map(|(gf, gp)| gf * &x + gp), k);
        // through the plane's thickness between land and hole
        let coax = |i: usize| {
            path.sides[0].feet[i].hole.map_or(0.0, |(r, land)| {
                0.2 * path.thickness[1] * MM * (r / land).ln() * 1e3
            })
        };
        let inductance = (0..k * k)
            .map(|i| {
                (energy[(i / k, i % k)] + if i / k == i % k { coax(i / k) } else { 0.0 }) * 1e-12
            })
            .collect();
        Ok(PathZ {
            n: k,
            inductance,
            squares: self.squares(path, g, (&x, &holes, &flux), threads),
            thickness: path.thickness,
        })
    }

    /// Partial inductances of the unknowns with their images, pH.
    fn inductances(&self, threads: usize) -> Mat<f64> {
        let s = &self.strips;
        let rows: Vec<usize> = (0..s.len()).collect();
        let full: Vec<Vec<f64>> = par_map_items(&rows, threads, &|&i| {
            let points = s[i].points();
            let lengths = s[i].area() / s[i].width();
            (0..s.len())
                .map(|j| {
                    if s[i].along != s[j].along {
                        return 0.0;
                    }
                    let image = if s[i].along == 2 { 1.0 } else { -1.0 };
                    let v: f64 = points
                        .iter()
                        .map(|&p| s[j].potential(p) + image * s[j].potential([p[0], p[1], -p[2]]))
                        .sum();
                    // μ₀/4π is 100 pH/mm
                    100.0 * 0.25 * v * lengths / s[j].width()
                })
                .collect()
        });
        // fold the drives' strips on both sides
        let half: Vec<Vec<f64>> = full.iter().map(|r| self.fold(r)).collect();
        let n = half[0].len();
        let columns: Vec<Vec<f64>> = (0..n)
            .map(|j| self.fold(&half.iter().map(|r| r[j]).collect::<Vec<_>>()))
            .collect();
        Mat::from_fn(n, n, |i, j| 0.5 * (columns[j][i] + columns[i][j]))
    }

    /// Squares of loss between the crossing currents, on the copper by what
    /// it is and on the planes.
    fn squares(
        &self,
        path: &PadPath,
        g: &Geometry,
        (x, holes, flux): (&Mat<f64>, &Aperture, &[Vec<f64>]),
        threads: usize,
    ) -> [Vec<f64>; 4] {
        let k = self.crossing;
        let drives: usize = self.drives.iter().map(Vec::len).sum();
        let nb = self.strips.len() - drives;
        let mut out: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; k * k]);
        let place = |s: &Strip| {
            let at = [s.lo[0], s.lo[1], s.hi[0], s.hi[1]].map(f64::to_bits);
            (s.along, at)
        };
        // a cell's two faces
        let mut pair = BTreeMap::new();
        for e in (0..nb).filter(|&e| self.kinds[e] == ON_PAD) {
            pair.entry(place(&self.strips[e]))
                .or_insert_with(Vec::new)
                .push(e);
        }
        let mut add = |to: Loss, (e, f): (usize, usize)| {
            let q = self.strips[e].length() / self.strips[e].width();
            let q = q * self.strips[e].uneven(path.thickness[0] * MM);
            let to = &mut out[to as usize];
            for ij in 0..k * k {
                to[ij] += q * x[(e, ij / k)] * x[(f, ij % k)];
            }
        };
        for e in (0..nb).filter(|&e| self.kinds[e] != ON_PAD) {
            add(Loss::Barrel, (e, e));
        }
        for faces in pair.into_values() {
            for &a in &faces {
                add(Loss::Copper, (a, a));
                for &b in faces.iter().filter(|b| **b != a) {
                    add(Loss::Other, (a, b));
                }
            }
        }
        let current = |e: usize, i: usize| {
            if e < nb {
                return x[(e, i)];
            }
            let d = self.drives.iter().enumerate();
            d.flat_map(|(n, d)| d.iter().map(move |s| (n, s)))
                .filter(|(_, s)| s.0 == e)
                .map(|(n, s)| s.1 * x[(nb + n, i)])
                .sum()
        };
        let currents: Vec<Vec<f64>> = (0..self.strips.len())
            .map(|e| (0..k).map(|i| current(e, i)).collect())
            .collect();
        let faces = Faces {
            strips: &self.strips,
            currents: &currents,
            holes,
            flux,
            feet: path.sides[0]
                .feet
                .iter()
                .map(|f| {
                    let (r, l) = f.hole.unwrap_or((f.r, f.r));
                    (f.centre.map(|x| x * MM), [f.r, l, r].map(|x| x * MM))
                })
                .collect(),
            cavity: path.cavity * MM,
        };
        let spots = faces.spots(g, 4.0 * path.height * MM + 0.2);
        for part in par_map_items(&spots, threads, &|s| faces.loss(s)) {
            for (o, v) in out[Loss::Plane as usize].iter_mut().zip(part) {
                *o += v;
            }
        }
        // the rims of the hole and of the land, round which each current goes
        for (i, (_, [_, land, hole])) in faces.feet.iter().enumerate() {
            if hole > land {
                out[Loss::Plane as usize][i * k + i] +=
                    path.thickness[1] * MM / std::f64::consts::TAU * (1.0 / land + 1.0 / hole);
            }
        }
        out
    }
}

/// The tangential field on the plane's two faces and across the cavity: a
/// face carries it as current.
struct Faces<'a> {
    strips: &'a [Strip],
    /// Per strip, its current per unit of each crossing current.
    currents: &'a [Vec<f64>],
    holes: &'a Aperture,
    /// Per cell of the holes, its upward flux (over `μ₀`), likewise.
    flux: &'a [Vec<f64>],
    /// Axis and radii of each crossing barrel, its land and its hole, mm.
    feet: Vec<(Pt, [f64; 3])>,
    cavity: f64,
}

/// Samples across the copper above, and how much finer they are at a hole.
const SPOTS: usize = 40;
const FINER: usize = 3;

impl Faces<'_> {
    /// `(middle, area)` of the squares the faces are summed over.
    fn spots(&self, g: &Geometry, margin: f64) -> Vec<(Pt, f64)> {
        let lo = [0, 1].map(|a| g.grid.x[a][0] - margin);
        let hi = [0, 1].map(|a| g.grid.x[a][g.grid.x[a].len() - 1] + margin);
        let size = [0, 1].map(|a| (hi[a] - lo[a]) / SPOTS as f64);
        let mut out = Vec::new();
        for q in 0..SPOTS * SPOTS {
            let at = [q / SPOTS, q % SPOTS];
            let c = [0, 1].map(|a| lo[a] + (at[a] as f64 + 0.5) * size[a]);
            let near = self
                .feet
                .iter()
                .any(|(p, [_, l, r])| dist(c, *p) < 2.0 * r - l + size[0].max(size[1]));
            let n = if near { FINER } else { 1 };
            for i in 0..n * n {
                let d = [i / n, i % n];
                let p = [0, 1].map(|a| c[a] + ((d[a] as f64 + 0.5) / n as f64 - 0.5) * size[a]);
                out.push((p, size[0] * size[1] / (n * n) as f64));
            }
        }
        out
    }

    /// Loss at a spot between each two crossing currents. The plane model
    /// has the closed cavity's, which is taken off below.
    fn loss(&self, &(p, area): &(Pt, f64)) -> Vec<f64> {
        let k = self.feet.len();
        let inside = |n: usize| self.feet.iter().any(|(c, r)| dist(p, *c) < r[n]);
        if inside(0) {
            return vec![0.0; k * k];
        }
        let open = inside(2) && !inside(1);
        // top, underside, the plane across the cavity
        let mut h = vec![[[0.0; 2]; 3]; k];
        if !open {
            for (s, i) in self.strips.iter().zip(self.currents) {
                let f = s.field([p[0], p[1], 0.0]);
                for (h, i) in h.iter_mut().zip(i) {
                    // doubled by the mirror
                    h[0][0] += 2.0 * f[0] * i;
                    h[0][1] += 2.0 * f[1] * i;
                }
            }
        }
        let closed: Vec<Pt> = self.feet.iter().map(|(c, _)| round(p, *c)).collect();
        for (h, c) in h.iter_mut().zip(&closed) {
            h[1] = *c;
            h[2] = *c;
        }
        for (c, b) in self.flux.iter().enumerate() {
            let g = self.holes.pull(c, p, self.cavity);
            for (h, b) in h.iter_mut().zip(b) {
                for a in 0..2 {
                    h[0][a] -= b * g[0][a];
                    h[1][a] += b * g[1][a];
                    h[2][a] += b * g[2][a];
                }
            }
        }
        let dot = |a: Pt, b: Pt| a[0] * b[0] + a[1] * b[1];
        (0..k * k)
            .map(|ij| {
                let (a, b) = (&h[ij / k], &h[ij % k]);
                let faces = if open {
                    0.0
                } else {
                    dot(a[0], b[0]) + dot(a[1], b[1])
                };
                let had = 2.0 * dot(closed[ij / k], closed[ij % k]);
                area * (faces + dot(a[2], b[2]) - had)
            })
            .collect()
    }
}

/// The field at `p` of unit current up a straight wire at `c`.
fn round(p: Pt, c: Pt) -> Pt {
    let r = [p[0] - c[0], p[1] - c[1]];
    let d = std::f64::consts::TAU * (r[0] * r[0] + r[1] * r[1]);
    [-r[1] / d, r[0] / d]
}

/// The flux through the crossing barrels' clearance holes, on square cells;
/// its unknowns are exchanges between neighbouring cells, so no net flux
/// passes a hole.
struct Aperture {
    /// Energy matrix of the exchanges, 1/mm.
    stiffness: Mat<f64>,
    /// The closed plane's potential jump along each exchange, per unit
    /// current of each strip and of each crossing barrel below.
    jump: Vec<Vec<f64>>,
    below: Vec<Vec<f64>>,
    /// The cells' middles and side, and the exchanges' two cells.
    cells: Vec<Pt>,
    side: f64,
    exchanges: Vec<(usize, usize)>,
}

/// Cells across a hole's narrowest ring, and most cells in all.
const RING_CELLS: f64 = 3.0;
const MOST_CELLS: usize = 1500;

impl Aperture {
    fn new(path: &PadPath, strips: &[Strip]) -> Self {
        let feet = &path.sides[0].feet;
        let rings: Vec<(Pt, f64, f64)> = feet
            .iter()
            .filter_map(|f| {
                f.hole
                    .map(|(r, l)| (f.centre.map(|x| x * MM), r * MM, l * MM))
            })
            .filter(|(_, r, l)| r > l)
            .collect();
        let empty = Self {
            stiffness: Mat::zeros(0, 0),
            jump: Vec::new(),
            below: Vec::new(),
            cells: Vec::new(),
            side: 0.0,
            exchanges: Vec::new(),
        };
        if rings.is_empty() {
            return empty;
        }
        let mut h = rings
            .iter()
            .map(|(_, r, l)| (r - l) / RING_CELLS)
            .fold(f64::INFINITY, f64::min);
        let area: f64 = rings
            .iter()
            .map(|(_, r, l)| std::f64::consts::PI * (r * r - l * l))
            .sum();
        h = h.max((area / MOST_CELLS as f64).sqrt());
        // a grid centred on the first hole
        let origin = rings[0].0;
        let mut cells: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        for &(c, r, _) in &rings {
            let key = |k: usize, d: f64| ((c[k] + d - origin[k]) / h).round() as i64;
            for i in key(0, -r)..=key(0, r) {
                for j in key(1, -r)..=key(1, r) {
                    let p = [origin[0] + i as f64 * h, origin[1] + j as f64 * h];
                    let open = rings.iter().any(|&(c, r, _)| dist(p, c) < r)
                        && rings.iter().all(|&(c, _, l)| dist(p, c) > l);
                    if open {
                        let n = cells.len();
                        cells.entry((i, j)).or_insert(n);
                    }
                }
            }
        }
        let mut at = vec![[0.0; 2]; cells.len()];
        for (&(i, j), &n) in &cells {
            at[n] = [origin[0] + i as f64 * h, origin[1] + j as f64 * h];
        }
        let tree = spanning(&cells);
        if tree.is_empty() {
            return empty;
        }
        let kernel = kernel(&at, h, (path.cavity * MM, path.thickness[1] * MM));
        let n = at.len();
        let stiffness = Mat::from_fn(tree.len(), tree.len(), |a, b| {
            let ((i, j), (k, l)) = (tree[a], tree[b]);
            kernel[i * n + k] - kernel[i * n + l] - kernel[j * n + k] + kernel[j * n + l]
        });
        let along = |&(i, j): &(usize, usize)| {
            let (p, q) = (at[i], at[j]);
            (
                [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])],
                [q[0] - p[0], q[1] - p[1]],
            )
        };
        let jump = tree
            .iter()
            .map(|e| {
                let (m, d) = along(e);
                strips
                    .iter()
                    .map(|s| {
                        // doubled by the mirror
                        let f = s.field([m[0], m[1], 0.0]);
                        2.0 * (f[0] * d[0] + f[1] * d[1])
                    })
                    .collect()
            })
            .collect();
        // A crossing current runs from the foot up into the pads: below, a
        // straight current toward +z, whose field the jump loses.
        let below = tree
            .iter()
            .map(|e| {
                let (m, d) = along(e);
                feet.iter()
                    .map(|f| {
                        let h = round(m, f.centre.map(|x| x * MM));
                        -(h[0] * d[0] + h[1] * d[1])
                    })
                    .collect()
            })
            .collect();
        Self {
            stiffness,
            jump,
            below,
            cells: at,
            side: h,
            exchanges: tree,
        }
    }

    /// Each cell's upward flux from the exchanges' amounts.
    fn flux(&self, amounts: Option<Mat<f64>>, k: usize) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; k]; self.cells.len()];
        let Some(a) = amounts else { return out };
        for (n, &(from, to)) in self.exchanges.iter().enumerate() {
            for i in 0..k {
                out[to][i] += a[(n, i)];
                out[from][i] -= a[(n, i)];
            }
        }
        out
    }

    /// `∇ ∫ 1/R / 2π` of cell `c`'s unit flux along the plane at `p`: above
    /// it, below it and across the closed cavity.
    fn pull(&self, c: usize, p: Pt, cavity: f64) -> [Pt; 3] {
        let (h, at) = (self.side, self.cells[c]);
        let d = [p[0] - at[0], p[1] - at[1]];
        let rr = d[0] * d[0] + d[1] * d[1];
        let far = |z: f64| (rr + z * z).powf(-1.5) / std::f64::consts::TAU;
        let own: Pt = if rr < 16.0 * h * h {
            let g = square(at, h).gradient([p[0], p[1], 0.0]);
            [0, 1].map(|a| g[a] / (h * h) / std::f64::consts::TAU)
        } else {
            [0, 1].map(|a| -d[a] * far(0.0))
        };
        let count = ((4.0 * rr.sqrt() / cavity).ceil() as usize).clamp(4, 400);
        let sum = |first: f64| -> f64 {
            (0..count)
                .map(|n| 2.0 * far((2.0 * n as f64 + first) * cavity))
                .sum()
        };
        let (even, odd) = (sum(2.0), sum(1.0));
        [
            own,
            [0, 1].map(|a| own[a] - d[a] * even),
            [0, 1].map(|a| -d[a] * odd),
        ]
    }
}

/// Edges that join every group of side-by-side cells without a loop.
fn spanning(cells: &BTreeMap<(i64, i64), usize>) -> Vec<(usize, usize)> {
    let mut seen = vec![false; cells.len()];
    let mut out = Vec::new();
    for (&start, &n) in cells {
        if seen[n] {
            continue;
        }
        seen[n] = true;
        let mut queue = std::collections::VecDeque::from([(start, n)]);
        while let Some(((i, j), a)) = queue.pop_front() {
            for d in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let k = (i + d.0, j + d.1);
                if let Some(&b) = cells.get(&k).filter(|b| !seen[**b]) {
                    seen[b] = true;
                    out.push((a, b));
                    queue.push_back((k, b));
                }
            }
        }
    }
    out
}

/// A square of side `h` in the plane.
fn square(at: Pt, h: f64) -> Strip {
    Strip {
        along: 0,
        normal: 2,
        at: 0.0,
        lo: at.map(|x| x - 0.5 * h),
        hi: at.map(|x| x + 0.5 * h),
        rim: false,
    }
}

/// The potential jump at cell `i` per unit flux of cell `j` (over `μ₀`).
fn kernel(at: &[Pt], h: f64, (cavity, t): (f64, f64)) -> Vec<f64> {
    let n = at.len();
    let extent = at.iter().map(|p| dist(*p, at[0])).fold(h, f64::max);
    let images = ((15.0 * extent / cavity).ceil() as usize).clamp(8, 2000);
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let r = dist(at[i], at[j]);
            let cell = square(at[j], h);
            // both sides' own term, over the two cells
            let direct: f64 = if r < 6.0 * h {
                GAUSS
                    .iter()
                    .flat_map(|a| GAUSS.iter().map(move |b| (a - 0.5, b - 0.5)))
                    .map(|(a, b)| {
                        0.25 * cell.potential([at[i][0] + a * h, at[i][1] + b * h, 0.0]) / (h * h)
                    })
                    .sum()
            } else {
                1.0 / r
            };
            let mirrored: f64 = (1..=images)
                .map(|k| {
                    let z = 2.0 * k as f64 * cavity;
                    1.0 / (r * r + z * z).sqrt() - 1.0 / z
                })
                .sum();
            let v = (2.0 * direct + 2.0 * mirrored) / std::f64::consts::TAU
                + if i == j { t / (h * h) } else { 0.0 };
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::shape::{Role, Shape, Solid};

    /// An 0.8 mm square pad at `x` (mm) with a 0.3 mm barrel in its middle.
    fn side(x: f64, hole: Option<(f64, f64)>) -> Terminal {
        side_at([x, 0.0], hole)
    }

    fn side_at([x, y]: Pt, hole: Option<(f64, f64)>) -> Terminal {
        let b = [[x - 0.4, y - 0.4], [x + 0.4, y + 0.4]].map(|p| p.map(|v| v * 1e-3));
        let p = [b[0], [b[1][0], b[0][1]], b[1], [b[0][0], b[1][1]]];
        let ring = (0..4)
            .map(|k| Curve::Line {
                a: p[k],
                b: p[(k + 1) % 4],
            })
            .collect();
        Terminal {
            copper: Conductor::new(vec![Solid {
                shape: Shape::new(vec![ring]),
                role: Role::Add,
                group: 0,
            }]),
            pads: vec![b],
            feet: vec![Foot {
                centre: [x * 1e-3, y * 1e-3],
                r: 0.15e-3,
                hole,
            }],
        }
    }

    /// Inductance, pH, and squares of loss.
    fn both(height: f64, cavity: f64, hole: Option<(f64, f64)>) -> (f64, f64) {
        let p = PadPath {
            sides: [side(0.5, hole), side(-0.5, None)],
            height,
            cavity,
            thickness: [35e-6; 2],
        };
        let z = p.solve(4).unwrap_or_else(|e| panic!("{e}"));
        // the reference's pads are bare
        let faces = [Loss::Copper, Loss::Barrel, Loss::Plane];
        let squares = faces.map(|k| z.squares[k as usize][0]);
        (z.inductance[0] * 1e12, squares.iter().sum())
    }

    fn ph(height: f64, cavity: f64, hole: Option<(f64, f64)>) -> f64 {
        both(height, cavity, hole).0
    }

    /// Against the same two pads with the first plane's faces, hole walls and
    /// the next plane meshed in full (125.8 and 193.7 pH, less the cavity
    /// post): independent code, another formulation.
    #[test]
    fn a_two_pad_part_agrees_with_the_fully_meshed_planes() {
        let (thin, squares) = both(75e-6, 75e-6, Some((0.5e-3, 0.3e-3)));
        assert!((thin / 125.8 - 1.0).abs() < 0.04, "{thin}");
        // its loss, less that of the closed cavity and of the post in it
        assert!((squares / 1.98 - 1.0).abs() < 0.08, "{squares} squares");
        let thick = ph(100e-6, 800e-6, Some((0.6e-3, 0.3e-3)));
        assert!((thick / 193.7 - 1.0).abs() < 0.04, "{thick}");
    }

    #[test]
    fn a_hole_adds_and_height_adds() {
        let closed = ph(75e-6, 75e-6, None);
        assert!(closed > 85.0 && closed < 105.0, "{closed}");
        assert!(ph(75e-6, 75e-6, Some((0.5e-3, 0.3e-3))) > 1.15 * closed);
        assert!(ph(150e-6, 75e-6, None) > 1.4 * closed);
    }

    #[test]
    fn a_pad_at_a_slant_is_reached_round_the_corner() {
        let to = |at: Pt| {
            let p = PadPath {
                sides: [side_at([0.0; 2], None), side_at(at, None)],
                height: 75e-6,
                cavity: 75e-6,
                thickness: [35e-6; 2],
            };
            p.solve(4).unwrap_or_else(|e| panic!("{e}")).inductance[0] * 1e12
        };
        let (one, two) = (to([1.0, 0.0]), to([2.0, 0.0]));
        let slant = to([1.0, 1.0]);
        assert!(
            slant > 1.3 * one && slant < 1.1 * two,
            "{one} {slant} {two}"
        );
        assert!((to([-1.0, 1.0]) / slant - 1.0).abs() < 0.02);
        // farther one way than the other
        let far = to([0.9, 1.9]);
        assert!(far > slant && far < 1.7 * slant, "{slant} {far}");
    }

    fn boxed(b: [Pt; 2]) -> Solid {
        let p = [b[0], [b[1][0], b[0][1]], b[1], [b[0][0], b[1][1]]];
        let side = |k: usize| Curve::Line {
            a: p[k],
            b: p[(k + 1) % 4],
        };
        Solid {
            shape: Shape::new(vec![(0..4).map(side).collect()]),
            role: Role::Add,
            group: 0,
        }
    }

    /// Two pads and from each a track `w` wide and `l` long (mm) to a barrel.
    fn tracks(pad: f64, w: f64, l: f64, sign: f64) -> Terminal {
        let mm = |b: [Pt; 2]| {
            let b = b.map(|p| [sign * p[0] * 1e-3, p[1] * 1e-3]);
            [
                [b[0][0].min(b[1][0]), b[0][1]],
                [b[0][0].max(b[1][0]), b[1][1]],
            ]
        };
        let box_of = mm([[0.2, -0.5 * pad], [0.5, 0.5 * pad]]);
        let track = mm([[0.4, -0.5 * w], [0.5 + l, 0.5 * w]]);
        Terminal {
            copper: Conductor::new(vec![boxed(box_of), boxed(track)]),
            pads: vec![box_of],
            feet: vec![Foot {
                centre: [sign * (0.5 + l - 0.1) * 1e-3, 0.0],
                r: 0.05e-3,
                hole: None,
            }],
        }
    }

    /// What a longer track adds, against fine filaments through its whole
    /// cross-section in 2D. At 7.2 MHz, where the crowding at the edges begins
    /// to level out, and for a track 1.5 mm wide it is 4 to 7 % high.
    #[test]
    fn a_track_loses_what_its_cross_section_does() {
        for (w, known) in [
            (0.2, [(309.4, 4.552), (299.7, 6.171), (291.9, 8.616)]),
            (0.6, [(158.9, 2.032), (153.6, 2.893), (149.5, 4.093)]),
        ] {
            let [short, long] = [1.0, 2.5].map(|l| {
                let p = PadPath {
                    sides: [1.0, -1.0].map(|sign| tracks(w, w, l, sign)),
                    height: 0.1e-3,
                    cavity: 0.1e-3,
                    thickness: [35e-6; 2],
                };
                p.solve(4).unwrap_or_else(|e| panic!("{e}"))
            });
            for (f, (l, r)) in [14.46e6, 30e6, 60e6].into_iter().zip(known) {
                let w0 = std::f64::consts::TAU * f;
                let more = (long.at(w0)[0] - short.at(w0)[0]) / 3.0;
                let (own, lost) = (more.im / w0 * 1e12, more.re * 1e3);
                let what = format!("{w} mm at {f:e}: {own:.1} pH/mm, {lost:.2} mOhm/mm");
                assert!((own / l - 1.0).abs() < 0.03, "{what} for {l}");
                assert!((lost / r - 1.0).abs() < 0.05, "{what} for {r}");
            }
        }
    }
}
