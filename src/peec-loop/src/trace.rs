//! What a solved stage's currents look like on the board: the current
//! density in every piece of copper and the path most of it takes.

use crate::dcmesh::Origin;
use crate::region::Region;
use crate::stage::{Answer, Stage};
use sim_numerics::Complex64;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
/// Length a step costs at least (m), so that ports and barrels count.
const LEAST_STEP_M: f64 = 1e-6;
/// Current below this share of the loop's carries no path.
const LEAST_CURRENT: f64 = 1e-6;

/// Mean current density of each mesh fragment (A/m² per ampere of loop
/// current), X and Y, from the currents across its cell's sides: for a
/// divergence-free current, `integral J dA = sum I_out (r_side - r)`.
#[must_use]
pub fn density(stage: &Stage, currents: &[Complex64]) -> Vec<[Complex64; 2]> {
    let region = &stage.region;
    let mesh = &region.mesh;
    let mut out = vec![[ZERO; 2]; mesh.fragments.len()];
    for (origin, &current) in stage.origins.iter().zip(currents) {
        let Origin::Link { from, to, side } = *origin else {
            continue;
        };
        let axis = usize::from(!side.is_x());
        let line = mesh.fragments[from as usize].side_line(side, &mesh.grid);
        for (fragment, sign) in [(from as usize, 1.0), (to as usize, -1.0)] {
            let f = &mesh.fragments[fragment];
            out[fragment][axis] += current * (sign * (line - f.point_m[axis]) / f.area_m2);
        }
    }
    for (f, j) in mesh.fragments.iter().zip(&mut out) {
        let slice = &region.model.planes[f.plane as usize].slice_key;
        let t = region.model.conductor(slice).and_then(|c| c.thickness_m);
        let scale = t.map_or(0.0, f64::recip);
        *j = j.map(|v| v * scale);
    }
    out
}

/// A point of the loop's path.
#[derive(Clone, Debug, PartialEq)]
pub struct PathPoint {
    /// Board frame (m).
    pub at: [f64; 2],
    pub slice_key: String,
}

/// One directed step of the search: to a node, at a cost, by an edge.
type Step = (usize, f64, usize);

/// Edges in the direction the in-phase current flows: branches, then ports.
fn edges(stage: &Stage, currents: &[Complex64], ports: &[Complex64]) -> Vec<Vec<Step>> {
    let mut out = vec![Vec::new(); stage.net.nodes];
    let mut add = |[a, b]: [usize; 2], i: f64, length: f64, edge: usize| {
        if i.abs() < LEAST_CURRENT {
            return;
        }
        let (from, to) = if i > 0.0 { (a, b) } else { (b, a) };
        out[from].push((to, length.max(LEAST_STEP_M) / i.abs(), edge));
    };
    for (k, (b, i)) in stage.net.branches.iter().zip(currents).enumerate() {
        let length = b.element.as_ref().map_or(0.0, |e| match e {
            crate::Element::Bar(b) => b.length(),
            crate::Element::Barrel(b) => b.length(),
        });
        add(b.nodes, i.re, length, k);
    }
    let first = stage.net.branches.len();
    let high = stage.high_ports().last().map_or(0, |p| p.end);
    for (p, (&[plus, minus], i)) in stage.net.ports.iter().zip(ports).enumerate().skip(high) {
        add([minus, plus], i.re, 0.0, first + p);
    }
    out
}

/// An `f64` cost with a total order, for the heap.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cost(f64);

impl Eq for Cost {}

impl PartialOrd for Cost {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cost {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Edges of the cheapest route from `from` to `to`, with the node each
/// arrives at.
fn route(graph: &[Vec<Step>], from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut best = vec![f64::INFINITY; graph.len()];
    let mut came: Vec<Option<(usize, usize)>> = vec![None; graph.len()];
    let mut heap = BinaryHeap::from([(Reverse(Cost(0.0)), from)]);
    best[from] = 0.0;
    while let Some((Reverse(Cost(cost)), node)) = heap.pop() {
        if node == to {
            break;
        }
        if cost > best[node] {
            continue;
        }
        for &(next, step, edge) in &graph[node] {
            let total = cost + step;
            if total < best[next] {
                best[next] = total;
                came[next] = Some((node, edge));
                heap.push((Reverse(Cost(total)), next));
            }
        }
    }
    let (mut out, mut node) = (Vec::new(), to);
    while let Some((before, edge)) = came[node] {
        out.push((edge, node));
        node = before;
    }
    out.reverse();
    out
}

fn fragment_point(region: &Region, fragment: u32) -> PathPoint {
    let f = &region.mesh.fragments[fragment as usize];
    PathPoint {
        at: f.point_m,
        slice_key: region.model.planes[f.plane as usize].slice_key.clone(),
    }
}

/// The two ends of branch `k`, in the order of its nodes.
fn ends(stage: &Stage, k: usize) -> Option<[PathPoint; 2]> {
    match stage.origins[k] {
        Origin::Link { from, to, .. } => Some([from, to].map(|f| fragment_point(&stage.region, f))),
        Origin::Correction | Origin::Part => None,
        Origin::Barrel { .. } => {
            let Some(crate::Element::Barrel(b)) = stage.net.branches[k].element else {
                return None;
            };
            let [x, y] = b.centre();
            let slice = |z: f64| {
                let near =
                    |c: &&board_model::model::ConductorSlice| (c.mid_depth_m + z).abs() < 1e-9;
                let found = stage.region.model.conductors.iter().find(near);
                found.map_or_else(String::new, |c| c.key.clone())
            };
            Some(b.z().map(|z| PathPoint {
                at: [x, y],
                slice_key: slice(z),
            }))
        }
    }
}

/// The path most of the loop current takes, from the busiest switch's hot
/// pads through copper, capacitor and return to its other pads.
#[must_use]
pub fn path(stage: &Stage, answer: &Answer, currents: &[Complex64]) -> Vec<PathPoint> {
    let i = &answer.ports.i;
    let busiest = stage.high_ports().iter().cloned().flatten();
    let busiest = busiest.max_by(|&a, &b| i[a].re.total_cmp(&i[b].re));
    let Some(&[start, end]) = busiest.and_then(|k| stage.net.ports.get(k)) else {
        return Vec::new();
    };
    let graph = edges(stage, currents, &answer.ports.i);
    let mut out: Vec<PathPoint> = Vec::new();
    for (edge, node) in route(&graph, start, end) {
        let Some(branch) = stage.net.branches.get(edge) else {
            continue; // through a part: straight to its next pad
        };
        let Some([a, b]) = ends(stage, edge) else {
            continue;
        };
        let points = if branch.nodes[1] == node {
            [a, b]
        } else {
            [b, a]
        };
        for p in points {
            if out.last() != Some(&p) {
                out.push(p);
            }
        }
    }
    out
}
