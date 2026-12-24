//! The thermal network: nodes with heat capacity and sources, linear
//! conductances between nodes, linear ties to fixed temperatures, and
//! exposed surfaces whose coefficient depends on temperature (convection
//! correlations, radiation).
//!
//! The steady balance at node `i` is
//! `sum_j G_ij (T_j - T_i) + sum_s G_s (T_s - T_i) + q_i = 0`, i.e.
//! `K T = q + sum_s G_s T_s` with `K` the weighted graph Laplacian plus the
//! tie conductances on the diagonal. `K` is symmetric positive definite once
//! every connected group of nodes has a tie or a surface (validated by
//! [`Network::check_grounded`]).
//!
//! [`Network::system`] writes `-K` and `-rhs`, as the DC engine writes its
//! systems.

use crate::boundary::{Convection, Orientation};
use crate::direct::{Factor, Places};
use crate::error::ThermalError;
use dc_grid::network::System;
use rayon::prelude::*;

/// A conductance between two nodes, W/K.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    pub conductance_w_per_k: f64,
}

/// A fixed conductance from a node to a fixed temperature (a mount, a
/// sink, or a convection coefficient that does not depend on temperature).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Tie {
    pub node: usize,
    pub conductance_w_per_k: f64,
    pub temperature_c: f64,
}

/// Which exposed face a surface lies on.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum Face {
    Top,
    Bottom,
    Edge,
    /// A component case facing the air above the top
    /// face.
    Case,
    /// The same below the bottom face.
    CaseBottom,
}

/// One face of a part's case. Air rises off a small part in a thinner layer
/// than off a whole board, so it cools it better.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CaseFace {
    /// The face away from the board, `[x, y]`, m.
    Outer { size_m: [f64; 2] },
    /// The four sides, taken as upright.
    Sides { height_m: f64 },
}

impl CaseFace {
    /// How air rises off this face where it rises off the board as
    /// `orientation` says.
    #[must_use]
    pub fn natural(&self, orientation: Orientation) -> Convection {
        let (orientation, length_m) = match (self, orientation) {
            (Self::Sides { height_m }, _) => (Orientation::Vertical, *height_m),
            (Self::Outer { size_m: [x, y] }, Orientation::Vertical) => {
                (orientation, (x * y).sqrt())
            }
            (Self::Outer { size_m: [x, y] }, _) => (orientation, x * y / (2.0 * (x + y))),
        };
        Convection::Natural {
            orientation,
            length_m,
        }
    }
}

/// An exposed surface on a node: area and the face it belongs to. Its
/// coefficient comes from the face's boundary at the surface temperature.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Surface {
    pub node: usize,
    pub face: Face,
    pub area_m2: f64,
    /// The surface's own emissivity; `None`: its face's.
    #[serde(default)]
    pub emissivity: Option<f64>,
    /// The size air sees when the surface is a part's case; `None`: its face's.
    #[serde(default)]
    pub own: Option<CaseFace>,
    /// Conductance from the node to the surface itself (half a row of
    /// conduction), W/K; `f64::INFINITY` when the node sits on the surface.
    pub inner_w_per_k: f64,
}

/// The assembled thermal network.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Network {
    pub nodes: usize,
    pub links: Vec<Link>,
    /// Negative symmetric couplings: the fine-to-fine corrections at the
    /// hanging faces of a refined mesh ([`crate::assemble`]). They carry no
    /// heat path of their own, so [`Self::check_grounded`] ignores them.
    #[serde(default)]
    pub corrections: Vec<Link>,
    pub ties: Vec<Tie>,
    pub surfaces: Vec<Surface>,
    /// Heat capacity per node, J/K.
    pub capacity_j_per_k: Vec<f64>,
    /// Fixed heat input per node, W.
    pub source_w: Vec<f64>,
}

impl Network {
    /// An empty network of `nodes` nodes.
    #[must_use]
    pub fn new(nodes: usize) -> Self {
        Self {
            nodes,
            capacity_j_per_k: vec![0.0; nodes],
            source_w: vec![0.0; nodes],
            ..Self::default()
        }
    }

    /// Adds a node and returns its index.
    pub fn add_node(&mut self) -> usize {
        self.nodes += 1;
        self.capacity_j_per_k.push(0.0);
        self.source_w.push(0.0);
        self.nodes - 1
    }

    /// Adds a positive finite conductance between distinct nodes; others
    /// are ignored.
    pub fn link(&mut self, a: usize, b: usize, conductance_w_per_k: f64) {
        if a != b && conductance_w_per_k.is_finite() && conductance_w_per_k > 0.0 {
            self.links.push(Link {
                a,
                b,
                conductance_w_per_k,
            });
        }
    }

    /// Adds a negative symmetric coupling of magnitude `conductance_w_per_k`
    /// between distinct nodes (a hanging-face correction); non-positive or
    /// non-finite magnitudes are ignored.
    pub fn correct(&mut self, a: usize, b: usize, conductance_w_per_k: f64) {
        if a != b && conductance_w_per_k.is_finite() && conductance_w_per_k > 0.0 {
            self.corrections.push(Link {
                a,
                b,
                conductance_w_per_k: -conductance_w_per_k,
            });
        }
    }

    /// Adds a tie to a fixed temperature.
    pub fn tie(&mut self, node: usize, conductance_w_per_k: f64, temperature_c: f64) {
        if conductance_w_per_k.is_finite() && conductance_w_per_k > 0.0 {
            self.ties.push(Tie {
                node,
                conductance_w_per_k,
                temperature_c,
            });
        }
    }

    /// Fails when some connected group of nodes has no tie and no surface:
    /// heat could not leave it and the matrix would be singular.
    ///
    /// # Errors
    /// [`ThermalError::NoHeatPath`].
    pub fn check_grounded(
        &self,
        surface_live: impl Fn(&Surface) -> bool,
    ) -> Result<(), ThermalError> {
        let mut parent: Vec<usize> = (0..self.nodes).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for l in &self.links {
            let (a, b) = (root(&mut parent, l.a), root(&mut parent, l.b));
            parent[a] = b;
        }
        let mut grounded = vec![false; self.nodes];
        let tied = self.ties.iter().map(|t| t.node);
        let open = self
            .surfaces
            .iter()
            .filter(|s| surface_live(s))
            .map(|s| s.node);
        for node in tied.chain(open) {
            let r = root(&mut parent, node);
            grounded[r] = true;
        }
        let floating = (0..self.nodes)
            .filter(|&i| {
                let r = root(&mut parent, i);
                !grounded[r]
            })
            .count();
        if floating > 0 {
            return Err(ThermalError::NoHeatPath { floating });
        }
        Ok(())
    }

    /// The linear system `K T = q + G_tie T_tie + extra` with `extra` the
    /// per-node extra diagonal conductance and its temperature (linearised
    /// surfaces, transient mass terms), negated.
    #[must_use]
    pub fn system(&self, extra: &[(f64, f64)], source_w: &[f64]) -> System {
        let mut linear = Linear::new(self);
        linear.set(extra, source_w);
        linear.system
    }

    /// Heat flowing out through the ties at `temperature_c`, W.
    #[must_use]
    pub fn tie_loss_w(&self, temperature_c: &[f64]) -> f64 {
        self.ties
            .iter()
            .map(|t| t.conductance_w_per_k * (temperature_c[t.node] - t.temperature_c))
            .sum()
    }
}

/// A network's linear system ([`Network::system`]), its entries put in place
/// once: other boundary coefficients change only the diagonal and the
/// right-hand side.
pub struct Linear {
    /// Without the extra conductances and the sources until [`Self::set`].
    pub system: System,
    /// Each node's diagonal entry; every node has one.
    pub diagonal: Vec<usize>,
    /// The diagonal and the right-hand side of the links and ties alone.
    own: Vec<(f64, f64)>,
}

impl Linear {
    #[must_use]
    pub fn new(net: &Network) -> Self {
        let mut entries: Vec<_> = (0..net.nodes).map(|i| (i, i, 0.0)).collect();
        entries.reserve(4 * net.links.len());
        let mut rhs = vec![0.0; net.nodes];
        for l in net.links.iter().chain(&net.corrections) {
            let g = l.conductance_w_per_k;
            entries.push((l.a, l.a, -g));
            entries.push((l.b, l.b, -g));
            entries.push((l.a, l.b, g));
            entries.push((l.b, l.a, g));
        }
        for t in &net.ties {
            entries.push((t.node, t.node, -t.conductance_w_per_k));
            rhs[t.node] -= t.conductance_w_per_k * t.temperature_c;
        }
        let entries = merge(net.nodes, &entries);
        let mut diagonal = vec![0; net.nodes];
        for (at, entry) in entries.iter().enumerate() {
            if entry.0 == entry.1 {
                diagonal[entry.0] = at;
            }
        }
        let own = diagonal.iter().zip(&rhs);
        Self {
            own: own.map(|(&at, &rhs)| (entries[at].2, rhs)).collect(),
            system: System {
                size: net.nodes,
                entries,
                rhs,
            },
            diagonal,
        }
    }

    /// Sets the extra conductances and the sources ([`Network::system`]).
    pub fn set(&mut self, extra: &[(f64, f64)], source_w: &[f64]) {
        let none = std::iter::repeat(&(0.0, 0.0));
        let terms = self.own.iter().zip(source_w).zip(extra.iter().chain(none));
        for (node, ((own, q), &(g, t))) in terms.enumerate() {
            self.system.entries[self.diagonal[node]].2 = own.0 - g;
            self.system.rhs[node] = own.1 - q - g * t;
        }
    }
}

/// Sorts triplets by column then row and sums duplicates, in their order.
fn merge(size: usize, entries: &[(usize, usize, f64)]) -> Vec<(usize, usize, f64)> {
    let mut start = vec![0; size + 1];
    for &(_, column, _) in entries {
        start[column + 1] += 1;
    }
    for column in 0..size {
        start[column + 1] += start[column];
    }
    let mut placed = vec![(0, 0.0); entries.len()];
    let mut next = start.clone();
    for &(row, column, value) in entries {
        placed[next[column]] = (row, value);
        next[column] += 1;
    }
    let mut out: Vec<(usize, usize, f64)> = Vec::with_capacity(entries.len());
    for column in 0..size {
        let own = &mut placed[start[column]..start[column + 1]];
        own.sort_by_key(|e| e.0);
        for &(row, value) in own.iter() {
            match out.last_mut() {
                Some(last) if last.0 == row && last.1 == column => last.2 += value,
                _ => out.push((row, column, value)),
            }
        }
    }
    out
}

/// A factored system that solves for any right-hand side, with up to two
/// steps of iterative refinement on the residual (the stiff copper links
/// next to small boundary conductances otherwise cost several digits of the
/// heat balance).
pub struct Solver {
    entries: Vec<(usize, usize, f64)>,
    factor: Factor,
}

impl Solver {
    /// Factors `system`'s matrix.
    ///
    /// # Errors
    /// [`ThermalError::Factor`].
    pub fn new(system: &System) -> Result<Self, ThermalError> {
        Ok(Self {
            factor: Places::new(system)?.factor(system)?,
            entries: system.entries.clone(),
        })
    }

    /// Solves for `rhs` (negated, as [`Network::system`] writes it).
    ///
    /// # Errors
    /// [`ThermalError::Factor`].
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, ThermalError> {
        let mut x = self.factor.solve(rhs)?;
        let norm = largest(rhs);
        for _ in 0..2 {
            let mut r = multiply(&self.entries, &x);
            r.iter_mut().zip(rhs).for_each(|(r, b)| *r = b - *r);
            if largest(&r) <= 1e-15 * norm {
                break;
            }
            let dx = self.factor.solve(&r)?;
            x.iter_mut().zip(&dx).for_each(|(a, d)| *a += d);
        }
        Ok(x)
    }

    /// Solves `system`, a matrix near this one (other boundary coefficients
    /// on its diagonal), by conjugate gradients from `start` with this
    /// factorisation as the preconditioner, for one or more right-hand sides
    /// one after the other in `system.rhs`. `None` when one has not reached
    /// [`CG_TOLERANCE`] in [`CG_LIMIT`] steps: factor `system` then.
    ///
    /// # Errors
    /// [`ThermalError::Factor`].
    pub fn near(&self, system: &System, start: &[f64]) -> Result<Option<Vec<f64>>, ThermalError> {
        if self.entries.len() != system.entries.len() || start.len() != system.rhs.len() {
            return Ok(None);
        }
        let (n, entries) = (system.size, &system.entries);
        let mut left: Vec<Descent> = system
            .rhs
            .par_chunks(n)
            .zip(start.par_chunks(n))
            .enumerate()
            .map(|(at, (rhs, x))| Descent::new(at, entries, (rhs, x)))
            .collect();
        let mut solved = vec![0.0; start.len()];
        for _ in 0..CG_LIMIT {
            left.retain(|d| {
                let there = largest(&d.r) <= d.goal;
                if there {
                    solved[d.at * n..][..n].copy_from_slice(&d.x);
                }
                !there
            });
            if left.is_empty() {
                return Ok(Some(solved));
            }
            let r: Vec<f64> = left.iter().flat_map(|d| d.r.iter().copied()).collect();
            let z = self.factor.solve(&r)?;
            let steps = left.par_iter_mut().zip(z.par_chunks(n));
            if !steps.all(|(d, z)| d.step(entries, z)) {
                return Ok(None);
            }
        }
        Ok(None)
    }
}

/// Conjugate gradients on one right-hand side, the `at`-th.
struct Descent {
    at: usize,
    x: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    rz: f64,
    /// The largest residual entry to stop at.
    goal: f64,
}

impl Descent {
    fn new(at: usize, entries: &[(usize, usize, f64)], (rhs, start): (&[f64], &[f64])) -> Self {
        let mut r = multiply(entries, start);
        r.iter_mut().zip(rhs).for_each(|(r, b)| *r = b - *r);
        // Below the rounding of `K x` itself no step makes headway.
        let mut terms = vec![0.0; r.len()];
        for &(row, column, value) in entries {
            terms[row] += (value * start[column]).abs();
        }
        let rounding = CG_ROUNDING * f64::EPSILON * largest(&terms);
        Self {
            at,
            x: start.to_vec(),
            r,
            p: Vec::new(),
            rz: 0.0,
            goal: (CG_TOLERANCE * largest(rhs)).max(rounding),
        }
    }

    /// One step, `z` the residual through the preconditioner; whether there
    /// is one.
    fn step(&mut self, entries: &[(usize, usize, f64)], z: &[f64]) -> bool {
        let next = dot(&self.r, z);
        if self.p.is_empty() {
            self.p = z.to_vec();
        } else {
            let beta = next / self.rz;
            let old = self.p.iter_mut().zip(z);
            old.for_each(|(p, z)| *p = z + beta * *p);
        }
        self.rz = next;
        let kp = multiply(entries, &self.p);
        let step = self.rz / dot(&self.p, &kp);
        if !step.is_finite() {
            return false;
        }
        let (x, r) = (self.x.iter_mut(), self.r.iter_mut());
        x.zip(&self.p).for_each(|(x, p)| *x += step * p);
        r.zip(&kp).for_each(|(r, k)| *r -= step * k);
        true
    }
}

/// Residual, as a share of the largest right-hand side entry, at which
/// [`Solver::near`] stops: 1e-11 keeps the heat balance of a board well
/// inside the 1e-6 the result promises.
pub const CG_TOLERANCE: f64 = 1e-11;
/// Roundings of a row's largest sum the residual cannot get below: about the
/// seven to a few dozen entries of a row.
pub const CG_ROUNDING: f64 = 16.0;
/// Steps after which a new factorisation is cheaper.
pub const CG_LIMIT: usize = 25;

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `K x` for the matrix of `entries`.
pub(crate) fn multiply(entries: &[(usize, usize, f64)], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for &(row, column, value) in entries {
        y[row] += value * x[column];
    }
    y
}
