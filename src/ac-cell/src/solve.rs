//! The circuit at each frequency: nodal admittance `Y = Σ y vvᵀ` over the
//! branches, one node grounded per connected piece of copper, and the port
//! matrix `Z = Bᵀ Y⁻¹ B` by sparse `LDLᵀ` on one symbolic analysis.
//!
//! A barrel or port reaches the cell circuit at its cavity sections'
//! centre nodes; the field between its own radius and the section is the
//! section's adapter ([`crate::network`]).

use crate::cells::Cells;
use crate::material::Stack;
use crate::policy::MU0;
use crate::structure::Structure;
use crate::system::{Net, System};
use sim_numerics::Complex64;
use sim_numerics::sparse::{Factorization, SparseColumns, SparseError, SymMatrix};
use std::collections::HashMap;
use std::sync::Arc;

/// The adapter's eighth of a square, already carried by the cell's own
/// section, and the least bracket an adapter is used at.
pub(crate) const ADAPTER_SECTION: f64 = 0.125;
pub(crate) const ADAPTER_MIN: f64 = 0.01;

/// A post between two layers (a port or a barrel): centre (m), radius
/// (m), layers (upper first), for a barrel its wall: length
/// (m), conductivity; and its layers' mid-plane depths (m; equal when not
/// known, which leaves out its rod inductance).
#[derive(Clone, Debug)]
pub struct Post {
    pub centre: [f64; 2],
    pub r: f64,
    pub layers: [usize; 2],
    pub wall: Option<(f64, f64)>,
    pub span: [f64; 2],
    /// A barrel section's plane connections at its shallower and deeper
    /// end: they cut its group's vertical coupling ([`crate::vias`]).
    pub planes: Option<[bool; 2]>,
}

/// The leaf holding `p` (m), by cell ownership ([`crate::cells::Cell::owns`]).
#[must_use]
pub fn locate(cells: &Cells, p: [f64; 2]) -> Option<usize> {
    cells.leaves.iter().position(|c| c.owns(p))
}

/// A lateral whose plate is a short at this `f`: `Z_s` times the `Z_m`
/// threshold below which a plate counts as a short.
const LATERAL_SHORT: f64 = 1e-5;

/// A lateral on a perfect plate (a distant reference): an ideal short,
/// held at this many ohms per square.
const PERFECT_SHORT: f64 = 1e-9;

/// The material between two layers, shared by the sweep's threads.
pub type StackFn<'a> = dyn Fn(usize, usize) -> Option<Stack> + Sync + 'a;

/// A branch: its nodes with signs, and how its admittance is made.
pub(crate) enum Kind {
    Shunt {
        pair: [usize; 2],
        area: f64,
        edge: f64,
    },
    Barrel {
        post: usize,
    },
    /// A plane's own path between two cells (a join,
    /// [`crate::structure::Lateral`]):
    /// a cavity `pair` holding its layer (`upper`: as that pair's upper
    /// plane) for the metal, and its `K`.
    Lateral {
        pair: [usize; 2],
        upper: bool,
        k: f64,
    },
    /// A fixed conductance (S).
    Fixed {
        y: f64,
    },
    /// A section's adapter ([`crate::network::Adapt`]).
    Adapter {
        pair: [usize; 2],
        bracket: f64,
    },
    /// An element of the prepared circuit, over its leaves
    /// ([`crate::prep`]).
    Net(crate::circuit::Val),
}

/// One leg of a section arm: its stack (index), `K`, leg inductance (H)
/// and layers.
pub(crate) struct Cav {
    pub stack: usize,
    pub k: f64,
    pub l: f64,
    pub layers: [usize; 2],
}

/// A section arm's leg and plane links `(layer, k)` ([`crate::series`]).
pub(crate) struct Group {
    pub cavs: Vec<Cav>,
    pub links: Vec<(usize, f64)>,
}

/// The assembled circuit, ready for any frequency.
pub struct Circuit<'a> {
    branches: Vec<(Vec<(u32, f64)>, Kind)>,
    stacks: Vec<Stack>,
    /// Matrix index of each node (`u32::MAX`: grounded).
    index: Vec<u32>,
    /// What the sweep solves.
    pub(crate) on: System,
    stack: &'a crate::solve::StackFn<'a>,
    posts: Vec<Post>,
    /// Each port: its posts (in series) and sign.
    chains: Vec<(Vec<usize>, f64)>,
    /// Coupled via groups of two or more sections: their posts and partial
    /// inductance matrix ([`crate::vias`]).
    vias: Vec<(Vec<usize>, Vec<Vec<f64>>)>,
    /// The prepared circuit's leaf admittances ([`Kind::Net`]).
    leaves: Vec<crate::prep::Leaf>,
    /// Each structure node's prepared node.
    alias: Vec<u32>,
}

impl<'a> Circuit<'a> {
    /// The circuit of `s` with `ports` first, then `barrels`; `stack(i, j)`
    /// is the material between layers `i` and `j`. The matrix has room for
    /// parts on the chains `stamped` ([`Circuit::z_loaded`]).
    ///
    /// # Errors
    /// A post outside every cell or off its layers' copper, or the pattern.
    pub fn new(
        cells: &Cells,
        s: &Structure,
        (ports, barrels): (&[Post], &[Post]),
        (chains, stamped): (Chains, &[usize]),
        stack: &'a crate::solve::StackFn<'a>,
        short_at: Option<f64>,
    ) -> Result<Self, SparseError> {
        let posts: Vec<Post> = ports.iter().chain(barrels).cloned().collect();
        let at = crate::contact::place(cells, s, &posts, ports.len())?;
        let parts = crate::prep::Parts {
            cells,
            s,
            posts: &posts,
            ports: ports.len(),
            at: &at,
            chains: &chains,
            stack,
            short_at,
        };
        let p = crate::prep::passes(&parts)?;
        let (branches, stacks, vias) = (p.branches, p.stacks, p.vias);
        let (index, inc) = (p.index, p.inc);
        let windings: Vec<&[(u32, f64)]> = vias
            .iter()
            .flat_map(|g| g.0.iter().map(|&k| inc[k].as_slice()))
            .collect();
        let floating = crate::floating::pieces((&branches, &p.leaves), &windings, &index);
        // the plate joins' side nodes as offsets, the floating copper on its
        // common voltages
        let basis =
            crate::offsets::Offsets::new(&branches, &p.leaves, &index).with_commons(floating);
        let on = System::new(
            &Net {
                branches: &branches,
                inc: &inc,
                vias: &vias,
                chains: &chains,
                stamped,
                index: &index,
                unknowns: p.unknowns,
            },
            basis,
        )?;
        Ok(Self {
            branches,
            stacks,
            index,
            on,
            stack,
            posts,
            chains,
            vias,
            leaves: p.leaves,
            alias: p.alias,
        })
    }

    /// The voltage of the structure's `node` from the solution `x` (zero:
    /// grounded).
    pub(crate) fn voltage(&self, node: u32, x: &[Complex64]) -> Complex64 {
        let node = self.alias.get(node as usize).copied().unwrap_or(node);
        self.on.voltage(node, (&self.index, x))
    }

    /// The coupled via groups (two or more sections) and the sections in
    /// them.
    #[must_use]
    pub fn via_groups(&self) -> [usize; 2] {
        [self.vias.len(), self.vias.iter().map(|g| g.0.len()).sum()]
    }

    /// Unknowns of the nodal system.
    #[must_use]
    pub fn unknowns(&self) -> usize {
        self.on.sym.pattern().n()
    }

    /// Bytes one frequency point of this circuit holds while it is solved
    /// (an estimate): the assembled matrix, its factor and the solution of
    /// every port column.
    #[must_use]
    pub fn point_bytes(&self) -> u64 {
        let entry = size_of::<Complex64>() + size_of::<usize>();
        let matrix = self.on.sym.pattern().nnz_lower() * entry;
        matrix as u64 + self.on.sym.bytes(self.on.b.ncols())
    }

    fn admittance(
        &self,
        kind: &Kind,
        w: f64,
        cache: &mut HashMap<[usize; 2], Option<Stack>>,
    ) -> Complex64 {
        let zero = Complex64::new(0.0, 0.0);
        match *kind {
            Kind::Shunt { pair, area, edge } => {
                crate::assembly::pair_stack(self.stack, cache, pair).map_or(zero, |s| {
                    Complex64::new(0.0, w) * s.eps(w) / s.h
                        * (area + edge * crate::series::fringe_width(s))
                })
            }
            Kind::Barrel { post } => 1.0 / (self.wall(post, w) + self.rod(post, w)),
            Kind::Lateral { pair, upper, k } => {
                crate::assembly::pair_stack(self.stack, cache, pair).map_or(zero, |s| {
                    let (zs, zm) = crate::series::metal(s, usize::from(!upper), w);
                    // a plate whose mutual impedance is negligible is a short:
                    // held at the threshold it counts as one at
                    let z = if zm.norm() > 0.0 {
                        zm
                    } else if zs.norm() > 0.0 {
                        zs * LATERAL_SHORT
                    } else {
                        Complex64::new(PERFECT_SHORT, 0.0)
                    };
                    1.0 / (z * k)
                })
            }
            Kind::Fixed { y } => Complex64::new(y, 0.0),
            // evaluated over the leaves ([`Self::leaf_values`])
            Kind::Net(_) => zero,
            Kind::Adapter { pair, bracket } => crate::assembly::pair_stack(self.stack, cache, pair)
                .map_or(zero, |s| {
                    let z_sq = crate::series::metal(s, 0, w).0
                        + crate::series::metal(s, 1, w).0
                        + Complex64::new(0.0, w * MU0 * s.h);
                    1.0 / (z_sq * bracket)
                }),
        }
    }

    /// A barrel's wall impedance (zero for a port's post).
    fn wall(&self, k: usize, w: f64) -> Complex64 {
        wall(&self.posts[k], w)
    }

    /// A section's rod self impedance `jω F(l, r)`.
    fn rod(&self, k: usize, w: f64) -> Complex64 {
        let p = &self.posts[k];
        Complex64::new(
            0.0,
            w * crate::vias::rod((p.span[1] - p.span[0]).abs(), p.r),
        )
    }

    /// Via group `(posts, L)`'s impedance matrix at `w`.
    fn via_z(&self, (posts, l): &(Vec<usize>, Vec<Vec<f64>>), w: f64) -> Vec<Vec<Complex64>> {
        posts
            .iter()
            .enumerate()
            .map(|(a, &pa)| {
                posts
                    .iter()
                    .enumerate()
                    .map(|(b, &pb)| {
                        let mut z = Complex64::new(0.0, w * l[a][b]);
                        if pa == pb {
                            z += self.wall(pa, w);
                        }
                        z
                    })
                    .collect()
            })
            .collect()
    }

    /// Group `g`'s impedance matrix on its cavity voltages at `w`.
    fn group_z(&self, g: &Group, w: f64) -> Vec<Vec<Complex64>> {
        let legs: Vec<crate::series::Leg> = g
            .cavs
            .iter()
            .map(|c| crate::series::Leg {
                stack: &self.stacks[c.stack],
                k: c.k,
                l: c.l,
                layers: c.layers,
            })
            .collect();
        crate::series::group_z(&legs, &g.links, w)
    }

    /// Stamps a multiport element: admittance `y` on elements whose
    /// voltages are `Σ s V` over `terms`.
    fn stamp(
        &self,
        a: &mut SymMatrix,
        terms: &[Vec<(u32, f64)>],
        y: &[Vec<Complex64>],
    ) -> Result<(), SparseError> {
        for (c, tc) in terms.iter().enumerate() {
            for (d, td) in terms.iter().enumerate() {
                self.stamp_pair(a, tc, td, y[c][d])?;
            }
        }
        Ok(())
    }

    /// Stamps the admittance `y` between two elements' terms, upper
    /// triangle only.
    fn stamp_pair(
        &self,
        a: &mut SymMatrix,
        tc: &[(u32, f64)],
        td: &[(u32, f64)],
        y: Complex64,
    ) -> Result<(), SparseError> {
        for &(p, sp) in tc {
            for &(q, sq) in td {
                let (ip, iq) = (self.index[p as usize], self.index[q as usize]);
                if ip != u32::MAX && iq != u32::MAX && ip <= iq {
                    a.add(ip as usize, iq as usize, y * sp * sq)?;
                }
            }
        }
        Ok(())
    }

    /// The prepared circuit's leaf admittances at `w`.
    fn leaf_values(&self, w: f64) -> Vec<Complex64> {
        crate::assembly::par_chunks(self.leaves.len(), &|range| {
            let mut cache = HashMap::new();
            self.leaves[range]
                .iter()
                .map(|l| match l {
                    crate::prep::Leaf::Kind(k) => self.admittance(k, w, &mut cache),
                    crate::prep::Leaf::Arm(g) => crate::series::invert(self.group_z(g, w))
                        .and_then(|y| y.first().and_then(|r| r.first()).copied())
                        .unwrap_or_default(),
                })
                .collect()
        })
    }

    /// The nodal matrix at `f` (Hz): the branches' admittances, evaluated in
    /// parallel, scattered into their precomputed slots.
    ///
    /// # Errors
    /// `f` not positive: a floating conductor's voltage has no value at DC.
    pub(crate) fn assemble(&self, f: f64) -> Result<SymMatrix, SparseError> {
        if f <= 0.0 || f.is_nan() {
            return Err(SparseError::Backend(format!(
                "no solution at {f} Hz: floating copper has no voltage at DC"
            )));
        }
        let (on, w) = (&self.on, std::f64::consts::TAU * f);
        let mut a = SymMatrix::zeros(Arc::clone(on.sym.pattern()));
        let leaf = self.leaf_values(w);
        let ys = crate::assembly::par_chunks(self.branches.len(), &|range| {
            let mut cache = HashMap::new();
            self.branches[range]
                .iter()
                .map(|(_, kind)| match kind {
                    Kind::Net(val) => val.eval(&leaf),
                    _ => self.admittance(kind, w, &mut cache),
                })
                .collect()
        });
        let (ptr, entries) = &on.scatter;
        let values = a.values_mut();
        for (k, y) in ys.iter().enumerate() {
            for &(slot, sign) in &entries[ptr[k]..ptr[k + 1]] {
                values[slot] += y * sign;
            }
        }
        for (tie, z) in &on.ties {
            tie.put(values, Some(Complex64::new(*z, 0.0)));
        }
        for (_, part) in &on.parts {
            part.put(values, None);
        }
        for g in &self.vias {
            if let Some(y) = crate::series::invert(self.via_z(g, w)) {
                let terms: Vec<Vec<(u32, f64)>> = g.0.iter().map(|&k| on.inc[k].clone()).collect();
                self.stamp(&mut a, &terms, &y)?;
            }
        }
        Ok(a)
    }

    /// The port matrix at `f` (Hz), row-major `p × p`.
    ///
    /// # Errors
    /// A zero pivot.
    pub fn z(&self, f: f64) -> Result<Vec<Complex64>, SparseError> {
        let all: Vec<usize> = (0..self.chains.len()).collect();
        self.z_loaded(f, &all, &[])
    }

    /// Port `k`'s own series impedance at `f`: each post's rod, seen
    /// through the chain's weight. The port matrix adds it to the nodal
    /// solve's.
    pub(crate) fn series(&self, k: usize, f: f64) -> Complex64 {
        let w = std::f64::consts::TAU * f;
        let (posts, weight) = &self.chains[k];
        posts
            .iter()
            .map(|&post| self.rod(post, w) * (weight * weight))
            .sum()
    }

    /// The port matrix over the ports `keep` at `f` (Hz), row-major, with
    /// `parts` across other ports, each its port and impedance (not finite:
    /// open). Only `keep`'s columns are solved.
    ///
    /// # Errors
    /// A singular matrix, or a part on a port without room for one.
    pub(crate) fn z_loaded(
        &self,
        f: f64,
        keep: &[usize],
        parts: &[(usize, Complex64)],
    ) -> Result<Vec<Complex64>, SparseError> {
        let on = &self.on;
        let mut a = self.assemble(f)?;
        for &(k, z) in parts {
            let part = on.parts.iter().find(|p| p.0 == k);
            let (_, part) = part.ok_or(SparseError::NotInPattern { row: k, column: k })?;
            // the port's own impedance is in series
            part.put(
                a.values_mut(),
                Some(z + self.series(k, f)).filter(|z| z.is_finite()),
            );
        }
        let fz = Factorization::new(&on.sym, &a)?;
        let cols: Vec<Vec<(usize, Complex64)>> = keep
            .iter()
            .map(|&k| {
                let (rows, vals) = on.b.column(k);
                rows.iter().copied().zip(vals.iter().copied()).collect()
            })
            .collect();
        let b = SparseColumns::new(a.n(), &cols)?;
        let mut z = crate::refine::port_matrix(&fz, &a, &b)?;
        for (i, &k) in keep.iter().enumerate() {
            z[i * keep.len() + i] += self.series(k, f);
        }
        Ok(z)
    }
}

/// Port chains: each its posts and weight.
pub type Chains = Vec<(Vec<usize>, f64)>;

/// The series and shunt branches of the cells.
pub(crate) fn cell_branches(s: &Structure) -> Vec<(Vec<(u32, f64)>, Kind)> {
    let mut out: Vec<(Vec<(u32, f64)>, Kind)> = Vec::new();
    // per layer, a cavity holding it (its metal for the laterals)
    let mut holder: HashMap<usize, ([usize; 2], bool)> = HashMap::new();
    for sh in &s.shunts {
        holder.entry(sh.layers[0]).or_insert((sh.layers, true));
        holder.entry(sh.layers[1]).or_insert((sh.layers, false));
    }
    for (nodes, y) in &s.fixed {
        out.push((nodes.clone(), Kind::Fixed { y: *y }));
    }
    for j in &s.sn.joins {
        if let Some(&(pair, upper)) = holder.get(&j.layer) {
            out.push((
                vec![(j.nodes[0], 1.0), (j.nodes[1], -1.0)],
                Kind::Lateral {
                    pair,
                    upper,
                    k: j.k,
                },
            ));
        }
    }
    for a in &s.sn.adapters {
        out.push((
            vec![(a.nodes[0], 1.0), (a.nodes[1], -1.0)],
            Kind::Adapter {
                pair: a.layers,
                bracket: a.bracket,
            },
        ));
    }
    for sh in &s.shunts {
        out.push((
            vec![(sh.p5.unwrap_or(sh.nodes[0]), 1.0), (sh.nodes[1], -1.0)],
            Kind::Shunt {
                pair: sh.layers,
                area: sh.area,
                edge: sh.edge,
            },
        ));
    }
    out
}

/// Post `p`'s wall impedance (zero for a port's post): per square of the
/// barrel's surface ([`rod_wall`]), times `l / 2πr`.
#[must_use]
pub fn wall(p: &Post, w: f64) -> Complex64 {
    p.wall.map_or(Complex64::new(0.0, 0.0), |(len, sigma)| {
        rod_wall(p.r, sigma, w) * len / (std::f64::consts::TAU * p.r)
    })
}

/// The solid-rod wall per square of the barrel's surface:
/// the solid rod's DC resistance `2ρ/r` (`ρl/πr²` once scaled by
/// `l/2πr`) plus the wave impedance of an infinitely thick wall,
/// `(1+j)√(ωμ₀ρ/2)`; the plating thickness does not enter.
fn rod_wall(r: f64, sigma: f64, w: f64) -> Complex64 {
    let rho = 1.0 / sigma;
    let wave = (w * MU0 * rho / 2.0).sqrt();
    Complex64::new(2.0 * rho / r + wave, wave)
}
