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
use std::sync::{Arc, Mutex};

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

/// Precomputed per-stack frequency quantities for one `w` (rad/s).
struct StackFreq {
    shunt_scale: Complex64,
    fringe: f64,
    lat_z: [Complex64; 2],
    adapter_z: Complex64,
    arm_face: Complex64,
}

impl StackFreq {
    fn of(s: &Stack, w: f64) -> Self {
        let (su, mu) = crate::series::metal(s, 0, w);
        let (sl, ml) = crate::series::metal(s, 1, w);
        let lat = |(zs, zm): (Complex64, Complex64)| {
            if zm.norm() > 0.0 {
                zm
            } else if zs.norm() > 0.0 {
                zs * LATERAL_SHORT
            } else {
                Complex64::new(PERFECT_SHORT, 0.0)
            }
        };
        Self {
            shunt_scale: Complex64::new(0.0, w) * s.eps(w) / s.h,
            fringe: crate::series::fringe_width(s),
            lat_z: [lat((su, mu)), lat((sl, ml))],
            adapter_z: su + sl + Complex64::new(0.0, w * MU0 * s.h),
            arm_face: su - mu + sl - ml,
        }
    }
}

/// Branch kind with its layer pair resolved to an index into `Circuit::stacks`.
enum EvalKind {
    Shunt {
        stack: Option<u32>,
        area: f64,
        edge: f64,
    },
    Barrel {
        post: usize,
    },
    Lateral {
        stack: Option<u32>,
        upper: bool,
        k: f64,
    },
    Fixed {
        y: f64,
    },
    Adapter {
        stack: Option<u32>,
        bracket: f64,
    },
    Net(crate::circuit::Val),
}

/// Leaf admittance with its layer pair resolved to an index into `Circuit::stacks`.
enum EvalLeaf {
    Kind(EvalKind),
    Arm1 { stack: u32, k: f64, l: f64 },
    Arm(Group),
}

/// Precomputed scatter entries `(c, d, slot, sign)` for one coupled via group.
type ViaScatter = Vec<(u32, u32, usize, f64)>;

/// Resolves `pair` into `stacks`, caching in `ids`.
fn stack_id(
    pair: [usize; 2],
    stacks: &mut Vec<Stack>,
    ids: &mut HashMap<[usize; 2], Option<u32>>,
    lookup: &StackFn<'_>,
) -> Option<u32> {
    *ids.entry(pair).or_insert_with(|| {
        lookup(pair[0], pair[1]).map(|st| {
            let id = stacks.len() as u32;
            stacks.push(st);
            id
        })
    })
}

fn eval_kind(
    kind: Kind,
    stacks: &mut Vec<Stack>,
    ids: &mut HashMap<[usize; 2], Option<u32>>,
    lookup: &StackFn<'_>,
) -> EvalKind {
    match kind {
        Kind::Shunt { pair, area, edge } => EvalKind::Shunt {
            stack: stack_id(pair, stacks, ids, lookup),
            area,
            edge,
        },
        Kind::Barrel { post } => EvalKind::Barrel { post },
        Kind::Lateral { pair, upper, k } => EvalKind::Lateral {
            stack: stack_id(pair, stacks, ids, lookup),
            upper,
            k,
        },
        Kind::Fixed { y } => EvalKind::Fixed { y },
        Kind::Adapter { pair, bracket } => EvalKind::Adapter {
            stack: stack_id(pair, stacks, ids, lookup),
            bracket,
        },
        Kind::Net(v) => EvalKind::Net(v),
    }
}

fn eval_leaf(
    leaf: crate::prep::Leaf,
    stacks: &mut Vec<Stack>,
    ids: &mut HashMap<[usize; 2], Option<u32>>,
    lookup: &StackFn<'_>,
) -> EvalLeaf {
    match leaf {
        crate::prep::Leaf::Kind(k) => EvalLeaf::Kind(eval_kind(k, stacks, ids, lookup)),
        crate::prep::Leaf::Arm(g) if g.cavs.len() == 1 && g.links.is_empty() => {
            let c = &g.cavs[0];
            EvalLeaf::Arm1 {
                stack: c.stack as u32,
                k: c.k,
                l: c.l,
            }
        }
        crate::prep::Leaf::Arm(g) => EvalLeaf::Arm(g),
    }
}

type TermSlice<'a> = &'a [(u32, f64)];

fn scatter_via_pair(
    (c, d): (usize, usize),
    (tc, td): (TermSlice<'_>, TermSlice<'_>),
    pattern: &sim_numerics::sparse::SymPattern,
    index: &[u32],
    entries: &mut ViaScatter,
) -> Result<(), SparseError> {
    for &(p, sp) in tc {
        let ip = index[p as usize];
        if ip == u32::MAX {
            continue;
        }
        for &(q, sq) in td {
            let iq = index[q as usize];
            if iq != u32::MAX && ip <= iq {
                let slot =
                    pattern
                        .slot(ip as usize, iq as usize)
                        .ok_or(SparseError::NotInPattern {
                            row: ip as usize,
                            column: iq as usize,
                        })?;
                entries.push((c as u32, d as u32, slot, sp * sq));
            }
        }
    }
    Ok(())
}

fn via_scatter_of(
    vias: &[(Vec<usize>, Vec<Vec<f64>>)],
    on: &System,
    index: &[u32],
) -> Result<Vec<ViaScatter>, SparseError> {
    let pattern = on.sym.pattern();
    let mut out = Vec::with_capacity(vias.len());
    for (posts, _) in vias {
        let mut entries = Vec::new();
        for (c, &pc) in posts.iter().enumerate() {
            for (d, &pd) in posts.iter().enumerate() {
                scatter_via_pair(
                    (c, d),
                    (&on.inc[pc], &on.inc[pd]),
                    pattern,
                    index,
                    &mut entries,
                )?;
            }
        }
        out.push(entries);
    }
    Ok(out)
}

/// The assembled circuit, ready for any frequency.
pub struct Circuit<'a> {
    branches: Vec<EvalKind>,
    stacks: Vec<Stack>,
    /// Matrix index of each node (`u32::MAX`: grounded).
    index: Vec<u32>,
    /// What the sweep solves.
    pub(crate) on: System,
    _stack: std::marker::PhantomData<&'a StackFn<'a>>,
    posts: Vec<Post>,
    /// Each port: its posts (in series) and sign.
    chains: Vec<(Vec<usize>, f64)>,
    /// Coupled via groups of two or more sections: their posts and partial
    /// inductance matrix ([`crate::vias`]).
    vias: Vec<(Vec<usize>, Vec<Vec<f64>>)>,
    /// Unsplit coupled via group count `[groups, sections]` for `Counts`.
    orig_via_groups: [usize; 2],
    via_scatter: Vec<ViaScatter>,
    /// The prepared circuit's leaf admittances ([`Kind::Net`]).
    leaves: Vec<EvalLeaf>,
    /// Each structure node's prepared node.
    alias: Vec<u32>,
    /// Lazily initialized optional GPU batch solver reused across sweep rounds.
    pub(crate) gpu: Mutex<crate::gpu_sweep::GpuState>,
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
        let (branches, mut stacks, vias) = (p.branches, p.stacks, p.vias);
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
        let via_scatter = via_scatter_of(&vias, &on, &index)?;
        let mut ids: HashMap<[usize; 2], Option<u32>> = HashMap::new();
        let leaves = p
            .leaves
            .into_iter()
            .map(|l| eval_leaf(l, &mut stacks, &mut ids, stack))
            .collect();
        let branches = branches
            .into_iter()
            .map(|(_, k)| eval_kind(k, &mut stacks, &mut ids, stack))
            .collect();
        Ok(Self {
            branches,
            stacks,
            index,
            on,
            _stack: std::marker::PhantomData,
            posts,
            chains,
            vias,
            orig_via_groups: p.orig_via_groups,
            via_scatter,
            leaves,
            alias: p.alias,
            gpu: Mutex::new(crate::gpu_sweep::GpuState::Uninit),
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
        self.orig_via_groups
    }

    /// Unknowns of the nodal system.
    #[must_use]
    pub fn unknowns(&self) -> usize {
        self.on.sym.pattern().n()
    }

    /// Resident bytes charged to the engine's memory budget by an initialized
    /// GPU batch solver on this circuit (0 when none is active).
    #[must_use]
    pub(crate) fn gpu_resident_bytes(&self) -> u64 {
        self.gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_budget_bytes()
    }

    /// Estimated resident bytes held by this circuit, its symbolic analysis,
    /// and any initialized GPU solver.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> u64 {
        let scatter = self.on.scatter.0.len() * size_of::<usize>()
            + self.on.scatter.1.len() * size_of::<(usize, f64)>();
        let pat = self.on.sym.pattern().nnz_lower() * size_of::<usize>()
            + self.on.sym.pattern().n() * size_of::<usize>();
        self.on.sym.resident_bytes() + (scatter + pat) as u64 + self.gpu_resident_bytes()
    }

    /// Estimated peak bytes one frequency-point worker holds while solving
    /// `open_ncols` open ports (without phantom dense buffers for stamped ports).
    #[must_use]
    pub(crate) fn point_bytes_for(&self, open_ncols: usize) -> u64 {
        let entry = size_of::<Complex64>() + size_of::<usize>();
        let matrix = self.on.sym.pattern().nnz_lower() * entry;
        matrix as u64 + self.on.sym.point_solver_bytes(open_ncols)
    }

    fn admittance(&self, kind: &EvalKind, w: f64, sf: &[StackFreq]) -> Complex64 {
        let zero = Complex64::new(0.0, 0.0);
        match *kind {
            EvalKind::Shunt { stack, area, edge } => stack.map_or(zero, |id| {
                let s = &sf[id as usize];
                s.shunt_scale * (area + edge * s.fringe)
            }),
            EvalKind::Barrel { post } => 1.0 / (self.wall(post, w) + self.rod(post, w)),
            EvalKind::Lateral { stack, upper, k } => stack.map_or(zero, |id| {
                1.0 / (sf[id as usize].lat_z[usize::from(!upper)] * k)
            }),
            EvalKind::Fixed { y } => Complex64::new(y, 0.0),
            EvalKind::Net(_) => zero,
            EvalKind::Adapter { stack, bracket } => {
                stack.map_or(zero, |id| 1.0 / (sf[id as usize].adapter_z * bracket))
            }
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

    /// The prepared circuit's leaf admittances at `w`.
    fn leaf_values(&self, w: f64, sf: &[StackFreq]) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        crate::assembly::par_chunks(self.leaves.len(), &|range, dst| {
            for (slot, l) in dst.iter_mut().zip(&self.leaves[range]) {
                *slot = match l {
                    EvalLeaf::Kind(k) => self.admittance(k, w, sf),
                    EvalLeaf::Arm1 { stack, k, l } => {
                        let z = sf[*stack as usize].arm_face * *k + Complex64::new(0.0, w * *l);
                        if z.norm() == 0.0 { zero } else { 1.0 / z }
                    }
                    EvalLeaf::Arm(g) => crate::series::invert(self.group_z(g, w))
                        .and_then(|y| y.first().and_then(|r| r.first()).copied())
                        .unwrap_or_default(),
                };
            }
        })
    }

    /// Builds a zeroed matrix on this circuit's pattern for reuse across
    /// frequencies.
    pub(crate) fn blank_matrix(&self) -> SymMatrix {
        SymMatrix::zeros(Arc::clone(self.on.sym.pattern()))
    }

    /// Scatters branch, tie, open-part, and coupled-via admittances into `values`.
    fn scatter_admittances(&self, ys: &[Complex64], w: f64, values: &mut [Complex64]) {
        let (ptr, entries) = &self.on.scatter;
        for (k, y) in ys.iter().enumerate() {
            for &(slot, sign) in &entries[ptr[k]..ptr[k + 1]] {
                values[slot] += y * sign;
            }
        }
        for (tie, z) in &self.on.ties {
            tie.put(values, Some(Complex64::new(*z, 0.0)));
        }
        for (_, part) in &self.on.parts {
            part.put(values, None);
        }
        for (g, sc) in self.vias.iter().zip(&self.via_scatter) {
            if let Some(y) = crate::series::invert(self.via_z(g, w)) {
                for &(c, d, slot, sign) in sc {
                    values[slot] += y[c as usize][d as usize] * sign;
                }
            }
        }
    }

    /// Assembles the nodal matrix at `f` (Hz) into `a`, clearing it first.
    ///
    /// # Errors
    /// `f` not positive: a floating conductor's voltage has no value at DC.
    pub(crate) fn assemble_into(&self, a: &mut SymMatrix, f: f64) -> Result<(), SparseError> {
        if f <= 0.0 || f.is_nan() {
            return Err(SparseError::Backend(format!(
                "no solution at {f} Hz: floating copper has no voltage at DC"
            )));
        }
        let w = std::f64::consts::TAU * f;
        a.clear();
        let sf: Vec<StackFreq> = self.stacks.iter().map(|s| StackFreq::of(s, w)).collect();
        let leaf = self.leaf_values(w, &sf);
        let ys = crate::assembly::par_chunks(self.branches.len(), &|range, dst| {
            for (slot, kind) in dst.iter_mut().zip(&self.branches[range]) {
                *slot = match kind {
                    EvalKind::Net(val) => val.eval(&leaf),
                    _ => self.admittance(kind, w, &sf),
                };
            }
        });
        self.scatter_admittances(&ys, w, a.values_mut());
        Ok(())
    }

    /// The nodal matrix at `f` (Hz): the branches' admittances, evaluated in
    /// parallel, scattered into their precomputed slots.
    ///
    /// # Errors
    /// `f` not positive: a floating conductor's voltage has no value at DC.
    pub(crate) fn assemble(&self, f: f64) -> Result<SymMatrix, SparseError> {
        let mut a = self.blank_matrix();
        self.assemble_into(&mut a, f)?;
        Ok(a)
    }

    /// Sparse right-hand-side columns for the ports `keep`, reusable across
    /// frequencies.
    pub(crate) fn columns_for(&self, keep: &[usize]) -> Result<SparseColumns, SparseError> {
        let cols: Vec<Vec<(usize, Complex64)>> = keep
            .iter()
            .map(|&k| {
                let (rows, vals) = self.on.b.column(k);
                rows.iter().copied().zip(vals.iter().copied()).collect()
            })
            .collect();
        SparseColumns::new(self.on.sym.pattern().n(), &cols)
    }

    /// The port matrix at `f` (Hz), row-major `p × p`.
    ///
    /// # Errors
    /// A zero pivot.
    #[cfg(test)]
    pub fn z(&self, f: f64) -> Result<Vec<Complex64>, SparseError> {
        let all: Vec<usize> = (0..self.chains.len()).collect();
        self.z_loaded(f, &all, &[])
    }

    /// The port matrix at `f` (Hz) together with the assembled matrix and its
    /// factor, for field runs that immediately solve for node voltages.
    ///
    /// # Errors
    /// A zero pivot.
    pub(crate) fn z_and_factor(
        &self,
        f: f64,
    ) -> Result<(Vec<Complex64>, SymMatrix, Factorization), SparseError> {
        let all: Vec<usize> = (0..self.chains.len()).collect();
        let a = self.assemble(f)?;
        let fz = Factorization::new(&self.on.sym, &a)?;
        let b = self.columns_for(&all)?;
        let mut z = crate::refine::port_matrix(&fz, &a, &b)?;
        for (i, &k) in all.iter().enumerate() {
            z[i * all.len() + i] += self.series(k, f);
        }
        Ok((z, a, fz))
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
}

use crate::woodbury::{DiffBasis, SolvePlan};

/// Per-set bare-first results and optional unconverged refinement error.
type BareFirstOut = (Vec<Option<Vec<Complex64>>>, Option<f64>);

impl<'a> Circuit<'a> {
    /// Builds reusable port RHS columns and optional bare-first differential
    /// Schur-complement plan for `sets` on this circuit.
    pub(crate) fn solve_plan(
        &self,
        sets: &[crate::components::Loads],
    ) -> Result<SolvePlan, SparseError> {
        let cols: Vec<SparseColumns> = sets
            .iter()
            .map(|l| self.columns_for(l.open()))
            .collect::<Result<_, _>>()?;
        let stamped: Vec<usize> = self.on.parts.iter().map(|&(k, _)| k).collect();
        let same_open = sets
            .first()
            .is_some_and(|first| sets.iter().all(|l| l.open() == first.open()));
        let bare_diff = if sets.len() >= 2
            && same_open
            && !stamped.is_empty()
            && stamped.len() <= crate::woodbury::MAX_PARTS
        {
            let common = self.on.basis.common_unknowns(&self.index);
            Some(DiffBasis::new(
                &self.on.b,
                sets[0].open(),
                &stamped,
                &common,
            )?)
        } else {
            None
        };
        Ok(SolvePlan { cols, bare_diff })
    }

    /// Factors or refactors `a` into `fac` and returns a reference to it.
    fn factor_into<'f>(
        &self,
        a: &SymMatrix,
        fac: &'f mut Option<Factorization>,
    ) -> Result<&'f Factorization, SparseError> {
        if let Some(existing) = fac.as_mut() {
            if let Err(e) = existing.refactor(&self.on.sym, a) {
                *fac = None;
                return Err(e);
            }
        } else {
            *fac = Some(Factorization::new(&self.on.sym, a)?);
        }
        fac.as_ref()
            .ok_or_else(|| SparseError::Backend("missing factor".into()))
    }

    /// Stamps `parts` into `a`, clearing any prior stamped parts first.
    fn stamp_parts(
        &self,
        f: f64,
        parts: &[(usize, Complex64)],
        a: &mut SymMatrix,
    ) -> Result<(), SparseError> {
        let values = a.values_mut();
        for (_, part) in &self.on.parts {
            part.put(values, None);
        }
        for &(k, z) in parts {
            let part = self.on.parts.iter().find(|p| p.0 == k);
            let (_, part) = part.ok_or(SparseError::NotInPattern { row: k, column: k })?;
            part.put(
                values,
                Some(z + self.series(k, f)).filter(|z| z.is_finite()),
            );
        }
        Ok(())
    }

    /// Stamps `parts` into `a`, factors or refactors into `fac`, and solves
    /// `keep` using pre-built `b`. Also returns `Some(worst)` when chunked
    /// iterative refinement did not converge.
    fn solve_one_set(
        &self,
        f: f64,
        (keep, b): (&[usize], &SparseColumns),
        parts: &[(usize, Complex64)],
        a: &mut SymMatrix,
        fac: &mut Option<Factorization>,
    ) -> Result<(Vec<Complex64>, Option<f64>), SparseError> {
        self.stamp_parts(f, parts, a)?;
        let fz = self.factor_into(a, fac)?;
        let (mut z, unconv) = crate::refine::port_matrix_checked(fz, a, b)?;
        for (i, &k) in keep.iter().enumerate() {
            z[i * keep.len() + i] += self.series(k, f);
        }
        Ok((z, unconv))
    }

    /// Active stamped parts `(pos_in_stamped, z_part + series)` with finite
    /// impedance for `l` at `f`.
    pub(crate) fn active_stamped(
        &self,
        f: f64,
        l: &crate::components::Loads,
        stamped: &[usize],
    ) -> Option<Vec<(usize, Complex64)>> {
        let w = std::f64::consts::TAU * f;
        let mut out = Vec::new();
        for (k, z) in l.impedances(w) {
            let pos = stamped.iter().position(|&s| s == k)?;
            let zt = z + self.series(k, f);
            if zt.is_finite() {
                out.push((pos, zt));
            }
        }
        Some(out)
    }

    /// Factors the bare matrix once and evaluates every part set in `sets`
    /// through the differential port-basis Schur complement, returning `None`
    /// only for sets whose accuracy guard requires a direct refactor.
    fn try_bare_first(
        &self,
        f: f64,
        sets: &[crate::components::Loads],
        plan: &SolvePlan,
        diff: &DiffBasis,
        (a, fac): (&mut SymMatrix, &mut Option<Factorization>),
    ) -> Result<BareFirstOut, SparseError> {
        let fz = self.factor_into(a, fac)?;
        let series_open: Vec<Complex64> =
            sets[0].open().iter().map(|&k| self.series(k, f)).collect();
        let solved = crate::refine::port_matrix_direct_diff(fz, a, &diff.b_diff)?;
        let Some((z_tilde, direct_err)) = solved else {
            let p = series_open.len();
            let mut out = vec![None; sets.len()];
            let mut unconv = None;
            for (slot, (l, b)) in out.iter_mut().zip(sets.iter().zip(&plan.cols)) {
                if l.loaded().is_empty() {
                    let (mut zb, err) = crate::refine::port_matrix_checked(fz, a, b)?;
                    unconv = crate::refine::merge_unconverged(unconv, err);
                    for (i, &s) in series_open.iter().enumerate() {
                        zb[i * p + i] += s;
                    }
                    *slot = Some(zb);
                }
            }
            return Ok((out, unconv));
        };
        let mut out = Vec::with_capacity(sets.len());
        for l in sets {
            let got = self
                .active_stamped(f, l, &diff.stamped)
                .and_then(|act| diff.bare_attach(&z_tilde, direct_err, &act, &series_open));
            out.push(got);
        }
        Ok((out, None))
    }

    /// Solves every part set at `f` (Hz) sharing one base assembly and
    /// reusing `a` and `fac` across sets and frequencies. Returns the per-set
    /// port matrices and `Some(worst)` when chunked iterative refinement did
    /// not converge.
    pub(crate) fn solve_sets_with(
        &self,
        f: f64,
        sets: &[crate::components::Loads],
        plan: &SolvePlan,
        a: &mut SymMatrix,
        fac: &mut Option<Factorization>,
    ) -> Result<(Vec<Vec<Complex64>>, Option<f64>), SparseError> {
        let w = std::f64::consts::TAU * f;
        self.assemble_into(a, f)?;
        if let Some(diff) = &plan.bare_diff {
            let (prelim, mut unconv) = self.try_bare_first(f, sets, plan, diff, (a, fac))?;
            let mut out = Vec::with_capacity(sets.len());
            for (slot, (l, b)) in prelim.into_iter().zip(sets.iter().zip(&plan.cols)) {
                match slot {
                    Some(z) => out.push(z),
                    None => {
                        let (z, err) =
                            self.solve_one_set(f, (l.open(), b), &l.impedances(w), a, fac)?;
                        unconv = crate::refine::merge_unconverged(unconv, err);
                        out.push(z);
                    }
                }
            }
            return Ok((out, unconv));
        }
        let mut out = Vec::with_capacity(sets.len());
        let mut unconv = None;
        for (l, b) in sets.iter().zip(&plan.cols) {
            let (z, err) = self.solve_one_set(f, (l.open(), b), &l.impedances(w), a, fac)?;
            unconv = crate::refine::merge_unconverged(unconv, err);
            out.push(z);
        }
        Ok((out, unconv))
    }

    /// The port matrix over the ports `keep` at `f` (Hz), row-major, with
    /// `parts` across other ports, each its port and impedance (not finite:
    /// open). Only `keep`'s columns are solved.
    ///
    /// # Errors
    /// A singular matrix, or a part on a port without room for one.
    #[cfg(test)]
    pub(crate) fn z_loaded(
        &self,
        f: f64,
        keep: &[usize],
        parts: &[(usize, Complex64)],
    ) -> Result<Vec<Complex64>, SparseError> {
        let mut a = self.assemble(f)?;
        let b = self.columns_for(keep)?;
        let mut fac = None;
        Ok(self
            .solve_one_set(f, (keep, &b), parts, &mut a, &mut fac)?
            .0)
    }
}

/// Port chains: each its posts and weight.
pub type Chains = Vec<(Vec<usize>, f64)>;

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
