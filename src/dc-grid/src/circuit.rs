//! The DC circuit on a mesh: conductor and barrel branches, source shunts,
//! signed current loads and the solve. Independent of the setup format, so tests drive it directly.

use crate::error::EngineError;
use crate::mesh::Mesh;
use crate::network::{self, Branch, Injection, Shunt, System};
use crate::regulate::{Regulation, Regulators, Sense, Solved};
use crate::settings::Unsupported;
use crate::solve::{Backend, Factorization};
use crate::sources::{self, Output, Stamps};
use board_model::model::{Barrel, BoardModel};
use sim_contracts::{Efficiency, OperatingPoint};
use std::f64::consts::{PI, TAU};

/// A set of pads by key (`REFDES.PAD`).
#[derive(Clone, Debug, PartialEq)]
pub struct PadSet {
    pub id: String,
    pub pads: Vec<String>,
}

/// A regulated supply at its pads.
#[derive(Clone, Debug, PartialEq)]
pub struct Supply {
    pub pads: PadSet,
    pub voltage_v: f64,
    /// Remote sense: the supply is adjusted to hold `voltage_v` there.
    pub sense: Option<Sense>,
    /// Return pads: the supply then floats between its pads and these (see
    /// [`sources`]); without them it is held against an ideal return.
    pub reference: Option<PadSet>,
}

/// A fixed current drawn equally over its pads, and returned equally over
/// its return pads when it has them.
#[derive(Clone, Debug, PartialEq)]
pub struct Draw {
    pub pads: PadSet,
    pub current_a: f64,
    pub reference: Option<PadSet>,
}

/// How a converter's input follows its output.
#[derive(Clone, Debug, PartialEq)]
pub enum Law {
    /// Input power is output power and what is lost by `efficiency`.
    Switching { efficiency: Efficiency },
    /// Input current is output current plus `quiescent_a`.
    Linear { quiescent_a: f64 },
    /// A part that joins the two rails with `ohm` (a shunt, a 0 Ω resistor):
    /// a branch from the draw's pads to the supply's, which holds no voltage.
    Link { ohm: f64 },
}

impl Law {
    /// Input current for an output of `v_out` at `i_out`, from an input at `v_in`.
    #[must_use]
    pub fn input_current(&self, v_out: f64, i_out: f64, v_in: f64) -> f64 {
        match self {
            Self::Switching { efficiency } => efficiency.input_a(&OperatingPoint {
                input_v: v_in,
                output_v: v_out,
                output_a: i_out,
            }),
            Self::Linear { quiescent_a } => i_out + quiescent_a,
            Self::Link { .. } => i_out,
        }
    }
}

/// A converter: its input `draw` takes what its output `supply` delivers,
/// by its `law`, at the voltage across the input's pads.
#[derive(Clone, Debug, PartialEq)]
pub struct Coupling {
    pub id: String,
    pub draw: usize,
    pub supply: usize,
    pub law: Law,
}

impl Coupling {
    #[must_use]
    pub fn links(&self) -> bool {
        matches!(self.law, Law::Link { .. })
    }
}

/// A converter's solved operating point.
#[derive(Clone, Debug, PartialEq)]
pub struct CouplingResult {
    pub id: String,
    pub input_voltage_v: f64,
    pub input_current_a: f64,
    pub output_voltage_v: f64,
    pub output_current_a: f64,
    /// Solves of the fixed point, and whether it settled.
    pub iterations: usize,
    pub converged: bool,
}

impl From<&CouplingResult> for OperatingPoint {
    fn from(c: &CouplingResult) -> Self {
        Self {
            input_v: c.input_voltage_v,
            output_v: c.output_voltage_v,
            output_a: c.output_current_a,
        }
    }
}

/// Coupled solves stop when no converter's input current moves by more
/// than this share of itself: nanoamps on amps, above the rounding of a
/// supply current read through a stiff pin conductance (about 1e-9 A).
pub const COUPLING_TOLERANCE: f64 = 1e-7;
/// The most coupled solves.
pub const MAX_COUPLING_ITERATIONS: usize = 50;

/// Per-plane electrical properties, indexed like `BoardModel::planes`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneElectrics {
    pub sheet_ohm_per_sq: Vec<f64>,
    pub resistivity_ohm_m: Vec<f64>,
    pub thickness_m: Vec<f64>,
}

/// Barrel plating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plating {
    /// Thickness used when the bundle gives none, metres.
    pub default_thickness_m: f64,
    /// Setup override for every barrel, metres.
    pub override_thickness_m: Option<f64>,
    pub resistivity_ohm_m: f64,
}

/// One barrel segment between two consecutive slices of a hole.
#[derive(Clone, Debug, PartialEq)]
pub struct BarrelSegment {
    pub hole: u32,
    pub upper_slice_key: String,
    pub lower_slice_key: String,
    pub length_m: f64,
    pub branch: Branch,
}

/// Resistance of a barrel segment of `length_m`: the plating annulus from
/// the finished-hole radius outward, `rho_p L / (2 pi r t + pi t^2)`, in
/// parallel with a conductive core `rho_f L / (pi r^2)` when the hole has one.
#[must_use]
pub fn barrel_resistance_ohm(barrel: &Barrel, plating: &Plating, length_m: f64) -> f64 {
    let class = barrel.electrics.as_ref();
    let t = class
        .and_then(|c| c.plating_m)
        .or(plating.override_thickness_m)
        .or(barrel.plating_m)
        .unwrap_or(plating.default_thickness_m);
    let rho = plating_resistivity_ohm_m(barrel, plating);
    let r = barrel.radius_m;
    let mut conductance = (TAU * r * t + PI * t * t) / (rho * length_m);
    if let Some(core) = class.and_then(|c| c.fill_resistivity_ohm_m) {
        conductance += PI * r * r / (core * length_m);
    }
    1.0 / conductance
}

/// The resistivity of a barrel's plating: its class's, or the run's.
#[must_use]
pub fn plating_resistivity_ohm_m(barrel: &Barrel, plating: &Plating) -> f64 {
    barrel
        .electrics
        .as_ref()
        .and_then(|c| c.plating_resistivity_ohm_m)
        .unwrap_or(plating.resistivity_ohm_m)
}

/// Barrel branches between the via contacts of consecutive spanned slices.
/// A slice where the hole touches no copper is skipped over.
#[must_use]
pub fn barrel_segments(model: &BoardModel, mesh: &Mesh, plating: &Plating) -> Vec<BarrelSegment> {
    let mut segments = Vec::new();
    for barrel in &model.barrels {
        let contacts: Vec<(u32, &str, f64)> = barrel
            .slices
            .iter()
            .filter_map(|slice| {
                let unknown = mesh.via_contacts.get(&(barrel.hole, slice.clone()))?;
                Some((
                    *unknown,
                    slice.as_str(),
                    model.conductor(slice)?.mid_depth_m,
                ))
            })
            .collect();
        for pair in contacts.windows(2) {
            let ((a, upper, za), (b, lower, zb)) = (pair[0], pair[1]);
            let length = (zb - za).abs();
            if a == b || length <= 0.0 {
                continue;
            }
            let resistance = barrel_resistance_ohm(barrel, plating, length);
            if !(resistance.is_finite() && resistance > 0.0) {
                continue;
            }
            segments.push(BarrelSegment {
                hole: barrel.hole,
                upper_slice_key: upper.to_owned(),
                lower_slice_key: lower.to_owned(),
                length_m: length,
                branch: Branch {
                    a,
                    b,
                    conductance_s: 1.0 / resistance,
                },
            });
        }
    }
    segments
}

/// Unknowns of a pad set, each with its share of the set (the shares sum to
/// one, the pads sharing equally); every pad must be on solved copper and must
/// not appear on more than one solved net.
pub fn unknowns(mesh: &Mesh, set: &PadSet) -> Result<Vec<(u32, f64)>, EngineError> {
    let per_pad = 1.0 / set.pads.len().max(1) as f64;
    let mut out = Vec::new();
    for pad in &set.pads {
        if let Some(nets) = mesh.ambiguous_pads.get(pad) {
            return Err(EngineError::Unsupported(Unsupported {
                path: "/terminals".into(),
                reason: format!(
                    "terminal {} names pad {pad}, which appears on multiple solved nets ({})",
                    set.id,
                    nets.join(", ")
                ),
            }));
        }
        let spread = mesh
            .pad_spread
            .get(pad)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| EngineError::PadNotOnCopper {
                terminal: set.id.clone(),
                pad: pad.clone(),
            })?;
        out.extend(spread.iter().map(|&(u, w)| (u, w * per_pad)));
    }
    Ok(out)
}

/// Average polarity of the active supplies: +1 or -1.
#[must_use]
pub fn polarity(supplies: &[Supply]) -> f64 {
    let mean =
        supplies.iter().map(|s| s.voltage_v.signum()).sum::<f64>() / supplies.len().max(1) as f64;
    if mean < 0.0 { -1.0 } else { 1.0 }
}

/// Load injections: each draw's `currents` entry signed by the supply
/// polarity, divided equally over its pads and over each pad's unknowns by
/// share, and returned the same way at its return pads.
fn injections(
    mesh: &Mesh,
    draws: &[Draw],
    currents: &[f64],
    sign: f64,
) -> Result<Vec<Injection>, EngineError> {
    let mut out = Vec::new();
    for (load, draw) in draws.iter().enumerate() {
        let current = sign * currents[load];
        let mut spread = |set: &PadSet, current: f64| -> Result<(), EngineError> {
            out.extend(
                unknowns(mesh, set)?
                    .into_iter()
                    .map(|(unknown, share)| Injection {
                        unknown,
                        current_a: current * share,
                        load,
                    }),
            );
            Ok(())
        };
        spread(&draw.pads, current)?;
        if let Some(reference) = &draw.reference {
            spread(reference, -current)?;
        }
    }
    Ok(out)
}

/// Per-element resistivity factors: the electro-thermal feedback
/// `rho(T) / rho(T_board)` on each mesh fragment and each barrel. Absent,
/// every element keeps its slice's (or the plating's) resistivity.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResistivityScale {
    /// Per mesh fragment; multiplies the fragment's sheet resistance.
    pub fragment: Vec<f64>,
    /// Per hole operation index; multiplies the barrel's resistance.
    pub barrel: std::collections::BTreeMap<u32, f64>,
}

impl ResistivityScale {
    /// Divides each listed barrel's segment conductances by its factor.
    pub fn apply_to_barrels(&self, segments: &mut [BarrelSegment]) {
        for segment in segments {
            if let Some(&k) = self.barrel.get(&segment.hole)
                && k.is_finite()
                && k > 0.0
            {
                segment.branch.conductance_s /= k;
            }
        }
    }
}

/// Inputs to [`solve`].
pub struct Problem<'a> {
    pub model: &'a BoardModel,
    pub mesh: &'a Mesh,
    pub electrics: &'a PlaneElectrics,
    pub plating: Plating,
    pub supplies: &'a [Supply],
    pub draws: &'a [Draw],
    pub couplings: &'a [Coupling],
    pub pin_resistance_ohm: f64,
    pub drop_floating_islands: bool,
    /// Electro-thermal resistivity factors; `None` for a plain DC solve.
    pub scale: Option<&'a ResistivityScale>,
}

impl Problem<'_> {
    fn outputs(&self) -> Vec<Output<'_>> {
        let of = |c: &Coupling| Output {
            supply: c.supply,
            link: match c.law {
                Law::Link { ohm } => self.draws.get(c.draw).map(|d| (&d.pads, ohm)),
                _ => None,
            },
        };
        self.couplings.iter().map(of).collect()
    }

    fn stamps(&self, gains: &[f64]) -> Result<Stamps, EngineError> {
        sources::stamps(
            self.mesh,
            self.supplies,
            self.pin_resistance_ohm,
            gains,
            &self.outputs(),
        )
    }
}

/// The solved circuit.
#[derive(Clone, Debug)]
pub struct Solution {
    /// Voltage per unknown; NaN for dropped islands.
    pub voltages: Vec<f64>,
    pub branches: Vec<Branch>,
    pub barrels: Vec<BarrelSegment>,
    /// What the supplies stamped, at the final gains.
    pub sources: Stamps,
    /// The loads' injections, at the final converter input currents.
    pub injections: Vec<Injection>,
    pub supply_current_a: Vec<f64>,
    pub couplings: Vec<CouplingResult>,
    pub relative_residual: f64,
    pub max_kcl_error_a: f64,
    pub nonzeros: usize,
    pub solved_unknowns: usize,
    pub dropped_islands: usize,
    pub solves: usize,
    /// Share of the hanging-face corrections the accepted solve kept
    /// ([`network::HANGING_CORRECTION_SHARE`] unless they had to be cut).
    pub hanging_share: f64,
    /// The supplies held at their sense pads.
    pub regulations: Vec<Regulation>,
    /// The backend that factored the system (see [`crate::solve`]).
    pub factorization: &'static str,
}

pub(crate) struct Reduced {
    kept: Vec<u32>,
    map: Vec<Option<u32>>,
    dropped: usize,
}

fn reduce(
    problem: &Problem<'_>,
    branches: &[Branch],
    shunts: &[Shunt],
    injections: &[Injection],
) -> Result<Reduced, EngineError> {
    let size = problem.mesh.unknowns as usize;
    let parts = network::partition(size, branches, shunts, injections);
    if shunts.is_empty() {
        return Err(EngineError::NoSources);
    }
    if !parts.unsupplied.is_empty() {
        // Name the side that is cut off: a return on a split ground (GNDA,
        // GND_CRYSTAL) reads as "return pads", not as an unsupplied rail.
        let mut loads: Vec<String> = Vec::new();
        for injection in injections {
            if !parts
                .unsupplied
                .iter()
                .any(|g| g.contains(&injection.unknown))
            {
                continue;
            }
            let draw = &problem.draws[injection.load];
            let on_supply = unknowns(problem.mesh, &draw.pads)
                .map(|found| {
                    found
                        .iter()
                        .any(|(unknown, _)| *unknown == injection.unknown)
                })
                .unwrap_or(true);
            let side = if on_supply {
                "supply pads"
            } else {
                "return pads"
            };
            let entry = format!("{} ({side})", draw.pads.id);
            if !loads.contains(&entry) {
                loads.push(entry);
            }
        }
        return Err(EngineError::Unsupplied {
            loads,
            unknowns: parts.unsupplied.iter().map(Vec::len).sum(),
        });
    }
    if !parts.islands.is_empty() && !problem.drop_floating_islands {
        return Err(EngineError::FloatingCopper {
            islands: parts.islands.len(),
        });
    }
    let mut map = vec![None; size];
    for (new, &old) in parts.kept.iter().enumerate() {
        map[old as usize] = u32::try_from(new).ok();
    }
    Ok(Reduced {
        kept: parts.kept,
        map,
        dropped: parts.islands.len(),
    })
}

fn remap<T: Copy>(
    items: &[T],
    map: &[Option<u32>],
    unknowns: impl Fn(&mut T) -> Vec<&mut u32>,
) -> Vec<T> {
    items
        .iter()
        .filter_map(|item| {
            let mut copy = *item;
            for u in unknowns(&mut copy) {
                *u = map[*u as usize]?;
            }
            Some(copy)
        })
        .collect()
}

/// Voltages per unknown of the mesh from the reduced solution; NaN off it.
pub(crate) fn expand(reduced: &Reduced, x: &[f64], size: usize) -> Vec<f64> {
    let mut voltages = vec![f64::NAN; size];
    for (new, &old) in reduced.kept.iter().enumerate() {
        voltages[old as usize] = x[new];
    }
    voltages
}

struct Built {
    system: System,
}

fn build_system(
    problem: &Problem<'_>,
    reduced: &Reduced,
    branches: &[Branch],
    injections: &[Injection],
    gains: &[f64],
) -> Result<Built, EngineError> {
    let stamps = problem.stamps(gains)?;
    let mut all_shunts = stamps.shunts.clone();
    all_shunts.extend(&stamps.anchors);
    let mut all_branches = branches.to_vec();
    all_branches.extend(stamps.branches.iter().map(|s| s.branch));
    let mut all_injections = injections.to_vec();
    all_injections.extend(stamps.emf_injections());
    let shunts = remap(&all_shunts, &reduced.map, |s| vec![&mut s.unknown]);
    let branches = remap(&all_branches, &reduced.map, |b| vec![&mut b.a, &mut b.b]);
    let injections = remap(&all_injections, &reduced.map, |i| vec![&mut i.unknown]);
    Ok(Built {
        system: network::assemble(reduced.kept.len(), &branches, &shunts, &injections),
    })
}

/// The right-hand side at `gains` and load `injections`, for the matrix
/// [`build_system`] made (which neither changes).
pub(crate) fn rhs_for(
    problem: &Problem<'_>,
    reduced: &Reduced,
    injections: &[Injection],
    gains: &[f64],
) -> Result<Vec<f64>, EngineError> {
    let stamps = problem.stamps(gains)?;
    let mut all_shunts = stamps.shunts.clone();
    all_shunts.extend(&stamps.anchors);
    let mut all_injections = injections.to_vec();
    all_injections.extend(stamps.emf_injections());
    let shunts = remap(&all_shunts, &reduced.map, |s| vec![&mut s.unknown]);
    let injections = remap(&all_injections, &reduced.map, |i| vec![&mut i.unknown]);
    Ok(network::rhs(reduced.kept.len(), &shunts, &injections))
}

/// One solve at the draws' `currents`: the shared factorization, then the
/// remote-sense adjustment.
fn solve_at(
    problem: &Problem<'_>,
    reduced: &Reduced,
    currents: &[f64],
    (factor, regulators): (&dyn Factorization, &Regulators<'_>),
) -> Result<(Solved, Vec<Injection>), EngineError> {
    let unity = vec![1.0; problem.supplies.len()];
    let loads = injections(
        problem.mesh,
        problem.draws,
        currents,
        polarity(problem.supplies),
    )?;
    let rhs = rhs_for(problem, reduced, &loads, &unity)?;
    let x = factor.solve(&rhs);
    let mut solved = Solved {
        x,
        rhs,
        gains: unity,
        regulations: Vec::new(),
    };
    regulators.hold(&mut solved)?;
    Ok((solved, loads))
}

/// Each converter's operating point at `voltages`, with the input current
/// its output power asks for: `V_out I_out / (eta V_in)`.
fn operating_points(
    problem: &Problem<'_>,
    stamps: &Stamps,
    voltages: &[f64],
    currents: &[f64],
) -> Result<Vec<CouplingResult>, EngineError> {
    let delivered = stamps.currents(problem.supplies.len(), voltages);
    let mut out = Vec::new();
    for c in problem.couplings {
        let draw = &problem.draws[c.draw];
        let supply = &problem.supplies[c.supply];
        let v_in = sources::across(problem.mesh, &draw.pads, draw.reference.as_ref(), voltages)?;
        let v_out = sources::across(
            problem.mesh,
            &supply.pads,
            supply.reference.as_ref(),
            voltages,
        )?;
        if !v_in.is_finite() {
            return Err(EngineError::Singular);
        }
        if v_in == 0.0 {
            return Err(Unsupported {
                path: "/converters".into(),
                reason: format!("converter {} has no input voltage", c.id),
            }
            .into());
        }
        out.push(CouplingResult {
            id: c.id.clone(),
            input_voltage_v: v_in,
            input_current_a: if c.links() {
                delivered[c.supply]
            } else {
                currents[c.draw]
            },
            output_voltage_v: v_out,
            output_current_a: delivered[c.supply],
            iterations: 0,
            converged: false,
        });
    }
    Ok(out)
}

/// Solves the circuit. Converters couple rails by a fixed point on their
/// input currents, each pass a new right-hand side on one factorization.
/// Supplies with remote sense are held there ([`crate::regulate`]).
///
/// The hanging-face corrections (`network::corrections`) make the
/// scheme consistent across refinement levels but are negative
/// conductances, so a group of them can leave the matrix nearly singular:
/// the factorization then succeeds and returns a wildly wrong solution. A
/// solution whose KCL error is not small next to the current it carries is
/// therefore solved again with the corrections halved, down to none.
pub fn solve(problem: &Problem<'_>, backend: &dyn Backend) -> Result<Solution, EngineError> {
    Ok(solve_with_responses(problem, backend, &[])?.0)
}

/// [`solve`], and on its accepted factorization the response matrix of
/// `excitations`: entry `(i, j)` is `w_i^T G^-1 w_j`, the weighted voltage
/// of excitation `i` per ampere driven into the copper by excitation `j`,
/// where `G` is the solved system's conductance matrix (sources shorted
/// behind their pin resistance, loads open). Each excitation is a list of
/// `(unknown, weight)`; one right-hand side and one back-substitution per
/// excitation. Weights on dropped islands are left out.
///
/// # Errors
/// As [`solve`].
pub fn solve_with_responses(
    problem: &Problem<'_>,
    backend: &dyn Backend,
    excitations: &[Vec<(u32, f64)>],
) -> Result<(Solution, Vec<Vec<f64>>), EngineError> {
    let mut share = network::HANGING_CORRECTION_SHARE;
    loop {
        let next = if share > network::HANGING_CORRECTION_SHARE / 8.0 {
            share / 2.0
        } else {
            0.0
        };
        // The hanging-face corrections are the only negative branches: with
        // them the conductance matrix can be indefinite (a sliver of copper
        // cut off by them), and the solve singular. Smaller corrections, down
        // to none (a positive network, always definite), recover it.
        let (mut solution, factor, reduced) = match solve_with(problem, backend, share) {
            Err(EngineError::Singular) if share > 0.0 => {
                share = next;
                continue;
            }
            other => other?,
        };
        // A Cholesky backend that had to fall back to LU met an indefinite
        // matrix: the answer may be finite and still unphysical.
        let indefinite =
            backend.id() == crate::solve::FAER_SPARSE_CHOLESKY && factor.method() != backend.id();
        solution.hanging_share = share;
        let carried: f64 = solution
            .supply_current_a
            .iter()
            .map(|i| i.abs())
            .sum::<f64>()
            + problem.draws.iter().map(|d| d.current_a.abs()).sum::<f64>();
        let allowed = KCL_TOLERANCE * carried.max(1e-3);
        if (solution.max_kcl_error_a <= allowed && !indefinite) || share == 0.0 {
            let matrix = responses(factor.as_ref(), &reduced, excitations);
            return Ok((solution, matrix));
        }
        share = next;
    }
}

/// Largest KCL error a solution may keep, as a share of the current it
/// carries; a well-conditioned solve is many orders of magnitude below.
pub const KCL_TOLERANCE: f64 = 1e-6;

/// `w_i^T G^-1 w_j` for every pair of excitations (see
/// [`solve_with_responses`]). The system is `A x = b` with `A = -G` and a
/// load drawn out of the copper positive in `b`, so current driven in is
/// `-w` on the right-hand side.
fn responses(
    factor: &dyn Factorization,
    reduced: &Reduced,
    excitations: &[Vec<(u32, f64)>],
) -> Vec<Vec<f64>> {
    let mapped: Vec<Vec<(usize, f64)>> = excitations
        .iter()
        .map(|e| {
            e.iter()
                .filter_map(|&(u, w)| Some((reduced.map[u as usize]? as usize, w)))
                .collect()
        })
        .collect();
    let k = mapped.len();
    let mut out = vec![vec![0.0; k]; k];
    for (j, drive) in mapped.iter().enumerate() {
        let mut rhs = vec![0.0; reduced.kept.len()];
        for &(m, w) in drive {
            rhs[m] -= w;
        }
        let x = factor.solve(&rhs);
        for (i, sense) in mapped.iter().enumerate() {
            out[i][j] = sense.iter().map(|&(m, w)| w * x[m]).sum();
        }
    }
    out
}

fn solve_with(
    problem: &Problem<'_>,
    backend: &dyn Backend,
    share: f64,
) -> Result<(Solution, Box<dyn Factorization>, Reduced), EngineError> {
    let sheets = network::fragment_sheets(
        problem.mesh,
        &problem.electrics.sheet_ohm_per_sq,
        problem.scale.map(|s| s.fragment.as_slice()),
    );
    let mut branches = network::conductor_branches_by_fragment(problem.mesh, &sheets, share);
    let mut barrels = barrel_segments(problem.model, problem.mesh, &problem.plating);
    if let Some(scale) = problem.scale {
        scale.apply_to_barrels(&mut barrels);
    }
    branches.extend(barrels.iter().map(|s| s.branch));
    let unity = vec![1.0; problem.supplies.len()];
    let first = problem.stamps(&unity)?;
    let mut currents: Vec<f64> = problem.draws.iter().map(|d| d.current_a).collect();
    // A link takes nothing out of the circuit: its own branch carries it.
    for c in problem.couplings.iter().filter(|c| c.links()) {
        currents[c.draw] = 0.0;
    }
    let loads = injections(
        problem.mesh,
        problem.draws,
        &currents,
        polarity(problem.supplies),
    )?;
    let mut linked = branches.clone();
    linked.extend(first.branches.iter().map(|s| s.branch));
    let mut held = first.shunts.clone();
    held.extend(&first.anchors);
    let reduced = reduce(problem, &linked, &held, &loads)?;
    let base = build_system(problem, &reduced, &branches, &loads, &unity)?;
    let factor = backend.factor(&base.system)?;
    let regulators = Regulators::new(problem, &reduced, factor.as_ref())?;
    let size = problem.mesh.unknowns as usize;
    let mut iterations = 0;
    let (solved, loads, voltages, stamps, points) = loop {
        let (solved, loads) =
            solve_at(problem, &reduced, &currents, (factor.as_ref(), &regulators))?;
        // Non-finite voltages: the system was singular in floating point.
        // Reported as such here, before a converter reads them as a missing
        // input voltage, so the caller can retry with smaller corrections.
        if solved.x.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::Singular);
        }
        iterations += 1;
        let voltages = expand(&reduced, &solved.x, size);
        let stamps = problem.stamps(&solved.gains)?;
        let mut points = operating_points(problem, &stamps, &voltages, &currents)?;
        let mut settled = true;
        for (c, point) in problem.couplings.iter().zip(&mut points) {
            point.iterations = iterations;
            // a link's current flows in its own branch
            if c.links() {
                continue;
            }
            let wanted = c.law.input_current(
                point.output_voltage_v,
                point.output_current_a,
                point.input_voltage_v,
            );
            settled &=
                (wanted - currents[c.draw]).abs() <= COUPLING_TOLERANCE * wanted.abs().max(1e-12);
            currents[c.draw] = wanted;
        }
        if settled || iterations >= MAX_COUPLING_ITERATIONS {
            points.iter_mut().for_each(|p| p.converged = settled);
            break (solved, loads, voltages, stamps, points);
        }
    };
    let mut solution = finish(
        problem,
        (branches, barrels, base.system),
        (solved, loads, voltages, stamps, points),
        (&reduced, iterations + regulators.solves()),
    )?;
    solution.factorization = factor.method();
    Ok((solution, factor, reduced))
}

type Outcome = (
    Solved,
    Vec<Injection>,
    Vec<f64>,
    Stamps,
    Vec<CouplingResult>,
);

fn finish(
    problem: &Problem<'_>,
    (branches, barrels, mut system): (Vec<Branch>, Vec<BarrelSegment>, System),
    (solved, loads, voltages, stamps, points): Outcome,
    (reduced, solves): (&Reduced, usize),
) -> Result<Solution, EngineError> {
    let Solved {
        x,
        rhs,
        regulations,
        ..
    } = solved;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::Singular);
    }
    system.rhs = rhs;
    let residual = system.residual(&x);
    Ok(Solution {
        supply_current_a: stamps.currents(problem.supplies.len(), &voltages),
        voltages,
        branches,
        barrels,
        sources: stamps,
        injections: loads,
        couplings: points,
        relative_residual: system.relative_residual(&x),
        max_kcl_error_a: residual.iter().fold(0.0f64, |m, r| m.max(r.abs())),
        nonzeros: system.entries.len(),
        solved_unknowns: reduced.kept.len(),
        dropped_islands: reduced.dropped,
        hanging_share: network::HANGING_CORRECTION_SHARE,
        solves,
        regulations,
        factorization: "",
    })
}

impl Solution {
    /// Power dissipated in the copper and barrels, W: `sum g (V_a - V_b)^2`.
    #[must_use]
    pub fn copper_loss_w(&self) -> f64 {
        self.branches
            .iter()
            .map(|b| {
                let dv = self.voltages[b.a as usize] - self.voltages[b.b as usize];
                if dv.is_finite() {
                    b.conductance_s * dv * dv
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// Terminal power, W: (delivered by the sources into the copper,
    /// drawn by the loads). Source power is each source contact's current
    /// into the copper times its voltage (shunts, the return anchor, and
    /// floating sources across their pads); load power is each load
    /// contact's drawn current times its voltage. By Tellegen's theorem
    /// their difference is [`Self::copper_loss_w`].
    #[must_use]
    pub fn terminal_power_w(&self) -> (f64, f64) {
        let v = |u: u32| self.voltages[u as usize];
        let finite = |p: f64| if p.is_finite() { p } else { 0.0 };
        let stamps = &self.sources;
        let shunts: f64 = stamps
            .shunts
            .iter()
            .chain(&stamps.anchors)
            .map(|s| finite(s.conductance_s * (s.voltage_v - v(s.unknown)) * v(s.unknown)))
            .sum();
        let floating: f64 = stamps
            .branches
            .iter()
            .map(|s| {
                let across = v(s.branch.a) - v(s.branch.b);
                finite(s.branch.conductance_s * (s.emf_v - across) * across)
            })
            .sum();
        let loads = self
            .injections
            .iter()
            .map(|i| finite(i.current_a * v(i.unknown)))
            .sum();
        (shunts + floating, loads)
    }

    /// Current through a barrel segment from its upper to its lower slice, A.
    #[must_use]
    pub fn segment_current_a(&self, segment: &BarrelSegment) -> f64 {
        let b = segment.branch;
        b.conductance_s * (self.voltages[b.a as usize] - self.voltages[b.b as usize])
    }

    /// Joule heat of a barrel segment, W: `I^2 R`.
    #[must_use]
    pub fn segment_power_w(&self, segment: &BarrelSegment) -> f64 {
        let i = self.segment_current_a(segment);
        i * i / segment.branch.conductance_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutcell::CutStats;
    use crate::grid::{Descriptor, Pitch, PitchRule};
    use crate::refine::Refinement;
    use std::collections::BTreeMap;

    fn minimal_mesh_with_ambiguous_pad() -> Mesh {
        let mut pads = BTreeMap::new();
        pads.insert("U1.1".into(), Some(0));
        pads.insert("J1.0".into(), Some(1));
        let mut pad_spread = BTreeMap::new();
        pad_spread.insert("U1.1".into(), vec![(0, 1.0)]);
        pad_spread.insert("J1.0".into(), vec![(1, 1.0)]);
        let mut ambiguous_pads = BTreeMap::new();
        ambiguous_pads.insert("J1.0".into(), vec!["5V".into(), "GND".into()]);
        Mesh {
            grid: Descriptor {
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                dx_m: 1e-3,
                dy_m: 1e-3,
                nx: 2,
                ny: 1,
            },
            pitch: Pitch {
                pitch_m: 1e-3,
                target_m: 1e-3,
                min_m: 1e-4,
                rule: PitchRule::Budget,
            },
            bbox_area_m2: 2e-6,
            budget: 10,
            windows: Vec::new(),
            fragments: Vec::new(),
            neighbours: Vec::new(),
            links: 0,
            clamped_factors: 0,
            stats: CutStats::default(),
            unknown_of: vec![0, 1],
            unknowns: 2,
            pads,
            pad_spread,
            ambiguous_pads,
            via_contacts: BTreeMap::new(),
            operation_of: Vec::new(),
            refinement: Refinement::default(),
            hanging: Vec::new(),
            uncovered_m2: Vec::new(),
            joins: Vec::new(),
            via_feature_m: Vec::new(),
            pad_feature_m: Vec::new(),
        }
    }

    #[test]
    fn unknowns_refuses_terminal_naming_multi_net_duplicate_pad() {
        let mesh = minimal_mesh_with_ambiguous_pad();
        let ok = PadSet {
            id: "u1-load".into(),
            pads: vec!["U1.1".into()],
        };
        assert_eq!(
            unknowns(&mesh, &ok).expect("unambiguous pad"),
            vec![(0, 1.0)]
        );

        let bad = PadSet {
            id: "j1-src".into(),
            pads: vec!["J1.0".into()],
        };
        let err = unknowns(&mesh, &bad).expect_err("ambiguous pad must be refused");
        let text = err.to_string();
        assert!(
            text.contains("j1-src"),
            "error should name terminal: {text}"
        );
        assert!(text.contains("J1.0"), "error should name pad: {text}");
        assert!(
            text.contains("5V") && text.contains("GND"),
            "error should list nets: {text}"
        );
    }
}
