//! The engine as a library: a typed setup in, the ports' impedance out.
//!
//! [`run`] takes the bundle's bytes, does no file I/O and reads nothing from
//! the process environment. A process runs one engine run at a time; a
//! second call waits for the first.

use prism_geometry::gaps::Assumption;
use serde::{Deserialize, Serialize};
use sim_numerics::Complex64;
use std::collections::BTreeMap;

/// A rail run: the analysed rails against their reference, the ports and
/// the parts mounted on the board, and the frequencies.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Setup {
    /// The analysed nets (power rails).
    pub rails: Vec<String>,
    /// Their reference net.
    pub reference: String,
    /// The ports: parts (every pad of the part on the rails) or pin groups.
    pub ports: Vec<PortSpec>,
    /// Mounted parts as series RLC loads (a capacitor's model, a short).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<Rlc>,
    /// Mounted parts given by their impedance over frequency (a host's
    /// model: vendor files, derating), sampled at the sweep's frequencies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<TablePart>,
    /// The sweep's frequencies (Hz); a field run takes its one frequency
    /// from its own spec.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub freqs: Vec<f64>,
    /// Whether the sweep adds points of its own to `freqs` (rising) where
    /// the ports' impedance has peaks between them, in any part set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub resolve: bool,
    /// Other part sets solved on the same board model at each frequency
    /// (the parts stamped): each replaces `components` and `tables`; a
    /// part it leaves out is open.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<Variant>,
}

/// A part set solved alongside the setup's ([`Setup::variants`]).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<Rlc>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<TablePart>,
}

/// A port: a part's name, a part on one rail, or explicit pin groups
/// (pins as `REF.PAD`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum PortSpec {
    Part(String),
    OnRail {
        part: String,
        #[serde(default)]
        rail: Option<String>,
    },
    Pins {
        id: String,
        positive: Vec<String>,
        reference: Vec<String>,
    },
}

/// A part as an impedance table: `z[i] = [re, im]` (Ω) at `f[i]` (Hz),
/// `f` rising; linear in `log f` between samples, held at the ends.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TablePart {
    pub part: String,
    /// The rail of its port, for a part on several of the analysed rails.
    #[serde(default)]
    pub rail: Option<String>,
    pub f: Vec<f64>,
    pub z: Vec<[f64; 2]>,
}

/// A part as a series R-L-C load (`c` 0: no capacitor, a short at DC).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rlc {
    pub part: String,
    #[serde(default)]
    pub c: f64,
    pub r: f64,
    pub l: f64,
}

/// How a run executes (none of it changes the physics).
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Worker threads for the model stages, and the most the sweep's
    /// frequency points use between them (all cores when `None`).
    pub threads: Option<usize>,
    /// The memory (bytes) the run's parallel stages size their concurrency
    /// to: how many conductors' copper booleans and distant-plane slices
    /// run at once, and how many frequency points the sweep solves at
    /// once. [`default_memory_budget`] when `None`. It changes how many run
    /// at once, never the results.
    pub memory_budget_bytes: Option<u64>,
}

/// Share of the machine's physical memory the default budget takes: the
/// rest is left to the model's own data and the system.
pub const MEMORY_BUDGET_SHARE: f64 = 0.5;

/// The budget where the machine's memory is unknown: 8 GiB, the share of
/// a 16 GB machine.
pub const DEFAULT_MEMORY_BUDGET_BYTES: u64 = 8 << 30;

/// The default memory budget: [`MEMORY_BUDGET_SHARE`] of the machine's
/// physical memory, else
/// [`DEFAULT_MEMORY_BUDGET_BYTES`].
#[must_use]
pub fn default_memory_budget() -> u64 {
    crate::memory::physical().map_or(DEFAULT_MEMORY_BUDGET_BYTES, |b| {
        (b as f64 * MEMORY_BUDGET_SHARE) as u64
    })
}

/// A run's stages, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Stage {
    /// Reading the bundle and building the board model.
    Board,
    /// Copper per layer and the cavity stacks.
    Layout,
    /// The cells and their conductances.
    Cells,
    /// Ports at the pads and the mounted parts.
    Ports,
    /// The circuit.
    Circuit,
    /// The frequency sweep.
    Sweep,
    /// The field's mesh packs.
    Output,
}

/// A run's error: the stage, what went wrong, and whether the host
/// cancelled it.
#[derive(Clone, Debug)]
pub struct RunError {
    pub stage: Stage,
    pub message: String,
    pub cancelled: bool,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.stage, self.message)
    }
}

impl std::error::Error for RunError {}

/// What the host hears of a run, and how it stops one. `point` is called
/// from the sweep's worker threads, in any order; `cancelled` is checked
/// at every stage and before every frequency.
pub trait Observer: Sync {
    /// The run started `stage`.
    fn stage(&self, _stage: Stage) {}
    /// Frequency `f_hz` is solved.
    fn point(&self, _f_hz: f64) {}
    /// Whether the host wants the run stopped.
    fn cancelled(&self) -> bool {
        false
    }
}

impl Observer for () {}

/// The size of a run's model.
#[derive(Clone, Debug, Serialize)]
pub struct Counts {
    pub unknowns: usize,
    pub cells: usize,
    pub leaves_with_metal_by_level: [usize; 12],
    /// Cells whose solid planes are joined above their leaves.
    pub coarse: usize,
    /// The coupled via groups and the barrel sections in them.
    pub via_groups: [usize; 2],
    pub shunts: usize,
    /// Port posts.
    pub ports: usize,
    /// Barrel sections.
    pub barrels: usize,
    /// Per port, the vertical steps of its path.
    pub pad_port_steps: BTreeMap<String, usize>,
}

/// What a run produced.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The reported ports, in matrix order.
    pub names: Vec<String>,
    /// The frequencies (Hz), rising: the setup's, and any the sweep added
    /// ([`Setup::resolve`]).
    pub freqs: Vec<f64>,
    /// Per frequency, the ports' impedance matrix, row-major (`z[f][i·p + j]`).
    pub z: Vec<Vec<Complex64>>,
    /// The model's size.
    pub counts: Counts,
    /// How long the run took.
    pub seconds: f64,
    /// The values assumed for data the bundle does not state.
    pub assumed: Vec<Assumption>,
    /// What the host should show: parts left out, checks not made.
    pub warnings: Vec<String>,
    /// Where the plane model stops holding: λ/h = 20 in the thinnest gap (Hz).
    pub validity_hz: f64,
    /// Each variant's name and its `z`, as `z` ([`Setup::variants`]).
    pub variants: Vec<(String, Vec<Vec<Complex64>>)>,
}

/// Runs `setup` on the bundle `bundle`.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub fn run(
    bundle: &[u8],
    setup: &Setup,
    opts: &Options,
    obs: &dyn Observer,
) -> Result<Outcome, RunError> {
    crate::pipeline::solve(setup, bundle, opts, obs)
}

/// The plane voltage at one frequency ([`crate::field`]): `setup`'s ports
/// (its `components` and `tables` must be empty: parts are given as
/// `spec.terminations`), the port `spec.drive` driven with 1 A.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub fn field(
    bundle: &[u8],
    setup: &Setup,
    spec: &crate::field::FieldSpec,
    opts: &Options,
    obs: &dyn Observer,
) -> Result<crate::field::FieldOutcome, RunError> {
    crate::pipeline::field(setup, bundle, spec, (opts, obs))
}

/// Plane noise maps at one or more frequencies with one or more simultaneous
/// drives, building the board model once.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub fn field_maps(
    bundle: &[u8],
    setup: &Setup,
    specs: &[crate::field::FieldPointSpec],
    opts: &Options,
    obs: &dyn Observer,
) -> Result<Vec<crate::field::FieldMapOutcome>, RunError> {
    crate::pipeline::field_maps(setup, bundle, specs, (opts, obs))
}
