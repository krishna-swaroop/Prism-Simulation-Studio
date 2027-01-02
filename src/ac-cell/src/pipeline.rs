//! One rail run, stage by stage: the board model, the copper and cells,
//! the ports at the pads, the circuit and the sweep.

use crate::api::{Counts, Observer, Options, Outcome, RunError, Setup, Stage};
use crate::board::rail::RailModel;
use crate::board::source::Board;
use crate::components::{Fitted, Loads};
use crate::material::Stack;
use crate::solve::Post;
use crate::stages::{Layout, Ports};
use prism_bundle::EngineBundle;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

/// One run at a time per process: the arc tables and the
/// width-solve cache are process-wide.
static RUN_LOCK: Mutex<()> = Mutex::new(());

const CANCELLED: &str = "cancelled";

/// The running stage, the host's observer and the warnings so far.
pub(crate) struct Ctl<'a> {
    pub(crate) obs: &'a dyn Observer,
    /// The run's memory budget (bytes, [`Options::memory_budget_bytes`]).
    budget: u64,
    /// The run's threads ([`Options::threads`], else all cores).
    pub(crate) threads: usize,
    stage: Cell<Stage>,
    pub(crate) warnings: RefCell<Vec<String>>,
}

impl<'a> Ctl<'a> {
    #[cfg(test)]
    pub(crate) fn for_test(obs: &'a dyn Observer) -> Self {
        Self {
            obs,
            threads: 2,
            budget: crate::api::default_memory_budget(),
            stage: Cell::new(Stage::Board),
            warnings: RefCell::new(Vec::new()),
        }
    }

    /// Starts `stage`, unless the host cancelled the run.
    pub(crate) fn begin(&self, stage: Stage) -> Result<(), String> {
        self.stage.set(stage);
        self.obs.stage(stage);
        if self.obs.cancelled() {
            Err(CANCELLED.into())
        } else {
            Ok(())
        }
    }
}

/// The model before the circuit: everything the sweep needs, owned.
pub(crate) struct Built {
    pub(crate) m: RailModel,
    pub(crate) layers: Vec<crate::copper::Layer>,
    pub(crate) stacks: HashMap<(usize, usize), Stack>,
    pub(crate) ports: Ports,
    pub(crate) barrels: Vec<Post>,
    pub(crate) cells: crate::cells::Cells,
    pub(crate) s: crate::structure::Structure,
    pub(crate) loads: Loads,
    /// The setup's variants: each name and its parts ([`variants`]).
    pub(crate) variants: Vec<(String, Loads)>,
    /// Values assumed of the board geometry/stack, computed before dropping `Board`.
    pub(crate) assumed: Vec<prism_geometry::gaps::Assumption>,
}

/// Runs the engine setup `setup` on `bytes`.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub(crate) fn solve(
    setup: &Setup,
    bytes: &[u8],
    opts: &Options,
    obs: &dyn Observer,
) -> Result<Outcome, RunError> {
    with_run(opts, obs, &|ctl| {
        let t0 = Instant::now();
        if setup.freqs.is_empty() {
            return Err("setup: no freqs".into());
        }
        ctl.begin(Stage::Board)?;
        let built = {
            let bundle = EngineBundle::open(bytes).map_err(|e| e.to_string())?;
            let board = Board::of(&bundle)?;
            build(setup, &board, ctl)?
        };
        finish(setup, (built, t0), ctl)
    })
}

/// The plane voltage at one frequency ([`crate::field`]) for the engine
/// setup `setup` on `bytes`: its ports, no parts of its own.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub(crate) fn field(
    setup: &Setup,
    bytes: &[u8],
    spec: &crate::field::FieldSpec,
    (opts, obs): (&Options, &dyn Observer),
) -> Result<crate::field::FieldOutcome, RunError> {
    let point = crate::field::FieldPointSpec::from(spec);
    let mut maps = field_maps(setup, bytes, &[point], (opts, obs))?;
    let m = maps.pop().ok_or_else(|| RunError {
        stage: Stage::Output,
        cancelled: false,
        message: "field: no output map".into(),
    })?;
    Ok(crate::field::FieldOutcome {
        ports: m.ports,
        from_field: m.from_field,
        nodal: m.nodal,
        packs: m.packs,
    })
}

/// Plane noise maps at one or more frequencies with one or more simultaneous
/// drives, reusing one board model build.
///
/// # Errors
/// A [`RunError`] naming the stage that failed (or was cancelled).
pub(crate) fn field_maps(
    setup: &Setup,
    bytes: &[u8],
    specs: &[crate::field::FieldPointSpec],
    (opts, obs): (&Options, &dyn Observer),
) -> Result<Vec<crate::field::FieldMapOutcome>, RunError> {
    with_run(opts, obs, &|ctl| {
        if !(setup.components.is_empty() && setup.tables.is_empty()) {
            return Err("field: parts are given as terminations, not components or tables".into());
        }
        ctl.begin(Stage::Board)?;
        let bundle = EngineBundle::open(bytes).map_err(|e| e.to_string())?;
        let board = Board::of(&bundle)?;
        let built = build(setup, &board, ctl)?;
        crate::field_run::finish_maps(setup, bytes, built, (specs, ctl))
    })
}

/// One run under the process's run lock, its errors named by stage.
fn with_run<T>(
    opts: &Options,
    obs: &dyn Observer,
    run: &dyn Fn(&Ctl<'_>) -> Result<T, String>,
) -> Result<T, RunError> {
    let _one = RUN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::bem::clear_cache();
    let threads = opts
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let ctl = Ctl {
        obs,
        threads,
        budget: opts
            .memory_budget_bytes
            .unwrap_or_else(crate::api::default_memory_budget),
        stage: Cell::new(Stage::Board),
        warnings: RefCell::new(Vec::new()),
    };
    run(&ctl).map_err(|message| RunError {
        stage: ctl.stage.get(),
        cancelled: message == CANCELLED,
        message,
    })
}

/// The board model, copper, cells, ports at the
/// pads and the parts.
pub(crate) fn build(setup: &Setup, board: &Board<'_>, ctl: &Ctl<'_>) -> Result<Built, String> {
    let m = crate::stages::model(setup, board)?;
    ctl.begin(Stage::Layout)?;
    let (layers, stacks, mut barrels): Layout =
        crate::stages::layout(&m, board, (ctl.threads, ctl.budget))?;
    ctl.begin(Stage::Cells)?;
    let window = crate::stages::root_window(board);
    let (cells, mut s) = crate::stages::grid((&layers, &barrels), window, ctl.threads)?;
    let dropped_barrels = crate::contact::retain_in_cells(&cells, &mut barrels);
    if dropped_barrels > 0 {
        ctl.warnings.borrow_mut().push(format!(
            "cells: {dropped_barrels} via barrel(s) outside the board outline were left out"
        ));
    }
    crate::bem::clear_cache();
    let lookup = |i: usize, j: usize| stacks.get(&(i.min(j), i.max(j))).cloned();
    ctl.begin(Stage::Ports)?;
    let ports = crate::stages::pad_ports(
        &m,
        (&cells, &mut s, &layers),
        &lookup,
        &barrels,
        ctl.threads,
    )?;
    // Leaf-level overlap cavities are only used by pathgraph/grouptie during Ports.
    s.own = Vec::new();
    let mut warn = Vec::new();
    let fitted = Fitted {
        rails: &setup.rails,
        components: &setup.components,
        tables: &setup.tables,
    };
    let loads = crate::stages::loads_of(fitted, board, &ports.names, &mut warn)?;
    let variants = variants(setup, board, &ports.names, &loads)?;
    let assumed = crate::assumed::values(&board.geometry, m.plating_assumed)?;
    ctl.warnings.borrow_mut().extend(warn);
    Ok(Built {
        m,
        layers,
        stacks,
        ports,
        barrels,
        cells,
        s,
        loads,
        variants,
        assumed,
    })
}

/// The setup's variants as part sets of `main` ([`Loads::variant_of`]).
///
/// # Errors
/// A variant [`Loads::variant_of`] refuses.
fn variants(
    setup: &Setup,
    board: &Board<'_>,
    ports: &[String],
    main: &Loads,
) -> Result<Vec<(String, Loads)>, String> {
    let of = |v: &crate::api::Variant| {
        let fitted = Fitted {
            rails: &setup.rails,
            components: &v.components,
            tables: &v.tables,
        };
        // its warnings are the setup's own
        let loads = crate::stages::loads_of(fitted, board, ports, &mut Vec::new())?
            .variant_of(main)
            .map_err(|e| format!("{}: {e}", v.name))?;
        Ok((v.name.clone(), loads))
    };
    setup.variants.iter().map(of).collect()
}

/// The leaves with metal per level.
fn leaves_by_level(cells: &crate::cells::Cells) -> [usize; 12] {
    cells
        .leaves
        .iter()
        .filter(|c| c.copper.iter().any(|r| !r.is_empty()))
        .fold([0; 12], |mut n, c| {
            n[usize::from(c.level).min(11)] += 1;
            n
        })
}

/// The circuit, the sweep and the outcome.
fn finish(setup: &Setup, (b, t0): (Built, Instant), ctl: &Ctl<'_>) -> Result<Outcome, String> {
    let Built {
        m,
        layers,
        stacks,
        ports,
        barrels,
        mut cells,
        s,
        loads,
        variants,
        assumed,
    } = b;
    // the copper and board model are in the cells now: not held through the sweep
    let validity = validity_hz(&m);
    drop((layers, m));
    let lookup = |i: usize, j: usize| stacks.get(&(i.min(j), i.max(j))).cloned();
    // counted before trimming and releasing the model
    let cell_count = cells.leaves.len();
    let by_level = leaves_by_level(&cells);
    let coarse_count = cells.coarse.len();
    cells.trim_for_circuit();
    let port_count = ports.posts.len();
    let barrel_count = barrels.len();
    let pad_port_steps: std::collections::BTreeMap<String, usize> = ports
        .names
        .iter()
        .cloned()
        .zip(ports.chains.iter().map(|c| c.0.len()))
        .collect();
    let (set_names, var_sets): (Vec<String>, Vec<Loads>) = variants.into_iter().unzip();
    let sets: Vec<Loads> = std::iter::once(loads).chain(var_sets).collect();
    ctl.begin(Stage::Circuit)?;
    let (counts, freqs, mut z) =
        sim_numerics::sparse::with_pool(ctl.threads, || -> Result<_, String> {
            let c = crate::stages::circuit(
                (&cells, &s),
                (&ports.posts, &barrels),
                ports.chains.clone(),
                &lookup,
                (None, &sets[0].loaded()),
            )?;
            let counts = Counts {
                unknowns: c.unknowns(),
                cells: cell_count,
                leaves_with_metal_by_level: by_level,
                coarse: coarse_count,
                via_groups: c.via_groups(),
                shunts: s.shunts.len(),
                ports: port_count,
                barrels: barrel_count,
                pad_port_steps,
            };
            ctl.begin(Stage::Sweep)?;
            let tick = ticker(ctl.obs);
            let mut sweep_warnings = Vec::new();
            let (freqs, z) = crate::sweep::swept(
                (&setup.freqs, setup.resolve),
                c,
                (cells, s),
                (&ports.posts, &barrels),
                &ports.chains,
                &lookup,
                (
                    (&sets, &tick, (ctl.threads, ctl.budget)),
                    &mut sweep_warnings,
                ),
            )?;
            ctl.warnings.borrow_mut().extend(sweep_warnings);
            Ok((counts, freqs, z))
        })?;
    let kept: Vec<&str> = sets[0]
        .open()
        .iter()
        .map(|&p| ports.names[p].as_str())
        .collect();
    let variants = set_names
        .into_iter()
        .zip(z.drain(1..))
        .map(|(n, zv)| (n, crate::sweep::reported(setup, &kept, zv).1))
        .collect();
    let (names, z) = crate::sweep::reported(setup, &kept, z.pop().unwrap_or_default());
    Ok(Outcome {
        names,
        freqs,
        z,
        counts,
        seconds: t0.elapsed().as_secs_f64(),
        assumed,
        warnings: ctl.warnings.borrow().clone(),
        validity_hz: validity,
        variants,
    })
}

/// The host's tick before (`false`) and after (`true`) each frequency:
/// a solved point is reported, a cancelled run stops before the next.
fn ticker(obs: &dyn Observer) -> impl Fn(f64, bool) -> Result<(), String> + Sync + '_ {
    move |f, solved| {
        if solved {
            obs.point(f);
        } else if obs.cancelled() {
            return Err(CANCELLED.into());
        }
        Ok(())
    }
}

/// `λ/h = 20` in the thinnest gap of `m`: where the plane model stops holding.
fn validity_hz(m: &RailModel) -> f64 {
    m.gaps
        .iter()
        .filter(|g| g.stack.h > 0.0 && g.stack.er > 0.0)
        .map(|g| crate::policy::C0 / (g.stack.er.sqrt() * 20.0 * g.stack.h))
        .fold(f64::INFINITY, f64::min)
}
