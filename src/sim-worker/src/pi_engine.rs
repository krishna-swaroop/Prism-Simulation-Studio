//! The `ac-cell` engine for `pi-ac` analyses: the
//! extraction (cached), the setup's part models attached to it, the
//! impedance check and plane noise judged, or, for a field job, the plane
//! voltage at one frequency.

use crate::Produced;
use crate::output::{Failure, write_bytes};
use crate::pi_extract::{self, Extracted, PortSpec, Rails, Role};
use crate::pi_links::Links;
use crate::pi_regulator::{self, Senses};
use crate::progress::Progress;
use crate::staging::Staged;
use ac_cell::api::{Setup, TablePart, Variant};
use pdn::impedance::Complex64;
use pdn::impedance::evaluate::{Evaluation, Site, evaluate, mags};
use pdn::impedance::extraction::Extraction;
use pdn::impedance::findings::{self, Check, Load};
use pdn::impedance::target::{Target, worst};
use pdn::parts::derate::Derating;
use pdn::parts::{Conditions, Model, Part};
use sim_contracts::{
    Analysis, AnalysisRealization, AnalysisSpec, Defaults, DeviceModelSnapshot, PiAcAnalysis,
    PiAcLoad, PiAcResolved, PiExtraction, ResultArtifact,
};
use std::path::Path;

pub const ENGINE_ID: &str = "ac-cell";

/// A regulator holds its rail up to its loop's bandwidth, tens of kilohertz
/// for a switcher; above this the capacitors do.
const REGULATOR_REACH_HZ: f64 = 1e5;

/// What a run works on: the analysis, its settings with the defaults filled
/// in, rail nets and ports.
pub(crate) struct Plan {
    pub a: PiAcAnalysis,
    pub s: PiAcResolved,
    pub defaults: Defaults,
    pub rails: Vec<String>,
    pub reference: String,
    pub ports: Vec<PortSpec>,
    pub senses: Senses,
    /// The parts that join the rails.
    pub links: Links,
    /// Tree source parts feeding each rail net, for naming unmodelled feeds
    /// that did not form a regulator port (e.g. a series switch or bead).
    pub source_parts: Vec<(String, String)>,
}

/// The net of `board_id:net`.
pub(crate) fn net(n: &str) -> &str {
    n.split_once(':').map_or(n, |x| x.1)
}

pub(crate) fn plan(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &prism_geometry::Geometry<'_>,
) -> Result<Plan, Failure> {
    let Some(AnalysisSpec::PiAc(mut a)) = analysis
        .spec()
        .map_err(|e| Failure::new("setup-unreadable", e))?
    else {
        return Err(Failure::new(
            "wrong-analysis",
            format!("{} is not pi-ac", analysis.id),
        ));
    };
    let rails = a
        .rails
        .iter()
        .map(|id| {
            staged
                .setup
                .rails
                .iter()
                .find(|r| &r.id == id)
                .map(|r| net(&r.net).to_owned())
                .ok_or_else(|| Failure::new("setup-unreadable", format!("no rail {id}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut defaults = Defaults::default();
    let reference = defaults.fill("/reference", &mut a.reference, "GND".to_owned());
    let nets = pi_extract::part_nets(geometry);
    let grounds = pi_extract::pads_on(geometry, &reference);
    let links = Links::of(staged, &rails, &reference, &nets)?;
    let on = Rails {
        nets: &rails,
        reference: &reference,
        parts: &nets,
        grounds: &grounds,
        links: &links,
    };
    let mut ports = pi_extract::ports(&a, &on, &staged.setup)?;
    let senses = pi_regulator::senses(&staged.setup, &on, &mut ports);
    let s = a.settings.get_or_insert_default().resolve(&mut defaults);
    let source_parts = staged
        .setup
        .sources
        .iter()
        .filter_map(|src| {
            let i = a.rails.iter().position(|r| *r == src.rail)?;
            let part = net(src.component.as_deref()?).to_owned();
            Some((rails.get(i)?.clone(), part))
        })
        .collect();
    Ok(Plan {
        a,
        s,
        defaults,
        rails,
        reference,
        ports,
        senses,
        links,
        source_parts,
    })
}

impl Plan {
    /// What a check on the extraction `ex` ran with.
    pub fn realization(&self, ex: &Extracted) -> AnalysisRealization {
        let settings = self.a.settings.clone().unwrap_or_default();
        AnalysisRealization::PiAc(ex.realization("pi-ac", settings, self.defaults.clone()))
    }

    /// The port of load `l`.
    pub fn load_port(&self, l: &PiAcLoad) -> Option<&PortSpec> {
        let i = self.a.rails.iter().position(|r| *r == l.rail)?;
        let rail = self.rails.get(i)?;
        let mut on = self.ports.iter();
        on.find(|p| p.role == Role::Load && p.part == l.part && p.rail == *rail)
    }

    /// The engine's setup of `ports` on these rails and the links between
    /// them, which carry their impedance when `freqs` are swept.
    pub fn engine_setup(&self, ports: &[PortSpec], freqs: &[f64]) -> Setup {
        let mut out = pi_extract::engine_setup(&self.rails, &self.reference, ports, freqs);
        let links = self.links.parts().map(str::to_owned);
        out.ports.extend(links.map(ac_cell::api::PortSpec::Part));
        if !freqs.is_empty() {
            out.tables = self.links.tables(&tabled(freqs));
        }
        out
    }

    /// The loads' rails whose supply has no regulator, or one whose output
    /// impedance is unknown: below its capacitors' reach the impedance of
    /// such a rail means nothing. Names the regulator, else an unmodelled
    /// linking or feeding part on the supply, else the rail's net.
    pub fn unregulated(&self, models: &[Option<Part>]) -> Vec<String> {
        let loaded = |rail: &&String| {
            let mut on = self.ports.iter();
            on.any(|p| p.role == Role::Load && p.rail == **rail)
        };
        let mut out: Vec<String> = Vec::new();
        for rail in self.rails.iter().filter(loaded) {
            let supply = self.links.supply(rail);
            let mut here =
                self.ports.iter().zip(models).filter(|(p, _)| {
                    p.role == Role::Regulator && supply.contains(&p.rail.as_str())
                });
            let first = here.next();
            if first.is_some_and(|x| x.1.is_some()) || here.any(|x| x.1.is_some()) {
                continue;
            }
            if let Some((reg, _)) = first {
                push_unique(&mut out, reg.component());
                continue;
            }
            let linking = self.links.unmodelled_for(&supply);
            if !linking.is_empty() {
                linking.into_iter().for_each(|p| push_unique(&mut out, p));
                continue;
            }
            let sources: Vec<&str> = self
                .source_parts
                .iter()
                .filter(|(r, _)| supply.contains(&r.as_str()))
                .map(|(_, p)| p.as_str())
                .collect();
            if !sources.is_empty() {
                sources.into_iter().for_each(|p| push_unique(&mut out, p));
            } else {
                push_unique(&mut out, rail);
            }
        }
        out
    }

    /// Where judging starts (Hz): the bottom of the sweep, or the reach of a
    /// regulator when a loaded rail's has no model.
    pub fn judged_from(&self, models: &[Option<Part>]) -> f64 {
        let bottom = self.s.f_min_hz;
        if self.unregulated(models).is_empty() {
            bottom
        } else {
            bottom.max(REGULATOR_REACH_HZ)
        }
    }
}

/// A setup component's file, checked against its pinned hash.
fn model_file(
    staged: &Staged,
    pins: Option<&std::collections::BTreeMap<String, String>>,
    name: &str,
) -> Result<Vec<u8>, String> {
    let pinned = pins
        .and_then(|p| p.get(name))
        .ok_or_else(|| format!("{name}: no pinned hash"))?;
    if name.contains(['/', '\\']) || name.starts_with('.') {
        return Err(format!("{name}: not a plain file name"));
    }
    let dir = staged.job.model_dir.as_deref().ok_or("no model_dir")?;
    let bytes =
        std::fs::read(staged.root.join(dir).join(name)).map_err(|e| format!("{name}: {e}"))?;
    if &prism_bundle::manifest::sha256_hex(&bytes) != pinned {
        return Err(format!("{name}: does not match its pinned hash"));
    }
    Ok(bytes)
}

/// The part a model snapshot describes; `None` without an AC model.
pub(crate) fn build_part(
    staged: &Staged,
    snap: &DeviceModelSnapshot,
) -> Result<Option<Part>, String> {
    let Some(ac) = &snap.ac else { return Ok(None) };
    let derating = snap.derating.as_ref().map(Derating::from_contract);
    let files = |name: &str| model_file(staged, snap.file_sha256.as_ref(), name);
    Part::build(ac, derating.transpose()?.unwrap_or_default(), &files).map(Some)
}

/// Each port's part model, where the setup gives one.
pub(crate) fn parts(staged: &Staged, ports: &[PortSpec]) -> Result<Vec<Option<Part>>, Failure> {
    let comps = staged
        .setup
        .components()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    ports
        .iter()
        .map(|p| {
            let found = comps
                .iter()
                .find(|(k, _)| net(k) == p.component())
                .and_then(|(_, c)| c.model.as_ref());
            found.map_or(Ok(None), |snap| {
                build_part(staged, snap)
                    .map_err(|e| Failure::new("model-invalid", format!("{}: {e}", p.part)))
            })
        })
        .collect()
}

/// The port of `spec` in the extraction.
pub(crate) fn port_of(x: &Extraction, p: &PortSpec) -> Option<usize> {
    let tagged = format!("{}@{}", p.part, p.rail);
    x.names
        .iter()
        .position(|n| *n == tagged)
        .or_else(|| x.port_of(&p.part))
}

/// The rail's nominal voltage (for DC-bias derating).
pub(crate) fn rail_v(staged: &Staged, rail_net: &str) -> f64 {
    staged
        .setup
        .rails
        .iter()
        .find(|r| net(&r.net) == rail_net)
        .map_or(0.0, |r| r.voltage_v)
}

/// A setup target as the analysis judges it.
fn target(staged: &Staged, id: &str) -> Option<Target> {
    let targets = staged.setup.targets.as_ref()?;
    targets.iter().find_map(|t| match t {
        sim_contracts::Target::Flat(f) if f.id == id => {
            let band = f
                .band
                .as_ref()
                .map_or([0.0, f64::INFINITY], |b| [b.f_min_hz, b.f_max_hz]);
            Some(if band[0] > 0.0 {
                Target::Mask {
                    points: vec![[band[0], f.z_ohm], [band[1], f.z_ohm]],
                }
            } else {
                Target::Flat {
                    z_ohm: f.z_ohm,
                    f_max_hz: band[1],
                }
            })
        }
        sim_contracts::Target::Mask(m) if m.id == id => Some(Target::Mask {
            points: m.points.iter().map(|p| [p.f_hz, p.z_ohm]).collect(),
        }),
        _ => None,
    })
}

/// The target load `l` is judged by: the one it names, else the tree's.
pub(crate) fn load_target(staged: &Staged, l: &PiAcLoad) -> Option<Target> {
    if let Some(id) = &l.target {
        return target(staged, id);
    }
    let t = staged.setup.tree_target(&l.part, &l.rail)?;
    Some(Target::Flat {
        z_ohm: t.z_ohm,
        f_max_hz: t.f_max_hz,
    })
}

/// Where extractions are kept: the job's cache, else the workspace's own.
pub(crate) fn cache_dir(staged: &Staged) -> std::path::PathBuf {
    let own = staged.job.mesh_cache_dir.as_deref().unwrap_or("cache");
    staged.root.join(own)
}

/// Runs a pi-ac analysis of the staged job (a field job when it asks for
/// one).
///
/// The check stamps the setup's part models into the engine's matrix and
/// solves only the loads and probes: one run
/// with the parts, the bare board and (when a part derates) the parts
/// without derating as its variants on the same board model.
///
/// # Errors
/// A [`Failure`] with a stable code.
pub fn run(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &prism_geometry::Geometry<'_>,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let mut pl = plan(staged, analysis, geometry)?;
    let network = pl.a.network.as_mut();
    let network = network.map(|n| n.resolve(&mut pl.defaults));
    let freqs = pi_extract::sweep(pl.s.f_min_hz, pl.s.f_max_hz, pl.s.points);
    let cache = cache_dir(staged);
    let models = pi_regulator::models(staged, &pl)?;
    let extract = |setup: &Setup, progress: &mut Progress| {
        pi_extract::extract(
            (&staged.bundle_bytes, &staged.job.bundle.sha256),
            setup,
            &cache,
            progress,
        )
    };
    progress.stage("extract");
    if pl.s.tolerances && staged.job.field.is_none() {
        return run_with_tolerances(staged, &pl, &models, network, progress);
    }
    let (setup, fitted, derates) = build_stamped_setup(staged, &pl, &models, &freqs);
    let loaded = extract(&setup, progress)?;
    let variant = |name: &str| {
        loaded
            .variant(name)
            .ok_or_else(|| Failure::new("extract-failed", format!("no {name} variant")))
    };
    // without modelled parts the loaded run is the bare board
    let bare = if fitted {
        variant(BARE)?
    } else {
        loaded.variant_free()
    };
    // a field job follows its check, whose extraction is in the cache
    if let Some(req) = &staged.job.field {
        return crate::pi_field::run(staged, (&pl, &loaded, &bare, &models), req, progress);
    }
    let nominal = (fitted && derates).then(|| variant(NOMINAL)).transpose()?;
    progress.stage("evaluate");
    let mut out = judge(staged, &pl, (&loaded, &bare, nominal.as_ref()), &models)?;
    if let Some(wanted) = network {
        let run = (&loaded, models.as_slice());
        crate::pi_export::add(staged, &pl, &wanted, run, (&mut out, progress))?;
    }
    Ok(out)
}

/// Builds the stamped board setup with its bare and (when applicable) nominal
/// variants on the same board model.
fn build_stamped_setup(
    staged: &Staged,
    pl: &Plan,
    models: &[Option<Part>],
    freqs: &[f64],
) -> (Setup, bool, bool) {
    let derates = pl.s.derate && models.iter().flatten().any(Part::derates);
    let mut setup = stamped(staged, pl, models, freqs, pl.s.derate);
    let fitted = !setup.tables.is_empty();
    if fitted {
        let of = |name: &str, tables| Variant {
            name: name.to_owned(),
            components: Vec::new(),
            tables,
        };
        setup.variants.push(of(BARE, Vec::new()));
        if derates {
            let nominal = stamped(staged, pl, models, freqs, false);
            setup.variants.push(of(NOMINAL, nominal.tables));
        }
    }
    (setup, fitted, derates)
}

/// Runs `pi-ac` with worst-case part tolerances on the single bare-board
/// every-site extraction (`pi_network::solve`, sim-adr-0024).
fn run_with_tolerances(
    staged: &Staged,
    pl: &Plan,
    models: &[Option<Part>],
    network: Option<sim_contracts::PiAcNetworkResolved>,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let ex = crate::pi_network::solve(staged, pl, progress)?;
    progress.stage("evaluate");
    let fine = ex.x.finer(crate::pi_tolerance::FINER_STEP);
    let obs = observed(pl, &fine)?;
    let idx: Vec<usize> = obs.iter().map(|o| o.1).collect();
    let (loaded, bare, nominal) =
        crate::pi_tolerance::pi_ac_evaluations(staged, pl, models, &fine, &idx)?;
    let (port_specs, _) = crate::pi_tolerance::site_models(staged, pl, models, &fine, pl.s.derate);
    let site_names: Vec<String> = port_specs.iter().map(|p| p.part.clone()).collect();
    let vrm_site = port_specs.iter().position(|p| p.role == Role::Regulator);
    let mut produced = judge_evals(
        staged,
        pl,
        &ex,
        models,
        JudgedInput {
            obs: &obs,
            loaded: &loaded,
            bare: &bare,
            nominal: nominal.as_ref(),
            site_names: &site_names,
            vrm_site,
            extra_findings: &[],
        },
    )?;
    progress.stage("tolerances");
    let (tol_summary, tol_fields, tol_findings) =
        crate::pi_tolerance::run_pi_ac(staged, pl, &ex, models, (&fine, &idx, &loaded))?;
    produced.fields.extend(tol_fields);
    if let sim_contracts::AnalysisSummary::PiAc(ref mut s) = produced.summary {
        s.findings.extend(tol_findings);
        s.tolerances = Some(tol_summary);
    }
    if let Some(wanted) = network {
        crate::pi_export::add(
            staged,
            pl,
            &wanted,
            (&ex, models),
            (&mut produced, progress),
        )?;
    }
    Ok(produced)
}

/// The check's variant without parts, and with them not derated.
const BARE: &str = "bare";
const NOMINAL: &str = "nominal";

/// Largest step of the parts' impedance tables, as a part of the frequency.
/// The board is also solved between `freqs`, at the peaks it finds, where a
/// part's impedance is read along the line between two entries: 1 % apart
/// they give it to 1e-5.
const TABLED: f64 = 0.01;

/// `freqs` with the points between them the tables need.
fn tabled(freqs: &[f64]) -> Vec<f64> {
    let between = freqs.windows(2).flat_map(|w| {
        let ratio = w[1] / w[0];
        let parts = (ratio.ln() / TABLED).ceil().max(1.0);
        (0..parts as usize).map(move |k| w[0] * ratio.powf(k as f64 / parts))
    });
    between.chain(freqs.last().copied()).collect()
}

/// The engine setup of a check run: the loads and probes as ports and every
/// modelled site stamped in the matrix from its impedance (derated
/// or not), but for the regulators [`remote`] attaches.
fn stamped(
    staged: &Staged,
    pl: &Plan,
    models: &[Option<Part>],
    freqs: &[f64],
    derate: bool,
) -> Setup {
    let mut ports: Vec<PortSpec> = Vec::new();
    let mut tables: Vec<TablePart> = Vec::new();
    let at = tabled(freqs);
    for ((p, m), sense) in pl.ports.iter().zip(models).zip(&pl.senses.at) {
        let part = m.as_ref().filter(|_| !p.watched());
        if p.watched() || part.is_some() {
            ports.push(p.clone());
        }
        // a regulator that senses elsewhere is attached after the solve
        if let Some(m) = part.filter(|_| sense.is_none()) {
            let c = Conditions {
                derate,
                ..pl.conditions(rail_v(staged, &p.rail))
            };
            let z: Vec<[f64; 2]> = at
                .iter()
                .map(|&f| {
                    let z = m.impedance(std::f64::consts::TAU * f, &c);
                    [z.re, z.im]
                })
                .collect();
            tables.push(TablePart {
                part: p.part.clone(),
                rail: Some(p.rail.clone()),
                f: at.clone(),
                z,
            });
        }
    }
    let mut setup = pl.engine_setup(&ports, freqs);
    setup.tables.extend(tables);
    setup.resolve = true;
    setup
}

/// The regulators that sense at another port, at their seats in `x`: their
/// plan port and site.
pub(crate) fn remote(
    staged: &Staged,
    pl: &Plan,
    models: &[Option<Part>],
    x: &Extraction,
) -> Vec<(usize, Site)> {
    let sensing = (0..pl.ports.len()).filter(|&i| pl.senses.at[i].is_some());
    let site = |i: usize| {
        let c = pl.conditions(rail_v(staged, &pl.ports[i].rail));
        let part = models[i].as_ref()?;
        let z = |f: &f64| part.impedance(std::f64::consts::TAU * f, &c);
        let at = pl.seat(x, i)?;
        let z = x.freqs.iter().map(z).collect();
        Some((i, Site { at, z }))
    };
    sensing.filter_map(site).collect()
}

/// The regulators among `sites` whose loop oscillates where it senses, as
/// findings of the check.
fn unstable(
    pl: &Plan,
    models: &[Option<Part>],
    x: &Extraction,
    sites: &[(usize, Site)],
) -> Vec<findings::Finding> {
    let of = |(i, s): &(usize, Site)| {
        let Model::Buck(b) = &models[*i].as_ref()?.model else {
            return None;
        };
        let p = x.ports();
        let z = x.z.iter().map(|z| z[s.at.sense * p + s.at.port]);
        let open: Vec<(f64, Complex64)> = x.freqs.iter().copied().zip(z).collect();
        let m = b.margin(&open).filter(|m| m.phase_deg < 0.0)?;
        let fail = findings::Severity::Fail;
        let mut f = findings::Finding::new("impedance", "regulator_oscillates", fail);
        f.objects = vec![pl.ports[*i].part.clone()];
        f.at_hz = Some(m.crossover_hz);
        Some(f)
    };
    sites.iter().filter_map(of).collect()
}

/// The observed ports: every load, then the probes the extraction holds,
/// as `(name, port)`.
pub(crate) fn observed(pl: &Plan, x: &Extraction) -> Result<Vec<(String, usize)>, Failure> {
    let mut out =
        pl.a.loads
            .iter()
            .map(|l| {
                pl.load_port(l)
                    .and_then(|spec| port_of(x, spec))
                    .map(|k| (l.id.clone(), k))
                    .ok_or_else(|| {
                        Failure::new("load-not-found", format!("{}: no port at {}", l.id, l.part))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
    let probes = pl.ports.iter().filter(|p| p.role == Role::Probe);
    out.extend(probes.filter_map(|p| Some((p.part.clone(), port_of(x, p)?))));
    Ok(out)
}

/// A run's observed ports over its sweep, with `sites` attached for good: like
/// the parts of the run itself, none is a site of the evaluation.
pub(crate) fn evaluated(
    x: &Extraction,
    obs: &[usize],
    sites: &[(usize, Site)],
) -> Result<Evaluation, Failure> {
    let on = |x: &Extraction, obs: &[usize], sites: &[Site]| {
        evaluate(x, obs, sites).map_err(|e| Failure::new("evaluate-failed", e))
    };
    if sites.is_empty() {
        return on(x, obs, &[]);
    }
    let sites: Vec<Site> = sites.iter().map(|s| s.1.clone()).collect();
    let loaded = Extraction {
        names: obs.iter().map(|&o| x.names[o].clone()).collect(),
        freqs: x.freqs.clone(),
        z: on(x, obs, &sites)?
            .points
            .into_iter()
            .map(|p| p.z)
            .collect(),
    };
    let all: Vec<usize> = (0..obs.len()).collect();
    on(&loaded, &all, &[])
}

/// Judges a check from its runs: with the parts, the bare board and,
/// when a part derates, without derating.
fn judge(
    staged: &Staged,
    pl: &Plan,
    (ex, bare_ex, nominal_ex): (&Extracted, &Extracted, Option<&Extracted>),
    models: &[Option<Part>],
) -> Result<Produced, Failure> {
    let on = |x: &Extracted,
              sites: &[(usize, Site)]|
     -> Result<(Vec<(String, usize)>, Evaluation), Failure> {
        let obs = observed(pl, &x.x)?;
        let idx: Vec<usize> = obs.iter().map(|o| o.1).collect();
        let e = evaluated(&x.x, &idx, sites)?;
        Ok((obs, e))
    };
    let sites = remote(staged, pl, models, &ex.x);
    let (obs, loaded) = on(ex, &sites)?;
    let bare = on(bare_ex, &[])?.1;
    let nominal = nominal_ex.map(|x| on(x, &sites));
    let nominal = nominal.transpose()?.map(|x| x.1);
    let extra = unstable(pl, models, &ex.x, &sites);
    judge_evals(
        staged,
        pl,
        ex,
        models,
        JudgedInput {
            obs: &obs,
            loaded: &loaded,
            bare: &bare,
            nominal: nominal.as_ref(),
            site_names: &[],
            vrm_site: None,
            extra_findings: &extra,
        },
    )
}

struct JudgedInput<'a> {
    obs: &'a [(String, usize)],
    loaded: &'a Evaluation,
    bare: &'a Evaluation,
    nominal: Option<&'a Evaluation>,
    site_names: &'a [String],
    vrm_site: Option<usize>,
    extra_findings: &'a [findings::Finding],
}

fn judge_evals(
    staged: &Staged,
    pl: &Plan,
    ex: &Extracted,
    models: &[Option<Part>],
    input: JudgedInput<'_>,
) -> Result<Produced, Failure> {
    let JudgedInput {
        obs,
        loaded,
        bare,
        nominal,
        site_names,
        vrm_site,
        extra_findings,
    } = input;
    let loads: Vec<Load> =
        pl.a.loads
            .iter()
            .zip(0..)
            .filter_map(|(l, k)| {
                Some(Load {
                    name: l.id.clone(),
                    port: k,
                    target: load_target(staged, l)?,
                })
            })
            .collect();
    let unmodelled: Vec<String> = pl
        .ports
        .iter()
        .zip(models)
        .filter(|(p, m)| p.site() && m.is_none())
        .map(|(p, _)| p.part.clone())
        .collect();
    let band = [pl.s.f_min_hz, pl.s.f_max_hz];
    let check = Check {
        loads: &loads,
        sites: site_names,
        vrm_site,
        loaded,
        band,
        validity_hz: ex.validity_hz,
        unheld_hz: pl.judged_from(models),
        unmodelled: &unmodelled,
        peak_db: pl.s.peak_prominence_db,
        redundant_db: pl.s.redundant_db,
    };
    let mut found = findings::impedance(&check);
    let rail_loads: Vec<(&str, usize, &str)> =
        pl.a.loads
            .iter()
            .enumerate()
            .map(|(k, l)| (l.id.as_str(), k, l.rail.as_str()))
            .collect();
    found.extend(findings::isolated_ports(bare, &rail_loads));
    found.extend(pl.unregulated(models).into_iter().map(|part| {
        let warn = findings::Severity::Warn;
        let mut f = findings::Finding::new("impedance", "unmodelled_regulator", warn);
        f.objects = vec![part];
        f
    }));
    found.extend(extra_findings.iter().cloned());
    if !pl.senses.ignored.is_empty() {
        let warn = findings::Severity::Warn;
        let mut f = findings::Finding::new("impedance", "sense_ignored", warn);
        f.objects.clone_from(&pl.senses.ignored);
        found.push(f);
    }
    let modes = pdn::impedance::modes::modes(bare, pl.s.peak_prominence_db);
    let couplings =
        pdn::impedance::modes::couplings(loaded, [band[0], band[1].min(ex.validity_hz)]);
    let names: Vec<String> = obs.iter().map(|o| o.0.clone()).collect();
    let load_idx: Vec<usize> = (0..pl.a.loads.len()).collect();
    found.extend(findings::plane_noise(&modes, &couplings, &names, &load_idx));
    let ctx = crate::pi_summary::Ctx {
        pl,
        ex,
        names: &names,
        loads: &loads,
        site_names,
        models,
        setup: &staged.setup,
    };
    Ok(crate::pi_summary::output(
        &ctx,
        (loaded, bare, nominal),
        (&modes, &couplings, found),
    ))
}

/// Writes `bytes` under `out/pi-ac/` as an artifact of `kind`.
pub(crate) fn artifact(
    root: &Path,
    name: &str,
    bytes: &[u8],
    kind: &str,
) -> Result<ResultArtifact, Failure> {
    let mut a = write_bytes(
        root,
        &format!("out/pi-ac/{name}"),
        bytes,
        "application/octet-stream",
    )?;
    a.kind = kind.into();
    Ok(a)
}

/// The extraction as the summary reports it.
pub(crate) fn extraction_summary(ex: &Extracted) -> PiExtraction {
    PiExtraction {
        key: ex.key.clone(),
        cached: ex.cached,
        ports: u32::try_from(ex.x.ports()).unwrap_or(u32::MAX),
        unknowns: ex.unknowns,
        seconds: ex.seconds,
    }
}

/// The loaded curve's worst margin at a load.
pub(crate) fn load_worst(e: &Evaluation, l: &Load, band: [f64; 2]) -> Option<(f64, f64)> {
    worst(&l.target, &mags(&e.curve(l.port, l.port)), band)
}

/// `z` as JSON-friendly parts.
pub(crate) fn re_im(z: &[(f64, Complex64)]) -> (Vec<f64>, Vec<f64>) {
    (
        z.iter().map(|c| c.1.re).collect(),
        z.iter().map(|c| c.1.im).collect(),
    )
}

fn push_unique(out: &mut Vec<String>, item: &str) {
    if !out.iter().any(|s| s == item) {
        out.push(item.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plan(
        rails: &[&str],
        ports: Vec<PortSpec>,
        links: Links,
        source_parts: Vec<(String, String)>,
    ) -> Plan {
        let a: PiAcAnalysis = serde_json::from_value(
            serde_json::json!({"id": "z", "kind": "pi-ac", "rails": [], "loads": []}),
        )
        .unwrap();
        let s = sim_contracts::PiAcSettings::default().resolve(&mut Defaults::default());
        Plan {
            a,
            s,
            defaults: Defaults::default(),
            rails: rails.iter().map(|r| (*r).to_owned()).collect(),
            reference: "GND".into(),
            ports,
            senses: Senses::default(),
            links,
            source_parts,
        }
    }

    #[test]
    fn unregulated_names_unmodelled_linking_and_source_parts() {
        let load = |rail: &str| PortSpec {
            part: "U1".into(),
            rail: rail.into(),
            role: Role::Load,
            pins: None,
        };
        // Unmodelled link FB1 between 3V3 and 3V3_FILT
        let pl = test_plan(
            &["3V3", "3V3_FILT"],
            vec![load("3V3_FILT")],
            Links::default().with_unmodelled(&[("FB1", ["3V3", "3V3_FILT"])]),
            vec![],
        );
        assert_eq!(pl.unregulated(&[None]), vec!["FB1"]);
        // Unmodelled series switch Q1 feeding VOUT with no regulator port
        let pl2 = test_plan(
            &["VOUT"],
            vec![load("VOUT")],
            Links::default(),
            vec![("VOUT".into(), "Q1".into())],
        );
        assert_eq!(pl2.unregulated(&[None]), vec!["Q1"]);
    }
}
