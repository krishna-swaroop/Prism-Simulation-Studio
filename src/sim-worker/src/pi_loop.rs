//! `peec-loop`: the commutation loop of each switching converter and how
//! well the board lays it out. The converters, their rails and return pins,
//! and the switching frequency are the power tree's; the loop's parts are
//! found from the board's pads and nets ([`peec_loop::hotloop`]); the copper
//! around them is solved by [`peec_loop::stage`].
//!
//! A loop passes or fails only when the tree gives its converter a limit;
//! there is no default. Findings say what would lower the inductance, each
//! predicted by solving the changed loop.

mod board;
mod findings;
#[cfg(test)]
mod oracle;
mod report;
#[cfg(test)]
mod tests;
mod vias;

use crate::Produced;
use crate::output::Failure;
use crate::pi_engine;
use crate::pi_extract::{PortSpec, Role};
use crate::progress::Progress;
use crate::staging::Staged;
use board::{Ask, Board, Electrics, Frame};
use board_model::poly::Rect;
use pdn::parts::Conditions;
use peec_loop::hotloop::{self, Cell, HotLoop, Topology};
use peec_loop::region;
use peec_loop::stage::{Answer, Device, Devices, Stage};
use sim_contracts::{
    Analysis, AnalysisRealization, AnalysisSpec, AnalysisSummary, Defaults, Finding, FrequencySet,
    GeometryKey, LoopInductanceAnalysis, LoopInductanceRealization, LoopInductanceSummary,
    ResultWarning, SimSetup,
};
use sim_numerics::Complex64;
use vias::ViaSite;

pub const ENGINE_ID: &str = "peec-loop";

const NM: f64 = region::NM;
const SHORT: Option<Complex64> = Some(Complex64::new(0.0, 0.0));
/// Branches of the dense solve when the setup gives no limit.
const BRANCHES: i32 = 9000;
/// Copper kept around the loop's parts when the setup gives no margin (m).
const MARGIN_M: f64 = 5e-3;
/// Capacitors further than this from the switches are not part of the loop,
/// unless none is nearer (nm).
const REACH_NM: f64 = 6e6;
const MOST_FITTED: usize = 12;
const MOST_FREE: usize = 4;
/// Multiples of the switching frequency solved: its edges ring far above it.
const MULTIPLES: [f64; 3] = [1.0, 10.0, 100.0];
/// Solved when no switching frequency is known (Hz).
const UNKNOWN_HZ: [f64; 3] = [1e5, 1e6, 1e7];
/// Most frequencies of one analysis.
const MOST_FREQUENCIES: usize = 200;

/// A place a capacitor stands, or could.
struct Seat {
    part: String,
    /// `false` for a footprint the setup leaves unpopulated.
    fitted: bool,
    distance_m: f64,
    /// The part's own impedance at each frequency, when it has a model.
    z: Option<Vec<Complex64>>,
}

/// One solved loop.
struct Case {
    id: String,
    ask: Ask,
    hot: HotLoop,
    stage: Stage,
    seats: Vec<Seat>,
    sites: Vec<ViaSite>,
    f_hz: Vec<f64>,
    /// Frequency the current field is drawn at.
    field: usize,
    /// Capacitors on the loop's nets out of its reach.
    far: Vec<String>,
    /// Seats nearer to another converter's switches: put there for it.
    others: Vec<usize>,
}

impl Case {
    /// Index of the highest frequency: where the loop's copper is judged.
    fn top(&self) -> usize {
        self.f_hz.len() - 1
    }

    /// The fitted capacitors as shorts: the copper's own loop.
    fn shorts(&self) -> Vec<Option<Complex64>> {
        let fitted = self.seats.iter().map(|s| s.fitted);
        fitted.map(|f| SHORT.filter(|_| f)).collect()
    }

    /// The fitted capacitors with their own impedance at frequency `k`;
    /// `None` unless every one has a model and conducts there.
    fn loaded(&self, k: usize) -> Option<Vec<Option<Complex64>>> {
        let of = |s: &Seat| match &s.z {
            _ if !s.fitted => Some(None),
            Some(z) => z.get(k).filter(|z| z.is_finite()).map(|z| Some(*z)),
            None => None,
        };
        self.seats.iter().map(of).collect()
    }

    fn modelled(&self) -> bool {
        self.seats.iter().all(|s| !s.fitted || s.z.is_some())
    }

    /// The loop with only the seats `keep` closed.
    fn through(&self, k: usize, keep: impl Fn(usize) -> bool) -> Option<Answer> {
        let on: Vec<_> = (0..self.seats.len())
            .map(|i| SHORT.filter(|_| keep(i)))
            .collect();
        self.stage.answer(k, &on, &[])
    }
}

/// What the analysis asks of every loop.
struct Request {
    a: LoopInductanceAnalysis,
    margin_nm: f64,
    budget: usize,
    defaults: Defaults,
}

fn request(analysis: &Analysis) -> Result<Request, Failure> {
    let spec = analysis
        .spec()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    let Some(AnalysisSpec::LoopInductance(mut a)) = spec else {
        let text = format!("{} is not loop-inductance", analysis.id);
        return Err(Failure::new("wrong-analysis", text));
    };
    if a.converters.is_empty() {
        let text = format!("{} names no converter", analysis.id);
        return Err(Failure::new("no-converter", text));
    }
    let mut defaults = Defaults::default();
    let region = a.region.get_or_insert_default();
    let margin_nm = defaults.fill("/region/margin_m", &mut region.margin_m, MARGIN_M) * NM;
    let s = a.settings.get_or_insert_default();
    let budget = defaults.fill("/dense_max_branches", &mut s.dense_max_branches, BRANCHES);
    Ok(Request {
        a,
        margin_nm,
        budget: usize::try_from(budget).unwrap_or(0),
        defaults,
    })
}

/// What `ask` finds of each converter in `named`. One the setup says too
/// little of gets a finding; when that is all of them, the first failure.
fn asks(
    named: &[String],
    ask: impl Fn(&str) -> Result<Ask, Failure>,
    findings: &mut Vec<Finding>,
) -> Result<Vec<Ask>, Failure> {
    let (mut asks, mut first) = (Vec::new(), None);
    for id in named {
        match ask(id) {
            Ok(ask) => asks.push(ask),
            Err(e) => {
                findings.push(findings::not_asked(id, &e.message));
                first = first.or(Some(e));
            }
        }
    }
    match first {
        Some(e) if asks.is_empty() => Err(e),
        _ => Ok(asks),
    }
}

/// Frequencies of a loop, rising, and the index its field is drawn at.
fn frequencies(a: &LoopInductanceAnalysis, ask: &Ask) -> Result<(Vec<f64>, usize), Failure> {
    let switching = ask.switching_hz.or(a.switching_frequency_hz);
    let mut f: Vec<f64> = match &a.frequencies {
        Some(FrequencySet::List(l)) => l.values_hz.clone(),
        Some(FrequencySet::Log(s)) => {
            let decades = (s.f_max_hz / s.f_min_hz).log10();
            let steps = (decades * f64::from(s.points_per_decade)).ceil().max(1.0);
            let n = steps.min(1e4) as u32;
            let at = |i| s.f_min_hz * 10f64.powf(decades * f64::from(i) / f64::from(n));
            (0..=n).map(at).collect()
        }
        None => {
            let known = switching.map_or(UNKNOWN_HZ, |s| MULTIPLES.map(|m| m * s));
            std::iter::once(0.0).chain(known).collect()
        }
    };
    f.sort_by(f64::total_cmp);
    f.dedup();
    let bad = |v: &f64| !v.is_finite() || *v < 0.0;
    if f.last().is_none_or(|v| *v <= 0.0) || f.iter().any(bad) || f.len() > MOST_FREQUENCIES {
        let text = format!("1 to {MOST_FREQUENCIES} frequencies, at least one above 0, are needed");
        return Err(Failure::new("bad-frequencies", text));
    }
    let far = |v: f64| switching.map_or(0.0, |s| (v.max(1e-3) / s).ln().abs());
    let ac = (0..f.len()).filter(|&k| f[k] > 0.0);
    let field = ac.min_by(|&a, &b| far(f[a]).total_cmp(&far(f[b])));
    Ok((f, field.unwrap_or(0)))
}

/// What every loop of the board is solved with.
struct Context<'a> {
    setup: &'a SimSetup,
    board: &'a Board,
    request: &'a Request,
    electrics: &'a Electrics,
    /// The switches' pads of every loop, by loop id.
    switches: &'a [(String, Vec<Rect>)],
}

/// The switches of a loop as devices.
fn switches(board: &Board, hot: &HotLoop) -> Devices {
    let device = |s: &hotloop::Switch| {
        let pads = |p: &[String]| p.iter().map(|n| format!("{}.{n}", s.part)).collect();
        Device {
            part: s.part.clone(),
            upper: pads(&s.upper),
            lower: pads(&s.lower),
        }
    };
    let (high, low) = match &hot.cell {
        Cell::Integrated(s) => (vec![board.own_pads(hot, device(s))], Vec::new()),
        Cell::Discrete { high, low } => (
            high.iter().map(device).collect(),
            low.iter().map(device).collect(),
        ),
    };
    Devices {
        high,
        low,
        capacitors: Vec::new(),
        ideal: false,
    }
}

/// Gives the seats with a model their impedance at `f_hz`, at `bias_v`.
fn model(
    staged: &Staged,
    board_c: f64,
    seats: &mut [Seat],
    (bias_v, f_hz): (f64, &[f64]),
) -> Result<(), Failure> {
    let port = |s: &Seat| PortSpec {
        part: s.part.clone(),
        rail: String::new(),
        role: Role::Site,
        pins: None,
    };
    let ports: Vec<PortSpec> = seats.iter().map(port).collect();
    let conditions = Conditions {
        bias_v,
        temp_c: board_c,
        derate: true,
    };
    let models = pi_engine::parts(staged, &ports)?;
    for (seat, model) in seats.iter_mut().zip(models) {
        seat.z = model.map(|m| {
            let at = |f: &f64| m.impedance(std::f64::consts::TAU * f, &conditions);
            f_hz.iter().map(at).collect()
        });
    }
    Ok(())
}

/// Fills in the seats' impedance, given their bias and the frequencies.
type Models<'a> = dyn Fn(&mut [Seat], f64, &[f64]) -> Result<(), Failure> + 'a;

/// What a loop needs from the setup's models and the rest of the board.
struct Around<'a> {
    /// Fills in the seats' impedance, given their bias and the frequencies.
    models: &'a Models<'a>,
    /// Places for more return vias.
    sites: &'a dyn Fn(&HotLoop, &Devices, &Frame) -> Vec<ViaSite>,
}

/// The pads of a loop's switches.
fn switch_pads(board: &Board, d: &Devices) -> Vec<Rect> {
    d.high
        .iter()
        .chain(&d.low)
        .flat_map(|s| s.upper.iter().chain(&s.lower))
        .flat_map(|p| board.pad(p))
        .map(|p| p.area)
        .collect()
}

/// Distance between a part's pads and `pads` (nm).
fn distance(board: &Board, part: &str, pads: &[Rect]) -> Option<f64> {
    let own = board.part_pads(part);
    let gaps = own
        .iter()
        .flat_map(|a| pads.iter().map(|b| region::gap(&a.area, b)));
    gaps.min_by(f64::total_cmp)
}

impl Context<'_> {
    /// The seats nearer to the switches of another loop than to `id`'s.
    fn others(&self, id: &str, seats: &[Seat]) -> Vec<usize> {
        let nearer = |s: &Seat| {
            let mut rest = self.switches.iter().filter(|x| x.0 != id);
            rest.any(|x| distance(self.board, &s.part, &x.1).is_some_and(|d| d / NM < s.distance_m))
        };
        (0..seats.len()).filter(|&i| nearer(&seats[i])).collect()
    }

    /// The seats near the loop, nearest first, fitted before free, and the
    /// fitted capacitors out of reach.
    fn seats(&self, hot: &HotLoop, d: &Devices) -> (Vec<Seat>, Vec<String>) {
        let pads = switch_pads(self.board, d);
        let mut near: Vec<(f64, &String)> = hot
            .capacitors
            .iter()
            .filter_map(|c| Some((distance(self.board, c, &pads)?, c)))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        let (mut seats, mut far) = (Vec::new(), Vec::new());
        for fitted in [true, false] {
            let most = if fitted { MOST_FITTED } else { MOST_FREE };
            let of = near.iter().filter(|n| self.board.fitted(n.1) == fitted);
            for (rank, (gap, part)) in of.enumerate() {
                let reached = *gap <= REACH_NM || (fitted && rank == 0);
                if reached && rank < most {
                    seats.push(Seat {
                        part: (*part).clone(),
                        fitted,
                        distance_m: gap / NM,
                        z: None,
                    });
                } else if fitted {
                    far.push((*part).clone());
                }
            }
        }
        (seats, far)
    }

    /// The loop's copper, solved. The error says what stopped it.
    fn case(
        &self,
        around: &Around<'_>,
        (id, ask, hot): (String, &Ask, HotLoop),
    ) -> Result<Case, Stopped> {
        let mut devices = switches(self.board, &hot);
        let (mut seats, far) = self.seats(&hot, &devices);
        if !seats.iter().any(|s| s.fitted) {
            return Err(Stopped::NoCapacitor(Box::new(hot)));
        }
        let (f_hz, field) = frequencies(&self.request.a, ask).map_err(Stopped::Failed)?;
        let bias_v = match hot.topology {
            Topology::Buck => ask.input_v,
            Topology::Boost => ask.output_v,
        };
        (around.models)(&mut seats, bias_v, &f_hz).map_err(Stopped::Failed)?;
        devices.capacitors = seats
            .iter()
            .map(|s| self.board.capacitor(&s.part, &hot))
            .collect();
        let frame = Frame::new(self.board, &devices, self.request);
        let sites = (around.sites)(&hot, &devices, &frame);
        let places: Vec<_> = sites.iter().map(|s| s.site.clone()).collect();
        let window = frame.window(&hot, &places, self.request);
        let unsolved = |e: String| Stopped::Unsolved(Box::new(hot.clone()), e);
        let copper = self.electrics.copper(&self.board.model);
        let region = region::build(&copper, &window).map_err(|e| unsolved(e.to_string()))?;
        let stage = Stage::solve(region, devices, sites.len(), &f_hz)
            .map_err(|e| unsolved(e.to_string()))?;
        Ok(Case {
            others: self.others(&id, &seats),
            id,
            ask: ask.clone(),
            hot,
            stage,
            seats,
            sites,
            f_hz,
            field,
            far,
        })
    }
}

/// Why a loop found has no answer.
enum Stopped {
    NoCapacitor(Box<HotLoop>),
    Unsolved(Box<HotLoop>, String),
    Failed(Failure),
}

/// What was solved, for the log.
fn described(case: &Case) -> String {
    let sites = (0..case.sites.len()).filter(|&k| case.stage.has_site(k));
    format!(
        "loop {}: {} capacitors, {} places for a via, {} branches, {:.0} um cells",
        case.id,
        case.seats.len(),
        sites.count(),
        case.stage.net.branches.len(),
        case.stage.region.cell_m * 1e6
    )
}

/// Collects the result over the loops.
#[derive(Default)]
struct Collected {
    summary: Vec<sim_contracts::LoopSummary>,
    converters: Vec<sim_contracts::ConverterLoop>,
    findings: Vec<Finding>,
    warnings: Vec<ResultWarning>,
    artifacts: Vec<sim_contracts::ResultArtifact>,
    fields: Vec<sim_contracts::ResultField>,
}

impl Collected {
    fn add(
        &mut self,
        cx: &Context<'_>,
        case: &Case,
        (root, key): (&std::path::Path, &GeometryKey),
    ) -> Result<(), Failure> {
        let (extra, plan) = findings::of(cx, case);
        self.findings.extend(extra);
        let (artifacts, paths) = report::packs(root, case, key)?;
        self.artifacts.extend(artifacts);
        self.fields.extend(report::fields(case, &plan));
        self.summary.extend(report::summary(case));
        self.converters
            .push(report::converter(cx.board, case, paths));
        Ok(())
    }
}

/// The loops of `ask`; a loop's id is its converter's, numbered from the
/// second phase on.
fn loops(board: &Board, ask: &Ask) -> Result<Vec<(String, HotLoop)>, hotloop::NotFound> {
    let found = hotloop::find(&board.parts, ask.converter())?;
    let id = |k: usize| match k {
        0 => ask.id.clone(),
        k => format!("{}-{}", ask.id, k + 1),
    };
    Ok(found
        .into_iter()
        .enumerate()
        .map(|(k, h)| (id(k), h))
        .collect())
}

/// Runs a loop-inductance analysis of the staged job.
///
/// # Errors
/// A [`Failure`] with a stable code when the setup lacks a fact the engine
/// needs. A converter whose loop is not on the board is a finding instead.
pub(crate) fn run(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &prism_geometry::Geometry<'_>,
    key: &GeometryKey,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let mut request = request(analysis)?;
    progress.stage("find-loops");
    let mut board = Board::new(&staged.setup, geometry)?;
    let named = request.a.converters.clone();
    let mut out = Collected::default();
    let ask = |id: &str| board.ask(&staged.setup, geometry, id);
    let asks = asks(&named, ask, &mut out.findings)?;
    let mut found = Vec::new();
    for ask in &asks {
        if ask
            .switching_hz
            .or(request.a.switching_frequency_hz)
            .is_none()
            && request.a.frequencies.is_none()
        {
            out.warnings.push(ResultWarning {
                code: "no-switching-frequency".into(),
                message: format!(
                    "the power tree gives {} no switching frequency; solved at 0, 100 kHz, 1 MHz and 10 MHz",
                    ask.id
                ),
                refs: None,
            });
        }
        match loops(&board, ask) {
            Ok(l) => found.extend(l.into_iter().map(|(id, h)| (id, ask, h))),
            Err(e) => out.findings.push(findings::not_found(&board, ask, &e)),
        }
    }
    let region = request.a.region.as_ref();
    let more = region.and_then(|r| r.nets.clone()).unwrap_or_default();
    board.lower(geometry, found.iter().map(|f| &f.2), &more)?;
    let electrics = Electrics::new(&staged.setup, geometry, &board.model, &mut request.defaults)?;
    progress.stage("solve");
    let switches: Vec<(String, Vec<Rect>)> = found
        .iter()
        .map(|(id, _, hot)| (id.clone(), switch_pads(&board, &switches(&board, hot))))
        .collect();
    let cx = Context {
        setup: &staged.setup,
        board: &board,
        request: &request,
        electrics: &electrics,
        switches: &switches,
    };
    let around = Around {
        models: &|seats, bias_v, f_hz| model(staged, electrics.board_c, seats, (bias_v, f_hz)),
        sites: &|hot, d, frame| vias::sites(geometry, &board, hot, (d, frame)),
    };
    let count = found.len();
    for (k, (id, ask, hot)) in found.into_iter().enumerate() {
        progress.fraction(0.1 + 0.85 * k as f64 / count as f64, &format!("loop {id}"));
        match cx.case(&around, (id, ask, hot)) {
            Ok(case) => {
                progress.log("info", described(&case));
                out.add(&cx, &case, (&staged.root, key))?;
            }
            Err(Stopped::Failed(failure)) => return Err(failure),
            Err(Stopped::NoCapacitor(hot)) => {
                out.findings.push(findings::no_capacitor(&board, ask, &hot));
            }
            Err(Stopped::Unsolved(hot, why)) => {
                out.findings
                    .push(findings::unsolved(&board, ask, &hot, &why));
            }
        }
    }
    Ok(produced(request, out))
}

fn produced(request: Request, out: Collected) -> Produced {
    Produced {
        summary: AnalysisSummary::LoopInductance(LoopInductanceSummary {
            kind: "loop-inductance".into(),
            loops: out.summary,
            converters: Some(out.converters),
            findings: Some(out.findings),
        }),
        realization: Some(AnalysisRealization::LoopInductance(
            LoopInductanceRealization {
                kind: "loop-inductance".into(),
                settings: request.a.settings.unwrap_or_default(),
                defaults: request.defaults.0,
            },
        )),
        warnings: out.warnings,
        artifacts: out.artifacts,
        fields: out.fields,
    }
}
