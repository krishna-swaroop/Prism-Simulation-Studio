//! The decoupling result: the summary, its findings and the loads' curves.

use crate::Produced;
use crate::output::Failure;
use crate::pi_decoupling::{Case, Kind, Origin};
use crate::pi_droop::counted;
use crate::pi_engine::{extraction_summary, rail_v};
use crate::pi_summary::{engine_warnings, series};
use pdn::decoupling::optimise::{Outcome, Step, Suggestion};
use pdn::decoupling::problem::State;
use pdn::decoupling::rank::Ranked;
use pdn::decoupling::score::Score;
use pdn::impedance::attach::Seat;
use pdn::impedance::evaluate::{Site, evaluate};
use pdn::parts::model::Model;
use sim_contracts::{
    AnalysisSummary, CapacitorSummary, DecouplingOptimiser, DecouplingScore, DecouplingStep,
    DecouplingSummary, Finding, Fix, FrequencyBand, OptimisationSummary, ParetoPoint,
    PiLoadSummary, PortInductance, ResultField, SiteChange,
};

/// What the engine worked out for one case.
pub(crate) struct Found<'a> {
    pub now: Score,
    /// The score with perfect parts on every site that may change.
    pub perfect: Score,
    pub ranked: Vec<Ranked>,
    pub suggestions: Vec<Suggestion>,
    pub best: Option<(&'a DecouplingOptimiser, Outcome)>,
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn scored(s: &Score) -> DecouplingScore {
    let mut loads = s.loads.iter();
    let first = loads.next();
    let worst = first.map(|first| {
        loads.fold(first, |a, b| {
            if b.worst_margin_db < a.worst_margin_db {
                b
            } else {
                a
            }
        })
    });
    DecouplingScore {
        worst_margin_db: worst.map(|w| w.worst_margin_db),
        worst_load: worst.map(|w| w.name.clone()),
        worst_f_hz: worst.map(|w| w.at_hz),
        violation_db_decades: s.violation_db_decades,
        met: s.met,
        count: count(s.count),
        bom_lines: count(s.bom_lines),
        cost: s.cost,
        area_mm2: s.area_m2.map(|a| a * 1e6),
    }
}

fn loads(case: &Case<'_>, now: &Score) -> Vec<PiLoadSummary> {
    let of = |k: usize| {
        let j = case.judged.iter().position(|&j| j == k)?;
        now.loads.get(j)
    };
    let loads = case.net.plan.a.loads.iter().enumerate();
    loads
        .map(|(k, l)| {
            let s = of(k);
            let met = s.map(|s| s.worst_margin_db >= case.problem.guard_db);
            PiLoadSummary {
                id: l.id.clone(),
                part: l.part.clone(),
                rail: l.rail.clone(),
                target: l.target.clone(),
                tree_target: match l.target {
                    Some(_) => None,
                    None => case.staged.setup.tree_target(&l.part, &l.rail),
                },
                worst_margin_db: s.map(|s| s.worst_margin_db),
                worst_f_hz: s.map(|s| s.at_hz),
                verdict: match met {
                    None => "unjudged",
                    Some(false) => "fail",
                    Some(true) => "pass",
                }
                .into(),
            }
        })
        .collect()
}

/// The rail (a net) site `name` is on.
fn rail_of<'c>(case: &'c Case<'_>, name: &str) -> &'c str {
    let mut ports = case.net.plan.ports.iter();
    ports
        .find(|p| p.part == name)
        .map_or("", |p| p.rail.as_str())
}

fn derated(case: &Case<'_>, kind: &Kind, rail: &str) -> Option<f64> {
    let Model::Rlc(rlc) = &kind.part.model else {
        return None;
    };
    let c = case.conditions(rail);
    let factor = if c.derate {
        kind.part.derating.factor(c.bias_v, c.temp_c)
    } else {
        1.0
    };
    (rlc.c_f > 0.0).then_some(rlc.c_f * factor)
}

fn capacitor(case: &Case<'_>, r: &Ranked) -> CapacitorSummary {
    let rail = rail_of(case, &r.name);
    let kind = case.kind(r.part);
    let mut flags = Vec::new();
    if let Some(k) = kind {
        if !k.part.derates() {
            flags.push("no-bias-derating".to_owned());
        }
        match k.max_voltage_v {
            None => flags.push("no-voltage-rating".to_owned()),
            Some(v) if v < rail_v(case.staged, rail).abs() => {
                flags.push("over-rated-voltage".to_owned());
            }
            Some(_) => {}
        }
    }
    let ids = case.problem.observed.iter().map(|o| &o.name);
    let loops: Vec<PortInductance> = ids
        .zip(&r.loop_inductance_h)
        .filter_map(|(id, l)| {
            Some(PortInductance {
                port: id.clone(),
                inductance_h: (*l)?,
            })
        })
        .collect();
    let bands = r.band_of_action.iter().flatten();
    let acts = bands
        .copied()
        .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
    CapacitorSummary {
        component: component(case, &r.name),
        site: Some(r.name.clone()),
        effectiveness_db: r.effectiveness_db,
        violation_area_db_decade: r.violation_area_db_decade,
        idle: r.idle,
        mounted_inductance_h: None,
        loop_inductance: (!loops.is_empty()).then_some(loops),
        band_of_action: acts.map(|[lo, hi]| FrequencyBand {
            f_min_hz: lo,
            f_max_hz: hi,
        }),
        derated_capacitance_f: kind.and_then(|k| derated(case, k, rail)),
        flags: (!flags.is_empty()).then_some(flags),
    }
}

fn component(case: &Case<'_>, part: &str) -> String {
    format!("{}:{part}", case.staged.setup.bundle.board_id)
}

fn step(case: &Case<'_>, from: &State, to: &State, score: &Score) -> DecouplingStep {
    DecouplingStep {
        changes: case.changes(from, to),
        score: scored(score),
    }
}

fn suggested(case: &Case<'_>, s: &Suggestion) -> Result<DecouplingStep, Failure> {
    let after = pdn::decoupling::moves::apply(&case.problem, &case.state, s.mv)
        .map_err(|e| Failure::new("decoupling-failed", e))?;
    Ok(step(case, &case.state, &after, &s.score))
}

/// The search's steps; moves made as one change are one step.
fn steps(case: &Case<'_>, moves: &[Step]) -> Result<Vec<DecouplingStep>, Failure> {
    let mut out = Vec::new();
    let mut from = case.state.clone();
    let mut now = from.clone();
    for m in moves {
        now = pdn::decoupling::moves::apply(&case.problem, &now, m.mv)
            .map_err(|e| Failure::new("decoupling-failed", e))?;
        if !m.partial {
            out.push(step(case, &from, &now, &m.score));
            from = now.clone();
        }
    }
    Ok(out)
}

fn optimisation(
    case: &Case<'_>,
    (o, found): &(&DecouplingOptimiser, Outcome),
) -> Result<OptimisationSummary, Failure> {
    let front = found.front.iter();
    Ok(OptimisationSummary {
        objective: o.objective.clone().unwrap_or_default(),
        met: found.met,
        steps: steps(case, &found.trajectory)?,
        changes: case.changes(&case.state, &found.state),
        score: scored(&found.score),
        front: front
            .map(|p| ParetoPoint {
                changes: case.changes(&case.state, &p.state),
                score: scored(&p.score),
            })
            .collect(),
    })
}

/// The loads' impedance over the whole sweep with the parts of `state`.
fn curves(case: &Case<'_>, state: &State, tag: &str) -> Result<Vec<ResultField>, Failure> {
    let ports = case.net.load_ports()?;
    let filled = case.problem.sites.iter().zip(&state.0);
    let sites: Vec<Site> = filled
        .filter_map(|(s, p)| {
            Some(Site {
                at: Seat {
                    port: s.port,
                    sense: s.sense.unwrap_or(s.port),
                },
                z: case.problem.parts[(*p)?].z.clone(),
            })
        })
        .collect();
    let e =
        evaluate(case.problem.x, &ports, &sites).map_err(|e| Failure::new("evaluate-failed", e))?;
    let loads = case.net.plan.a.loads.iter().enumerate();
    Ok(loads
        .map(|(k, l)| {
            let id = format!("z-{}{tag}", l.id);
            series(id, vec![l.id.clone()], &e.freqs, &e.curve(k, k))
        })
        .collect())
}

fn hertz(f: f64) -> String {
    crate::pi_droop::hertz(f)
}

/// A change in words.
fn words(case: &Case<'_>, changes: &[SiteChange]) -> String {
    let filled = |c: &SiteChange| {
        let site = case.problem.sites.iter().position(|s| s.name == c.site);
        site.is_some_and(|s| case.state.0[s].is_some())
    };
    let one = |c: &SiteChange| {
        let what = match (&c.part, &c.like) {
            (Some(id), _) => id.clone(),
            (None, Some(like)) => format!("a part like {like}"),
            (None, None) => return format!("remove {}", c.site),
        };
        if filled(c) {
            format!("change {} to {what}", c.site)
        } else {
            format!("put {what} on {}", c.site)
        }
    };
    let all: Vec<String> = changes.iter().map(one).collect();
    let text = all.join(" and ");
    let mut letters = text.chars();
    letters.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(letters).collect()
    })
}

fn note(kind: &str, severity: &str, text: String) -> Finding {
    Finding {
        check: "decoupling".into(),
        kind: kind.into(),
        severity: severity.into(),
        text,
        ..Finding::default()
    }
}

fn fix(case: &Case<'_>, s: &DecouplingStep) -> Fix {
    let after = s.score.worst_margin_db;
    let gain = after.map_or_else(String::new, |m| format!(": worst margin becomes {m:.1} dB"));
    let unrated = |c: &SiteChange| {
        let id = c.part.as_ref()?;
        let mut library = case.staged.setup.library.iter().flatten();
        library.find(|l| l.id == *id && l.max_voltage_v.is_none())
    };
    let mut rating = String::new();
    if let Some(l) = s.changes.iter().find_map(unrated) {
        rating = format!(" The voltage rating of {} is not known.", l.id);
    }
    Fix {
        kind: "change-parts".into(),
        objects: s.changes.iter().map(|c| component(case, &c.site)).collect(),
        text: format!("{}{gain}.{rating}", words(case, &s.changes)),
        value: after,
        estimate: false,
    }
}

/// Loads that miss their target, with the changes that help.
fn missed(case: &Case<'_>, loads: &[PiLoadSummary], helps: &[DecouplingStep]) -> Vec<Finding> {
    let short = loads.iter().filter(|l| l.verdict == "fail");
    short
        .map(|l| {
            let (margin, f) = (
                l.worst_margin_db.unwrap_or_default(),
                l.worst_f_hz.unwrap_or_default(),
            );
            let text = if margin < 0.0 {
                format!(
                    "{} is {:.1} dB over its target impedance at {}.",
                    l.part,
                    -margin,
                    hertz(f)
                )
            } else {
                format!(
                    "{} meets its target by {margin:.1} dB at {}, less than the {:.1} dB asked for.",
                    l.part,
                    hertz(f),
                    case.problem.guard_db
                )
            };
            Finding {
                rail: Some(l.rail.clone()),
                load: Some(l.id.clone()),
                value: Some(margin),
                limit: Some(case.problem.guard_db),
                unit: Some("dB".into()),
                at_hz: Some(f),
                objects: vec![component(case, &l.part)],
                fixes: helps.iter().map(|s| fix(case, s)).collect(),
                ..note("target-missed", "fail", text)
            }
        })
        .collect()
}

/// What the answer rests on that the tree does not have.
fn gaps(case: &Case<'_>) -> Vec<Finding> {
    let mut out = Vec::new();
    let refs = |parts: &[String]| parts.iter().map(|p| component(case, p)).collect();
    let open: Vec<String> = case.net.unmodelled(case.staged);
    if !open.is_empty() {
        let text = format!(
            "No model for {} on these rails: counted as absent.",
            counted(open.len(), "part")
        );
        out.push(Finding {
            objects: refs(&open),
            ..note("parts-without-model", "warn", text)
        });
    }
    let unregulated = case.net.plan.unregulated(&case.net.models);
    if !unregulated.is_empty() {
        let text = format!(
            "The regulator of {} has no output impedance: the capacitors are judged from {} up.",
            unregulated.join(", "),
            hertz(case.problem.band[0])
        );
        out.push(Finding {
            objects: refs(&unregulated),
            ..note("regulator-without-model", "warn", text)
        });
    }
    out
}

/// Loads whose target no choice of parts on these sites can meet.
fn out_of_reach(case: &Case<'_>, perfect: &Score) -> Vec<Finding> {
    if case.problem.sites.iter().all(|s| s.locked) {
        let text = "These rails have no capacitor to ground and no empty place for one.";
        return vec![note("no-sites", "warn", text.into())];
    }
    let short = perfect.loads.iter().zip(&case.judged);
    short
        .filter(|(s, _)| s.worst_margin_db < case.problem.guard_db)
        .map(|(s, &k)| {
            let load = &case.net.plan.a.loads[k];
            let text = format!(
                "No capacitor on these sites can bring {} to its target: with perfect parts on \
                 all of them it is still {:.1} dB short at {}. The connection between the sites \
                 and the load is the limit: sites closer to its pins, more vias, a thinner plane \
                 pair, or a slower current step.",
                load.part,
                case.problem.guard_db - s.worst_margin_db,
                hertz(s.at_hz)
            );
            Finding {
                rail: Some(load.rail.clone()),
                load: Some(load.id.clone()),
                value: Some(s.worst_margin_db),
                limit: Some(case.problem.guard_db),
                unit: Some("dB".into()),
                at_hz: Some(s.at_hz),
                objects: vec![component(case, &load.part)],
                ..note("out-of-reach", "warn", text)
            }
        })
        .collect()
}

/// Parts above their rating, and parts that do nothing.
fn on_parts(case: &Case<'_>, capacitors: &[CapacitorSummary]) -> Vec<Finding> {
    let mut out = Vec::new();
    let flagged = |c: &&CapacitorSummary| {
        let flags = c.flags.iter().flatten();
        flags.into_iter().any(|f| f == "over-rated-voltage")
    };
    for c in capacitors.iter().filter(flagged) {
        let site = c.site.clone().unwrap_or_default();
        let volts = rail_v(case.staged, rail_of(case, &site)).abs();
        let text = format!("{site} is on a {volts:.2} V rail, above its rated voltage.");
        out.push(Finding {
            value: Some(volts),
            unit: Some("V".into()),
            objects: vec![c.component.clone()],
            ..note("over-rated-voltage", "fail", text)
        });
    }
    let idle: Vec<String> = capacitors
        .iter()
        .filter(|c| c.idle)
        .map(|c| c.component.clone())
        .collect();
    if !idle.is_empty() {
        let text = format!(
            "No margin is lost when any one of these capacitors ({} of {}) is removed. Several of \
             them together may matter: try it as a change first.",
            idle.len(),
            capacitors.len()
        );
        out.push(Finding {
            objects: idle,
            ..note("idle-capacitors", "info", text)
        });
    }
    out
}

/// A search that did not reach the targets.
fn not_found(best: Option<&(&DecouplingOptimiser, Outcome)>) -> Option<Finding> {
    let (_, found) = best.filter(|b| !b.1.met)?;
    let limits = if found.limits_broken.is_empty() {
        String::new()
    } else {
        format!(" Limits not kept: {}.", found.limits_broken.join("; "))
    };
    let text = format!(
        "The search found no set of these parts on these sites that meets every target; the \
             best reaches {:.1} dB.{limits}",
        found.score.worst_margin_db
    );
    Some(note("no-set-found", "warn", text))
}

/// The run's output.
///
/// # Errors
/// A move of the search that does not apply, or a singular point.
pub(crate) fn output(case: &Case<'_>, found: &Found<'_>) -> Result<Produced, Failure> {
    let loads = loads(case, &found.now);
    let best = found.best.as_ref();
    let mut capacitors: Vec<CapacitorSummary> =
        found.ranked.iter().map(|r| capacitor(case, r)).collect();
    capacitors.sort_by(|a, b| {
        let area = |c: &CapacitorSummary| c.violation_area_db_decade;
        let gain = |c: &CapacitorSummary| c.effectiveness_db;
        (area(b).total_cmp(&area(a))).then(gain(b).total_cmp(&gain(a)))
    });
    let suggestions = found
        .suggestions
        .iter()
        .map(|s| suggested(case, s))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fields = curves(case, &case.state, "")?;
    if let Some((_, best)) = best {
        fields.extend(curves(case, &best.state, "-proposed")?);
    }
    let mut findings = missed(case, &loads, &suggestions);
    findings.extend(out_of_reach(case, &found.perfect));
    findings.extend(on_parts(case, &capacitors));
    findings.extend(not_found(best));
    findings.extend(gaps(case));
    let [lo, hi] = case.problem.band;
    Ok(Produced {
        summary: AnalysisSummary::Decoupling(DecouplingSummary {
            kind: "decoupling".into(),
            band: FrequencyBand {
                f_min_hz: lo,
                f_max_hz: hi,
            },
            extraction: extraction_summary(&case.net.ex),
            loads,
            score: scored(&found.now),
            capacitors,
            suggestions,
            optimisation: best.map(|b| optimisation(case, b)).transpose()?,
            findings,
        }),
        realization: None,
        warnings: engine_warnings(&case.net.ex),
        artifacts: Vec::new(),
        fields,
    })
}

/// How a kind is named in the setup.
impl std::fmt::Display for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Library(id) => write!(f, "library part {id}"),
            Self::Like(part) => write!(f, "part like {part}"),
        }
    }
}
