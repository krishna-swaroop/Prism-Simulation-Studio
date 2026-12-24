//! What would make a loop smaller. Every change is predicted by solving
//! the changed loop; only a change the solve leaves something out of (a
//! plane that does not exist, a pour a via would cut) is an estimate.

use super::board::{Ask, Board, Frame};
use super::{Case, Context, SHORT};
use board_model::model::{BoardModel, Plane};
use board_model::poly;
use peec_loop::hotloop::{HotLoop, NotFound};
use peec_loop::region;
use peec_loop::stage::Stage;
use sim_contracts::{FieldPoint, Finding, Fix};
use sim_numerics::Complex64;

/// A capacitor with less than this share of the current at every frequency,
/// and less than a third of an even share, does almost nothing.
const IDLE: f64 = 0.05;
/// Changes that lower the inductance by less than this are not worth a
/// finding; by more than [`LARGE`] they are a warning.
const WORTH: f64 = 0.05;
const LARGE: f64 = 0.2;
/// An added via that brings less than this ends the search for more.
const VIA_WORTH: f64 = 0.02;
const MOST_VIAS: usize = 6;
/// Return copper under less than this share of the loop is no plane.
const COVERED: f64 = 0.5;

/// An inductance in the unit it reads best in.
fn henry(l: f64) -> String {
    if l < 1e-9 {
        format!("{:.0} pH", l * 1e12)
    } else {
        format!("{:.2} nH", l * 1e9)
    }
}

fn hertz(f: f64) -> String {
    match f {
        f if f >= 1e9 => format!("{:.3} GHz", f / 1e9),
        f if f >= 1e6 => format!("{:.3} MHz", f / 1e6),
        f if f >= 1e3 => format!("{:.3} kHz", f / 1e3),
        f => format!("{f:.0} Hz"),
    }
}

fn finding(kind: &str, severity: &str, text: String) -> Finding {
    Finding {
        check: "loop".into(),
        kind: kind.into(),
        severity: severity.into(),
        text,
        ..Finding::default()
    }
}

/// The setup does not say enough of converter `id` to look for its loop.
pub fn not_asked(id: &str, why: &str) -> Finding {
    let text = format!("The hot loop was not looked for: {why}.");
    let mut f = finding("converter-unclear", "warn", text);
    f.loop_id = Some(id.to_owned());
    f
}

/// The converter's loop cannot be made out on the board.
pub fn not_found(board: &Board, ask: &Ask, why: &NotFound) -> Finding {
    let mut f = finding(
        "loop-not-found",
        "warn",
        format!("The hot loop of {} was not found: {why}.", ask.part),
    );
    f.objects = vec![board.reference(&ask.part)];
    f.loop_id = Some(ask.id.clone());
    f
}

pub fn no_capacitor(board: &Board, ask: &Ask, hot: &HotLoop) -> Finding {
    let mut f = finding(
        "no-loop-capacitor",
        "warn",
        format!(
            "No fitted capacitor joins {} to {} near {}, so its switched current has no local path.",
            hot.hot_net, hot.return_net, ask.part
        ),
    );
    f.objects = vec![board.reference(&ask.part), board.reference(&hot.hot_net)];
    f.loop_id = Some(ask.id.clone());
    f
}

pub fn unsolved(board: &Board, ask: &Ask, hot: &HotLoop, why: &str) -> Finding {
    let mut f = finding(
        "loop-not-solved",
        "warn",
        format!(
            "The hot loop of {} was found but not solved: {why}.",
            ask.part
        ),
    );
    f.objects = vec![board.reference(&ask.part), board.reference(&hot.switch_net)];
    f.loop_id = Some(ask.id.clone());
    f
}

/// A better loop: its inductance beside the present one.
struct Better {
    now: f64,
    then: f64,
}

impl Better {
    fn gain(&self) -> f64 {
        1.0 - self.then / self.now
    }

    fn severity(&self) -> &'static str {
        if self.gain() >= LARGE { "warn" } else { "info" }
    }
}

/// The findings of one loop.
struct Judge<'a> {
    cx: &'a Context<'a>,
    case: &'a Case,
    /// The loop's inductance at the highest frequency.
    now: f64,
}

/// The findings of a solved loop, and the via places they propose.
pub fn of(cx: &Context<'_>, case: &Case) -> (Vec<Finding>, Vec<usize>) {
    let Some(now) = case.stage.answer(case.top(), &case.shorts(), &[]) else {
        return (Vec::new(), Vec::new());
    };
    let judge = Judge {
        cx,
        case,
        now: now.inductance_h,
    };
    let mut out: Vec<Finding> = judge.over_limit().into_iter().collect();
    out.extend(judge.idle());
    out.extend(judge.free_place());
    out.extend(judge.swap());
    let (vias, plan) = judge.vias();
    out.extend(vias);
    out.extend(judge.no_plane());
    for f in &mut out {
        f.assumptions = judge.assumed(f.limit.is_some());
        f.loop_id = Some(case.id.clone());
    }
    (out, plan)
}

impl Judge<'_> {
    fn reference(&self, thing: &str) -> String {
        self.cx.board.reference(thing)
    }

    fn top_hz(&self) -> f64 {
        self.case.f_hz[self.case.top()]
    }

    fn better(&self, then: f64) -> Option<Better> {
        let b = Better {
            now: self.now,
            then,
        };
        (b.gain() >= WORTH).then_some(b)
    }

    /// The assumed facts a finding rests on: the switching frequency, which
    /// sets the frequencies, and for one that names it the limit.
    fn assumed(&self, limited: bool) -> Option<Vec<String>> {
        let known = self.cx.setup.provenance.as_ref()?;
        let facts = ["switching_hz", "max_loop_inductance_h"];
        let keys: Vec<String> = facts[..=usize::from(limited)]
            .iter()
            .map(|fact| format!("converters/{}/{fact}", self.case.ask.id))
            .filter(|key| known.get(key).is_some_and(|p| p.source == "assumed"))
            .collect();
        (!keys.is_empty()).then_some(keys)
    }

    /// The loop has more inductance than the tree allows it. What would
    /// lower it is in the other findings.
    fn over_limit(&self) -> Option<Finding> {
        let limit = self.case.ask.limit_h.filter(|limit| self.now > *limit)?;
        let case = self.case;
        Some(Finding {
            value: Some(self.now),
            limit: Some(limit),
            unit: Some("H".into()),
            margin_pct: Some(100.0 * (1.0 - self.now / limit)),
            at_hz: Some(self.top_hz()),
            objects: vec![
                self.reference(&case.ask.part),
                self.reference(&case.hot.switch_net),
            ],
            ..finding(
                "loop-over-limit",
                "fail",
                format!(
                    "The copper of {}'s hot loop has {} at {}, more than its limit of {}.",
                    case.ask.part,
                    henry(self.now),
                    hertz(self.top_hz()),
                    henry(limit)
                ),
            )
        })
    }

    /// A finding on the loop's inductance at the highest frequency.
    fn loop_finding(&self, kind: &str, b: &Better, text: String, fix: Fix) -> Finding {
        Finding {
            value: Some(b.now),
            unit: Some("H".into()),
            at_hz: Some(self.top_hz()),
            fixes: vec![fix],
            ..finding(kind, b.severity(), text)
        }
    }

    /// The capacitors placed for this converter that carry next to none of
    /// its current, together.
    fn idle(&self) -> Option<Finding> {
        let case = self.case;
        let fitted: Vec<usize> = (0..case.seats.len())
            .filter(|&i| case.seats[i].fitted)
            .collect();
        let limit = IDLE.min(1.0 / fitted.len() as f64 / 3.0);
        let ac = (0..case.f_hz.len()).filter(|&k| case.f_hz[k] > 0.0);
        let answers: Vec<_> = ac.filter_map(|k| case.divided(k)).collect();
        if fitted.len() < 2 || answers.is_empty() {
            return None;
        }
        let most = |i: usize| {
            let each = answers.iter().map(|a| a.capacitors[i].norm());
            each.fold(0.0, f64::max)
        };
        let idle: Vec<usize> = fitted
            .into_iter()
            .filter(|&i| most(i) < limit && !case.others.contains(&i))
            .collect();
        let share = idle.iter().map(|&i| most(i)).reduce(f64::max)?;
        let without = case.through(case.top(), |s| case.seats[s].fitted && !idle.contains(&s))?;
        let names: Vec<&str> = idle.iter().map(|&i| case.seats[i].part.as_str()).collect();
        let objects: Vec<String> = names.iter().map(|n| self.reference(n)).collect();
        let (names, each) = (names.join(", "), if idle.len() > 1 { " each" } else { "" });
        let verb = if idle.len() > 1 { "carry" } else { "carries" };
        Some(Finding {
            value: Some(100.0 * share),
            unit: Some("%".into()),
            objects: objects.clone(),
            fixes: vec![Fix {
                kind: "remove-capacitor".into(),
                objects,
                text: format!(
                    "The loop is {} without {names}, against {} with. A capacitor this far out is bulk capacitance only.",
                    henry(without.inductance_h),
                    henry(self.now)
                ),
                value: None,
                estimate: false,
            }],
            ..finding(
                "idle-capacitor",
                "info",
                format!(
                    "{names} {verb} at most {:.1} %{each} of {}'s loop current at any frequency solved.",
                    100.0 * share,
                    case.ask.part
                ),
            )
        })
    }

    /// A fitted capacitor would do more on a free footprint.
    fn free_place(&self) -> Option<Finding> {
        let case = self.case;
        let on =
            |fitted: bool| (0..case.seats.len()).filter(move |&i| case.seats[i].fitted == fitted);
        let moved = |from: usize, to: usize| {
            let keep = |s: usize| s == to || (s != from && case.seats[s].fitted);
            Some((case.through(case.top(), keep)?.inductance_h, from, to))
        };
        let each = on(true).flat_map(|a| on(false).filter_map(move |b| moved(a, b)));
        let (then, from, to) = each.min_by(|a, b| a.0.total_cmp(&b.0))?;
        let b = self.better(then)?;
        let (from, to) = (&case.seats[from].part, &case.seats[to].part);
        let objects = vec![self.reference(from), self.reference(to)];
        let fix = Fix {
            kind: "move-capacitor".into(),
            objects: objects.clone(),
            text: format!("Fit the capacitor of {from} at {to}."),
            value: Some(b.then),
            estimate: false,
        };
        let text = format!(
            "{from} has a longer loop to {} than the free place {to}: moving it there takes the loop from {} to {}.",
            case.ask.part,
            henry(b.now),
            henry(b.then)
        );
        Some(Finding {
            objects,
            ..self.loop_finding("far-capacitor", &b, text, fix)
        })
    }

    /// Two fitted capacitors would do more in each other's place. Judged
    /// with the parts' own impedance, so only when all have models.
    fn swap(&self) -> Option<Finding> {
        let (case, k) = (self.case, self.case.top());
        let z = case.loaded(k)?;
        let inductance =
            |on: &[Option<Complex64>]| Some(case.stage.answer(k, on, &[])?.inductance_h);
        let now = inductance(&z)?;
        let fitted: Vec<usize> = (0..z.len()).filter(|&i| z[i].is_some()).collect();
        let pairs = fitted
            .iter()
            .flat_map(|&a| fitted.iter().filter(move |&&b| b > a).map(move |&b| (a, b)));
        let swapped = pairs.filter_map(|(a, b)| {
            let mut on = z.clone();
            on.swap(a, b);
            Some((inductance(&on)?, a, b))
        });
        let (then, a, b) = swapped.min_by(|x, y| x.0.total_cmp(&y.0))?;
        let better = Better { now, then };
        if better.gain() < WORTH {
            return None;
        }
        let (a, b) = (&case.seats[a].part, &case.seats[b].part);
        let objects = vec![self.reference(a), self.reference(b)];
        let fix = Fix {
            kind: "swap-capacitor".into(),
            objects: objects.clone(),
            text: format!("Exchange {a} and {b}."),
            value: Some(then),
            estimate: false,
        };
        let text = format!(
            "The better high-frequency capacitor of {a} and {b} has the longer loop: exchanging them takes the loop, with the parts' own inductance, from {} to {}.",
            henry(now),
            henry(then)
        );
        Some(Finding {
            objects,
            ..self.loop_finding("far-capacitor", &better, text, fix)
        })
    }

    /// Adds vias one at a time, each where it helps most.
    fn vias(&self) -> (Option<Finding>, Vec<usize>) {
        let case = self.case;
        let shorts = case.shorts();
        let with =
            |sites: &[usize]| Some(case.stage.answer(case.top(), &shorts, sites)?.inductance_h);
        let mut plan: Vec<usize> = Vec::new();
        let mut last = self.now;
        while plan.len() < MOST_VIAS {
            let open =
                (0..case.sites.len()).filter(|k| case.stage.has_site(*k) && !plan.contains(k));
            let next = open.filter_map(|k| {
                let mut sites = plan.clone();
                sites.push(k);
                Some((with(&sites)?, k))
            });
            let Some((then, k)) = next.min_by(|a, b| a.0.total_cmp(&b.0)) else {
                break;
            };
            if last - then < VIA_WORTH * self.now {
                break;
            }
            plan.push(k);
            last = then;
        }
        let Some(b) = self.better(last) else {
            return (None, Vec::new());
        };
        (Some(self.via_finding(&b, &plan)), plan)
    }

    fn via_finding(&self, b: &Better, plan: &[usize]) -> Finding {
        let case = self.case;
        let count = plan.len();
        let vias = if count == 1 { "via" } else { "vias" };
        let estimate = plan.iter().any(|&k| case.sites[k].cuts_hot);
        let net = self.reference(&case.hot.return_net);
        let radius_m = plan.first().map_or(0.0, |&k| case.sites[k].site.radius_m);
        let fix = Fix {
            kind: "add-via".into(),
            objects: vec![net.clone()],
            text: format!(
                "Add {count} {vias} with a {:.2} mm finished hole on {} at the marked places{}.",
                2e3 * radius_m,
                case.hot.return_net,
                if estimate {
                    "; the pour of the input they pass is cut back around them, which is not in the prediction"
                } else {
                    ""
                }
            ),
            value: Some(b.then),
            estimate,
        };
        let text = format!(
            "The return of {}'s loop has few vias: {count} more {vias} beside its return pads would take it from {} to {}.",
            case.ask.part,
            henry(b.now),
            henry(b.then)
        );
        let at = plan.first().map(|&k| &case.sites[k].site);
        Finding {
            at: at.map(|s| FieldPoint {
                x_m: s.at[0] / super::NM,
                y_m: s.at[1] / super::NM,
                slice_key: Some(s.slices[0].clone()),
                value: None,
                axis_value: None,
                refs: None,
            }),
            objects: vec![self.reference(&case.ask.part), net],
            ..self.loop_finding("few-return-vias", b, text, fix)
        }
    }

    /// No return plane on the layer next to the loop, and what one brings.
    fn no_plane(&self) -> Option<Finding> {
        let (case, model) = (self.case, &self.cx.board.model);
        let frame = Frame::new(self.cx.board, &case.stage.devices, self.cx.request);
        let slice = beside(model, frame.slices.iter().next()?)?;
        let ret = case.hot.return_net.as_str();
        let under: f64 = model
            .planes
            .iter()
            .filter(|p| p.slice_key == slice && p.net_key == ret)
            .map(|p| poly::clipped_area(&p.copper, &frame.core))
            .sum();
        let covered = under / frame.core.area();
        if covered >= COVERED {
            return None;
        }
        let filled = with_plane(model, (&slice, ret), &frame.area)?;
        let then = self.resolve(&filled, &frame)?;
        let b = self.better(then)?;
        let objects = vec![self.reference(&case.ask.part), self.reference(ret)];
        let fix = Fix {
            kind: "add-plane".into(),
            objects: objects.clone(),
            text: format!("Keep {slice} a solid {ret} plane under the loop."),
            value: Some(b.then),
            estimate: true,
        };
        let text = format!(
            "{ret} covers {:.0} % of the area under {}'s loop on {slice}, the next layer: a solid plane there would take the loop from {} to about {} at {}.",
            100.0 * covered,
            case.ask.part,
            henry(b.now),
            henry(b.then),
            hertz(self.top_hz())
        );
        Some(Finding {
            objects,
            ..self.loop_finding("no-plane-under-loop", &b, text, fix)
        })
    }

    /// The loop's inductance on other copper.
    fn resolve(&self, model: &BoardModel, frame: &Frame) -> Option<f64> {
        let case = self.case;
        let copper = self.cx.electrics.copper(model);
        let window = frame.window(&case.hot, &[], self.cx.request);
        let region = region::build(&copper, &window).ok()?;
        let devices = case.stage.devices.clone();
        let stage = Stage::solve(region, devices, 0, &[self.top_hz()]).ok()?;
        let fitted = case.seats.iter().map(|s| SHORT.filter(|_| s.fitted));
        let on: Vec<_> = fitted.collect();
        Some(stage.answer(0, &on, &[])?.inductance_h)
    }
}

/// The conductor slice nearest to `slice`.
fn beside(model: &BoardModel, slice: &str) -> Option<String> {
    let depth = model.conductor(slice)?.mid_depth_m;
    let others = model.conductors.iter().filter(|c| c.key != slice);
    let far = |d: f64| (d - depth).abs();
    others
        .min_by(|a, b| far(a.mid_depth_m).total_cmp(&far(b.mid_depth_m)))
        .map(|c| c.key.clone())
}

/// `model` with `net` filling `area` on `slice`, and nothing else there.
fn with_plane(
    model: &BoardModel,
    (slice, net): (&str, &str),
    area: &poly::Rect,
) -> Option<BoardModel> {
    let mut out = model.clone();
    let old = out
        .planes
        .iter()
        .find(|p| p.slice_key == slice && p.net_key == net)
        .cloned();
    out.planes.retain(|p| p.slice_key != slice);
    let copper = poly::union(&vec![vec![area.ring()]]).ok()?;
    out.planes.push(Plane {
        slice_key: slice.to_owned(),
        net_key: net.to_owned(),
        bounds: poly::region_bounds(&copper)?,
        copper,
        contacts: old.map(|p| p.contacts).unwrap_or_default(),
        operations: Vec::new(),
    });
    Some(out)
}
