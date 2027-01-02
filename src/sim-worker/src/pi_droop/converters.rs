//! The step-down converters that hold the droop's rails: the entries the
//! model needs to follow them, and what they deliver in a case.

use super::drawn::Drawn;
use super::{Fit, fail};
use crate::output::Failure;
use crate::pi_engine::net;
use crate::pi_links::Links;
use crate::pi_network::Fitted;
use crate::pi_regulator::{oscillates, step_down};
use pdn::impedance::evaluate::Evaluation;
use pdn::parts::PartScale;
use pdn::parts::buck::Buck;
use pdn::transient::converter::{Between, Converter, Delivered, deliver};
use pdn::transient::model::{EntryKind, Model};
use pdn::transient::response::{Pwl, Stimulus};
use sim_contracts::{DroopConverter, PiAcLoad, SimSetup};

/// A converter on the droop's rails.
pub(super) struct Held {
    pub buck: Buck,
    /// The net it holds.
    rail: String,
    /// Which of the modelled parts it is.
    site: usize,
    /// Where it stands and where it senses, among the listened-to ports.
    port: usize,
    sense: usize,
}

/// The ports a droop looks at, the loads' first and then the converters', and
/// the entries between them in the model's order.
pub(super) struct Ports {
    /// Ports of the extraction.
    pub at: Vec<usize>,
    loads: usize,
    pub held: Vec<Held>,
}

impl Ports {
    pub fn new(loads: Vec<usize>, fitted: &[Fitted<'_>]) -> Self {
        let scales = vec![PartScale::default(); fitted.len()];
        Self::new_scaled(loads, fitted, &scales)
    }

    pub fn new_scaled(loads: Vec<usize>, fitted: &[Fitted<'_>], scales: &[PartScale]) -> Self {
        let mut out = Self {
            loads: loads.len(),
            at: loads,
            held: Vec::new(),
        };
        for (site, (f, sc)) in fitted.iter().zip(scales).enumerate() {
            let Some(buck) = f.part.scaled_buck(sc) else {
                continue;
            };
            let port = out.at.len() - out.loads;
            out.at.push(f.site.at.port);
            let remote = f.site.at.sense != f.site.at.port;
            if remote {
                out.at.push(f.site.at.sense);
            }
            out.held.push(Held {
                buck,
                rail: f.port.rail.clone(),
                site,
                port,
                sense: port + usize::from(remote),
            });
        }
        out
    }

    fn listening(&self) -> usize {
        self.at.len() - self.loads
    }

    /// Whether a converter senses elsewhere: the rails then answer two loads'
    /// currents differently each way, and a load's own impedance can be
    /// active.
    fn remote(&self) -> bool {
        self.held.iter().any(|h| h.sense != h.port)
    }

    /// Every entry as `(its victim, its driver, kind)`, by index in
    /// [`Self::at`]. Between loads a pair is one entry where it is the same
    /// both ways.
    pub fn entries(&self) -> Vec<(usize, usize, EntryKind)> {
        let (n, remote) = (self.loads, self.remote());
        let feeding = || self.held.iter().map(|h| n + h.port);
        let from = |a: usize| if remote { 0 } else { a };
        let between = (0..n).flat_map(|a| (from(a)..n).map(move |b| (a, b)));
        let mut out: Vec<_> = between
            .map(|(a, b)| {
                let kind = if a == b && !remote {
                    EntryKind::SelfPort
                } else {
                    EntryKind::Transfer
                };
                (a, b, kind)
            })
            .collect();
        for l in n..self.at.len() {
            out.extend((0..n).chain(feeding()).map(|d| (l, d, EntryKind::Transfer)));
        }
        for k in 0..n {
            out.extend(feeding().map(|d| (k, d, EntryKind::Transfer)));
        }
        out
    }

    /// The entry at load `a` from load `b`.
    pub fn between(&self, a: usize, b: usize) -> usize {
        if self.remote() {
            return a * self.loads + b;
        }
        let (a, b) = (a.min(b), a.max(b));
        // row `a` follows rows of n, n - 1, ... entries
        (0..a).map(|r| self.loads - r).sum::<usize>() + b - a
    }

    /// The entry at listened-to port `l` from load or converter `d`.
    fn heard(&self, l: usize, d: usize) -> usize {
        let n = self.loads;
        let before = if self.remote() {
            n * n
        } else {
            n * (n + 1) / 2
        };
        before + l * (n + self.held.len()) + d
    }

    /// The entries at the converters' ports from load `d`.
    pub fn heard_from(&self, d: usize) -> impl Iterator<Item = usize> {
        (0..self.listening()).map(move |l| self.heard(l, d))
    }

    /// The entry at load `k` from converter `c`.
    fn fed(&self, k: usize, c: usize) -> usize {
        self.heard(self.listening(), 0) + k * self.held.len() + c
    }

    /// What every converter's loop has left on this board.
    ///
    /// # Errors
    /// One that oscillates: the rail has no steady state to step from.
    pub fn judged(
        &self,
        setup: &SimSetup,
        (e, fitted): (&Evaluation, &[Fitted<'_>]),
    ) -> Result<Vec<DroopConverter>, Failure> {
        let mut out = Vec::new();
        for h in &self.held {
            let (port, sense) = (self.loads + h.port, self.loads + h.sense);
            let margin = h.buck.margin(&e.curve_without(h.site, sense, port));
            let at = fitted[h.site].port;
            if let Some(m) = margin.filter(|m| m.phase_deg < 0.0) {
                let what = oscillates(&at.part, m.phase_deg);
                return Err(Failure::new("regulator-oscillates", what));
            }
            let Some(c) = step_down(setup, at) else {
                continue;
            };
            let mut sources = setup.sources.iter();
            let source = sources.find(|s| s.id == c.output_source);
            out.push(DroopConverter {
                converter: c.id.clone(),
                component: c.component.clone(),
                rail: source.map_or_else(String::new, |s| s.rail.clone()),
                bandwidth_hz: h.buck.bandwidth_hz,
                bandwidth_assumed: c.control_bandwidth_hz.is_none(),
                crossover_hz: margin.map(|m| m.crossover_hz),
                phase_margin_deg: margin.map(|m| m.phase_deg),
            });
        }
        Ok(out)
    }
}

/// What the converters of a load's rail do in one case.
pub(super) struct Supply {
    /// Their inductors' current together.
    pub current: Pwl,
    /// The longest one was at its limits, s.
    pub limited_s: f64,
    /// What they do beyond the model, by entry at the load asked about.
    pub beyond: Vec<(usize, Stimulus)>,
}

/// The loads of a run on the converters' side.
pub(super) struct Rails<'a> {
    pub setup: &'a SimSetup,
    pub loads: &'a [PiAcLoad],
    pub ports: &'a Ports,
    pub links: &'a Links,
}

impl Rails<'_> {
    fn net_of(&self, load: usize) -> Option<&str> {
        Some(net(&self.setup.rail(&self.loads[load].rail)?.net))
    }

    /// Whether converter `h` feeds load `k`.
    fn feeds(&self, h: &Held, k: usize) -> bool {
        self.net_of(k)
            .is_some_and(|rail| self.links.joined(&h.rail, rail))
    }

    /// The converters under what the loads switch (by load), as load `k`
    /// sees them. `None` on a rail without one.
    pub fn supply(
        &self,
        (fit, edged): (&Fit, &Model),
        k: usize,
        drives: &[(usize, Stimulus)],
        span: (f64, f64),
    ) -> Result<Option<Supply>, Failure> {
        let held = &self.ports.held;
        let feeds: Vec<usize> = (0..held.len())
            .filter(|&c| self.feeds(&held[c], k))
            .collect();
        if feeds.is_empty() {
            return Ok(None);
        }
        let converters: Vec<Converter> = held.iter().map(|h| self.converter(h, drives)).collect();
        let n = self.ports.loads;
        let from = |to: usize| (0..held.len()).map(move |d| self.ports.heard(to, n + d));
        let between = Between {
            port: held.iter().map(|h| from(h.port).collect()).collect(),
            sense: held.iter().map(|h| from(h.sense).collect()).collect(),
        };
        let all = deliver((&fit.model, edged), &converters, &between, span).map_err(fail)?;
        let beyond = |(c, d): (usize, &Delivered)| {
            let less = d.beyond.as_ref()?.0.iter().map(|p| (p.0, -p.1));
            Some((self.ports.fed(k, c), Stimulus::Pwl(Pwl(less.collect()))))
        };
        let feeding = || feeds.iter().filter_map(|&c| all.get(c));
        Ok(Some(Supply {
            current: together(feeding().map(|d| &d.current)),
            limited_s: feeding().map(|d| d.limited_s).fold(0.0, f64::max),
            beyond: all.iter().enumerate().filter_map(beyond).collect(),
        }))
    }

    fn converter(&self, h: &Held, drives: &[(usize, Stimulus)]) -> Converter {
        let at = |port: usize| {
            let each = drives.iter();
            each.map(|(j, s)| (self.ports.heard(port, *j), s.clone()))
                .collect()
        };
        let mine = |&&(j, _): &&(usize, Stimulus)| self.feeds(h, j);
        let first = |(_, s): &(usize, Stimulus)| match s {
            Stimulus::Step(s) => s.i0,
            Stimulus::Pwl(p) => p.0.first().map_or(0.0, |p| p.1),
        };
        let same = |o: &&Held| self.links.joined(&o.rail, &h.rail);
        let sharing = self.ports.held.iter().filter(same).count();
        Converter {
            buck: h.buck,
            start_a: drives.iter().filter(mine).map(first).sum::<f64>() / sharing as f64,
            port: at(h.port),
            sense: at(h.sense),
        }
    }
}

/// The currents added up.
fn together<'a>(all: impl Iterator<Item = &'a Pwl>) -> Pwl {
    let all: Vec<&Pwl> = all.collect();
    let mut times: Vec<f64> = all.iter().flat_map(|p| p.0.iter().map(|p| p.0)).collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let sum = |t: f64| all.iter().map(|p| p.at(t)).sum();
    Pwl(times.into_iter().map(|t| (t, sum(t))).collect())
}

/// Every load's edge, for the entries at load `k` and at the converters.
pub(super) fn edges<T: Copy>(
    ports: &Ports,
    drawn: &[Drawn],
    k: usize,
    of: impl Fn(&Drawn) -> Option<T>,
) -> Vec<Option<T>> {
    let mut out = vec![None; ports.entries().len()];
    for (j, d) in drawn.iter().enumerate() {
        out[ports.between(k, j)] = of(d);
        for entry in ports.heard_from(j) {
            out[entry] = of(d);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three loads and two converters, the second sensing elsewhere or not.
    #[test]
    fn every_entry_is_where_it_is_looked_for() {
        let stage = pdn::parts::buck::Stage {
            input_v: 5.0,
            output_v: 1.0,
            inductance_h: 1e-6,
            switching_hz: 1e6,
        };
        let rail = |_| pdn::parts::Complex64::new(0.01, 0.0);
        let buck = Buck::new(stage, None, rail).unwrap();
        let held = |site, port, sense| Held {
            buck,
            rail: "V".into(),
            site,
            port,
            sense,
        };
        for remote in [true, false] {
            let second = held(1, 1, if remote { 2 } else { 1 });
            let ports = Ports {
                at: vec![4, 5, 6, 0, 1, 2],
                loads: 3,
                held: vec![held(0, 0, 0), second],
            };
            let all: Vec<(usize, usize)> = ports.entries().iter().map(|e| (e.0, e.1)).collect();
            assert_eq!(all.len(), if remote { 9 } else { 6 } + 3 * 5 + 3 * 2);
            for a in 0..3 {
                for b in 0..3 {
                    let one_way = (a.min(b), a.max(b));
                    let want = if remote { (a, b) } else { one_way };
                    assert_eq!(all[ports.between(a, b)], want);
                }
                for l in 0..3 {
                    assert_eq!(all[ports.heard(l, a)], (3 + l, a));
                }
                for (c, port) in [(0, 3), (1, 4)] {
                    assert_eq!(all[ports.fed(a, c)], (a, port));
                    assert_eq!(all[ports.heard(a, 3 + c)], (3 + a, port));
                }
            }
        }
    }

    #[test]
    fn currents_add_at_every_corner() {
        let a = Pwl(vec![(0.0, 1.0), (2.0, 3.0)]);
        let b = Pwl(vec![(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]);
        let sum = together([&a, &b].into_iter());
        assert_eq!(sum.0, [(0.0, 1.0), (1.0, 3.0), (2.0, 3.0)]);
    }
}
