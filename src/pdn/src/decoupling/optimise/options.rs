//! Which changes may be tried from a state.

use super::Existing;
use crate::decoupling::loaded::Change;
use crate::decoupling::problem::{Problem, State};

/// What may be changed, from the locks and the initial state.
pub(super) struct Permit<'p, 'x> {
    problem: &'p Problem<'x>,
    /// Per site: its part may be replaced.
    change: Vec<bool>,
    /// Per site: its part may be taken away.
    empty: Vec<bool>,
}

impl<'p, 'x> Permit<'p, 'x> {
    pub(super) fn new(problem: &'p Problem<'x>, initial: &State, existing: Existing) -> Self {
        let allows = |needs: &[Existing]| {
            problem
                .sites
                .iter()
                .zip(&initial.0)
                .map(|(site, now)| !site.locked && (now.is_none() || needs.contains(&existing)))
                .collect()
        };
        Self {
            problem,
            change: allows(&[Existing::Swappable, Existing::Removable]),
            empty: allows(&[Existing::Removable]),
        }
    }

    /// The part of `site` may be replaced by another.
    pub(super) fn may_change(&self, site: usize) -> bool {
        self.change[site]
    }

    /// Parts a site allows, rising and without repeats.
    pub(super) fn parts(&self, site: usize) -> Vec<usize> {
        let mut parts = self.problem.sites[site].allowed.clone();
        parts.sort_unstable();
        parts.dedup();
        parts
    }

    /// Every (site, part) that could be put into a free site.
    fn puts(&self, state: &State) -> Vec<(usize, usize)> {
        (0..state.0.len())
            .filter(|&s| state.0[s].is_none() && !self.problem.sites[s].locked)
            .flat_map(|s| self.parts(s).into_iter().map(move |p| (s, p)))
            .collect()
    }

    /// Every other part `site` could hold instead of `now`.
    fn swaps(&self, site: usize, now: usize) -> Vec<Change> {
        if !self.change[site] {
            return Vec::new();
        }
        self.parts(site)
            .into_iter()
            .filter(|&p| p != now)
            .map(|p| Change {
                out: Some(site),
                put: Some((site, p)),
            })
            .collect()
    }

    /// Every part at every free site.
    pub(super) fn additions(&self, state: &State) -> Vec<Change> {
        let put = |put| Change {
            out: None,
            put: Some(put),
        };
        self.puts(state).into_iter().map(put).collect()
    }

    /// Every part that may be taken away.
    pub(super) fn removals(&self, state: &State) -> Vec<Change> {
        (0..state.0.len())
            .filter(|&s| state.0[s].is_some() && self.empty[s])
            .map(|s| Change {
                out: Some(s),
                put: None,
            })
            .collect()
    }

    /// Every removal, swap and relocation, by site.
    pub(super) fn single_changes(&self, state: &State) -> Vec<Change> {
        self.replacements(state, true)
    }

    /// Every change of one part's site, value or both, by site.
    pub(super) fn exchanges(&self, state: &State) -> Vec<Change> {
        self.replacements(state, false)
    }

    fn replacements(&self, state: &State, single: bool) -> Vec<Change> {
        let puts = self.puts(state);
        let mut out = Vec::new();
        for (site, now) in state.0.iter().enumerate() {
            let Some(now) = *now else { continue };
            if self.empty[site] && single {
                out.push(Change {
                    out: Some(site),
                    put: None,
                });
            }
            out.extend(self.swaps(site, now));
            if self.empty[site] {
                let moved = puts.iter().filter(|&&(_, p)| !single || p == now);
                out.extend(moved.map(|&put| Change {
                    out: Some(site),
                    put: Some(put),
                }));
            }
        }
        out
    }
}

impl Change {
    /// Place in a tie: the site changed, the part there after (or before,
    /// when it only leaves), then the destination.
    pub(super) fn key(self, state: &State) -> (usize, usize, usize) {
        let now = |site: usize| state.0[site].unwrap_or(usize::MAX);
        match (self.out, self.put) {
            (Some(out), Some((site, part))) => (out, part, site),
            (Some(out), None) => (out, now(out), out),
            (None, Some((site, part))) => (site, part, site),
            (None, None) => (usize::MAX, usize::MAX, usize::MAX),
        }
    }
}
