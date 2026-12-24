//! Fewer distinct part ids: one id replaced everywhere by another in use.

use super::order::by_violation;
use super::search::{Found, Search};
use super::{CostTerm, Objective};
use std::collections::BTreeMap;

impl Search<'_, '_> {
    /// Replaces the least used part id by the used id that costs the least
    /// violation, going on to the next least used when that is refused. Done
    /// when there are more ids than the limit, or when the number of ids is a
    /// cost term and the change improves the objective.
    pub(super) fn drop_part_id(&mut self) -> Result<bool, String> {
        let over = self
            .limits
            .max_bom_lines
            .is_some_and(|most| self.score.bom_lines > most);
        let wanted = matches!(self.objective, Objective::MinCost { priority }
            if priority.contains(&CostTerm::BomLines));
        if !over && !wanted {
            return Ok(false);
        }
        let sites_of = self.sites_by_id();
        let mut ids: Vec<&String> = sites_of.keys().collect();
        ids.sort_by_key(|&id| (sites_of[id].len(), id));
        for &old in &ids {
            let mut best: Option<Found> = None;
            for &new in ids.iter().filter(|&&id| id != old) {
                let found = self.with_id(&sites_of[old], new)?.filter(|(_, s)| {
                    self.admissible(s) && (over || self.objective.improves(s, &self.score))
                });
                best = [best, found]
                    .into_iter()
                    .flatten()
                    .min_by(|a, b| by_violation(&a.1, &b.1));
            }
            if let Some((state, _)) = best {
                return self.accept(state);
            }
        }
        Ok(false)
    }

    /// Unlocked sites holding each part id.
    fn sites_by_id(&self) -> BTreeMap<String, Vec<usize>> {
        let mut out: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (site, part) in self.state().0.iter().enumerate() {
            if let Some(p) = part.filter(|_| !self.problem.sites[site].locked) {
                let id = self.problem.parts[p].id.clone();
                out.entry(id).or_default().push(site);
            }
        }
        out
    }

    /// The state with part id `id` at every one of `sites`, `None` when one
    /// of them may not change or does not allow it.
    fn with_id(&mut self, sites: &[usize], id: &str) -> Result<Option<Found>, String> {
        let mut found = None;
        let mut state = self.state().clone();
        for &site in sites {
            let mut parts = self.permit.parts(site);
            parts.retain(|&p| self.problem.parts[p].id == id);
            if parts.is_empty() || !self.permit.may_change(site) {
                return Ok(None);
            }
            found = self.best_swap(state, site, &parts)?;
            match &found {
                Some((next, _)) => state = next.clone(),
                None => return Ok(None),
            }
        }
        Ok(found)
    }
}
