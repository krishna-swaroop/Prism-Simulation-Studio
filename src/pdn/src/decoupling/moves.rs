//! Changes to a state.

use crate::decoupling::loaded::Change;
use crate::decoupling::problem::{Problem, State};

/// A change to one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Move {
    /// Place a part at an empty site.
    Add {
        /// Site index.
        site: usize,
        /// Part index.
        part: usize,
    },
    /// Empty an occupied site.
    Remove {
        /// Site index.
        site: usize,
    },
    /// Replace the part at an occupied site.
    Swap {
        /// Site index.
        site: usize,
        /// New part index.
        part: usize,
    },
    /// Move a part from its site to an empty one.
    Relocate {
        /// Occupied source site.
        from: usize,
        /// Empty destination site.
        to: usize,
    },
}

/// The site's name, refusing an unknown or locked site.
fn open_site<'p>(problem: &'p Problem<'_>, site: usize) -> Result<&'p str, String> {
    match problem.sites.get(site) {
        None => Err(format!("move: site {site} is out of range")),
        Some(s) if s.locked => Err(format!("move: site {site} `{}` is locked", s.name)),
        Some(s) => Ok(&s.name),
    }
}

/// Takes the part out of `site`.
fn take(problem: &Problem<'_>, state: &mut State, site: usize) -> Result<usize, String> {
    let name = open_site(problem, site)?;
    state.0[site]
        .take()
        .ok_or_else(|| format!("move: site {site} `{name}` is empty"))
}

/// Puts `part` into `site`.
fn put(problem: &Problem<'_>, state: &mut State, site: usize, part: usize) -> Result<(), String> {
    let name = open_site(problem, site)?;
    if state.0[site].is_some() {
        return Err(format!("move: site {site} `{name}` is occupied"));
    }
    let id = &problem
        .parts
        .get(part)
        .ok_or_else(|| format!("move: part {part} is out of range"))?
        .id;
    if !problem.sites[site].allowed.contains(&part) {
        return Err(format!(
            "move: part {part} `{id}` is not allowed at site {site} `{name}`"
        ));
    }
    state.0[site] = Some(part);
    Ok(())
}

/// The state after one move.
///
/// # Errors
/// A site or part out of range, a locked site, an empty source, an occupied
/// destination, or a part the site does not allow.
pub fn apply(problem: &Problem<'_>, state: &State, mv: Move) -> Result<State, String> {
    problem.check_state(state)?;
    let mut out = state.clone();
    match mv {
        Move::Add { site, part } => put(problem, &mut out, site, part)?,
        Move::Remove { site } => {
            take(problem, &mut out, site)?;
        }
        Move::Swap { site, part } => {
            take(problem, &mut out, site)?;
            put(problem, &mut out, site, part)?;
        }
        Move::Relocate { from, to } => {
            if from == to {
                return Err(format!("move: site {from} is both source and destination"));
            }
            let part = take(problem, &mut out, from)?;
            put(problem, &mut out, to, part)?;
        }
    }
    Ok(out)
}

impl Change {
    /// The change a move makes to `state`.
    pub(crate) fn of(mv: Move, state: &State) -> Result<Self, String> {
        let (out, put) = match mv {
            Move::Add { site, part } => (None, Some((site, part))),
            Move::Remove { site } => (Some(site), None),
            Move::Swap { site, part } => (Some(site), Some((site, part))),
            Move::Relocate { from, to } => {
                let part = state.0[from].ok_or_else(|| format!("move: site {from} is empty"))?;
                (Some(from), Some((to, part)))
            }
        };
        Ok(Self { out, put })
    }

    /// The state after the change, which must fit `state`.
    pub(crate) fn applied(self, state: &State) -> State {
        let mut out = state.clone();
        if let Some(site) = self.out {
            out.0[site] = None;
        }
        if let Some((site, part)) = self.put {
            out.0[site] = Some(part);
        }
        out
    }
}

/// The moves that lead from one state to the other, additions first so that
/// the board is not left short on the way.
pub(crate) fn between(before: &State, after: &State) -> Vec<Move> {
    let mut moves = Vec::new();
    let mut emptied: Vec<(usize, usize)> = Vec::new();
    let mut filled: Vec<(usize, usize)> = Vec::new();
    for (site, (b, a)) in before.0.iter().zip(&after.0).enumerate() {
        match (*b, *a) {
            (Some(b), None) => emptied.push((site, b)),
            (None, Some(a)) => filled.push((site, a)),
            (Some(b), Some(a)) if a != b => moves.push(Move::Swap { site, part: a }),
            _ => {}
        }
    }
    for (to, part) in filled {
        match emptied.iter().position(|&(_, p)| p == part) {
            Some(i) => moves.push(Move::Relocate {
                from: emptied.remove(i).0,
                to,
            }),
            None => moves.push(Move::Add { site: to, part }),
        }
    }
    moves.extend(emptied.iter().map(|&(site, _)| Move::Remove { site }));
    moves
}
