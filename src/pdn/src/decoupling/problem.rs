//! The decoupling problem: parts, sites, observed loads and the stored
//! extraction they are judged on.

use crate::impedance::extraction::Extraction;
use crate::impedance::target::Target;
use sim_numerics::Complex64;

/// A part model over the extraction's frequencies, already derated.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// Stable part identifier; equal ids are one BOM line.
    pub id: String,
    /// Mounted impedance at each extraction frequency.
    pub z: Vec<Complex64>,
    /// Unit cost, when known.
    pub cost: Option<f64>,
    /// Footprint area in square metres, when known.
    pub area_m2: Option<f64>,
}

/// A placement site on the board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    /// Site name for reports.
    pub name: String,
    /// Port of the stored extraction at this site.
    pub port: usize,
    /// The port whose voltage a locked regulator answers, when not its own.
    pub sense: Option<usize>,
    /// Part indices this site may hold.
    pub allowed: Vec<usize>,
    /// A locked site's content may not change.
    pub locked: bool,
}

/// Per site, the placed part index or empty.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct State(pub Vec<Option<usize>>);

/// An observed load port and its impedance target.
#[derive(Clone, Debug, PartialEq)]
pub struct Observed {
    /// Load name for reports.
    pub name: String,
    /// Port of the stored extraction at this load.
    pub port: usize,
    /// Impedance target of the load.
    pub target: Target,
}

/// Everything the decoupling search needs, over a stored port matrix.
///
/// The regulator and any other always-present element are locked sites.
#[derive(Clone)]
pub struct Problem<'a> {
    /// The stored port matrix.
    pub x: &'a Extraction,
    /// Observed loads.
    pub observed: Vec<Observed>,
    /// Candidate placement sites.
    pub sites: Vec<Site>,
    /// Part models.
    pub parts: Vec<Part>,
    /// Judged frequency band in Hz, inclusive.
    pub band: [f64; 2],
    /// Guard margin in dB: a load is met when its worst margin is at least this.
    pub guard_db: f64,
}

/// Fewest judged frequencies a load needs: the violation area is an integral
/// over frequency, and one point has no width.
const MIN_JUDGED: usize = 2;

fn check_optional(v: Option<f64>, what: &str) -> Result<(), String> {
    match v {
        Some(v) if !v.is_finite() || v < 0.0 => {
            Err(format!("{what} must be finite and not negative"))
        }
        _ => Ok(()),
    }
}

fn check_extraction(x: &Extraction) -> Result<(), String> {
    let p = x.ports();
    if p == 0 {
        return Err("problem: extraction has no ports".into());
    }
    if x.freqs.is_empty() || x.freqs.len() != x.z.len() {
        return Err("problem: extraction frequencies and matrices differ in length".into());
    }
    check_rising(&x.freqs)?;
    for (k, m) in x.z.iter().enumerate() {
        if m.len() != p * p {
            return Err(format!("problem: extraction matrix {k} is not {p}x{p}"));
        }
        if m.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(format!("problem: extraction matrix {k} is not finite"));
        }
    }
    Ok(())
}

fn check_rising(freqs: &[f64]) -> Result<(), String> {
    if freqs.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err("problem: extraction frequencies must be positive and finite".into());
    }
    if freqs.windows(2).any(|w| w[0] >= w[1]) {
        return Err("problem: extraction frequencies must rise".into());
    }
    Ok(())
}

fn check_parts(problem: &Problem<'_>) -> Result<(), String> {
    let n = problem.x.freqs.len();
    for (i, part) in problem.parts.iter().enumerate() {
        if part.z.len() != n {
            return Err(format!(
                "problem: part {i} `{}` has {} impedances, expected {n}",
                part.id,
                part.z.len()
            ));
        }
        if part
            .z
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(format!(
                "problem: part {i} `{}` has a non-finite value",
                part.id
            ));
        }
        check_optional(part.cost, "cost")
            .and_then(|()| check_optional(part.area_m2, "area"))
            .map_err(|e| format!("problem: part {i} `{}`: {e}", part.id))?;
    }
    Ok(())
}

fn check_sites(problem: &Problem<'_>) -> Result<(), String> {
    let p = problem.x.ports();
    let mut seen: Vec<usize> = Vec::with_capacity(problem.sites.len());
    for (i, site) in problem.sites.iter().enumerate() {
        if site.port >= p {
            return Err(format!(
                "problem: site {i} `{}` port {} is out of range",
                site.name, site.port
            ));
        }
        if seen.contains(&site.port) {
            return Err(format!(
                "problem: site {i} `{}` repeats port {}",
                site.name, site.port
            ));
        }
        seen.push(site.port);
        if let Some(&bad) = site.allowed.iter().find(|&&a| a >= problem.parts.len()) {
            return Err(format!(
                "problem: site {i} `{}` allows part {bad}, out of range",
                site.name
            ));
        }
    }
    Ok(())
}

fn check_observed(problem: &Problem<'_>) -> Result<(), String> {
    if problem.observed.is_empty() {
        return Err("problem: no observed loads".into());
    }
    let p = problem.x.ports();
    for (i, o) in problem.observed.iter().enumerate() {
        if o.port >= p {
            return Err(format!(
                "problem: observed load {i} `{}` port {} is out of range",
                o.name, o.port
            ));
        }
        o.target
            .check()
            .map_err(|e| format!("problem: observed load {i} `{}`: {e}", o.name))?;
        let judged = problem.judged(o).count();
        if judged < MIN_JUDGED {
            return Err(format!(
                "problem: observed load {i} `{}` has {judged} extraction frequencies inside \
                 both its target and the band; at least {MIN_JUDGED} are needed",
                o.name
            ));
        }
    }
    Ok(())
}

fn check_band(problem: &Problem<'_>) -> Result<(), String> {
    let [lo, hi] = problem.band;
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > hi {
        return Err("problem: band must be finite, positive and ordered".into());
    }
    if !problem.guard_db.is_finite() {
        return Err("problem: guard_db must be finite".into());
    }
    Ok(())
}

impl Problem<'_> {
    /// Checks every index, length and finite value, that no site port
    /// repeats, and that every load is judged at two frequencies or more.
    ///
    /// # Errors
    /// A message naming the first invalid item.
    pub fn check(&self) -> Result<(), String> {
        check_extraction(self.x)?;
        check_parts(self)?;
        check_sites(self)?;
        check_band(self)?;
        check_observed(self)
    }

    /// Extraction frequency indices inside the band where `load`'s target
    /// speaks.
    fn judged<'s>(&'s self, load: &'s Observed) -> impl Iterator<Item = usize> + 's {
        let in_band = |f: f64| f >= self.band[0] && f <= self.band[1];
        (0..self.x.freqs.len())
            .filter(move |&i| in_band(self.x.freqs[i]) && load.target.at(self.x.freqs[i]).is_some())
    }

    /// Validates a state's length and placed part indices.
    ///
    /// # Errors
    /// Wrong length or a part index out of range.
    pub fn check_state(&self, state: &State) -> Result<(), String> {
        if state.0.len() != self.sites.len() {
            return Err(format!(
                "problem: state has {} entries, expected {}",
                state.0.len(),
                self.sites.len()
            ));
        }
        for (i, placed) in state.0.iter().enumerate() {
            if let Some(part) = *placed
                && part >= self.parts.len()
            {
                return Err(format!(
                    "problem: state site {i} places part {part}, out of range"
                ));
            }
        }
        Ok(())
    }

    /// Extraction frequency indices inside the band where at least one
    /// observed target speaks, rising.
    #[must_use]
    pub fn active_frequencies(&self) -> Vec<usize> {
        let mut active: Vec<usize> = self.observed.iter().flat_map(|o| self.judged(o)).collect();
        active.sort_unstable();
        active.dedup();
        active
    }
}
