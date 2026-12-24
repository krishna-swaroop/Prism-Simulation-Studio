//! Parts attached to the stored matrix, over the ports that matter: the
//! observed loads and every site.
//!
//! One kernel serves every trial: optionally take one part out, then
//! optionally put one part in. With `Z` the loaded matrix and `U`, `X`, `W` as
//! in `crate::impedance::attach`,
//!
//! ```text
//! part j out:      Z′[a,b] = Z[a,b] + U[a,j] X[j,b] / W[j,j]
//! part t in at s:  Z″[k,k] = Z′[k,k] − Z′[k,s] Z′[s,k] / (Z′[s,s] + t)
//! ```
//!
//! so a trial reads a few entries of the matrix at each frequency. The add
//! formula is never inverted to take a part out: that cancels badly when the
//! part's impedance is far below the board's. After an accepted change the
//! matrix is rebuilt from the state, so round-off does not build up along a
//! search; only the growth of candidate sets updates a matrix in place of
//! rebuilding it.

use crate::decoupling::problem::{Problem, Site, State};
use crate::impedance::attach::{Seat, attach};
use rayon::prelude::*;
use sim_numerics::Complex64;
use std::ops::Range;

/// Trials per parallel task when nothing is taken out first: large enough to
/// outweigh the cost of a task, small enough to share the work.
const TRIALS_PER_TASK: usize = 32;

/// Fewest frequencies in one parallel task of a rebuild, for the same reason.
const POINTS_PER_TASK: usize = 16;

/// Trials times frequencies below which a batch runs on the calling thread.
const WORTH_SHARING: usize = 20_000;

/// Largest relative difference allowed between the two ways of attaching the
/// parts: 1e-5 of an impedance is 1e-4 dB, below any use of a margin. Parts
/// very far below the board get there: every port then sees the same large
/// impedance, and the parts are told apart in its last digits.
const PRECISION: f64 = 1e-5;

/// One part out, then one part in; either may be absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    /// Site whose part is taken out.
    pub out: Option<usize>,
    /// Site and part index put in.
    pub put: Option<(usize, usize)>,
}

/// Self impedance of each load at each active frequency:
/// `[active * loads + load]`.
pub type Curves = Vec<Complex64>;

/// The bare matrix at one frequency over the ports `ports`, with the locked
/// parts already added one after the other.
///
/// A regulator of a milliohm on a board of kilohms leaves few digits to a
/// solve of all parts at once. Added first and alone it costs none, and what
/// is left for the solve is a board as low as the regulator makes it.
fn with_locked(
    problem: &Problem<'_>,
    state: &State,
    fi: usize,
    ports: &[usize],
    sites: &[Seat],
) -> Vec<Complex64> {
    let (p, n) = (problem.x.ports(), ports.len());
    let bare = &problem.x.z[fi];
    let mut z: Vec<Complex64> = ports
        .iter()
        .flat_map(|&a| ports.iter().map(move |&b| bare[a * p + b]))
        .collect();
    for (site, part) in state.0.iter().enumerate() {
        if let Some(part) = part.filter(|_| problem.sites[site].locked) {
            z = add(&z, n, sites[site], problem.parts[part].z[fi]);
        }
    }
    z
}

/// The loaded matrix of one state at every active frequency.
#[derive(Clone, Debug)]
pub struct Loaded {
    /// Extraction port of each matrix row.
    ports: Vec<usize>,
    /// Matrix row of each observed load.
    loads: Vec<usize>,
    /// Matrix row of each site.
    sites: Vec<usize>,
    /// Extraction frequency indices in use, rising.
    active: Vec<usize>,
    /// Per unlocked site, the position of its part among the attached parts.
    position: Vec<Option<usize>>,
    /// The matrix at each active frequency, row-major.
    z: Vec<Vec<Complex64>>,
    /// What taking a part out needs, at each active frequency; `None` for a
    /// matrix updated by additions.
    factors: Option<Vec<Factors>>,
}

/// `U`, `X` and `diag W` of the attached parts at one frequency.
#[derive(Clone, Debug)]
struct Factors {
    /// Ports × parts, row-major.
    u: Vec<Complex64>,
    /// Parts × ports, row-major.
    x: Vec<Complex64>,
    /// `1 / W[j,j]`.
    inverse_w: Vec<Complex64>,
}

/// The loaded matrix with one part taken out, read entry by entry.
struct Without<'a> {
    z: &'a [Complex64],
    ports: usize,
    /// The factors, the part's position, and the number of parts.
    part: Option<(&'a Factors, usize, usize)>,
}

impl Without<'_> {
    fn at(&self, a: usize, b: usize) -> Complex64 {
        let z = self.z[a * self.ports + b];
        match self.part {
            Some((f, j, parts)) => {
                z + f.u[a * parts + j] * f.x[j * self.ports + b] * f.inverse_w[j]
            }
            None => z,
        }
    }
}

/// Attaches the parts `zt` at ports `sites` of the `n × n` matrix `z`.
///
/// `attach` keeps its factors to itself, so one more port `e` is given to it
/// for each part, with `Z[e,l] = Z[l,e] = 1` at that part's site and zero
/// elsewhere. Its result `Z_KK − Z_KL W Z_LK` then holds `−W` between those
/// ports, `−Z_KL W = −U` in their columns and `−W Z_LK = −X` in their rows,
/// the last two with the 1 still added at the part's own site.
fn attach_with_factors(
    z: &[Complex64],
    n: usize,
    sites: &[usize],
    zt: &[Complex64],
) -> Result<(Vec<Complex64>, Factors), String> {
    let m = n + sites.len();
    let one = Complex64::new(1.0, 0.0);
    let mut bordered = vec![Complex64::new(0.0, 0.0); m * m];
    for (row, from) in bordered.chunks_exact_mut(m).zip(z.chunks_exact(n)) {
        row[..n].copy_from_slice(from);
    }
    for (j, &site) in sites.iter().enumerate() {
        bordered[site * m + n + j] = one;
        bordered[(n + j) * m + site] = one;
    }
    let observed: Vec<usize> = (0..m).collect();
    let all = attach(&bordered, m, &observed, sites, zt)?.z;
    let block = |rows: Range<usize>, cols: Range<usize>, sign: f64| {
        rows.flat_map(|i| &all[i * m + cols.start..i * m + cols.end])
            .map(|v| v * sign)
            .collect::<Vec<_>>()
    };
    let (mut u, mut x) = (block(0..n, n..m, -1.0), block(n..m, 0..n, -1.0));
    for (j, &site) in sites.iter().enumerate() {
        u[site * sites.len() + j] += one;
        x[j * n + site] += one;
    }
    let factors = Factors {
        u,
        x,
        inverse_w: (n..m).map(|i| -all[i * m + i].inv()).collect(),
    };
    if factors.inverse_w.iter().any(|v| !finite(*v)) {
        return Err("loaded: a part cannot be taken out of the loaded board".into());
    }
    Ok((block(0..n, 0..n, 1.0), factors))
}

fn finite(v: Complex64) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

/// `Z − Z[:,s] Z[s,:] / (Z[s,s] + t)`: the whole matrix after an addition,
/// the rows `s` being those of the port the part senses.
fn add(z: &[Complex64], n: usize, s: Seat, t: Complex64) -> Vec<Complex64> {
    let d = z[s.sense * n + s.port] + t;
    let mut out = z.to_vec();
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        let share = z[i * n + s.port] / d;
        for (v, across) in row.iter_mut().zip(&z[s.sense * n..(s.sense + 1) * n]) {
            *v -= share * across;
        }
    }
    out
}

/// Ports that matter, rising and without repeats.
fn used_ports(problem: &Problem<'_>) -> Vec<usize> {
    let loads = problem.observed.iter().map(|o| o.port);
    let sites = problem.sites.iter();
    let sites = sites.flat_map(|s| [Some(s.port), s.sense].into_iter().flatten());
    let mut ports: Vec<usize> = loads.chain(sites).collect();
    ports.sort_unstable();
    ports.dedup();
    ports
}

impl Loaded {
    /// Attaches `state`'s parts at every active frequency.
    ///
    /// # Errors
    /// A state that does not fit the problem, or a singular point.
    pub fn build(problem: &Problem<'_>, state: &State) -> Result<Self, String> {
        problem.check_state(state)?;
        let ports = used_ports(problem);
        // every looked-up port is in `ports` by construction
        let row = |port: usize| ports.partition_point(|&p| p < port);
        let seat = |s: &Site| Seat {
            port: row(s.port),
            sense: row(s.sense.unwrap_or(s.port)),
        };
        let seats: Vec<Seat> = problem.sites.iter().map(seat).collect();
        let sites: Vec<usize> = seats.iter().map(|s| s.port).collect();
        let placed: Vec<(usize, usize)> = (0..sites.len())
            .filter(|&site| !problem.sites[site].locked)
            .filter_map(|site| state.0[site].map(|part| (site, part)))
            .collect();
        let mut position = vec![None; sites.len()];
        for (pos, &(site, _)) in placed.iter().enumerate() {
            position[site] = Some(pos);
        }
        let rows: Vec<usize> = placed.iter().map(|&(site, _)| sites[site]).collect();
        let active = problem.active_frequencies();
        let (z, factors) = active
            .par_iter()
            .with_min_len(POINTS_PER_TASK)
            .map(|&fi| {
                let z = with_locked(problem, state, fi, &ports, &seats);
                let zt: Vec<Complex64> = placed
                    .iter()
                    .map(|&(_, p)| problem.parts[p].z[fi])
                    .collect();
                attach_with_factors(&z, ports.len(), &rows, &zt)
                    .map_err(|e| format!("{e} at {} Hz", problem.x.freqs[fi]))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<(Vec<_>, Vec<_>), String>>()?;
        Ok(Self {
            loads: problem.observed.iter().map(|o| row(o.port)).collect(),
            sites,
            ports,
            active,
            position,
            z,
            factors: Some(factors),
        })
    }

    /// [`Self::build`], refused where round-off could change the answer. The
    /// load impedances are reckoned a second time by adding one part after
    /// the other, and the two must agree.
    ///
    /// # Errors
    /// As [`Self::build`], or too few digits left at a frequency it names.
    pub fn build_checked(problem: &Problem<'_>, state: &State) -> Result<Self, String> {
        let loaded = Self::build(problem, state)?;
        let locked = state.0.iter().zip(&problem.sites);
        let locked = State(locked.map(|(part, s)| part.filter(|_| s.locked)).collect());
        let mut again = Self::build(problem, &locked)?;
        for (site, part) in state.0.iter().enumerate() {
            if let Some(part) = part.filter(|_| !problem.sites[site].locked) {
                again = again.added(problem, site, part)?;
            }
        }
        let loads = loaded.loads.len();
        for (i, (a, b)) in loaded.curves().iter().zip(again.curves()).enumerate() {
            if (a - b).norm() > PRECISION * a.norm() {
                return Err(format!(
                    "nothing holds the rail of load {} at {:.0} Hz: its impedance there is the bare \
                     board's and cannot be resolved beside the parts. The rail needs a regulator \
                     with a model",
                    problem.observed[i % loads].name,
                    problem.x.freqs[loaded.active[i / loads]]
                ));
            }
        }
        Ok(loaded)
    }

    /// The matrices after adding `part` at the empty `site`, by update.
    ///
    /// # Errors
    /// A part that cancels the board exactly.
    pub(crate) fn added(
        &self,
        problem: &Problem<'_>,
        site: usize,
        part: usize,
    ) -> Result<Self, String> {
        let (n, s) = (self.ports.len(), self.sites[site]);
        let z: Vec<Vec<Complex64>> = self
            .active
            .par_iter()
            .enumerate()
            .with_min_len(POINTS_PER_TASK)
            .map(|(ai, &fi)| add(self.matrix(ai), n, s.into(), problem.parts[part].z[fi]))
            .collect();
        if z.iter().flatten().any(|v| !finite(*v)) {
            return Err(format!(
                "loaded: part {part} and the board cancel exactly at site {site}"
            ));
        }
        Ok(Self {
            z,
            factors: None,
            ports: self.ports.clone(),
            loads: self.loads.clone(),
            sites: self.sites.clone(),
            active: self.active.clone(),
            position: vec![None; self.sites.len()],
        })
    }

    /// Extraction frequency indices the matrix is kept at, rising.
    #[must_use]
    pub fn active(&self) -> &[usize] {
        &self.active
    }

    /// The loaded matrix (row-major, in the order of its ports) at active
    /// frequency `ai`.
    #[must_use]
    pub fn matrix(&self, ai: usize) -> &[Complex64] {
        &self.z[ai]
    }

    /// Current into the part at `site` for 1 A into `load`, at each active
    /// frequency; `None` when the site is empty or locked.
    #[must_use]
    pub fn part_current(&self, site: usize, load: usize) -> Option<Vec<Complex64>> {
        let pos = self.position.get(site).copied().flatten()?;
        let at = pos * self.ports.len() + *self.loads.get(load)?;
        let factors = self.factors.as_ref()?;
        Some(factors.iter().map(|f| f.x[at]).collect())
    }

    /// The load curves of the state itself.
    #[must_use]
    pub fn curves(&self) -> Curves {
        let n = self.ports.len();
        (0..self.active.len())
            .flat_map(|ai| self.loads.iter().map(move |&k| self.matrix(ai)[k * n + k]))
            .collect()
    }

    /// The load curves after each change, in the order given. A part may go
    /// into the site that is emptied, or into an empty one. Changes that take
    /// the same part out are quickest when given together. The result does
    /// not depend on the thread count.
    ///
    /// # Errors
    /// Taking a part out of an empty site, or a singular trial.
    pub fn trials(&self, problem: &Problem<'_>, changes: &[Change]) -> Result<Vec<Curves>, String> {
        // changes that take the same part out share its downdated matrix
        let mut tasks: Vec<&[Change]> = Vec::new();
        for group in changes.chunk_by(|a, b| a.out == b.out) {
            if group[0].out.is_some() {
                tasks.push(group);
            } else {
                tasks.extend(group.chunks(TRIALS_PER_TASK));
            }
        }
        let small = changes.len() * self.active.len() < WORTH_SHARING;
        let done: Vec<Result<Vec<Curves>, String>> = tasks
            .par_iter()
            .with_min_len(if small { tasks.len().max(1) } else { 1 })
            .map(|task| self.task(problem, task))
            .collect();
        let mut out = Vec::with_capacity(changes.len());
        for curves in done {
            out.extend(curves?);
        }
        Ok(out)
    }

    /// Trials that all take the same part out (or none).
    fn task(&self, problem: &Problem<'_>, changes: &[Change]) -> Result<Vec<Curves>, String> {
        let position = match changes.first().and_then(|c| c.out) {
            Some(site) => {
                let pos = self.position.get(site).copied().flatten();
                Some(pos.ok_or_else(|| format!("loaded: site {site} has no part to take out"))?)
            }
            None => None,
        };
        let parts = self.position.iter().flatten().count();
        let size = self.active.len() * self.loads.len();
        let mut curves = vec![Vec::with_capacity(size); changes.len()];
        for (ai, &fi) in self.active.iter().enumerate() {
            let factors = self.factors.as_ref().map(|f| &f[ai]);
            let z = Without {
                z: &self.z[ai],
                ports: self.ports.len(),
                part: factors.zip(position).map(|(f, j)| (f, j, parts)),
            };
            self.point(problem, fi, &z, changes, &mut curves)
                .map_err(|e| format!("{e} at {} Hz", problem.x.freqs[fi]))?;
        }
        Ok(curves)
    }

    /// The trials at one frequency, pushed onto `curves`.
    fn point(
        &self,
        problem: &Problem<'_>,
        fi: usize,
        z: &Without<'_>,
        changes: &[Change],
        curves: &mut [Curves],
    ) -> Result<(), String> {
        let own: Vec<Complex64> = self.loads.iter().map(|&k| z.at(k, k)).collect();
        // what every part tried at one site has in common
        let mut at_site = usize::MAX;
        let mut site_own = Complex64::new(0.0, 0.0);
        let mut through = own.clone();
        for (change, curve) in changes.iter().zip(curves) {
            let Some((site, part)) = change.put else {
                curve.extend(&own);
                continue;
            };
            if site != at_site {
                let s = self.sites[site];
                at_site = site;
                site_own = z.at(s, s);
                for (v, &k) in through.iter_mut().zip(&self.loads) {
                    *v = z.at(k, s) * z.at(s, k);
                }
            }
            let y = (site_own + problem.parts[part].z[fi]).inv();
            if !finite(y) {
                return Err(format!(
                    "loaded: part {part} and the board cancel exactly at site {site}"
                ));
            }
            curve.extend(own.iter().zip(&through).map(|(a, b)| a - b * y));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_factors_give_what_attach_gives_without_each_part() {
        let n = 6;
        let z: Vec<Complex64> = (0..n * n)
            .map(|k| {
                let (i, j) = ((k / n) as f64, (k % n) as f64);
                // not symmetric, so that rows and columns cannot be mixed up
                let near = 1.0 / (1.0 + (i - j).abs() + 0.1 * j);
                Complex64::new(1e-2 * near, 0.3 * near)
            })
            .collect();
        let sites = [4, 1, 2];
        let zt = [(0.01, -0.2), (0.003, 0.1), (0.02, -0.05)].map(|(a, b)| Complex64::new(a, b));
        let all: Vec<usize> = (0..n).collect();
        let want = attach(&z, n, &all, &sites, &zt).unwrap();
        let (loaded, factors) = attach_with_factors(&z, n, &sites, &zt).unwrap();
        for j in 0..sites.len() {
            let view = Without {
                z: &loaded,
                ports: n,
                part: Some((&factors, j, sites.len())),
            };
            for (k, w) in want.without(j).iter().enumerate() {
                let got = view.at(k / n, k % n);
                assert!((got - w).norm() <= 1e-13 * w.norm(), "{j} {got} {w}");
            }
        }
    }
}
