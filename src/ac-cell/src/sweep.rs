//! The frequency sweep: every point's port matrix for every part set, and
//! the reported ports' part of it.

use crate::api::{PortSpec, Setup};
use crate::components::Loads;
use crate::resolve::Curve;
use crate::solve::{Chains, Circuit, Post};
use crate::stages::circuit;
use sim_numerics::Complex64;
use std::collections::HashMap;

/// The impedance matrix over the ports without a part at `f`, the parts of
/// `loads` in the circuit's matrix.
fn point(c: &Circuit, loads: &Loads, f: f64) -> Result<Vec<Complex64>, String> {
    let w = std::f64::consts::TAU * f;
    c.z_loaded(f, loads.open(), &loads.impedances(w))
        .map_err(|e| format!("{e} at {f:.6e} Hz"))
}

/// What each sweep point needs besides the circuit: the part
/// sets (the setup's, then its variants'), and the host's tick before (`false`) and after (`true`) each frequency.
pub(crate) type SweepCtx<'a> = (
    &'a [Loads],
    &'a (dyn Fn(f64, bool) -> Result<(), String> + Sync),
    (usize, u64),
);

/// Per part set, per frequency, the impedance matrix ([`swept`]).
pub(crate) type BySet = Vec<Vec<Vec<Complex64>>>;

/// A frequency and the key of its circuit.
type At = (f64, Vec<bool>);

/// One frequency solved: per part set, the impedance matrix.
struct Point {
    at: At,
    z: Vec<Vec<Complex64>>,
}

/// The sweep of `c` over `freqs`, the circuit prepared again wherever the
/// joins' shorts change ([`crate::prep::short_key`]). Every circuit is
/// prepared first; the cells and the structure (taken by value) and the
/// half-cell cache are then released before the points are solved. Each
/// point solves every part set on its circuit. With `resolve`, points are
/// added where the curves need them ([`crate::resolve`]). The result is the
/// frequencies and, per part set, per frequency, the matrix.
///
/// # Errors
/// A circuit or a solve.
pub(crate) fn swept<'a>(
    (freqs, resolve): (&[f64], bool),
    c: &Circuit<'a>,
    (cells, s): (crate::cells::Cells, crate::structure::Structure),
    (ports, barrels): (&[Post], &[Post]),
    chains: &Chains,
    lookup: &'a crate::solve::StackFn<'a>,
    ctx: SweepCtx<'_>,
) -> Result<(Vec<f64>, BySet), String> {
    let (sets, ..) = ctx;
    let loads = sets.first().ok_or("sweep: no part set")?;
    let mut prepared: HashMap<Vec<bool>, Circuit<'a>> = HashMap::new();
    let stamped = loads.loaded();
    // the plates the joins use, once: only their short state changes with f
    let plates = crate::prep::plates(&s);
    let base = crate::prep::short_key(&plates, lookup, 1.0);
    let mut prepare = |f: f64| -> Result<At, String> {
        let key = crate::prep::short_key(&plates, lookup, f);
        if key != base && !prepared.contains_key(&key) {
            let ci = circuit(
                (&cells, &s),
                (ports, barrels),
                chains.clone(),
                lookup,
                (Some(f), &stamped),
            )?;
            prepared.insert(key.clone(), ci);
        }
        Ok((f, key))
    };
    let at = freqs
        .iter()
        .map(|&f| prepare(f))
        .collect::<Result<Vec<_>, String>>()?;
    // every circuit is prepared: the model they came from is not needed
    // for the points
    drop((cells, s));
    crate::bem::clear_cache();
    let of = |key: &Vec<bool>| prepared.get(key).unwrap_or(c);
    let all = prepared.values().chain([c]);
    let bytes = all.map(Circuit::point_bytes).max().unwrap_or(0);
    let solve = |at: &[At]| points(at, &of, bytes, ctx);
    let mut points = solve(&at)?;
    if resolve {
        resolved(&mut points, &solve, ctx.2.0)?;
    }
    let freqs = points.iter().map(|p| p.at.0).collect();
    // per part set, per frequency
    let mut by_set: BySet = vec![Vec::with_capacity(points.len()); sets.len()];
    for p in points {
        for (k, zk) in p.z.into_iter().enumerate() {
            by_set[k].push(zk);
        }
    }
    Ok((freqs, by_set))
}

/// Solves the frequencies `at`, each on the circuit `of` its key.
fn points<'c, 'a: 'c>(
    at: &[At],
    of: &(dyn Fn(&Vec<bool>) -> &'c Circuit<'a> + Sync),
    bytes: u64,
    (sets, tick, limits): SweepCtx<'_>,
) -> Result<Vec<Point>, String> {
    let workers = crate::pool::sweep_workers(at.len(), limits, bytes);
    crate::pool::par_map_items(at, workers, &|(f, key)| {
        tick(*f, false)?;
        let z = sets
            .iter()
            .map(|l| point(of(key), l, *f))
            .collect::<Result<Vec<_>, String>>()?;
        tick(*f, true)?;
        Ok(Point {
            at: (*f, key.clone()),
            z,
        })
    })
    .into_iter()
    .collect()
}

/// Solves frequencies ([`points`]).
type Solve<'f> = dyn Fn(&[At]) -> Result<Vec<Point>, String> + 'f;

/// Adds to `points` (rising) what [`crate::resolve::wanted`] asks for, by
/// `solve`. An added point takes the circuit of the point above it: a plate
/// shorted there still lets too little through at the frequency below to
/// tell.
///
/// # Errors
/// Frequencies that do not rise, or a solve.
fn resolved(points: &mut Vec<Point>, solve: &Solve<'_>, threads: usize) -> Result<(), String> {
    if points.windows(2).any(|p| p[0].at.0 >= p[1].at.0) {
        return Err("setup: freqs must rise to be resolved".into());
    }
    let mut fresh = vec![true; points.len()];
    for _ in 0..crate::resolve::ROUNDS {
        let freqs: Vec<f64> = points.iter().map(|p| p.at.0).collect();
        let more = crate::resolve::wanted((&freqs, &fresh), &curves(points), threads);
        if more.is_empty() {
            break;
        }
        let above = |f: f64| points[freqs.partition_point(|x| *x < f)].at.1.clone();
        let at: Vec<At> = more.iter().map(|&f| (f, above(f))).collect();
        points.extend(solve(&at)?);
        points.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
        fresh = points.iter().map(|p| more.contains(&p.at.0)).collect();
    }
    Ok(())
}

/// Every entry of the upper triangle of every part set's matrix.
fn curves(points: &[Point]) -> Vec<Curve> {
    let Some(first) = points.first() else {
        return Vec::new();
    };
    let entries = first.z.iter().enumerate().flat_map(|(set, z)| {
        let p = z.len().isqrt();
        (0..p).flat_map(move |i| (i..p).map(move |j| (set, i * p + j, i == j)))
    });
    entries
        .map(|(set, at, own)| Curve {
            z: points.iter().map(|p| p.z[set][at]).collect(),
            own,
        })
        .collect()
}

/// Each port of `setup` and its index among the solved `ports`. A part with
/// pads on several rails is a port on the listed ones alone.
fn listed(setup: &Setup, ports: &[&str]) -> Vec<(String, usize)> {
    let several = setup.rails.len() > 1;
    let of_part = |part: &str, rail: Option<&str>| {
        let rail = rail.filter(|_| several);
        let holds = |name: &str| match name.rsplit_once('@') {
            Some((p, r)) if several => p == part && rail.is_none_or(|want| want == r),
            _ => name == part,
        };
        let i = ports.iter().position(|p| holds(p))?;
        Some((rail.map_or(part.to_string(), |r| format!("{part}@{r}")), i))
    };
    let of = |p: &PortSpec| match p {
        PortSpec::Part(part) => of_part(part, None),
        PortSpec::OnRail { part, rail } => of_part(part, rail.as_deref()),
        PortSpec::Pins { id, .. } => {
            let on = |d: &str| d == id || d.split_once('@').is_some_and(|x| x.0 == id);
            Some((id.clone(), ports.iter().position(|p| on(p))?))
        }
    };
    setup.ports.iter().filter_map(of).collect()
}

/// The reported ports' names and `z` reduced to them: the setup's ports
/// ([`listed`]), or every solved port when none of them is one.
pub(crate) fn reported(
    setup: &Setup,
    solved: &[&str],
    z: Vec<Vec<Complex64>>,
) -> (Vec<String>, Vec<Vec<Complex64>>) {
    let mut ports = listed(setup, solved);
    if ports.is_empty() {
        ports = solved.iter().map(|p| (*p).to_owned()).zip(0..).collect();
    }
    let (names, keep): (Vec<String>, Vec<usize>) = ports.into_iter().unzip();
    (names, reduce(z, solved.len(), &keep))
}

/// `z` (`p × p` per frequency) reduced to the ports `keep`.
fn reduce(z: Vec<Vec<Complex64>>, p: usize, keep: &[usize]) -> Vec<Vec<Complex64>> {
    z.into_iter()
        .map(|m| {
            keep.iter()
                .flat_map(|&i| keep.iter().map(move |&j| (i, j)))
                .map(|(i, j)| m[i * p + j])
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::listed;

    #[test]
    fn bare_names_and_part_objects_mix() {
        let setup = serde_json::json!({"rails": ["V"], "reference": "GND", "ports": [
            {"part": "U1", "rail": "V"}, {"part": "C2"}, "C1"]});
        let got = listed(&serde_json::from_value(setup).unwrap(), &["U1", "C1", "C2"]);
        assert_eq!(
            got,
            vec![
                ("U1".to_owned(), 0),
                ("C2".to_owned(), 2),
                ("C1".to_owned(), 1)
            ]
        );
    }
}
