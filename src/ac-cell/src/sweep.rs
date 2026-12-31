//! The frequency sweep: every point's port matrix for every part set, and
//! the reported ports' part of it.

use crate::api::{PortSpec, Setup};
use crate::components::Loads;
use crate::resolve::Curve;
use crate::solve::{Chains, Circuit, Post};
use crate::stages::circuit;
use sim_numerics::Complex64;
use sim_numerics::sparse::{Factorization, SymMatrix};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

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

/// Solves all frequencies `freqs` on one circuit `c`, reusing one `SymMatrix`
/// and `Factorization` (`refactor`) per worker thread across frequencies.
/// `resident` is the resident bytes held by all currently live circuits.
fn solve_group(
    c: &Circuit<'_>,
    key: &[bool],
    freqs: &[(usize, f64)],
    resident: u64,
    (sets, tick, (threads, budget)): SweepCtx<'_>,
) -> Result<Vec<(usize, Point)>, String> {
    if freqs.is_empty() {
        return Ok(Vec::new());
    }
    let plan = c.solve_plan(sets).map_err(|e| e.to_string())?;
    let avail = budget.saturating_sub(resident);
    let workers = crate::pool::sweep_workers(freqs.len(), (threads, avail), c.point_bytes());
    let inner = (threads.max(1) / workers).max(1);
    let lent = sim_numerics::sparse::current_pool();
    let next = AtomicUsize::new(0);
    let run_worker = || -> Result<Vec<(usize, Point)>, String> {
        sim_numerics::sparse::with_lent_threads(&lent, inner, || {
            let mut a: SymMatrix = c.blank_matrix();
            let mut fac: Option<Factorization> = None;
            let mut mine = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(orig_idx, f)) = freqs.get(i) else {
                    break;
                };
                tick(f, false)?;
                let z = c
                    .solve_sets_with(f, sets, &plan, &mut a, &mut fac)
                    .map_err(|e| format!("{e} at {f:.6e} Hz"))?;
                tick(f, true)?;
                mine.push((
                    orig_idx,
                    Point {
                        at: (f, key.to_vec()),
                        z,
                    },
                ));
            }
            Ok(mine)
        })
    };
    let parts = if workers <= 1 {
        vec![run_worker()?]
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers).map(|_| s.spawn(run_worker)).collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect::<Result<Vec<_>, String>>()
        })?
    };
    Ok(parts.into_iter().flatten().collect())
}

/// One `short_key` group: the key and its `(original_index, freq_hz)` items.
type KeyGroup = (Vec<bool>, Vec<(usize, f64)>);

/// Groups `at` by `short_key` in first-appearance order, keeping original indices.
fn group_by_key(at: &[At]) -> Vec<KeyGroup> {
    let mut order: Vec<Vec<bool>> = Vec::new();
    let mut by: HashMap<Vec<bool>, Vec<(usize, f64)>> = HashMap::new();
    for (idx, (f, key)) in at.iter().enumerate() {
        by.entry(key.clone())
            .or_insert_with(|| {
                order.push(key.clone());
                Vec::new()
            })
            .push((idx, *f));
    }
    order
        .into_iter()
        .filter_map(|k| by.remove(&k).map(|v| (k, v)))
        .collect()
}

fn sweep_sequential<'a>(
    (mut groups, base, stamped): (Vec<KeyGroup>, Vec<bool>, &[usize]),
    mut base_c: Option<Circuit<'a>>,
    (cells, s): (crate::cells::Cells, crate::structure::Structure),
    (ports, barrels): (&[Post], &[Post]),
    chains: &Chains,
    lookup: &'a crate::solve::StackFn<'a>,
    ctx: SweepCtx<'_>,
) -> Result<Vec<Point>, String> {
    if let Some(pos) = groups.iter().position(|(key, _)| *key == base) {
        groups.swap(0, pos);
    }
    let mut solved: Vec<(usize, Point)> = Vec::new();
    for (key, items) in groups {
        if key == base {
            let bc = base_c.take().ok_or("sweep: missing base circuit")?;
            solved.extend(solve_group(&bc, &key, &items, bc.resident_bytes(), ctx)?);
        } else {
            drop(base_c.take());
            let ci = circuit(
                (&cells, &s),
                (ports, barrels),
                chains.clone(),
                lookup,
                (Some(items[0].1), stamped),
            )?;
            solved.extend(solve_group(&ci, &key, &items, ci.resident_bytes(), ctx)?);
        }
    }
    drop((cells, s));
    solved.sort_unstable_by_key(|(idx, _)| *idx);
    Ok(solved.into_iter().map(|(_, p)| p).collect())
}

fn sweep_resolved<'a>(
    (at, groups, base, stamped): (&[At], &[KeyGroup], Vec<bool>, &[usize]),
    c: Circuit<'a>,
    (cells, s): (crate::cells::Cells, crate::structure::Structure),
    (ports, barrels): (&[Post], &[Post]),
    chains: &Chains,
    lookup: &'a crate::solve::StackFn<'a>,
    (ctx, warnings): (SweepCtx<'_>, &mut Vec<String>),
) -> Result<Vec<Point>, String> {
    let mut prepared: HashMap<Vec<bool>, Circuit<'a>> = HashMap::new();
    let mut keep_base = false;
    for (key, items) in groups {
        if *key == base {
            keep_base = true;
        } else if !prepared.contains_key(key) {
            let ci = circuit(
                (&cells, &s),
                (ports, barrels),
                chains.clone(),
                lookup,
                (Some(items[0].1), stamped),
            )?;
            prepared.insert(key.clone(), ci);
        }
    }
    drop((cells, s));
    if keep_base {
        prepared.insert(base, c);
    } else {
        drop(c);
    }
    let resident: u64 = prepared.values().map(Circuit::resident_bytes).sum();
    let solve = |batch: &[At]| -> Result<Vec<Point>, String> {
        let mut solved: Vec<(usize, Point)> = Vec::with_capacity(batch.len());
        for (key, items) in group_by_key(batch) {
            let ci = prepared
                .get(&key)
                .ok_or("sweep: missing prepared circuit")?;
            solved.extend(solve_group(ci, &key, &items, resident, ctx)?);
        }
        solved.sort_unstable_by_key(|(idx, _)| *idx);
        Ok(solved.into_iter().map(|(_, p)| p).collect())
    };
    let mut pts = solve(at)?;
    resolved(&mut pts, &solve, ctx.2.0, warnings)?;
    Ok(pts)
}

/// The sweep of `c` over `freqs`, the circuit prepared again wherever the
/// joins' shorts change ([`crate::prep::short_key`]). Without `resolve`,
/// each key's circuit is solved and dropped before the next is built.
/// With `resolve`, points are added where the curves need them
/// ([`crate::resolve`]). The result is the frequencies and, per part set,
/// per frequency, the matrix.
///
/// # Errors
/// A circuit or a solve.
pub(crate) fn swept<'a>(
    (freqs, resolve): (&[f64], bool),
    c: Circuit<'a>,
    (cells, s): (crate::cells::Cells, crate::structure::Structure),
    (ports, barrels): (&[Post], &[Post]),
    chains: &Chains,
    lookup: &'a crate::solve::StackFn<'a>,
    (ctx, warnings): (SweepCtx<'_>, &mut Vec<String>),
) -> Result<(Vec<f64>, BySet), String> {
    let (sets, ..) = ctx;
    let loads = sets.first().ok_or("sweep: no part set")?;
    let stamped = loads.loaded();
    let plates = crate::prep::plates(&s);
    let base = crate::prep::short_key(&plates, lookup, 1.0);
    let at: Vec<At> = freqs
        .iter()
        .map(|&f| (f, crate::prep::short_key(&plates, lookup, f)))
        .collect();
    let groups = group_by_key(&at);
    let mut points = if !resolve {
        sweep_sequential(
            (groups, base, &stamped),
            Some(c),
            (cells, s),
            (ports, barrels),
            chains,
            lookup,
            ctx,
        )?
    } else {
        sweep_resolved(
            (&at, &groups, base, &stamped),
            c,
            (cells, s),
            (ports, barrels),
            chains,
            lookup,
            (ctx, warnings),
        )?
    };
    let freqs = points.iter().map(|p| p.at.0).collect();
    let mut by_set: BySet = vec![Vec::with_capacity(points.len()); sets.len()];
    for p in points.drain(..) {
        for (k, zk) in p.z.into_iter().enumerate() {
            by_set[k].push(zk);
        }
    }
    Ok((freqs, by_set))
}

/// Solves frequencies ([`points`]).
type Solve<'f> = dyn Fn(&[At]) -> Result<Vec<Point>, String> + 'f;

/// Adds to `points` (rising) what [`crate::resolve::wanted`] asks for, by
/// `solve`, stopping within the point budget and warning when intervals
/// remain unsettled. An added point takes the circuit of the point above it:
/// a plate shorted there still lets too little through at the frequency
/// below to tell.
///
/// # Errors
/// Frequencies that do not rise, or a solve.
fn resolved(
    points: &mut Vec<Point>,
    solve: &Solve<'_>,
    threads: usize,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if points.windows(2).any(|p| p[0].at.0 >= p[1].at.0) {
        return Err("setup: freqs must rise to be resolved".into());
    }
    let max_points = (points.len() * 10).max(crate::resolve::MAX_RESOLVED_POINTS);
    let mut fresh = vec![true; points.len()];
    let mut remaining_unsettled: Vec<f64> = Vec::new();
    for _ in 0..crate::resolve::ROUNDS {
        let freqs: Vec<f64> = points.iter().map(|p| p.at.0).collect();
        let mut wanted = crate::resolve::wanted((&freqs, &fresh), &curves(points), threads);
        if wanted.is_empty() {
            remaining_unsettled.clear();
            break;
        }
        let room = max_points.saturating_sub(points.len());
        if room == 0 {
            remaining_unsettled = wanted.into_iter().map(|(_, f)| f).collect();
            break;
        }
        if wanted.len() > room {
            wanted.sort_by(|a, b| b.0.total_cmp(&a.0));
            remaining_unsettled = wanted.split_off(room).into_iter().map(|(_, f)| f).collect();
            wanted.sort_by(|a, b| a.1.total_cmp(&b.1));
        } else {
            remaining_unsettled.clear();
        }
        let more: Vec<f64> = wanted.into_iter().map(|(_, f)| f).collect();
        let above = |f: f64| points[freqs.partition_point(|x| *x < f)].at.1.clone();
        let at: Vec<At> = more.iter().map(|&f| (f, above(f))).collect();
        points.extend(solve(&at)?);
        points.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
        fresh = points
            .iter()
            .map(|p| more.binary_search_by(|x| x.total_cmp(&p.at.0)).is_ok())
            .collect();
        if !remaining_unsettled.is_empty() {
            break;
        }
    }
    if !remaining_unsettled.is_empty() {
        let lo = remaining_unsettled
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let hi = remaining_unsettled
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        warnings.push(format!(
            "sweep: adaptive refinement reached its point budget ({max_points} points); {} \
             intervals remained unsettled between {lo:.3e} Hz and {hi:.3e} Hz",
            remaining_unsettled.len()
        ));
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
        (0..p).flat_map(move |i| (i..p).map(move |j| (set, i, j, p)))
    });
    entries
        .map(|(set, i, j, p)| {
            let own = i == j;
            let at = i * p + j;
            let z: Vec<Complex64> = points.iter().map(|pt| pt.z[set][at]).collect();
            let floor = if own {
                vec![0.0; z.len()]
            } else {
                points
                    .iter()
                    .map(|pt| {
                        let scale =
                            (pt.z[set][i * p + i].norm() * pt.z[set][j * p + j].norm()).sqrt();
                        crate::resolve::TRANSFER_FLOOR * scale
                    })
                    .collect()
            };
            Curve { z, floor, own }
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
    use super::*;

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

    #[test]
    fn resolved_stops_at_point_budget_and_warns() {
        // Non-smooth self-impedance oscillation forces repeated subdivision
        let f_val = |f: f64| {
            let phase = (f.ln() * 250.0).sin();
            Complex64::new(1.0 + 0.5 * phase, 0.2 * (f.ln() * 400.0).cos())
        };
        let n = 250;
        let step = 1e6f64.powf(1.0 / (n - 1) as f64);
        let mut pts: Vec<Point> = (0..n)
            .map(|k| {
                let f = 1e3 * step.powi(k as i32);
                Point {
                    at: (f, Vec::new()),
                    z: vec![vec![f_val(f)]],
                }
            })
            .collect();
        let solve = |batch: &[At]| -> Result<Vec<Point>, String> {
            Ok(batch
                .iter()
                .map(|(f, k)| Point {
                    at: (*f, k.clone()),
                    z: vec![vec![f_val(*f)]],
                })
                .collect())
        };
        let mut warnings = Vec::new();
        resolved(&mut pts, &solve, 1, &mut warnings).expect("resolved");
        assert!(
            pts.len() <= (n * 10).max(crate::resolve::MAX_RESOLVED_POINTS),
            "exceeded point budget: {}",
            pts.len()
        );
        assert!(
            warnings.iter().any(|w| w.contains("point budget")),
            "expected budget warning, got {warnings:?}"
        );
    }
}
