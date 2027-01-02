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
#[derive(Clone)]
struct Point {
    at: At,
    z: Vec<Vec<Complex64>>,
}

/// Solves all frequencies `freqs` on one circuit `c`, running CPU workers and
/// (when available, eligible, and within memory limits) a concurrent GPU batch
/// worker on the same work-stealing queue, reusing one `SymMatrix` and
/// `Factorization` (`refactor`) per CPU worker thread. `resident` is the
/// resident bytes held by all currently live circuits.
fn solve_group(
    c: &Circuit<'_>,
    key: &[bool],
    freqs: &[(usize, f64)],
    resident: u64,
    (sets, tick, (threads, budget)): SweepCtx<'_>,
    warnings: &mut Vec<String>,
) -> Result<Vec<(usize, Point)>, String> {
    if freqs.is_empty() {
        return Ok(Vec::new());
    }
    let plan = c.solve_plan(sets).map_err(|e| e.to_string())?;
    let open_cols = sets.first().map_or(1, |l| l.open().len());
    let point_bytes = c.point_bytes_for(open_cols);
    let avail_without_this_gpu =
        budget.saturating_sub(resident.saturating_sub(c.gpu_resident_bytes()));
    let gpu_budget = c.prepare_gpu(
        &plan,
        freqs.len(),
        (avail_without_this_gpu, point_bytes),
        warnings,
    );
    let use_gpu = gpu_budget.is_some();
    let cpu_avail = match gpu_budget {
        Some(gpu_bytes) => avail_without_this_gpu.saturating_sub(gpu_bytes),
        None => budget.saturating_sub(resident),
    };
    let cpu_threads = threads.max(1);
    let workers = crate::pool::sweep_workers(freqs.len(), (cpu_threads, cpu_avail), point_bytes);
    let inner = (cpu_threads / workers).max(1);
    let (mut done, retry, mut unconv) = run_sweep_workers(
        (c, key, freqs),
        (sets, &plan, tick),
        (workers, inner, use_gpu),
    )?;
    if !retry.is_empty() {
        let (extra, _, extra_unconv) = run_sweep_workers(
            (c, key, &retry),
            (sets, &plan, tick),
            (workers.min(retry.len()), inner, false),
        )?;
        done.extend(extra);
        unconv.extend(extra_unconv);
    }
    emit_refine_warning(&unconv, warnings);
    Ok(done)
}

/// Shared read-only solve inputs for a sweep worker batch.
type WorkerPlan<'a> = (
    &'a [Loads],
    &'a crate::woodbury::SolvePlan,
    &'a (dyn Fn(f64, bool) -> Result<(), String> + Sync),
);

/// `(solved_points, unconverged_refinements)` returned by one CPU sweep worker.
type CpuWorkerOut = (Vec<(usize, Point)>, Vec<(f64, f64)>);

/// `(solved_points, failed_to_retry_on_cpu, unconverged_refinements)` from one sweep worker wave.
type WorkerWaveOut = (Vec<(usize, Point)>, Vec<(usize, f64)>, Vec<(f64, f64)>);

fn run_sweep_workers(
    (c, key, freqs): (&Circuit<'_>, &[bool], &[(usize, f64)]),
    (sets, plan, tick): WorkerPlan<'_>,
    (workers, inner, use_gpu): (usize, usize, bool),
) -> Result<WorkerWaveOut, String> {
    let lent = sim_numerics::sparse::current_pool();
    let next = AtomicUsize::new(0);
    let run_cpu = || -> Result<CpuWorkerOut, String> {
        sim_numerics::sparse::with_lent_threads(&lent, inner, || {
            let mut a: SymMatrix = c.blank_matrix();
            let mut fac: Option<Factorization> = None;
            let mut mine = Vec::new();
            let mut unconv = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(orig_idx, f)) = freqs.get(i) else {
                    break;
                };
                tick(f, false)?;
                let (z, err) = c
                    .solve_sets_with(f, sets, plan, &mut a, &mut fac)
                    .map_err(|e| format!("{e} at {f:.6e} Hz"))?;
                if let Some(worst) = err {
                    unconv.push((f, worst));
                }
                tick(f, true)?;
                mine.push((
                    orig_idx,
                    Point {
                        at: (f, key.to_vec()),
                        z,
                    },
                ));
            }
            Ok((mine, unconv))
        })
    };
    if workers <= 1 && !use_gpu {
        let (mine, unconv) = run_cpu()?;
        return Ok((mine, Vec::new(), unconv));
    }
    std::thread::scope(|s| {
        let gpu_handle =
            use_gpu.then(|| s.spawn(|| c.run_gpu_worker(freqs, &next, sets, plan, tick)));
        let cpu_handles: Vec<_> = (0..workers).map(|_| s.spawn(run_cpu)).collect();
        let mut done: Vec<(usize, Point)> = Vec::with_capacity(freqs.len());
        let mut unconv = Vec::new();
        for h in cpu_handles {
            let (pts, u) = h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?;
            done.extend(pts);
            unconv.extend(u);
        }
        let mut retry = Vec::new();
        if let Some(gh) = gpu_handle {
            let (gpu_pts, gpu_retry) =
                gh.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?;
            for (orig_idx, z) in gpu_pts {
                let f = freqs
                    .iter()
                    .find_map(|&(idx, f)| (idx == orig_idx).then_some(f))
                    .unwrap_or(0.0);
                done.push((
                    orig_idx,
                    Point {
                        at: (f, key.to_vec()),
                        z,
                    },
                ));
            }
            retry = gpu_retry;
        }
        Ok((done, retry, unconv))
    })
}

fn emit_refine_warning(unconv: &[(f64, f64)], warnings: &mut Vec<String>) {
    if unconv.is_empty() {
        return;
    }
    let Some(&(worst_f, worst_err)) = unconv.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
        return;
    };
    warnings.push(format!(
        "sweep: chunked iterative refinement did not converge at {} frequency point(s) \
         (worst relative correction {worst_err:.2e} at {worst_f:.3e} Hz)",
        unconv.len()
    ));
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
    (ctx, warnings): (SweepCtx<'_>, &mut Vec<String>),
) -> Result<Vec<Point>, String> {
    if let Some(pos) = groups.iter().position(|(key, _)| *key == base) {
        groups.swap(0, pos);
    }
    let mut solved: Vec<(usize, Point)> = Vec::new();
    for (key, items) in groups {
        if key == base {
            let bc = base_c.take().ok_or("sweep: missing base circuit")?;
            solved.extend(solve_group(
                &bc,
                &key,
                &items,
                bc.resident_bytes(),
                ctx,
                warnings,
            )?);
        } else {
            drop(base_c.take());
            let ci = circuit(
                (&cells, &s),
                (ports, barrels),
                chains.clone(),
                lookup,
                (Some(items[0].1), stamped),
            )?;
            solved.extend(solve_group(
                &ci,
                &key,
                &items,
                ci.resident_bytes(),
                ctx,
                warnings,
            )?);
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
    let solve_warnings = std::cell::RefCell::new(Vec::new());
    let solve = |batch: &[At]| -> Result<Vec<Point>, String> {
        let mut solved: Vec<(usize, Point)> = Vec::with_capacity(batch.len());
        let mut local_warn = solve_warnings.borrow_mut();
        for (key, items) in group_by_key(batch) {
            let resident: u64 = prepared.values().map(Circuit::resident_bytes).sum();
            let ci = prepared
                .get(&key)
                .ok_or("sweep: missing prepared circuit")?;
            solved.extend(solve_group(
                ci,
                &key,
                &items,
                resident,
                ctx,
                &mut local_warn,
            )?);
        }
        solved.sort_unstable_by_key(|(idx, _)| *idx);
        Ok(solved.into_iter().map(|(_, p)| p).collect())
    };
    let pts = solve_coarse_and_resolve(at, &solve, ctx.2.0, warnings)?;
    warnings.extend(solve_warnings.into_inner());
    Ok(pts)
}

/// Splits a rising initial sweep `at` into a coarse seed subset (preserving
/// endpoints and all `short_key` transition boundaries) and skipped frequencies
/// that will be certified by rational interpolation or solved directly.
fn coarse_seed_split(at: &[At]) -> (Vec<At>, Vec<At>) {
    if at.len() < 32 {
        return (at.to_vec(), Vec::new());
    }
    let mut seed = Vec::with_capacity(at.len() / 2 + 4);
    let mut skipped = Vec::with_capacity(at.len() / 2);
    let mut last_kept = 0usize;
    for i in 0..at.len() {
        let end = i == 0 || i + 1 == at.len();
        let boundary = (!end) && (at[i].1 != at[i - 1].1 || at[i].1 != at[i + 1].1);
        if end || boundary || i - last_kept >= 2 {
            seed.push(at[i].clone());
            last_kept = i;
        } else {
            skipped.push(at[i].clone());
        }
    }
    (seed, skipped)
}

/// Solves a coarse seed of `at`, adaptively resolves unsettled intervals,
/// verifies every skipped requested frequency via certified rational
/// interpolation (solving any uncertified ones directly), and densifies
/// certified intervals.
fn solve_coarse_and_resolve(
    at: &[At],
    solve: &Solve<'_>,
    threads: usize,
    warnings: &mut Vec<String>,
) -> Result<Vec<Point>, String> {
    if at.windows(2).any(|p| p[0].0 >= p[1].0) {
        return Err("setup: freqs must rise to be resolved".into());
    }
    let max_points = (at.len() * 10).max(crate::resolve::MAX_RESOLVED_POINTS);
    let (seed, skipped) = coarse_seed_split(at);
    let mut pts = solve(&seed)?;
    let mut fresh = vec![true; pts.len()];
    let mut unsettled = resolve_exact_loop(&mut pts, &mut fresh, solve, max_points, threads)?;
    let mut late_unsettled = Vec::new();
    let certified_skipped = fill_skipped_requested(
        &mut pts,
        &skipped,
        solve,
        (max_points, threads),
        (&mut unsettled, &mut late_unsettled),
    )?;
    if let Some(template) = pts.first().cloned() {
        let exact_freqs: Vec<f64> = pts.iter().map(|p| p.at.0).collect();
        let exact_curves = curves(&pts);
        let dense_room = max_points.saturating_sub(pts.len() + certified_skipped.len());
        let dense = crate::resolve::densify(&exact_freqs, &exact_curves, dense_room, threads);
        pts.extend(certified_skipped);
        for (f, vals) in &dense {
            if !has_near_freq(&pts, *f) {
                pts.push(unflatten_point(*f, vals, &template));
            }
        }
        pts.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
    }
    emit_unsettled_warning(&unsettled, max_points, warnings);
    emit_late_unsettled_warning(&late_unsettled, warnings);
    Ok(pts)
}

fn has_near_freq(pts: &[Point], f: f64) -> bool {
    pts.iter().any(|p| (p.at.0 - f).abs() <= f * 1e-9)
}

/// Evaluates skipped requested frequencies via certified rational interpolation
/// when their enclosing exact interval shares the same `short_key` and passes
/// certification; solves any uncertified ones directly and re-checks nearby
/// intervals. Any intervals around late-solved (`still_need`) points that
/// remain unsettled are recorded in `late_unsettled` for a warning.
fn fill_skipped_requested(
    pts: &mut Vec<Point>,
    skipped: &[At],
    solve: &Solve<'_>,
    (max_points, threads): (usize, usize),
    (unsettled, late_unsettled): (&mut Vec<f64>, &mut Vec<f64>),
) -> Result<Vec<Point>, String> {
    if skipped.is_empty() || pts.is_empty() {
        return Ok(Vec::new());
    }
    let (certified, need_exact) = classify_skipped(pts, skipped, threads);
    if need_exact.is_empty() {
        return Ok(certified);
    }
    let solved_freqs: Vec<f64> = need_exact.iter().map(|(f, _)| *f).collect();
    pts.extend(solve(&need_exact)?);
    pts.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
    let mut fresh: Vec<bool> = pts
        .iter()
        .map(|p| {
            solved_freqs
                .binary_search_by(|x| x.total_cmp(&p.at.0))
                .is_ok()
        })
        .collect();
    *unsettled = resolve_exact_loop(pts, &mut fresh, solve, max_points, threads)?;
    // Re-evaluate remaining skipped points on the enriched exact grid.
    let (certified2, still_need) = classify_skipped(pts, skipped, threads);
    if !still_need.is_empty() {
        let mut still_freqs: Vec<f64> = still_need.iter().map(|(f, _)| *f).collect();
        still_freqs.sort_by(f64::total_cmp);
        pts.extend(solve(&still_need)?);
        pts.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
        let exact_freqs: Vec<f64> = pts.iter().map(|p| p.at.0).collect();
        let fresh_still: Vec<bool> = pts
            .iter()
            .map(|p| {
                still_freqs
                    .binary_search_by(|x| x.total_cmp(&p.at.0))
                    .is_ok()
            })
            .collect();
        let extra =
            crate::resolve::wanted_for_solve((&exact_freqs, &fresh_still), &curves(pts), threads);
        late_unsettled.extend(extra.into_iter().map(|(_, f)| f));
    }
    Ok(certified2)
}

fn classify_skipped(pts: &[Point], skipped: &[At], threads: usize) -> (Vec<Point>, Vec<At>) {
    let Some(template) = pts.first() else {
        return (Vec::new(), Vec::new());
    };
    let exact_freqs: Vec<f64> = pts.iter().map(|p| p.at.0).collect();
    let mut cands: Vec<&At> = Vec::new();
    let mut need_exact: Vec<At> = Vec::new();
    for item in skipped {
        let pos = exact_freqs.partition_point(|&x| x < item.0);
        if pos < exact_freqs.len() && exact_freqs[pos] == item.0 {
            continue;
        }
        let same_key =
            pos > 0 && pos < pts.len() && pts[pos - 1].at.1 == item.1 && pts[pos].at.1 == item.1;
        if same_key {
            cands.push(item);
        } else {
            need_exact.push(item.clone());
        }
    }
    let cand_freqs: Vec<f64> = cands.iter().map(|(f, _)| *f).collect();
    let exact_curves = curves(pts);
    let evals =
        crate::resolve::eval_certified_at(&exact_freqs, &exact_curves, &cand_freqs, threads);
    let mut certified = Vec::new();
    for (item, got) in cands.into_iter().zip(evals) {
        match got {
            Some(vals) => certified.push(unflatten_point(item.0, &vals, template)),
            None => need_exact.push(item.clone()),
        }
    }
    (certified, need_exact)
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
            (ctx, warnings),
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

/// Reconstructs per-set symmetric `p × p` matrices from the flattened upper
/// triangle returned by [`crate::resolve::densify`].
fn unflatten_point(f: f64, vals: &[Complex64], template: &Point) -> Point {
    let mut z = Vec::with_capacity(template.z.len());
    let mut cursor = 0usize;
    for tz in &template.z {
        let p = tz.len().isqrt();
        let mut mat = vec![Complex64::default(); p * p];
        for i in 0..p {
            for j in i..p {
                let v = vals[cursor];
                cursor += 1;
                mat[i * p + j] = v;
                mat[j * p + i] = v;
            }
        }
        z.push(mat);
    }
    Point {
        at: (f, Vec::new()),
        z,
    }
}

/// Runs the exact-solve adaptive refinement loop on `points`, returning any
/// remaining unsettled frequencies if the point budget is reached.
fn resolve_exact_loop(
    points: &mut Vec<Point>,
    fresh: &mut Vec<bool>,
    solve: &Solve<'_>,
    max_points: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let mut remaining_unsettled: Vec<f64> = Vec::new();
    for _ in 0..crate::resolve::ROUNDS {
        let freqs: Vec<f64> = points.iter().map(|p| p.at.0).collect();
        let mut wanted =
            crate::resolve::wanted_for_solve((&freqs, fresh), &curves(points), threads);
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
        *fresh = points
            .iter()
            .map(|p| more.binary_search_by(|x| x.total_cmp(&p.at.0)).is_ok())
            .collect();
        if !remaining_unsettled.is_empty() {
            break;
        }
    }
    Ok(remaining_unsettled)
}

fn emit_unsettled_warning(unsettled: &[f64], max_points: usize, warnings: &mut Vec<String>) {
    if unsettled.is_empty() {
        return;
    }
    let lo = unsettled.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = unsettled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    warnings.push(format!(
        "sweep: adaptive refinement reached its point budget ({max_points} points); {} \
         intervals remained unsettled between {lo:.3e} Hz and {hi:.3e} Hz",
        unsettled.len()
    ));
}

fn emit_late_unsettled_warning(unsettled: &[f64], warnings: &mut Vec<String>) {
    if unsettled.is_empty() {
        return;
    }
    let lo = unsettled.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = unsettled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    warnings.push(format!(
        "sweep: {} intervals around late-solved skipped frequency points remained unsettled \
         between {lo:.3e} Hz and {hi:.3e} Hz",
        unsettled.len()
    ));
}

#[cfg(test)]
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
    let remaining_unsettled = resolve_exact_loop(points, &mut fresh, solve, max_points, threads)?;
    if let Some(template) = points.first() {
        let exact_freqs: Vec<f64> = points.iter().map(|p| p.at.0).collect();
        let exact_curves = curves(points);
        let dense_room = max_points.saturating_sub(points.len());
        let dense = crate::resolve::densify(&exact_freqs, &exact_curves, dense_room, threads);
        if !dense.is_empty() {
            let extra: Vec<Point> = dense
                .iter()
                .map(|(f, vals)| unflatten_point(*f, vals, template))
                .collect();
            points.extend(extra);
            points.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
        }
    }
    emit_unsettled_warning(&remaining_unsettled, max_points, warnings);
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

    #[test]
    fn late_solved_still_need_points_warn_when_unsettled() {
        // Every seed point is flat so pass-1 certification accepts skipped points
        // except one skipped point with a distinct key (`need_exact`). Solving that
        // point introduces a jump into `pts`, causing its neighbouring skipped points
        // to fail pass-2 certification (`still_need`); solving those late points
        // leaves unsettled intervals that must surface as a warning.
        let n = 48i32;
        let step = 1e4f64.powf(1.0 / (n - 1) as f64);
        let at: Vec<At> = (0..n).map(|k| (1e3 * step.powi(k), Vec::new())).collect();
        let (seed, mut skipped) = coarse_seed_split(&at);
        let trigger_f = skipped[10].0;
        skipped[10].1 = vec![true];
        let mut pts: Vec<Point> = seed
            .iter()
            .map(|(f, k)| {
                let z = Complex64::new(
                    1.0 / (1.0 + f / 1e4) + 0.5 / (1.0 + f / 2e5),
                    0.1 / (1.0 + f / 5e4),
                );
                Point {
                    at: (*f, k.clone()),
                    z: vec![vec![z]],
                }
            })
            .collect();
        let solve = |batch: &[At]| -> Result<Vec<Point>, String> {
            Ok(batch
                .iter()
                .map(|(f, k)| {
                    let z = if (*f - trigger_f).abs() < 1e-9 {
                        Complex64::new(80.0, 30.0)
                    } else {
                        let phase = (f.ln() * 250.0).sin();
                        Complex64::new(40.0 + 25.0 * phase, 15.0 * (f.ln() * 400.0).cos())
                    };
                    Point {
                        at: (*f, k.clone()),
                        z: vec![vec![z]],
                    }
                })
                .collect())
        };
        let mut unsettled = Vec::new();
        let mut late_unsettled = Vec::new();
        let budget_pts = pts.len() + 4;
        let before = pts.len();
        let _ = fill_skipped_requested(
            &mut pts,
            &skipped,
            &solve,
            (budget_pts, 1),
            (&mut unsettled, &mut late_unsettled),
        )
        .unwrap();
        let mut warnings = Vec::new();
        emit_late_unsettled_warning(&late_unsettled, &mut warnings);
        assert!(
            !late_unsettled.is_empty(),
            "expected unsettled intervals around late-solved skipped points (before={before}, after={}, unsettled={unsettled:?})",
            pts.len()
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("late-solved skipped frequency points")),
            "expected late-solved warning, got {warnings:?}"
        );
    }
}
