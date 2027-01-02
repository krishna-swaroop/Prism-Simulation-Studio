//! Per-analysis golden comparison with explicit board, quantity, old, new, and tolerance errors.

use crate::schema::{
    CurveGolden, DcGolden, DecouplingGolden, DroopGolden, DroopTolGolden, JobGolden, NetworkGolden,
    NoiseMapGolden, PiAcGolden, PiTolGolden, ThermalGolden,
};

pub const IMPEDANCE_REL_TOL: f64 = 1e-5;
pub const DC_REL_TOL: f64 = 1e-5;
const FREQ_REL_TOL: f64 = 1e-4;
const POWER_REL_TOL: f64 = 1e-4;
const DROOP_REL_TOL: f64 = 1e-3;
const THERMAL_REL_TOL: f64 = 1e-3;
const MARGIN_DB_ABS_TOL: f64 = 1e-3;
const SEARCH_DB_ABS_TOL: f64 = 1e-2;
const ASYMMETRY_ABS_TOL: f64 = 1e-9;

fn fmt_c(z: [f64; 2]) -> String {
    format!("({:.6e}, {:.6e})", z[0], z[1])
}

pub fn check_rel(
    ctx: &str,
    qty: &str,
    (old, new): (f64, f64),
    (rel_tol, abs_floor): (f64, f64),
    failures: &mut Vec<String>,
) {
    let diff = (new - old).abs();
    let limit = (old.abs() * rel_tol).max(abs_floor);
    if !diff.is_finite() || diff > limit {
        failures.push(format!(
            "{ctx} / {qty}: old={old:.6e}, new={new:.6e} (diff={diff:.3e}, tol=rel {rel_tol:.1e} / abs {limit:.3e})"
        ));
    }
}

fn check_abs(
    ctx: &str,
    qty: &str,
    (old, new): (f64, f64),
    abs_tol: f64,
    failures: &mut Vec<String>,
) {
    let diff = (new - old).abs();
    if !diff.is_finite() || diff > abs_tol {
        failures.push(format!(
            "{ctx} / {qty}: old={old:.6e}, new={new:.6e} (diff={diff:.3e}, tol=abs {abs_tol:.1e})"
        ));
    }
}

fn check_opt_rel(
    ctx: &str,
    qty: &str,
    (old, new): (Option<f64>, Option<f64>),
    tol: (f64, f64),
    failures: &mut Vec<String>,
) {
    match (old, new) {
        (Some(a), Some(b)) => check_rel(ctx, qty, (a, b), tol, failures),
        (None, None) => {}
        (a, b) => failures.push(format!("{ctx} / {qty}: old={a:?}, new={b:?} (tol=exact)")),
    }
}

fn check_opt_abs(
    ctx: &str,
    qty: &str,
    (old, new): (Option<f64>, Option<f64>),
    abs_tol: f64,
    failures: &mut Vec<String>,
) {
    match (old, new) {
        (Some(a), Some(b)) => check_abs(ctx, qty, (a, b), abs_tol, failures),
        (None, None) => {}
        (a, b) => failures.push(format!("{ctx} / {qty}: old={a:?}, new={b:?} (tol=exact)")),
    }
}

fn check_eq<T: PartialEq + std::fmt::Debug>(
    ctx: &str,
    qty: &str,
    old: &T,
    new: &T,
    failures: &mut Vec<String>,
) {
    if old != new {
        failures.push(format!(
            "{ctx} / {qty}: old={old:?}, new={new:?} (tol=exact)"
        ));
    }
}

fn eval_curve_at(got: &CurveGolden, f_want: f64) -> Option<[f64; 2]> {
    let pos = got.freqs.partition_point(|&f| f < f_want);
    if pos < got.freqs.len() && (got.freqs[pos] - f_want).abs() <= f_want * 1e-9 {
        return Some(got.z[pos]);
    }
    if pos > 0 && (got.freqs[pos - 1] - f_want).abs() <= f_want * 1e-9 {
        return Some(got.z[pos - 1]);
    }
    if pos == 0 || pos >= got.freqs.len() {
        return None;
    }
    let (f0, f1) = (got.freqs[pos - 1], got.freqs[pos]);
    let t = (f_want.ln() - f0.ln()) / (f1.ln() - f0.ln());
    let (z0, z1) = (got.z[pos - 1], got.z[pos]);
    Some([z0[0] + t * (z1[0] - z0[0]), z0[1] + t * (z1[1] - z0[1])])
}

fn compare_curve(
    ctx: &str,
    name: &str,
    old: &CurveGolden,
    new: &CurveGolden,
    failures: &mut Vec<String>,
) {
    for (k, (&f, &za)) in old.freqs.iter().zip(&old.z).enumerate() {
        let Some(zb) = eval_curve_at(new, f) else {
            failures.push(format!(
                "{ctx} / curve.{name}@{f:.3e}Hz: old={}, new=missing (tol=rel {IMPEDANCE_REL_TOL:.1e})",
                fmt_c(za)
            ));
            return;
        };
        let scale = old.z[k.saturating_sub(1)..(k + 2).min(old.z.len())]
            .iter()
            .map(|c| c[0].hypot(c[1]))
            .fold(0.0f64, f64::max)
            .max(1e-12);
        let rel = (za[0] - zb[0]).hypot(za[1] - zb[1]) / scale;
        if !rel.is_finite() || rel > IMPEDANCE_REL_TOL {
            failures.push(format!(
                "{ctx} / curve.{name}@{f:.3e}Hz: old={}, new={} (rel={rel:.3e}, tol=rel {IMPEDANCE_REL_TOL:.1e})",
                fmt_c(za),
                fmt_c(zb)
            ));
            return;
        }
    }
}

fn compare_dc(ctx: &str, old: &DcGolden, new: &DcGolden, failures: &mut Vec<String>) {
    check_opt_rel(
        ctx,
        "copper_loss_w",
        (old.copper_loss_w, new.copper_loss_w),
        (DC_REL_TOL, 1e-12),
        failures,
    );
    check_opt_rel(
        ctx,
        "max_current_density_a_per_m2",
        (
            old.max_current_density_a_per_m2,
            new.max_current_density_a_per_m2,
        ),
        (DC_REL_TOL, 1e-6),
        failures,
    );
    for (id, a) in &old.loads {
        let Some(b) = new.loads.get(id) else {
            failures.push(format!("{ctx} / loads.{id}: missing in new result"));
            continue;
        };
        check_rel(
            ctx,
            &format!("loads.{id}.min_voltage_v"),
            (a.min_voltage_v, b.min_voltage_v),
            (DC_REL_TOL, 1e-12),
            failures,
        );
        check_rel(
            ctx,
            &format!("loads.{id}.max_drop_v"),
            (a.max_drop_v, b.max_drop_v),
            (DC_REL_TOL, 1e-12),
            failures,
        );
    }
    for (id, a) in &old.converters {
        let Some(b) = new.converters.get(id) else {
            failures.push(format!("{ctx} / converters.{id}: missing in new result"));
            continue;
        };
        for (q, pair) in [
            ("input_voltage_v", (a.input_voltage_v, b.input_voltage_v)),
            ("output_voltage_v", (a.output_voltage_v, b.output_voltage_v)),
            ("loss_w", (a.loss_w, b.loss_w)),
        ] {
            check_rel(
                ctx,
                &format!("converters.{id}.{q}"),
                pair,
                (DC_REL_TOL, 1e-12),
                failures,
            );
        }
    }
}

fn compare_network(
    ctx: &str,
    old: &NetworkGolden,
    new: &NetworkGolden,
    failures: &mut Vec<String>,
) {
    check_eq(ctx, "network.board", &old.board, &new.board, failures);
    check_eq(
        ctx,
        "network.parameter",
        &old.parameter,
        &new.parameter,
        failures,
    );
    check_eq(ctx, "network.points", &old.points, &new.points, failures);
    check_eq(ctx, "network.ports", &old.ports, &new.ports, failures);
    check_rel(
        ctx,
        "network.largest_gain",
        (old.largest_gain, new.largest_gain),
        (IMPEDANCE_REL_TOL, 1e-12),
        failures,
    );
    check_rel(
        ctx,
        "network.largest_gain_hz",
        (old.largest_gain_hz, new.largest_gain_hz),
        (FREQ_REL_TOL, 1.0),
        failures,
    );
    check_abs(
        ctx,
        "network.asymmetry",
        (old.asymmetry, new.asymmetry),
        ASYMMETRY_ABS_TOL,
        failures,
    );
    check_eq(
        ctx,
        "network.samples.len",
        &old.samples.len(),
        &new.samples.len(),
        failures,
    );
    for (s_old, s_new) in old.samples.iter().zip(&new.samples) {
        check_rel(
            ctx,
            "network.sample.f_hz",
            (s_old.f_hz, s_new.f_hz),
            (1e-9, 1e-9),
            failures,
        );
        let scale = s_old
            .matrix
            .iter()
            .map(|c| c[0].hypot(c[1]))
            .fold(1.0f64, f64::max);
        for (j, (&a, &b)) in s_old.matrix.iter().zip(&s_new.matrix).enumerate() {
            let diff = (a[0] - b[0]).hypot(a[1] - b[1]);
            if !diff.is_finite() || diff > scale * IMPEDANCE_REL_TOL {
                failures.push(format!(
                    "{ctx} / network.matrix@{:.3e}Hz[{j}]: old={}, new={} (diff={diff:.3e}, tol=rel {IMPEDANCE_REL_TOL:.1e})",
                    s_old.f_hz,
                    fmt_c(a),
                    fmt_c(b)
                ));
                break;
            }
        }
    }
}

fn compare_pi_ac(ctx: &str, old: &PiAcGolden, new: &PiAcGolden, failures: &mut Vec<String>) {
    check_eq(ctx, "unknowns", &old.unknowns, &new.unknowns, failures);
    for (id, a) in &old.loads {
        let Some(b) = new.loads.get(id) else {
            failures.push(format!("{ctx} / loads.{id}: missing in new result"));
            continue;
        };
        check_eq(
            ctx,
            &format!("loads.{id}.verdict"),
            &a.verdict,
            &b.verdict,
            failures,
        );
        check_opt_abs(
            ctx,
            &format!("loads.{id}.worst_margin_db"),
            (a.worst_margin_db, b.worst_margin_db),
            MARGIN_DB_ABS_TOL,
            failures,
        );
        check_opt_rel(
            ctx,
            &format!("loads.{id}.worst_f_hz"),
            (a.worst_f_hz, b.worst_f_hz),
            (FREQ_REL_TOL, 1.0),
            failures,
        );
    }
    for (name, a) in &old.curves {
        let Some(b) = new.curves.get(name) else {
            failures.push(format!("{ctx} / curve.{name}: missing in new result"));
            continue;
        };
        compare_curve(ctx, name, a, b, failures);
    }
    compare_pi_tolerances(
        ctx,
        old.tolerances.as_ref(),
        new.tolerances.as_ref(),
        failures,
    );
    match (&old.network, &new.network) {
        (Some(a), Some(b)) => compare_network(ctx, a, b, failures),
        (None, None) => {}
        (a, b) => failures.push(format!(
            "{ctx} / network: old_present={}, new_present={} (tol=exact)",
            a.is_some(),
            b.is_some()
        )),
    }
}

fn compare_pi_tolerances(
    ctx: &str,
    old: Option<&PiTolGolden>,
    new: Option<&PiTolGolden>,
    failures: &mut Vec<String>,
) {
    let (Some(a), Some(b)) = (old, new) else {
        if old.is_some() != new.is_some() {
            failures.push(format!("{ctx} / tolerances: presence differs (tol=exact)"));
        }
        return;
    };
    check_eq(
        ctx,
        "tolerances.unvaried_parts",
        &a.unvaried_parts,
        &b.unvaried_parts,
        failures,
    );
    for (id, la) in &a.loads {
        let Some(lb) = b.loads.get(id) else {
            failures.push(format!("{ctx} / tolerances.loads.{id}: missing"));
            continue;
        };
        check_eq(
            ctx,
            &format!("tolerances.{id}.verdict"),
            &la.verdict,
            &lb.verdict,
            failures,
        );
        check_eq(
            ctx,
            &format!("tolerances.{id}.corner"),
            &la.corner,
            &lb.corner,
            failures,
        );
        check_opt_abs(
            ctx,
            &format!("tolerances.{id}.worst_margin_db"),
            (la.worst_margin_db, lb.worst_margin_db),
            SEARCH_DB_ABS_TOL,
            failures,
        );
        check_rel(
            ctx,
            &format!("tolerances.{id}.worst_z_ohm"),
            (la.worst_z_ohm, lb.worst_z_ohm),
            (FREQ_REL_TOL, 1e-12),
            failures,
        );
    }
}

fn compare_noise_map(
    ctx: &str,
    old: &NoiseMapGolden,
    new: &NoiseMapGolden,
    failures: &mut Vec<String>,
) {
    check_eq(ctx, "maps.len", &old.maps.len(), &new.maps.len(), failures);
    for (a, b) in old.maps.iter().zip(&new.maps) {
        let tag = format!("map@{:.3e}Hz", a.f_hz);
        check_rel(
            ctx,
            &format!("{tag}.f_hz"),
            (a.f_hz, b.f_hz),
            (1e-9, 1e-9),
            failures,
        );
        check_rel(
            ctx,
            &format!("{tag}.max_v_abs"),
            (a.max_v_abs, b.max_v_abs),
            (IMPEDANCE_REL_TOL, 1e-12),
            failures,
        );
        check_rel(
            ctx,
            &format!("{tag}.max_v_bound_abs"),
            (a.max_v_bound_abs, b.max_v_bound_abs),
            (IMPEDANCE_REL_TOL, 1e-12),
            failures,
        );
        let floor = a.max_v_bound_abs.max(1e-12) * IMPEDANCE_REL_TOL;
        for (port, pa) in &a.ports {
            let Some(pb) = b.ports.get(port) else {
                failures.push(format!("{ctx} / {tag}.ports.{port}: missing"));
                continue;
            };
            let diff = (pa.v_re - pb.v_re).hypot(pa.v_im - pb.v_im);
            let scale = pa.v_re.hypot(pa.v_im).max(a.max_v_bound_abs).max(1e-12);
            if !diff.is_finite() || diff > scale * IMPEDANCE_REL_TOL {
                failures.push(format!(
                    "{ctx} / {tag}.ports.{port}.v: old={}, new={} (diff={diff:.3e}, tol=rel {IMPEDANCE_REL_TOL:.1e})",
                    fmt_c([pa.v_re, pa.v_im]),
                    fmt_c([pb.v_re, pb.v_im])
                ));
            }
            check_rel(
                ctx,
                &format!("{tag}.ports.{port}.v_bound_abs"),
                (pa.v_bound_abs, pb.v_bound_abs),
                (IMPEDANCE_REL_TOL, floor),
                failures,
            );
        }
    }
}

fn compare_droop(ctx: &str, old: &DroopGolden, new: &DroopGolden, failures: &mut Vec<String>) {
    check_eq(
        ctx,
        "fit.passive",
        &old.fit_passive,
        &new.fit_passive,
        failures,
    );
    check_abs(
        ctx,
        "fit.rms_relative_error",
        (old.fit_rms_relative_error, new.fit_rms_relative_error),
        1e-3,
        failures,
    );
    for (id, a) in &old.loads {
        let Some(b) = new.loads.get(id) else {
            failures.push(format!("{ctx} / loads.{id}: missing"));
            continue;
        };
        check_eq(
            ctx,
            &format!("loads.{id}.verdict"),
            &a.verdict,
            &b.verdict,
            failures,
        );
        for (q, pair) in [
            ("step_droop_v", (a.step_droop_v, b.step_droop_v)),
            ("step_overshoot_v", (a.step_overshoot_v, b.step_overshoot_v)),
            ("release_droop_v", (a.release_droop_v, b.release_droop_v)),
            (
                "release_overshoot_v",
                (a.release_overshoot_v, b.release_overshoot_v),
            ),
            ("worst_droop_v", (a.worst_droop_v, b.worst_droop_v)),
            (
                "worst_overshoot_v",
                (a.worst_overshoot_v, b.worst_overshoot_v),
            ),
        ] {
            check_opt_rel(
                ctx,
                &format!("loads.{id}.{q}"),
                pair,
                (DROOP_REL_TOL, 1e-6),
                failures,
            );
        }
    }
    for (part, &a) in &old.capacitors_rms_a {
        let Some(&b) = new.capacitors_rms_a.get(part) else {
            failures.push(format!("{ctx} / capacitors.{part}: missing"));
            continue;
        };
        check_rel(
            ctx,
            &format!("capacitors.{part}.rms_current_a"),
            (a, b),
            (DROOP_REL_TOL, 1e-6),
            failures,
        );
    }
    compare_droop_tolerances(
        ctx,
        old.tolerances.as_ref(),
        new.tolerances.as_ref(),
        failures,
    );
}

fn compare_droop_tolerances(
    ctx: &str,
    old: Option<&DroopTolGolden>,
    new: Option<&DroopTolGolden>,
    failures: &mut Vec<String>,
) {
    let (Some(a), Some(b)) = (old, new) else {
        if old.is_some() != new.is_some() {
            failures.push(format!("{ctx} / tolerances: presence differs (tol=exact)"));
        }
        return;
    };
    check_eq(
        ctx,
        "tolerances.unvaried_parts",
        &a.unvaried_parts,
        &b.unvaried_parts,
        failures,
    );
    for (id, la) in &a.loads {
        let Some(lb) = b.loads.get(id) else {
            failures.push(format!("{ctx} / tolerances.{id}: missing"));
            continue;
        };
        check_eq(
            ctx,
            &format!("tolerances.{id}.verdict"),
            &la.verdict,
            &lb.verdict,
            failures,
        );
        check_eq(
            ctx,
            &format!("tolerances.{id}.corner"),
            &la.corner,
            &lb.corner,
            failures,
        );
        check_rel(
            ctx,
            &format!("tolerances.{id}.droop_v"),
            (la.droop_v, lb.droop_v),
            (DROOP_REL_TOL, 1e-6),
            failures,
        );
        check_rel(
            ctx,
            &format!("tolerances.{id}.overshoot_v"),
            (la.overshoot_v, lb.overshoot_v),
            (DROOP_REL_TOL, 1e-6),
            failures,
        );
    }
}

fn compare_decoupling(
    ctx: &str,
    old: &DecouplingGolden,
    new: &DecouplingGolden,
    failures: &mut Vec<String>,
) {
    check_eq(
        ctx,
        "baseline.met",
        &old.baseline_met,
        &new.baseline_met,
        failures,
    );
    check_eq(
        ctx,
        "baseline.count",
        &old.baseline_count,
        &new.baseline_count,
        failures,
    );
    check_opt_abs(
        ctx,
        "baseline.worst_margin_db",
        (old.baseline_worst_margin_db, new.baseline_worst_margin_db),
        SEARCH_DB_ABS_TOL,
        failures,
    );
    check_abs(
        ctx,
        "baseline.violation_db_decades",
        (
            old.baseline_violation_db_decades,
            new.baseline_violation_db_decades,
        ),
        SEARCH_DB_ABS_TOL,
        failures,
    );
    check_eq(ctx, "opt.met", &old.opt_met, &new.opt_met, failures);
    check_eq(ctx, "opt.count", &old.opt_count, &new.opt_count, failures);
    check_eq(
        ctx,
        "opt.changes",
        &old.opt_changes,
        &new.opt_changes,
        failures,
    );
    check_opt_abs(
        ctx,
        "opt.worst_margin_db",
        (old.opt_worst_margin_db, new.opt_worst_margin_db),
        SEARCH_DB_ABS_TOL,
        failures,
    );
    check_abs(
        ctx,
        "opt.violation_db_decades",
        (old.opt_violation_db_decades, new.opt_violation_db_decades),
        SEARCH_DB_ABS_TOL,
        failures,
    );
}

fn compare_thermal(
    ctx: &str,
    old: &ThermalGolden,
    new: &ThermalGolden,
    failures: &mut Vec<String>,
) {
    for (q, pair, tol) in [
        (
            "ambient_c",
            (old.ambient_c, new.ambient_c),
            (THERMAL_REL_TOL, 0.05),
        ),
        (
            "max_temperature_c",
            (old.max_temperature_c, new.max_temperature_c),
            (THERMAL_REL_TOL, 0.05),
        ),
        (
            "sources_w",
            (old.sources_w, new.sources_w),
            (POWER_REL_TOL, 1e-9),
        ),
        (
            "losses_w",
            (old.losses_w, new.losses_w),
            (POWER_REL_TOL, 1e-9),
        ),
        (
            "convection_w",
            (old.convection_w, new.convection_w),
            (THERMAL_REL_TOL, 1e-6),
        ),
        (
            "radiation_w",
            (old.radiation_w, new.radiation_w),
            (THERMAL_REL_TOL, 1e-6),
        ),
    ] {
        check_rel(ctx, q, pair, tol, failures);
    }
    check_eq(
        ctx,
        "coupling.converged",
        &old.coupling_converged,
        &new.coupling_converged,
        failures,
    );
    check_opt_rel(
        ctx,
        "coupling.copper_loss_w",
        (old.coupling_copper_loss_w, new.coupling_copper_loss_w),
        (POWER_REL_TOL, 1e-9),
        failures,
    );
    for (part, a) in &old.components {
        let Some(b) = new.components.get(part) else {
            failures.push(format!("{ctx} / components.{part}: missing"));
            continue;
        };
        check_opt_rel(
            ctx,
            &format!("components.{part}.power_w"),
            (a.power_w, b.power_w),
            (POWER_REL_TOL, 1e-9),
            failures,
        );
        for (q, pair) in [
            ("board_c", (a.board_c, b.board_c)),
            ("case_c", (a.case_c, b.case_c)),
            ("junction_c", (a.junction_c, b.junction_c)),
        ] {
            check_opt_rel(
                ctx,
                &format!("components.{part}.{q}"),
                pair,
                (THERMAL_REL_TOL, 0.05),
                failures,
            );
        }
    }
}

pub fn compare_job(board: &str, job_id: &str, old: &JobGolden, new: &JobGolden) -> Vec<String> {
    let ctx = format!("{board} / {job_id}");
    let mut failures = Vec::new();
    match (old, new) {
        (JobGolden::DcDrop(a), JobGolden::DcDrop(b)) => compare_dc(&ctx, a, b, &mut failures),
        (JobGolden::PiAc(a), JobGolden::PiAc(b)) => compare_pi_ac(&ctx, a, b, &mut failures),
        (JobGolden::NoiseMap(a), JobGolden::NoiseMap(b)) => {
            compare_noise_map(&ctx, a, b, &mut failures);
        }
        (JobGolden::Droop(a), JobGolden::Droop(b)) => compare_droop(&ctx, a, b, &mut failures),
        (JobGolden::Decoupling(a), JobGolden::Decoupling(b)) => {
            compare_decoupling(&ctx, a, b, &mut failures);
        }
        (JobGolden::Thermal(a), JobGolden::Thermal(b)) => {
            compare_thermal(&ctx, a, b, &mut failures);
        }
        (a, b) => failures.push(format!("{ctx}: kind mismatch old={a:?} new={b:?}")),
    }
    failures
}
