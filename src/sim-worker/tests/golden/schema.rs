//! Frozen golden record schema and extraction from `sim-worker` results.

use serde::{Deserialize, Serialize};
use sim_contracts::{
    AnalysisRealization, AnalysisSummary, DcDropSummary, DecouplingSummary, PdnTransientSummary,
    PiAcSummary, ResultField, SeriesValues, SimResult, ThermalSummary,
};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BoardGolden {
    pub jobs: BTreeMap<String, JobGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", content = "values", rename_all = "kebab-case")]
pub enum JobGolden {
    DcDrop(DcGolden),
    PiAc(PiAcGolden),
    NoiseMap(NoiseMapGolden),
    Droop(DroopGolden),
    Decoupling(DecouplingGolden),
    Thermal(ThermalGolden),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DcGolden {
    pub copper_loss_w: Option<f64>,
    pub max_current_density_a_per_m2: Option<f64>,
    pub loads: BTreeMap<String, DcLoadGolden>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub converters: BTreeMap<String, DcConvGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DcLoadGolden {
    pub min_voltage_v: f64,
    pub max_drop_v: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DcConvGolden {
    pub input_voltage_v: f64,
    pub output_voltage_v: f64,
    pub loss_w: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiAcGolden {
    pub unknowns: Option<u32>,
    pub loads: BTreeMap<String, PiLoadGolden>,
    pub curves: BTreeMap<String, CurveGolden>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<PiTolGolden>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<NetworkGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiLoadGolden {
    pub verdict: String,
    pub worst_margin_db: Option<f64>,
    pub worst_f_hz: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CurveGolden {
    pub freqs: Vec<f64>,
    pub z: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiTolGolden {
    pub unvaried_parts: Vec<String>,
    pub loads: BTreeMap<String, PiTolLoadGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiTolLoadGolden {
    pub verdict: String,
    pub nominal_margin_db: Option<f64>,
    pub worst_margin_db: Option<f64>,
    pub worst_f_hz: Option<f64>,
    pub worst_z_ohm: f64,
    pub corner: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NetworkGolden {
    pub board: String,
    pub parameter: String,
    pub reference_ohm: f64,
    pub points: u32,
    pub ports: Vec<String>,
    pub largest_gain: f64,
    pub largest_gain_hz: f64,
    pub asymmetry: f64,
    pub samples: Vec<TouchstoneSample>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TouchstoneSample {
    pub f_hz: f64,
    pub matrix: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NoiseMapGolden {
    pub maps: Vec<NoisePointGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NoisePointGolden {
    pub f_hz: f64,
    pub max_v_abs: f64,
    pub max_v_bound_abs: f64,
    pub ports: BTreeMap<String, NoisePortGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NoisePortGolden {
    pub v_re: f64,
    pub v_im: f64,
    pub v_bound_abs: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DroopGolden {
    pub fit_passive: bool,
    pub fit_rms_relative_error: f64,
    pub loads: BTreeMap<String, DroopLoadGolden>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capacitors_rms_a: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<DroopTolGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DroopLoadGolden {
    pub verdict: String,
    pub start_v: f64,
    pub step_droop_v: Option<f64>,
    pub step_overshoot_v: Option<f64>,
    pub release_droop_v: Option<f64>,
    pub release_overshoot_v: Option<f64>,
    pub worst_droop_v: Option<f64>,
    pub worst_overshoot_v: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DroopTolGolden {
    pub unvaried_parts: Vec<String>,
    pub loads: BTreeMap<String, DroopTolLoadGolden>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DroopTolLoadGolden {
    pub verdict: String,
    pub droop_v: f64,
    pub overshoot_v: f64,
    pub corner: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecouplingGolden {
    pub baseline_met: bool,
    pub baseline_count: u32,
    pub baseline_worst_margin_db: Option<f64>,
    pub baseline_violation_db_decades: f64,
    pub opt_met: bool,
    pub opt_count: u32,
    pub opt_worst_margin_db: Option<f64>,
    pub opt_violation_db_decades: f64,
    pub opt_changes: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ThermalGolden {
    pub ambient_c: f64,
    pub max_temperature_c: f64,
    pub sources_w: f64,
    pub losses_w: f64,
    pub convection_w: f64,
    pub radiation_w: f64,
    pub components: BTreeMap<String, ThermalPartGolden>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling_converged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling_copper_loss_w: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ThermalPartGolden {
    pub power_w: Option<f64>,
    pub board_c: Option<f64>,
    pub case_c: Option<f64>,
    pub junction_c: Option<f64>,
}

pub fn extract_job(res: &SimResult, ws: &Path) -> Result<JobGolden, String> {
    match res.summary.as_ref() {
        Some(AnalysisSummary::DcDrop(s)) => Ok(JobGolden::DcDrop(extract_dc(s))),
        Some(AnalysisSummary::PiAc(s)) => extract_pi_ac(s, res, ws),
        Some(AnalysisSummary::PdnTransient(s)) => Ok(JobGolden::Droop(extract_droop(s))),
        Some(AnalysisSummary::Decoupling(s)) => Ok(JobGolden::Decoupling(extract_decoupling(s)?)),
        Some(AnalysisSummary::Thermal(s)) => Ok(JobGolden::Thermal(extract_thermal(s))),
        other => Err(format!("unsupported summary: {other:?}")),
    }
}

fn extract_dc(s: &DcDropSummary) -> DcGolden {
    let loads = s
        .loads
        .iter()
        .map(|l| {
            (
                l.load.clone(),
                DcLoadGolden {
                    min_voltage_v: l.min_voltage_v,
                    max_drop_v: l.max_drop_v,
                },
            )
        })
        .collect();
    let converters = s
        .converters
        .iter()
        .flatten()
        .map(|c| {
            (
                c.converter.clone(),
                DcConvGolden {
                    input_voltage_v: c.input_voltage_v,
                    output_voltage_v: c.output_voltage_v,
                    loss_w: c.loss_w,
                },
            )
        })
        .collect();
    DcGolden {
        copper_loss_w: s.copper_loss_w,
        max_current_density_a_per_m2: s.max_current_density_a_per_m2,
        loads,
        converters,
    }
}

fn sample_on_grid(
    freqs: &[f64],
    re: &[f64],
    im: &[f64],
    (f0, f1, pts): (f64, f64, u32),
) -> Option<CurveGolden> {
    let n = freqs.len().min(re.len()).min(im.len());
    if pts < 2 || n == 0 {
        return None;
    }
    let stride = (pts / 20).max(1) as usize;
    let mut ks: Vec<u32> = (0..pts).step_by(stride).collect();
    if ks.last().copied() != Some(pts - 1) {
        ks.push(pts - 1);
    }
    let mut out_f = Vec::with_capacity(ks.len());
    let mut out_z = Vec::with_capacity(ks.len());
    for k in ks {
        let f_want = f0 * (f1 / f0).powf(f64::from(k) / f64::from(pts - 1));
        let pos = freqs[..n].partition_point(|&f| f < f_want);
        let hit = [pos.saturating_sub(1), pos]
            .into_iter()
            .find(|&i| i < n && (freqs[i] - f_want).abs() <= f_want * 1e-9);
        if let Some(i) = hit {
            out_f.push(freqs[i]);
            out_z.push([re[i], im[i]]);
        }
    }
    (!out_f.is_empty()).then_some(CurveGolden {
        freqs: out_f,
        z: out_z,
    })
}

fn sample_curve(
    freqs: &[f64],
    re: &[f64],
    im: &[f64],
    grid: Option<(f64, f64, u32)>,
) -> CurveGolden {
    if let Some(g) = grid
        && let Some(c) = sample_on_grid(freqs, re, im, g)
    {
        return c;
    }
    let n = freqs.len().min(re.len()).min(im.len());
    let stride = (n / 20).max(1);
    let mut idxs: Vec<usize> = (0..n).step_by(stride).collect();
    if n > 0 && idxs.last().copied() != Some(n - 1) {
        idxs.push(n - 1);
    }
    CurveGolden {
        freqs: idxs.iter().map(|&i| freqs[i]).collect(),
        z: idxs.iter().map(|&i| [re[i], im[i]]).collect(),
    }
}

fn pi_ac_grid(res: &SimResult) -> Option<(f64, f64, u32)> {
    let Some(AnalysisRealization::PiAc(r)) = &res.realization else {
        return None;
    };
    Some((
        r.settings.f_min_hz?,
        r.settings.f_max_hz?,
        r.settings.points?,
    ))
}

fn extract_curves(res: &SimResult) -> BTreeMap<String, CurveGolden> {
    let grid = pi_ac_grid(res);
    let mut out = BTreeMap::new();
    for field in res.fields.as_deref().into_iter().flatten() {
        let ResultField::Series(s) = field else {
            continue;
        };
        if !s.id.starts_with("z-") || s.id.ends_with("-bare") || s.id.ends_with("-nominal") {
            continue;
        }
        let Some(axis) = s.axes.first() else {
            continue;
        };
        let SeriesValues::Complex(vals) = &s.values else {
            continue;
        };
        out.insert(
            s.id.clone(),
            sample_curve(&axis.values, &vals.re, &vals.im, grid),
        );
    }
    out
}

fn parse_touchstone_samples(path: &Path, n_ports: usize) -> Result<Vec<TouchstoneSample>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut nums = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('#') {
            continue;
        }
        for tok in trimmed.split_whitespace() {
            let v = tok
                .parse::<f64>()
                .map_err(|e| format!("touchstone float '{tok}': {e}"))?;
            nums.push(v);
        }
    }
    let row_len = 1 + 2 * n_ports * n_ports;
    if row_len <= 1 || !nums.len().is_multiple_of(row_len) {
        return Err(format!(
            "touchstone value count {} not divisible by {row_len}",
            nums.len()
        ));
    }
    let n_pts = nums.len() / row_len;
    let pick: Vec<usize> = if n_pts <= 5 {
        (0..n_pts).collect()
    } else {
        vec![0, n_pts / 4, n_pts / 2, (3 * n_pts) / 4, n_pts - 1]
    };
    let mut out = Vec::with_capacity(pick.len());
    for idx in pick {
        let row = &nums[idx * row_len..(idx + 1) * row_len];
        let matrix = row[1..].as_chunks::<2>().0.to_vec();
        out.push(TouchstoneSample {
            f_hz: row[0],
            matrix,
        });
    }
    Ok(out)
}

fn extract_noise_map(field: &sim_contracts::PiField) -> NoiseMapGolden {
    let maps = field
        .maps
        .iter()
        .flatten()
        .map(|m| {
            let ports = m
                .ports
                .iter()
                .map(|p| {
                    (
                        p.port.clone(),
                        NoisePortGolden {
                            v_re: p.v_re,
                            v_im: p.v_im,
                            v_bound_abs: p.v_bound_abs.unwrap_or_else(|| p.v_re.hypot(p.v_im)),
                        },
                    )
                })
                .collect();
            NoisePointGolden {
                f_hz: m.f_hz,
                max_v_abs: m.max_v_abs,
                max_v_bound_abs: m.max_v_bound_abs,
                ports,
            }
        })
        .collect();
    NoiseMapGolden { maps }
}

fn extract_pi_tolerances(t: &sim_contracts::PiToleranceSummary) -> PiTolGolden {
    let mut unvaried = t.unvaried_parts.clone();
    unvaried.sort();
    let loads = t
        .loads
        .iter()
        .map(|l| {
            let mut corner: Vec<String> = l
                .corner
                .iter()
                .map(|c| format!("{}.{}={}", c.part, c.parameter, c.end))
                .collect();
            corner.sort();
            (
                l.load.clone(),
                PiTolLoadGolden {
                    verdict: l.verdict.clone(),
                    nominal_margin_db: l.nominal_margin_db,
                    worst_margin_db: l.worst_margin_db,
                    worst_f_hz: l.worst_f_hz,
                    worst_z_ohm: l.worst_z_ohm,
                    corner,
                },
            )
        })
        .collect();
    PiTolGolden {
        unvaried_parts: unvaried,
        loads,
    }
}

fn extract_pi_ac(s: &PiAcSummary, res: &SimResult, ws: &Path) -> Result<JobGolden, String> {
    if let Some(field) = &s.field {
        return Ok(JobGolden::NoiseMap(extract_noise_map(field)));
    }
    let loads = s
        .loads
        .iter()
        .map(|l| {
            (
                l.id.clone(),
                PiLoadGolden {
                    verdict: l.verdict.clone(),
                    worst_margin_db: l.worst_margin_db,
                    worst_f_hz: l.worst_f_hz,
                },
            )
        })
        .collect();
    let network = match &s.network {
        Some(n) => {
            let samples = parse_touchstone_samples(&ws.join(&n.path), n.ports.len())?;
            Some(NetworkGolden {
                board: n.board.clone(),
                parameter: n.parameter.clone(),
                reference_ohm: n.reference_ohm,
                points: n.points,
                ports: n.ports.iter().map(|p| p.name.clone()).collect(),
                largest_gain: n.largest_gain,
                largest_gain_hz: n.largest_gain_hz,
                asymmetry: n.asymmetry,
                samples,
            })
        }
        None => None,
    };
    Ok(JobGolden::PiAc(PiAcGolden {
        unknowns: s.extraction.unknowns,
        loads,
        curves: extract_curves(res),
        tolerances: s.tolerances.as_ref().map(extract_pi_tolerances),
        network,
    }))
}

fn extract_droop(s: &PdnTransientSummary) -> DroopGolden {
    let loads = s
        .loads
        .iter()
        .map(|l| {
            (
                l.id.clone(),
                DroopLoadGolden {
                    verdict: l.verdict.clone(),
                    start_v: l.start_v,
                    step_droop_v: l.step.as_ref().map(|x| x.droop_v),
                    step_overshoot_v: l.step.as_ref().map(|x| x.overshoot_v),
                    release_droop_v: l.release.as_ref().map(|x| x.droop_v),
                    release_overshoot_v: l.release.as_ref().map(|x| x.overshoot_v),
                    worst_droop_v: l.worst_case.as_ref().map(|x| x.droop_v),
                    worst_overshoot_v: l.worst_case.as_ref().map(|x| x.overshoot_v),
                },
            )
        })
        .collect();
    let capacitors_rms_a = s
        .capacitors
        .iter()
        .map(|c| (c.component.clone(), c.rms_current_a))
        .collect();
    let tolerances = s.tolerances.as_ref().map(|t| {
        let mut unvaried = t.unvaried_parts.clone();
        unvaried.sort();
        let tloads = t
            .loads
            .iter()
            .map(|l| {
                let mut corner: Vec<String> = l
                    .corner
                    .iter()
                    .map(|c| format!("{}.{}={}", c.part, c.parameter, c.end))
                    .collect();
                corner.sort();
                (
                    l.load.clone(),
                    DroopTolLoadGolden {
                        verdict: l.verdict.clone(),
                        droop_v: l.worst_case.droop_v,
                        overshoot_v: l.worst_case.overshoot_v,
                        corner,
                    },
                )
            })
            .collect();
        DroopTolGolden {
            unvaried_parts: unvaried,
            loads: tloads,
        }
    });
    DroopGolden {
        fit_passive: s.fit.passive,
        fit_rms_relative_error: s.fit.rms_relative_error,
        loads,
        capacitors_rms_a,
        tolerances,
    }
}

fn extract_decoupling(s: &DecouplingSummary) -> Result<DecouplingGolden, String> {
    let opt = s
        .optimisation
        .as_ref()
        .ok_or("decoupling: missing optimisation summary")?;
    let mut opt_changes: Vec<String> = opt
        .changes
        .iter()
        .map(|c| format!("{}->{}", c.site, c.part.as_deref().unwrap_or("remove")))
        .collect();
    opt_changes.sort();
    Ok(DecouplingGolden {
        baseline_met: s.score.met,
        baseline_count: s.score.count,
        baseline_worst_margin_db: s.score.worst_margin_db,
        baseline_violation_db_decades: s.score.violation_db_decades,
        opt_met: opt.met,
        opt_count: opt.score.count,
        opt_worst_margin_db: opt.score.worst_margin_db,
        opt_violation_db_decades: opt.score.violation_db_decades,
        opt_changes,
    })
}

fn extract_thermal(s: &ThermalSummary) -> ThermalGolden {
    let components = s
        .components
        .iter()
        .map(|c| {
            (
                c.component.clone(),
                ThermalPartGolden {
                    power_w: c.power_w,
                    board_c: c.board_c,
                    case_c: c.case_c,
                    junction_c: c.junction_c,
                },
            )
        })
        .collect();
    ThermalGolden {
        ambient_c: s.ambient_c,
        max_temperature_c: s.max_temperature_c,
        sources_w: s.energy_balance.sources_w,
        losses_w: s.energy_balance.losses_w,
        convection_w: s.energy_balance.convection_w,
        radiation_w: s.energy_balance.radiation_w,
        components,
        coupling_converged: s.coupling.as_ref().map(|c| c.converged),
        coupling_copper_loss_w: s.coupling.as_ref().and_then(|c| c.dc.copper_loss_w),
    }
}
