//! Findings: annotations on a result, each with
//! the objects it is about, its evidence (the curve and the frequency) and,
//! where the stored solve predicts one exactly, a fix with its margin.

use crate::impedance::evaluate::{Evaluation, mags};
use crate::impedance::modes::{Coupling, Mode};
use crate::impedance::peaks::peaks;
use crate::impedance::target::{Target, margin_db, worst};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Fail,
    Warn,
    Info,
}

/// An anti-resonance this far under its target (dB, a factor of two) is only
/// information, as is one where the load has no target.
const CLOSE_DB: f64 = 6.0;

/// A change the stored solve predicts, and the margin it gives.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Fix {
    pub kind: &'static str,
    pub site: String,
    pub predicted_margin_db: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub check: &'static str,
    pub kind: &'static str,
    pub severity: Severity,
    pub load: Option<String>,
    pub at_hz: Option<f64>,
    pub band_hz: Option<[f64; 2]>,
    pub value_ohm: Option<f64>,
    pub limit_ohm: Option<f64>,
    pub margin_db: Option<f64>,
    pub objects: Vec<String>,
    pub fixes: Vec<Fix>,
}

impl Finding {
    /// A finding with nothing but what it is.
    #[must_use]
    pub fn new(check: &'static str, kind: &'static str, severity: Severity) -> Self {
        Self {
            check,
            kind,
            severity,
            load: None,
            at_hz: None,
            band_hz: None,
            value_ohm: None,
            limit_ohm: None,
            margin_db: None,
            objects: Vec::new(),
            fixes: Vec::new(),
        }
    }
}

/// A load: its name, its observed index and its target.
#[derive(Clone, Debug)]
pub struct Load {
    pub name: String,
    pub port: usize,
    pub target: Target,
}

/// What the impedance check judges.
pub struct Check<'a> {
    pub loads: &'a [Load],
    /// Site names in the evaluation's site order.
    pub sites: &'a [String],
    /// The regulator's site, when it is one.
    pub vrm_site: Option<usize>,
    pub loaded: &'a Evaluation,
    /// The judged band, cut at `validity_hz`.
    pub band: [f64; 2],
    pub validity_hz: f64,
    /// Below this the regulator holds the rail and its model is missing: a
    /// target missed only there is a warning.
    pub unheld_hz: f64,
    /// Sites with no part model (evaluated open).
    pub unmodelled: &'a [String],
    /// Least prominence of a reported peak (dB).
    pub peak_db: f64,
    /// A part is redundant when removing it costs less than this (dB).
    pub redundant_db: f64,
}

/// Over-target bands: runs of points under zero margin, each a finding at
/// its worst point. One that ends below `unheld_hz` says that the regulator's
/// model is missing, not that the board is wrong.
fn over_target(l: &Load, curve: &[(f64, f64)], band: [f64; 2], unheld_hz: f64) -> Vec<Finding> {
    let mut out = Vec::new();
    let mut run: Vec<(f64, f64, f64)> = Vec::new(); // (f, |Z|, limit)
    let mut flush = |run: &mut Vec<(f64, f64, f64)>| {
        if let Some(w) = run
            .iter()
            .min_by(|a, b| margin_db(a.2, a.1).total_cmp(&margin_db(b.2, b.1)))
        {
            let top = run[run.len() - 1].0;
            let severity = if top < unheld_hz {
                Severity::Warn
            } else {
                Severity::Fail
            };
            let mut f = Finding::new("impedance", "over_target", severity);
            f.load = Some(l.name.clone());
            f.at_hz = Some(w.0);
            f.band_hz = Some([run[0].0, top]);
            f.value_ohm = Some(w.1);
            f.limit_ohm = Some(w.2);
            f.margin_db = Some(margin_db(w.2, w.1));
            f.objects = vec![l.name.clone()];
            out.push(f);
        }
        run.clear();
    };
    for &(f, z) in curve.iter().filter(|(f, _)| *f >= band[0] && *f <= band[1]) {
        match l.target.at(f) {
            Some(lim) if z > lim => run.push((f, z, lim)),
            _ => flush(&mut run),
        }
    }
    flush(&mut run);
    out
}

/// Anti-resonance peaks at a load, each tagged by the two parts carrying
/// the most current there (or the regulator).
fn anti_resonances(c: &Check<'_>, l: &Load, curve: &[(f64, f64)]) -> Vec<Finding> {
    peaks(curve, c.peak_db)
        .into_iter()
        .filter(|p| p.f_hz >= c.band[0] && p.f_hz <= c.band[1])
        .map(|p| {
            let mut share: Vec<(usize, f64)> = c
                .loaded
                .shares(p.index, l.port)
                .into_iter()
                .enumerate()
                .collect();
            share.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<usize> = share
                .iter()
                .take(2)
                .filter(|s| s.1 > 0.0)
                .map(|s| s.0)
                .collect();
            let vrm = c.vrm_site.is_some_and(|v| top.contains(&v));
            let limit_ohm = l.target.at(p.f_hz);
            let margin = limit_ohm.map(|lim| margin_db(lim, p.z_ohm));
            let mut f = Finding::new(
                "impedance",
                if vrm { "vrm_peak" } else { "anti_resonance" },
                if margin.is_some_and(|m| m < CLOSE_DB) {
                    Severity::Warn
                } else {
                    Severity::Info
                },
            );
            f.load = Some(l.name.clone());
            f.at_hz = Some(p.f_hz);
            f.value_ohm = Some(p.z_ohm);
            f.limit_ohm = limit_ohm;
            f.margin_db = margin;
            f.objects = top.iter().map(|&j| c.sites[j].clone()).collect();
            f
        })
        .collect()
}

/// Parts whose removal keeps the load's margin and costs under
/// `redundant_db`.
fn redundant(c: &Check<'_>, l: &Load, base: f64) -> Vec<Finding> {
    c.loaded
        .if_removed(l.port, &l.target, c.band)
        .into_iter()
        .enumerate()
        .filter_map(|(j, w)| {
            let (m, at) = w?;
            (m >= 0.0 && base - m < c.redundant_db && Some(j) != c.vrm_site).then(|| {
                let mut f = Finding::new("impedance", "redundant_part", Severity::Info);
                f.load = Some(l.name.clone());
                f.at_hz = Some(at);
                f.margin_db = Some(m);
                f.objects = vec![c.sites[j].clone()];
                f.fixes = vec![Fix {
                    kind: "remove_part",
                    site: c.sites[j].clone(),
                    predicted_margin_db: Some(m),
                }];
                f
            })
        })
        .collect()
}

/// The impedance check's findings, by load then kind.
#[must_use]
pub fn impedance(c: &Check<'_>) -> Vec<Finding> {
    let band = [c.band[0], c.band[1].min(c.validity_hz)];
    let mut out = Vec::new();
    for l in c.loads {
        let curve = mags(&c.loaded.curve(l.port, l.port));
        out.extend(over_target(l, &curve, band, c.unheld_hz));
        out.extend(anti_resonances(c, l, &curve));
        if let Some((base, _)) = worst(&l.target, &curve, band) {
            out.extend(redundant(c, l, base));
        }
    }
    if c.band[1] > c.validity_hz {
        let mut f = Finding::new("impedance", "above_validity", Severity::Info);
        f.band_hz = Some([c.validity_hz, c.band[1]]);
        out.push(f);
    }
    for s in c.unmodelled {
        let mut f = Finding::new("impedance", "unmodelled_part", Severity::Warn);
        f.objects = vec![s.clone()];
        out.push(f);
    }
    out
}

/// A load whose lowest-frequency bare impedance exceeds its rail's median by
/// more than this factor (and sits above [`ISOLATED_FLOOR_OHM`]) is likely
/// disconnected from the rail's copper.
const ISOLATED_RATIO: f64 = 10.0;
const ISOLATED_FLOOR_OHM: f64 = 10.0;

/// Flags any load whose lowest-frequency bare impedance sits far above its
/// same-rail peers, pointing to an island or broken connection on the rail.
#[must_use]
pub fn isolated_ports(bare: &Evaluation, loads: &[(&str, usize, &str)]) -> Vec<Finding> {
    let Some(&f0) = bare.freqs.first() else {
        return Vec::new();
    };
    let mut by_rail: std::collections::BTreeMap<&str, Vec<(&str, f64)>> =
        std::collections::BTreeMap::new();
    for &(name, port, rail) in loads {
        let Some(&(_, z)) = bare.curve(port, port).first() else {
            continue;
        };
        let mag = z.norm();
        if mag.is_finite() {
            by_rail.entry(rail).or_default().push((name, mag));
        }
    }
    let mut out = Vec::new();
    for entries in by_rail.into_values() {
        if entries.len() < 2 {
            continue;
        }
        let mut mags: Vec<f64> = entries.iter().map(|(_, z)| *z).collect();
        mags.sort_by(f64::total_cmp);
        let med = mags[(mags.len() - 1) / 2];
        let limit = (med * ISOLATED_RATIO).max(ISOLATED_FLOOR_OHM);
        for (name, z) in entries {
            if z > limit {
                let mut f = Finding::new("impedance", "isolated_port", Severity::Warn);
                f.load = Some(name.to_owned());
                f.at_hz = Some(f0);
                f.value_ohm = Some(z);
                f.limit_ohm = Some(med);
                f.objects = vec![name.to_owned()];
                out.push(f);
            }
        }
    }
    out
}

/// Plane noise findings: a load on a mode's antinode, and the strongest
/// couplings (`names` the observed ports' names).
#[must_use]
pub fn plane_noise(
    modes: &[Mode],
    couplings: &[Coupling],
    names: &[String],
    loads: &[usize],
) -> Vec<Finding> {
    let mut out = Vec::new();
    for m in modes {
        for a in m.antinodes().into_iter().filter(|a| loads.contains(a)) {
            let mut f = Finding::new("plane_noise", "mode_at_load", Severity::Info);
            f.load = Some(names[a].clone());
            f.at_hz = Some(m.f_hz);
            f.value_ohm = Some(m.z_ohm);
            f.objects = vec![names[a].clone()];
            out.push(f);
        }
    }
    for c in couplings.iter().take(3) {
        let mut f = Finding::new("plane_noise", "coupling", Severity::Info);
        f.at_hz = Some(c.f_hz);
        f.value_ohm = Some(c.z_ohm);
        f.objects = vec![names[c.a].clone(), names[c.b].clone()];
        out.push(f);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impedance::Complex64;
    use crate::impedance::evaluate::evaluate;
    use crate::impedance::extraction::Extraction;

    #[test]
    fn isolated_ports_flags_capacitively_cut_off_load_against_rail_peers() {
        let zero = Complex64::new(0.0, 0.0);
        let peer = Complex64::new(200.0, -3.3e4);
        let cut = Complex64::new(2.0e6, -3.3e8);
        let x = Extraction {
            names: vec!["U1".into(), "U2".into(), "U6".into()],
            freqs: vec![1e3],
            z: vec![vec![peer, zero, zero, zero, peer, zero, zero, zero, cut]],
        };
        let bare = evaluate(&x, &[0, 1, 2], &[]).expect("bare evaluation");
        let found = isolated_ports(
            &bare,
            &[("U1", 0, "3V3"), ("U2", 1, "3V3"), ("U6", 2, "3V3")],
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, "isolated_port");
        assert_eq!(found[0].load.as_deref(), Some("U6"));
        assert_eq!(found[0].severity, Severity::Warn);
    }
}
