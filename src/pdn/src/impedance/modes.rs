//! Plane noise: cavity modes from the bare board's
//! curves, where the loads sit on them, and transfer impedance between
//! observed ports.

use crate::impedance::evaluate::{Evaluation, mags};
use crate::impedance::peaks::peaks;

/// Peaks at two ports within this fraction of each other are one mode.
pub const MERGE: f64 = 0.02;
/// A load is on a mode's antinode within this many dB of the loudest load.
pub const ANTINODE_DB: f64 = 3.0;

/// A cavity mode: its frequency, quality factor (from the −3 dB width at
/// the port where it is strongest), the port and `|Z|` there, and each
/// observed port's `|Z|` at the mode (dB below the strongest).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Mode {
    pub f_hz: f64,
    pub q: Option<f64>,
    pub port: usize,
    pub z_ohm: f64,
    pub below_db: Vec<f64>,
}

impl Mode {
    /// Observed ports on the mode's antinode.
    #[must_use]
    pub fn antinodes(&self) -> Vec<usize> {
        (0..self.below_db.len())
            .filter(|&k| self.below_db[k] <= ANTINODE_DB)
            .collect()
    }
}

/// `Q = f0 / Δf` of the peak at `i`, `Δf` between the −3 dB crossings
/// (log-interpolated); `None` when a side never falls 3 dB.
fn q_of(curve: &[(f64, f64)], i: usize) -> Option<f64> {
    let half = curve[i].1 / 2f64.sqrt();
    let cross = |a: usize, b: usize| {
        let (fa, za) = curve[a];
        let (fb, zb) = curve[b];
        let t = (half.ln() - za.ln()) / (zb.ln() - za.ln());
        (fa.ln() + t * (fb.ln() - fa.ln())).exp()
    };
    let lo = (0..i)
        .rev()
        .find(|&j| curve[j].1 <= half)
        .map(|j| cross(j, j + 1))?;
    let hi = (i + 1..curve.len())
        .find(|&j| curve[j].1 <= half)
        .map(|j| cross(j - 1, j))?;
    Some(curve[i].0 / (hi - lo))
}

/// The modes of a bare-board evaluation: peaks of every observed port's
/// self impedance with `prominence_db`, merged across ports.
#[must_use]
pub fn modes(bare: &Evaluation, prominence_db: f64) -> Vec<Mode> {
    let k = bare.observed.len();
    let curves: Vec<Vec<(f64, f64)>> = (0..k).map(|a| mags(&bare.curve(a, a))).collect();
    let mut found: Vec<(usize, usize, f64)> = Vec::new(); // (port, index, |Z|)
    for (a, c) in curves.iter().enumerate() {
        for p in peaks(c, prominence_db) {
            found.push((a, p.index, p.z_ohm));
        }
    }
    found.sort_by(|x, y| y.2.total_cmp(&x.2));
    let mut out: Vec<Mode> = Vec::new();
    for (a, i, z) in found {
        let f = bare.freqs[i];
        if out.iter().any(|m| (f / m.f_hz - 1.0).abs() <= MERGE) {
            continue;
        }
        let at: Vec<f64> = curves.iter().map(|c| c[i].1).collect();
        let top = at.iter().copied().fold(0.0, f64::max);
        out.push(Mode {
            f_hz: f,
            q: q_of(&curves[a], i),
            port: a,
            z_ohm: z,
            below_db: at.iter().map(|&v| 20.0 * (top / v).log10()).collect(),
        });
    }
    out.sort_by(|x, y| x.f_hz.total_cmp(&y.f_hz));
    out
}

/// A pair of observed ports and the largest `|Z_ab|` in a band.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Coupling {
    pub a: usize,
    pub b: usize,
    pub z_ohm: f64,
    pub f_hz: f64,
}

/// Every pair's largest transfer impedance in `band`, largest first.
#[must_use]
pub fn couplings(e: &Evaluation, band: [f64; 2]) -> Vec<Coupling> {
    let k = e.observed.len();
    let mut out = Vec::new();
    for a in 0..k {
        for b in a + 1..k {
            let best = mags(&e.curve(a, b))
                .into_iter()
                .filter(|(f, _)| *f >= band[0] && *f <= band[1])
                .max_by(|x, y| x.1.total_cmp(&y.1));
            if let Some((f, z)) = best {
                out.push(Coupling {
                    a,
                    b,
                    z_ohm: z,
                    f_hz: f,
                });
            }
        }
    }
    out.sort_by(|x, y| y.z_ohm.total_cmp(&x.z_ohm));
    out
}

/// Why a default plane-noise map frequency was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldFreqSource {
    ImpedancePeak,
    CavityMode,
    MaxImpedance,
}

impl FieldFreqSource {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ImpedancePeak => "impedance_peak",
            Self::CavityMode => "cavity_mode",
            Self::MaxImpedance => "max_impedance",
        }
    }
}

/// Chooses up to `limit` default frequencies for plane-noise maps from the
/// loaded impedance peaks of `driven_ports` and the bare-board cavity modes,
/// within `band`, deduplicating within [`MERGE`] (2 %).
#[must_use]
pub fn default_field_frequencies(
    loaded: &Evaluation,
    bare_modes: &[Mode],
    driven_ports: &[usize],
    (band, prominence_db, limit): ([f64; 2], f64, usize),
) -> Vec<(f64, FieldFreqSource)> {
    let limit = limit.max(1);
    let ports: Vec<usize> = if driven_ports.is_empty() {
        (0..loaded.observed.len()).collect()
    } else {
        driven_ports.to_vec()
    };
    let peak_cands = peak_candidates(loaded, &ports, band, prominence_db);
    let mode_cands = mode_candidates(bare_modes, band);
    let mut chosen = merge_field_candidates(&peak_cands, &mode_cands, limit);
    if chosen.is_empty()
        && let Some((f, _)) = max_in_band(loaded, &ports, band)
    {
        chosen.push((f, FieldFreqSource::MaxImpedance));
    }
    chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
    chosen
}

fn peak_candidates(
    loaded: &Evaluation,
    ports: &[usize],
    band: [f64; 2],
    prominence_db: f64,
) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = ports
        .iter()
        .flat_map(|&p| peaks(&mags(&loaded.curve(p, p)), prominence_db))
        .filter(|pk| pk.f_hz >= band[0] && pk.f_hz <= band[1])
        .map(|pk| (pk.f_hz, pk.z_ohm))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn mode_candidates(bare_modes: &[Mode], band: [f64; 2]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = bare_modes
        .iter()
        .filter(|m| m.f_hz >= band[0] && m.f_hz <= band[1])
        .map(|m| (m.f_hz, m.z_ohm))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn merge_field_candidates(
    peak_cands: &[(f64, f64)],
    mode_cands: &[(f64, f64)],
    limit: usize,
) -> Vec<(f64, FieldFreqSource)> {
    const MERGE: f64 = 0.02;
    let mut chosen: Vec<(f64, FieldFreqSource)> = Vec::new();
    let mut add = |cands: &[(f64, f64)], src: FieldFreqSource, cap: usize| {
        for &(f, _) in cands {
            if chosen.len() >= cap {
                break;
            }
            if !chosen.iter().any(|&(g, _)| (f / g - 1.0).abs() <= MERGE) {
                chosen.push((f, src));
            }
        }
    };
    let peak_quota = (limit * 3).div_ceil(5).min(limit);
    add(peak_cands, FieldFreqSource::ImpedancePeak, peak_quota);
    add(mode_cands, FieldFreqSource::CavityMode, limit);
    add(peak_cands, FieldFreqSource::ImpedancePeak, limit);
    chosen
}

fn max_in_band(loaded: &Evaluation, ports: &[usize], band: [f64; 2]) -> Option<(f64, f64)> {
    ports
        .iter()
        .flat_map(|&p| mags(&loaded.curve(p, p)))
        .filter(|(f, _)| *f >= band[0] && *f <= band[1])
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impedance::evaluate::evaluate;
    use crate::impedance::extraction::Extraction;
    use sim_numerics::Complex64;

    /// Two ports on a parallel RLC tank (a mode at `f0`), the second seeing
    /// half its voltage.
    fn tank(freqs: &[f64], f0: f64, q: f64) -> Extraction {
        let (l, r) = (1e-9, 1.0);
        let c = 1.0 / ((std::f64::consts::TAU * f0).powi(2) * l);
        let rq = q * (l / c).sqrt();
        let z = freqs
            .iter()
            .map(|&f| {
                let w = std::f64::consts::TAU * f;
                let y = Complex64::new(1.0 / rq, w * c) + 1.0 / Complex64::new(r * 1e-3, w * l);
                let zt = 1.0 / y;
                vec![zt, zt * 0.5, zt * 0.5, zt * 0.25]
            })
            .collect();
        Extraction {
            names: vec!["U1".into(), "U2".into()],
            freqs: freqs.to_vec(),
            z,
        }
    }

    #[test]
    fn a_tank_gives_one_mode_with_its_q_and_antinode() {
        let freqs: Vec<f64> = (0..401)
            .map(|k| 1e7 * 10f64.powf(k as f64 / 200.0))
            .collect();
        let bare = evaluate(&tank(&freqs, 1e8, 20.0), &[0, 1], &[]).unwrap();
        let m = modes(&bare, 3.0);
        assert_eq!(m.len(), 1, "{m:?}");
        assert!((m[0].f_hz / 1e8 - 1.0).abs() < 0.02);
        let q = m[0].q.unwrap();
        assert!((q / 20.0 - 1.0).abs() < 0.1, "{q}");
        assert_eq!(m[0].antinodes(), vec![0]);
        let c = couplings(&bare, [1e7, 1e9]);
        assert_eq!((c[0].a, c[0].b), (0, 1));
        assert!((c[0].f_hz / 1e8 - 1.0).abs() < 0.02);
        // Default field frequencies merge overlapping peak & mode at 100 MHz
        let picked = default_field_frequencies(&bare, &m, &[0], ([1e7, 1e9], 3.0, 5));
        assert_eq!(picked.len(), 1);
        assert!((picked[0].0 / 1e8 - 1.0).abs() < 0.02);
        assert_eq!(picked[0].1, FieldFreqSource::ImpedancePeak);
    }

    #[test]
    fn default_field_frequencies_combines_peaks_and_modes_and_handles_flat_curves() {
        let freqs: Vec<f64> = (0..401)
            .map(|k| 1e6 * 10f64.powf(k as f64 / 200.0))
            .collect();
        // Loaded curve peaks at 10 MHz; bare mode sits at 40 MHz
        let loaded = evaluate(&tank(&freqs, 1e7, 15.0), &[0, 1], &[]).unwrap();
        let bare = evaluate(&tank(&freqs, 4e7, 20.0), &[0, 1], &[]).unwrap();
        let bm = modes(&bare, 3.0);
        let picked = default_field_frequencies(&loaded, &bm, &[0], ([1e6, 1e8], 3.0, 5));
        assert_eq!(picked.len(), 2, "{picked:?}");
        assert!(picked[0].0 < picked[1].0);
        assert_eq!(picked[0].1, FieldFreqSource::ImpedancePeak);
        assert_eq!(picked[1].1, FieldFreqSource::CavityMode);
        // Monotone curve with no interior peaks or modes falls back to MaxImpedance
        let flat = Extraction {
            names: vec!["U1".into()],
            freqs: vec![1e6, 1e7, 1e8],
            z: vec![
                vec![Complex64::new(0.01, 0.0)],
                vec![Complex64::new(0.02, 0.0)],
                vec![Complex64::new(0.05, 0.0)],
            ],
        };
        let flat_e = evaluate(&flat, &[0], &[]).unwrap();
        let fb = default_field_frequencies(&flat_e, &[], &[0], ([1e6, 1e8], 3.0, 5));
        assert_eq!(fb, vec![(1e8, FieldFreqSource::MaxImpedance)]);
    }
}
