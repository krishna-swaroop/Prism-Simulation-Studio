//! Peaks of `|Z|` over frequency: local maxima that
//! stand at least `prominence_db` above the lower of the two valleys around
//! them.

/// A peak: its index, frequency, `|Z|` and prominence (dB).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Peak {
    pub index: usize,
    pub f_hz: f64,
    pub z_ohm: f64,
    pub prominence_db: f64,
}

/// The peaks of the curve `(f, |Z|)` (rising `f`), by frequency.
#[must_use]
pub fn peaks(curve: &[(f64, f64)], prominence_db: f64) -> Vec<Peak> {
    let n = curve.len();
    let db = |i: usize| 20.0 * curve[i].1.log10();
    let mut out = Vec::new();
    for i in 1..n.saturating_sub(1) {
        if !(curve[i].1 > curve[i - 1].1 && curve[i].1 >= curve[i + 1].1) {
            continue;
        }
        // the lowest point on each side before a higher point
        let side = |range: &mut dyn Iterator<Item = usize>| -> f64 {
            let mut low = db(i);
            for j in range {
                if curve[j].1 > curve[i].1 {
                    break;
                }
                low = low.min(db(j));
            }
            low
        };
        let left = side(&mut (0..i).rev());
        let right = side(&mut (i + 1..n));
        let prom = db(i) - left.max(right);
        if prom >= prominence_db {
            out.push(Peak {
                index: i,
                f_hz: curve[i].0,
                z_ohm: curve[i].1,
                prominence_db: prom,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resonance_is_found_and_a_ripple_is_not() {
        // a parallel resonance at 1 MHz over a falling background
        let curve: Vec<(f64, f64)> = (0..61)
            .map(|k| {
                let f = 1e4 * 10f64.powf(k as f64 / 15.0);
                let x = (f / 1e6).ln();
                (f, 0.01 / (1.0 + f / 1e5) + 0.2 * (-x * x * 8.0).exp())
            })
            .collect();
        let p = peaks(&curve, 3.0);
        assert_eq!(p.len(), 1);
        assert!((p[0].f_hz / 1e6 - 1.0).abs() < 0.2, "{p:?}");
        let flat: Vec<(f64, f64)> = (0..10)
            .map(|k| (k as f64 + 1.0, 1.0 + 0.01 * (k % 2) as f64))
            .collect();
        assert!(peaks(&flat, 3.0).is_empty());
    }
}
