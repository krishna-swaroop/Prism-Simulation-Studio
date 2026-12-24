//! Exact reference circuits for the tests: a board as a state-space system,
//! its impedance by solving `(jω - A) x = B`, and its response in time by
//! matrix exponentials. Nothing here uses the crate under test.
#![allow(dead_code, reason = "each test file uses a part of this")]
#![allow(clippy::unwrap_used, reason = "only tests call this")]

use pdn::transient::Complex64;
use pdn::transient::model::{EntryId, EntryKind, FitOptions, Model};
use pdn::transient::response::{Response, ResponseOptions, Stimulus};
use sim_numerics::dense;
use sim_numerics::vfit::{Rational, Samples};
use std::f64::consts::{PI, TAU};

pub const TIGHT: FitOptions = FitOptions {
    tolerance: 1e-9,
    max_order: 12,
    dc_tolerance: 1e-9,
};

pub fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| a * (b / a).powf(k as f64 / (n - 1) as f64))
        .collect()
}

pub fn self_port(name: &str) -> EntryId {
    EntryId {
        name: name.into(),
        kind: EntryKind::SelfPort,
    }
}

pub fn transfer(name: &str) -> EntryId {
    EntryId {
        name: name.into(),
        kind: EntryKind::Transfer,
    }
}

/// The drop at one entry's victim for the load current `stimulus`.
pub fn response(
    model: &Model,
    entry: usize,
    stimulus: &Stimulus,
    options: &ResponseOptions,
) -> Result<Response, String> {
    model.superposed(&[(entry, stimulus.clone())], options)
}

/// A model of given rationals on the same poles, without a fit.
pub fn model_of(entries: Vec<Rational>, band_hz: (f64, f64)) -> Model {
    Model {
        names: (0..entries.len()).map(|i| format!("Z{i}")).collect(),
        poles: entries[0].poles.clone(),
        entries,
        edge_poles: 0,
        band_hz,
    }
}

/// `x' = A x + b_j i_j`, `v_i = c_i x` plus a series `R + sL` on the
/// diagonal of the ports.
pub struct System {
    pub n: usize,
    pub a: Vec<f64>,
    pub b: Vec<Vec<f64>>,
    pub c: Vec<Vec<f64>>,
    pub series: Vec<(f64, f64)>,
}

/// A row-major matrix product.
fn mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let v = a[i * n + k];
            if v != 0.0 {
                for j in 0..n {
                    out[i * n + j] += v * b[k * n + j];
                }
            }
        }
    }
    out
}

/// `e^{A t}` by scaling and squaring of the Taylor series. `A` is balanced
/// by its caller through sensible units.
pub fn expm(a: &[f64], n: usize, t: f64) -> Vec<f64> {
    let norm = (0..n)
        .map(|i| (0..n).map(|j| (a[i * n + j] * t).abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let halvings = (norm.log2().ceil() + 3.0).max(0.0) as i32;
    let s = t * 0.5f64.powi(halvings);
    let m: Vec<f64> = a.iter().map(|v| v * s).collect();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    let mut term = out.clone();
    for k in 1..=14 {
        term = mul(&term, &m, n);
        for (t, o) in term.iter_mut().zip(&mut out) {
            *t /= f64::from(k);
            *o += *t;
        }
    }
    for _ in 0..halvings {
        out = mul(&out, &out, n);
    }
    out
}

impl System {
    /// States per ampere at `f` for current into port `j`.
    pub fn states(&self, f: f64, j: usize) -> Vec<Complex64> {
        let n = self.n;
        let mut m: Vec<Complex64> = self.a.iter().map(|&v| Complex64::new(-v, 0.0)).collect();
        for i in 0..n {
            m[i * n + i] += Complex64::new(0.0, TAU * f);
        }
        let b = self.b[j].iter().map(|&v| Complex64::new(v, 0.0)).collect();
        dense::solve(m, b, n, 1).unwrap()
    }

    pub fn z(&self, f: f64, i: usize, j: usize) -> Complex64 {
        let x = self.states(f, j);
        let v: Complex64 = x.iter().zip(&self.c[i]).map(|(x, c)| x * c).sum();
        if i == j {
            let (r, l) = self.series[i];
            v + Complex64::new(r, TAU * f * l)
        } else {
            v
        }
    }

    pub fn samples(&self, f: &[f64], i: usize, j: usize) -> Samples {
        f.iter().map(|&f| (f, self.z(f, i, j))).collect()
    }

    /// `v_i` at rising `times` for a current at port `j` that ramps from 0
    /// to `di` in `[0, rise]`; at `t = rise` the value just before the end.
    pub fn ramp_response(
        &self,
        (i, j): (usize, usize),
        di: f64,
        rise: f64,
        times: &[f64],
    ) -> Vec<f64> {
        let n = self.n;
        // states, current, slope
        let m = n + 2;
        let mut a = vec![0.0; m * m];
        for r in 0..n {
            a[r * m..r * m + n].copy_from_slice(&self.a[r * n..(r + 1) * n]);
            a[r * m + n] = self.b[j][r];
        }
        a[n * m + n + 1] = 1.0;
        let mut x = vec![0.0; m];
        x[n + 1] = di / rise;
        let mut now = 0.0;
        let mut last: Option<(f64, Vec<f64>)> = None;
        let mut out = Vec::new();
        let mut go = |x: &mut Vec<f64>, dt: f64| {
            if dt <= 0.0 {
                return;
            }
            if last.as_ref().is_none_or(|l| (l.0 / dt - 1.0).abs() > 1e-9) {
                last = Some((dt, expm(&a, m, dt)));
            }
            let e = &last.as_ref().unwrap().1;
            *x = (0..m)
                .map(|r| (0..m).map(|c| e[r * m + c] * x[c]).sum())
                .collect();
        };
        for &t in times {
            if now <= rise && t > rise {
                go(&mut x, rise - now);
                now = rise;
                x[n + 1] = 0.0;
            }
            go(&mut x, t - now);
            now = t;
            let mut v: f64 = (0..n).map(|k| self.c[i][k] * x[k]).sum();
            if i == j {
                v += self.series[i].0 * x[n] + self.series[i].1 * x[n + 1];
            }
            out.push(v);
        }
        out
    }
}

/// A part from the plane to ground at `at`; no `c` means a regulator.
#[derive(Clone, Copy)]
pub struct Part {
    pub at: (f64, f64),
    pub r: f64,
    pub l: f64,
    pub c: Option<f64>,
}

/// A rectangular plane pair with cavity modes, parts and observed ports.
/// Positions are fractions of the board; `cavities` are `(m, n, hertz, Q)`.
pub fn board(
    plane_c: f64,
    cavities: &[(u32, u32, f64, f64)],
    parts: &[Part],
    ports: &[(f64, f64)],
) -> System {
    let nv = 1 + 2 * cavities.len();
    let n = nv
        + parts
            .iter()
            .map(|p| 1 + usize::from(p.c.is_some()))
            .sum::<usize>();
    // plane voltage at a place: Σ shape_k v_k, with v_k at state 0, 1, 3, ...
    let shape = |(x, y): (f64, f64)| {
        let mut s = vec![0.0; n];
        s[0] = 1.0;
        for (k, &(m, q, ..)) in cavities.iter().enumerate() {
            let g = |o: u32, u: f64| {
                if o == 0 {
                    1.0
                } else {
                    2f64.sqrt() * (f64::from(o) * PI * u).cos()
                }
            };
            s[1 + 2 * k] = g(m, x) * g(q, y);
        }
        s
    };
    let mut a = vec![0.0; n * n];
    for (k, &(_, _, f, q)) in cavities.iter().enumerate() {
        let (v, i) = (1 + 2 * k, 2 + 2 * k);
        let w = TAU * f;
        a[v * n + v] = -w / q;
        // inductor current scaled by ω C: both states in volts
        a[v * n + i] = -w;
        a[i * n + v] = w;
    }
    let mut s = nv;
    for p in parts {
        let at = shape(p.at);
        for k in 0..nv {
            a[k * n + s] -= at[k] / plane_c;
            a[s * n + k] += at[k] / p.l;
        }
        a[s * n + s] = -p.r / p.l;
        if let Some(c) = p.c {
            a[s * n + s + 1] = -1.0 / p.l;
            a[(s + 1) * n + s] = 1.0 / c;
            s += 1;
        }
        s += 1;
    }
    let c: Vec<Vec<f64>> = ports.iter().map(|&p| shape(p)).collect();
    System {
        n,
        a,
        b: c.iter()
            .map(|s| s.iter().map(|v| v / plane_c).collect())
            .collect(),
        c,
        series: vec![(0.0, 0.0); ports.len()],
    }
}

/// A 100 x 60 mm board: a regulator, a bulk capacitor, ten different
/// ceramics, 2.2 nF of plane with four cavity resonances.
pub fn real_board(ports: usize) -> System {
    let part = |at, r, l, c| Part {
        at,
        r,
        l,
        c: Some(c),
    };
    let mut parts = vec![
        Part {
            at: (0.08, 0.5),
            r: 1.2e-3,
            l: 12e-9,
            c: None,
        },
        part((0.15, 0.4), 9e-3, 3.5e-9, 330e-6),
    ];
    let ceramics = [
        (47e-6, 2.5e-3, 1.1e-9),
        (22e-6, 3e-3, 0.95e-9),
        (10e-6, 4e-3, 0.8e-9),
        (4.7e-6, 5e-3, 0.7e-9),
        (2.2e-6, 7e-3, 0.62e-9),
        (1e-6, 9e-3, 0.55e-9),
        (470e-9, 12e-3, 0.5e-9),
        (220e-9, 17e-3, 0.46e-9),
        (100e-9, 24e-3, 0.42e-9),
        (10e-9, 60e-3, 0.38e-9),
    ];
    for (k, (c, r, l)) in ceramics.into_iter().enumerate() {
        let k = k as f64;
        parts.push(part(
            (0.3 + 0.06 * k, 0.2 + 0.6 * (k * 0.37).fract()),
            r,
            l,
            c,
        ));
    }
    let places = [
        (0.7, 0.45),
        (0.62, 0.7),
        (0.85, 0.3),
        (0.4, 0.85),
        (0.9, 0.8),
        (0.5, 0.15),
    ];
    let mut s = board(
        2.2e-9,
        &[
            (1, 0, 0.73e9, 40.0),
            (0, 1, 1.22e9, 45.0),
            (1, 1, 1.42e9, 50.0),
            (2, 0, 1.46e9, 50.0),
        ],
        &parts,
        &places[..ports],
    );
    s.series = vec![(0.8e-3, 60e-12); ports];
    s
}
