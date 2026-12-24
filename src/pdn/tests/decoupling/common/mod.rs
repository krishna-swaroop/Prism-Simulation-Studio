//! Constructed boards: a plane capacitance common to all ports, a series
//! R-L at each port, and inductive coupling that falls with distance. All
//! values are made up for the tests.

#![allow(dead_code, reason = "each test binary uses a part of this")]

use pdn::decoupling::Complex64;
use pdn::decoupling::moves::{Move, apply};
use pdn::decoupling::problem::{Observed, Part, Problem, Site, State};
use pdn::decoupling::score::{Score, score};
use pdn::impedance::extraction::Extraction;
use pdn::impedance::target::Target;

pub const TAU: f64 = std::f64::consts::TAU;

pub fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Small deterministic generator, so that boards are the same everywhere.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in `[lo, hi)`.
    pub fn within(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }
}

pub fn log_grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|k| lo * (hi / lo).powf(k as f64 / (n - 1) as f64))
        .collect()
}

/// A random board of `ports` ports. The coupling `exp(−d/d0)` is positive
/// definite, so the board is passive.
pub fn board(seed: u64, ports: usize, freqs: &[f64]) -> Extraction {
    let plane = Rng::new(seed ^ 0xB0A2D).within(2e-9, 30e-9);
    board_on_plane(seed, ports, freqs, plane)
}

/// The same with a given plane capacitance, F.
pub fn board_on_plane(seed: u64, ports: usize, freqs: &[f64], plane: f64) -> Extraction {
    let mut rng = Rng::new(seed);
    let at: Vec<[f64; 2]> = (0..ports)
        .map(|_| [rng.within(0.0, 40.0), rng.within(0.0, 30.0)])
        .collect();
    let own: Vec<[f64; 2]> = (0..ports)
        .map(|_| [rng.within(0.5e-3, 2e-3), rng.within(0.1e-9, 0.6e-9)])
        .collect();
    let shared = rng.within(0.2e-9, 0.6e-9);
    let z = freqs
        .iter()
        .map(|&f| {
            let w = TAU * f;
            let common = 1.0 / c(1e-6, w * plane);
            (0..ports * ports)
                .map(|n| {
                    let (i, j) = (n / ports, n % ports);
                    let d = (at[i][0] - at[j][0]).hypot(at[i][1] - at[j][1]);
                    let spread = (-d / 15.0).exp();
                    let mut z = common + c(1e-3 * spread, w * shared * spread);
                    if i == j {
                        z += c(own[i][0], w * own[i][1]);
                    }
                    z
                })
                .collect()
        })
        .collect();
    Extraction {
        names: (0..ports).map(|i| format!("P{i}")).collect(),
        freqs: freqs.to_vec(),
        z,
    }
}

/// `(C, ESR, ESL, cost)` as a part; its area follows the capacitance rank.
pub fn part(id: &str, freqs: &[f64], [cap, r, l, cost]: [f64; 4]) -> Part {
    Part {
        id: id.into(),
        z: freqs
            .iter()
            .map(|&f| c(r, TAU * f * l - 1.0 / (TAU * f * cap)))
            .collect(),
        cost: Some(cost),
        area_m2: Some(cost * 1e-5),
    }
}

pub fn three_parts(freqs: &[f64]) -> Vec<Part> {
    vec![
        part("bulk", freqs, [22e-6, 4e-3, 0.8e-9, 0.40]),
        part("mid", freqs, [1e-6, 9e-3, 0.45e-9, 0.15]),
        part("small", freqs, [100e-9, 20e-3, 0.25e-9, 0.05]),
    ]
}

pub fn flat_load(port: usize, z_ohm: f64) -> Observed {
    Observed {
        name: format!("U{port}"),
        port,
        target: Target::Flat {
            z_ohm,
            f_max_hz: 1e9,
        },
    }
}

/// Two loads on ports 0 and 1, then `sites` sites that allow every part.
pub fn problem<'a>(
    x: &'a Extraction,
    parts: Vec<Part>,
    sites: usize,
    targets: [f64; 2],
) -> Problem<'a> {
    Problem {
        observed: vec![flat_load(0, targets[0]), flat_load(1, targets[1])],
        sites: (0..sites)
            .map(|i| Site {
                name: format!("S{i}"),
                port: 2 + i,
                sense: None,
                allowed: (0..parts.len()).collect(),
                locked: false,
            })
            .collect(),
        parts,
        band: [x.freqs[0], x.freqs[x.freqs.len() - 1]],
        guard_db: 0.0,
        x,
    }
}

pub fn empty(p: &Problem<'_>) -> State {
    State(vec![None; p.sites.len()])
}

/// The score after a list of moves, applied in order.
pub fn score_after(problem: &Problem<'_>, state: &State, moves: &[Move]) -> Result<Score, String> {
    let start = Ok(state.clone());
    let end = moves.iter().fold(start, |s, &mv| apply(problem, &s?, mv));
    score(problem, &end?)
}
