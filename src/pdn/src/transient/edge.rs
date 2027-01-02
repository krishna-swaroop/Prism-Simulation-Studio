//! The edges of a load's current.
//!
//! A chip's current has no corners: what switches inside it reaches the
//! board through its package and past its own capacitance. A straight ramp
//! has two, and at each the path's inductance makes a voltage appear or
//! vanish in no time; corners also ring resonances no real edge reaches.
//!
//! So a load switches in jumps, and the jumps reach the board through a
//! fourth order Bessel low-pass `H(s)`: an edge like a Gaussian's, with
//! 0.8 % overshoot and a hundredth of its content above two over its rise
//! time. `Z(s) H(s)` is again a sum of modes, so every answer stays exact.
//! It has no inductance left, and any pattern of jumps is allowed: the worst
//! one needs no limit on the current's slope.

use crate::transient::model::Model;
use crate::transient::response::Pwl;
use sim_numerics::Complex64;
use sim_numerics::vfit::{Pole, Rational};

/// The upper poles of the low-pass, for a delay of 1.
const POLES: [(f64, f64); 2] = [
    (-2.103_789_397_179_628, 2.657_418_041_856_753),
    (-2.896_210_602_820_372, 0.867_234_128_934_504),
];

/// Its rise time in delays: that of the straight ramp that takes as long
/// from 10 to 90 %.
const RISE: f64 = 1.300_862;

/// How long an edge is drawn, in rise times, and in how many points.
const DRAWN: (f64, u32) = (3.0, 60);

/// An edge by its rise time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    delay: f64,
}

impl Edge {
    /// The edge that goes from 10 to 90 % as fast as a straight ramp of
    /// `rise` seconds from 0 to 100 %.
    ///
    /// # Errors
    /// `rise` is not above 0.
    pub fn new(rise: f64) -> Result<Self, String> {
        if rise.is_finite() && rise > 0.0 {
            Ok(Self { delay: rise / RISE })
        } else {
            Err(format!("an edge must take time, got {rise} s"))
        }
    }

    /// How much later than a jump the edge delivers its charge, seconds.
    #[must_use]
    pub fn delay_s(self) -> f64 {
        self.delay
    }

    /// The upper poles and their residues.
    fn modes(self) -> [(Complex64, Complex64); 2] {
        let upper = POLES.map(|(a, b)| Complex64::new(a, b) / self.delay);
        let all = [upper[0], upper[0].conj(), upper[1], upper[1].conj()];
        upper.map(|p| {
            let apart: Complex64 = all.iter().filter(|q| **q != p).map(|q| p - q).product();
            (p, self.dc() / apart)
        })
    }

    /// The product of the poles: `H(0) = 1`.
    fn dc(self) -> f64 {
        let size = |(a, b): (f64, f64)| (a * a + b * b) / (self.delay * self.delay);
        size(POLES[0]) * size(POLES[1])
    }

    /// `H(s)`.
    fn gain(self, s: Complex64) -> Complex64 {
        let pair = |(a, b): (f64, f64)| {
            let p = Complex64::new(a, b) / self.delay;
            (s - p) * (s - p.conj())
        };
        self.dc() / (pair(POLES[0]) * pair(POLES[1]))
    }

    /// Magnitude `|H(j 2π f)|` of this edge's Bessel low-pass at `f_hz`.
    #[must_use]
    pub fn gain_at(self, f_hz: f64) -> f64 {
        self.gain(Complex64::new(0.0, std::f64::consts::TAU * f_hz))
            .norm()
    }

    /// The part of a jump still to come `t` after it.
    fn rest(self, t: f64) -> f64 {
        let each = self.modes().map(|(p, h)| (h / p * (p * t).exp()).re);
        -2.0 * (each[0] + each[1])
    }

    /// The current that reaches the board when the load switches by the jumps
    /// in `jumps`, in points close enough to draw.
    #[must_use]
    pub fn current(self, jumps: &Pwl) -> Pwl {
        let edges: Vec<(f64, f64)> = jumps
            .0
            .windows(2)
            .filter(|w| w[0].1 != w[1].1)
            .map(|w| (w[1].0, w[1].1 - w[0].1))
            .collect();
        let (Some(&first), Some(&last)) = (jumps.0.first(), jumps.0.last()) else {
            return jumps.clone();
        };
        let (long, n) = (DRAWN.0 * RISE * self.delay, DRAWN.1);
        let mut out = vec![first];
        let (mut begun, mut settled) = (0, first.1);
        for (k, &(at, jump)) in edges.iter().enumerate() {
            let next = edges.get(k + 1).map_or(f64::INFINITY, |e| e.0);
            settled += jump;
            // what jumped long ago has arrived
            while edges[begun].0 + 2.0 * long < at {
                begun += 1;
            }
            let steps = (0..=n).map(|j| at + long * f64::from(j) / f64::from(n));
            // a jump at the start moves nothing yet
            let from = if at > first.0 { at } else { at.next_up() };
            for t in steps.take_while(|&t| t < next).filter(|&t| t >= from) {
                let due = edges[begun..=k].iter().map(|e| e.1 * self.rest(t - e.0));
                out.push((t, settled - due.sum::<f64>()));
            }
        }
        if out.last().is_some_and(|p| p.0 < last.0) {
            out.push(last);
        }
        Pwl(out)
    }
}

impl Model {
    /// The model as seen by loads that switch in jumps: entry `i` behind
    /// `edges[i]`. The edges' own poles come last and are counted in
    /// [`Model::edge_poles`].
    #[must_use]
    pub fn behind_edges(&self, edges: &[Option<Edge>]) -> Self {
        let mut kinds: Vec<Edge> = Vec::new();
        for edge in edges.iter().flatten() {
            if !kinds.contains(edge) {
                kinds.push(*edge);
            }
        }
        let added = kinds.iter().flat_map(|e| e.modes());
        let mut poles = self.poles.clone();
        poles.extend(added.map(|(p, _)| Pole::Pair(p.re, p.im)));
        let given = edges.iter().copied().chain(std::iter::repeat(None));
        let entries = self.entries.iter().zip(given);
        Self {
            names: self.names.clone(),
            entries: entries
                .map(|(r, edge)| behind(r, edge, &kinds, &poles))
                .collect(),
            edge_poles: poles.len() - self.poles.len(),
            poles,
            band_hz: self.band_hz,
        }
    }
}

/// `r` behind `edge` on `poles`: its own, then those of every one of `kinds`.
fn behind(r: &Rational, edge: Option<Edge>, kinds: &[Edge], poles: &[Pole]) -> Rational {
    let mut c = Vec::with_capacity(r.c.len() + 4 * kinds.len());
    let mut own = r.c.iter().copied();
    for pole in &r.poles {
        let gain = |s| edge.map_or(Complex64::new(1.0, 0.0), |e| e.gain(s));
        match *pole {
            Pole::Real(a) => {
                let g = gain(Complex64::new(a, 0.0)).re;
                c.extend(own.next().map(|x| x * g));
            }
            Pole::Pair(a, b) => {
                let x = Complex64::new(own.next().unwrap_or(0.0), own.next().unwrap_or(0.0));
                let x = x * gain(Complex64::new(a, b));
                c.extend([x.re, x.im]);
            }
        }
    }
    for kind in kinds {
        for (p, h) in kind.modes() {
            let x = if edge == Some(*kind) {
                r.eval(p) * h
            } else {
                Complex64::new(0.0, 0.0)
            };
            c.extend([x.re, x.im]);
        }
    }
    let through = edge.is_some();
    Rational {
        poles: poles.to_vec(),
        c,
        d: if through { 0.0 } else { r.d },
        e: if through { 0.0 } else { r.e },
    }
}
