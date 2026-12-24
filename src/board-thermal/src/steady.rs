//! Steady temperature with temperature-dependent boundaries: Picard
//! iteration on the surface coefficients.
//!
//! Each pass evaluates every surface's convection and radiation
//! coefficient at the surface temperature of the previous pass, puts the
//! surface on the diagonal as a conductance to its effective sink
//! temperature (in series with the half-row conduction to the surface),
//! and solves the linear system. It stops when no node moves by more than
//! the tolerance. Coefficients are under-relaxed once the largest change
//! flips sign between passes.

use crate::boundary::{Convection, FaceBoundary};
use crate::error::ThermalError;
use crate::network::{Face, Linear, Network, Solver, Surface};
use dc_grid::network::System;

/// The air and the surroundings, and each face's boundary.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Environment {
    pub ambient_c: f64,
    /// Radiation sink temperature.
    pub surroundings_c: f64,
    pub top: FaceBoundary,
    pub bottom: FaceBoundary,
    pub edges: FaceBoundary,
}

impl Environment {
    /// The boundary of `surface`: its face's, with its own emissivity and
    /// size where it has them.
    #[must_use]
    pub fn of(&self, surface: &Surface) -> FaceBoundary {
        let face = match surface.face {
            Face::Top | Face::Case => self.top,
            Face::Bottom | Face::CaseBottom => self.bottom,
            Face::Edge => self.edges,
        };
        let convection = match (face.convection, surface.own) {
            (Convection::Natural { orientation, .. }, Some(own)) => own.natural(orientation),
            (convection, _) => convection,
        };
        FaceBoundary {
            convection,
            emissivity: surface.emissivity.unwrap_or(face.emissivity),
        }
    }
}

/// No board is this hot, C: the heat runs away.
pub const RUNAWAY_C: f64 = 5_000.0;

/// Picard settings.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SteadyOptions {
    /// Stop when max |dT| falls below this, K.
    pub tolerance_k: f64,
    /// Reaching it without converging is an error.
    pub max_iterations: usize,
    /// First estimate above ambient, K.
    pub initial_rise_k: f64,
    /// Coefficient under-relaxation after a sign flip.
    pub relaxation: f64,
}

impl Default for SteadyOptions {
    fn default() -> Self {
        Self {
            tolerance_k: 0.05,
            max_iterations: 50,
            initial_rise_k: 20.0,
            relaxation: 0.7,
        }
    }
}

/// Where the heat went, W.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Balance {
    pub source_w: f64,
    pub tie_w: f64,
    pub convection_w: f64,
    pub radiation_w: f64,
}

impl Balance {
    /// `(sources - losses) / sources`, 0 when nothing is dissipated.
    #[must_use]
    pub fn relative_error(&self) -> f64 {
        let out = self.tie_w + self.convection_w + self.radiation_w;
        if self.source_w.abs() > 0.0 {
            (self.source_w - out) / self.source_w
        } else {
            out
        }
    }
}

/// A steady solution.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Steady {
    pub temperature_c: Vec<f64>,
    pub iterations: usize,
    /// Max |dT| per pass, K.
    pub history_k: Vec<f64>,
    pub balance: Balance,
    /// The coefficients the balance holds at.
    #[serde(default)]
    pub coefficients: Coefficients,
}

/// Per-surface coefficients in use, W/(m^2 K): (convection, radiation).
pub type Coefficients = Vec<(f64, f64)>;

/// The surface temperature and its effective outer conductance and sink.
fn surface_terms(s: &Surface, h: (f64, f64), env: &Environment) -> (f64, f64) {
    let (hc, hr) = h;
    let g_out = (hc + hr) * s.area_m2;
    if g_out <= 0.0 {
        return (0.0, env.ambient_c);
    }
    let sink = (hc * env.ambient_c + hr * env.surroundings_c) / (hc + hr);
    let g = if s.inner_w_per_k.is_finite() {
        s.inner_w_per_k * g_out / (s.inner_w_per_k + g_out)
    } else {
        g_out
    };
    (g, sink)
}

/// Temperature of the surface itself given its node's temperature.
#[must_use]
pub fn surface_temperature(s: &Surface, h: (f64, f64), env: &Environment, node_c: f64) -> f64 {
    let (hc, hr) = h;
    let g_out = (hc + hr) * s.area_m2;
    if !s.inner_w_per_k.is_finite() || g_out <= 0.0 {
        return node_c;
    }
    let sink = (hc * env.ambient_c + hr * env.surroundings_c) / (hc + hr);
    (s.inner_w_per_k * node_c + g_out * sink) / (s.inner_w_per_k + g_out)
}

/// Coefficients of every surface at node temperatures `t`, starting from
/// the surface temperatures `previous` gives.
#[must_use]
pub fn coefficients(
    net: &Network,
    env: &Environment,
    t: &[f64],
    previous: &Coefficients,
) -> Coefficients {
    net.surfaces
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let ts = surface_temperature(s, previous[k], env, t[s.node]);
            env.of(s)
                .coefficients(ts, env.ambient_c, env.surroundings_c)
        })
        .collect()
}

/// Per-node extra diagonal conductance and sink from the surfaces.
#[must_use]
pub fn extra(net: &Network, env: &Environment, h: &Coefficients) -> Vec<(f64, f64)> {
    let mut g = vec![0.0; net.nodes];
    let mut gt = vec![0.0; net.nodes];
    for (s, &hk) in net.surfaces.iter().zip(h) {
        let (gs, sink) = surface_terms(s, hk, env);
        g[s.node] += gs;
        gt[s.node] += gs * sink;
    }
    g.iter()
        .zip(&gt)
        .map(|(&g, &gt)| if g > 0.0 { (g, gt / g) } else { (0.0, 0.0) })
        .collect()
}

/// Heat balance at `t` with coefficients `h`.
#[must_use]
pub fn balance(
    net: &Network,
    env: &Environment,
    t: &[f64],
    h: &Coefficients,
    source_w: &[f64],
) -> Balance {
    let mut b = Balance {
        source_w: source_w.iter().sum(),
        tie_w: net.tie_loss_w(t),
        ..Balance::default()
    };
    for (s, &(hc, hr)) in net.surfaces.iter().zip(h) {
        let (g, _) = surface_terms(s, (hc, hr), env);
        if g <= 0.0 {
            continue;
        }
        let ts = surface_temperature(s, (hc, hr), env, t[s.node]);
        b.convection_w += hc * s.area_m2 * (ts - env.ambient_c);
        b.radiation_w += hr * s.area_m2 * (ts - env.surroundings_c);
    }
    b
}

/// One linear solve: by conjugate gradients on an earlier factorisation of
/// the same network when that converges, else on a new one, which is kept.
fn linear(
    system: &System,
    start: &[f64],
    kept: &mut Option<Solver>,
) -> Result<Vec<f64>, ThermalError> {
    if let Some(solver) = kept
        && let Some(t) = solver.near(system, start)?
    {
        return Ok(t);
    }
    let solver = Solver::new(system)?;
    let t = solver.solve(&system.rhs)?;
    *kept = Some(solver);
    Ok(t)
}

/// The steady temperatures of `net` under `source_w`: Picard passes on the
/// surface coefficients from `start` (else a uniform rise over ambient).
/// `kept` holds the factorisation for the next call on the same network
/// (other heat, other coefficients).
///
/// # Errors
/// A network with no path to ambient, temperatures that run away, or passes
/// that do not settle.
pub fn solve_with(
    net: &Network,
    env: &Environment,
    source_w: &[f64],
    (start, kept): (Option<&[f64]>, &mut Option<Solver>),
    options: &SteadyOptions,
) -> Result<Steady, ThermalError> {
    net.check_grounded(|s| env.of(s).is_live())?;
    let mut t: Vec<f64> = match start {
        Some(s) => s.to_vec(),
        None => vec![env.ambient_c + options.initial_rise_k; net.nodes],
    };
    let mut h: Coefficients = vec![(0.0, 0.0); net.surfaces.len()];
    h = coefficients(net, env, &t, &h);
    let mut system = Linear::new(net);
    let mut history = Vec::new();
    let mut previous_sign = 0.0f64;
    let mut weight = 1.0;
    for pass in 1..=options.max_iterations.max(1) {
        system.set(&extra(net, env, &h), source_w);
        let next = linear(&system.system, &t, kept)?;
        let (change, signed) = largest_change(&t, &next);
        history.push(change);
        if !next.iter().all(|v| v.is_finite() && *v < RUNAWAY_C) {
            return Err(ThermalError::Runaway(
                next.iter().copied().fold(f64::NAN, f64::max),
            ));
        }
        if previous_sign * signed < 0.0 {
            weight = options.relaxation;
        }
        previous_sign = signed;
        t = next;
        if change < options.tolerance_k {
            return Ok(Steady {
                balance: balance(net, env, &t, &h, source_w),
                coefficients: h,
                temperature_c: t,
                iterations: pass,
                history_k: history,
            });
        }
        let fresh = coefficients(net, env, &t, &h);
        h = h
            .iter()
            .zip(&fresh)
            .map(|(&(c0, r0), &(c1, r1))| (c0 + weight * (c1 - c0), r0 + weight * (r1 - r0)))
            .collect();
    }
    Err(ThermalError::NotConverged {
        what: "steady thermal solve",
        iterations: options.max_iterations,
        last_change_k: history.last().copied().unwrap_or(f64::NAN),
    })
}

/// Largest |change| and its sign.
fn largest_change(a: &[f64], b: &[f64]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0, 0.0), |(m, s), (x, y)| {
        let d = y - x;
        if d.abs() > m {
            (d.abs(), d.signum())
        } else {
            (m, s)
        }
    })
}
