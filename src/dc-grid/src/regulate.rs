//! Remote sense: supplies whose settings are moved, all together, until the
//! voltage at each one's sense pads is its rail's.
//!
//! The solution is linear in the settings, so each regulated supply is solved
//! once on its own, at one more of its setting, and the settings follow from a
//! small dense system. They depend on the loads only through its right-hand
//! side: the passes that couple converters reuse the same solutions.

use crate::circuit::{PadSet, Problem, Reduced, expand, rhs_for};
use crate::error::EngineError;
use crate::settings::Unsupported;
use crate::solve::Factorization;
use crate::sources;
use faer::Mat;
use faer::linalg::solvers::Solve;

/// Where a supply senses: its pads, and the pads it senses against. Those
/// count only for a supply with return pads of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Sense {
    pub pads: PadSet,
    pub reference: Option<PadSet>,
}

/// One supply held at its sense pads.
#[derive(Clone, Debug, PartialEq)]
pub struct Regulation {
    pub supply: usize,
    pub target_v: f64,
    /// The sensed voltage with every supply at its rail's voltage.
    pub unregulated_v: f64,
    /// The supply's setting over its rail's voltage.
    pub gain: f64,
}

/// The furthest a setting may move from the rail's voltage: beyond it the
/// sense pads do not follow their supply.
const MAX_CHANGE: f64 = 0.5;

/// Supplies that sense at the same pads and move together, and what one more
/// of their setting adds to the solution and its right-hand side.
struct Unit {
    supplies: Vec<usize>,
    x: Vec<f64>,
    rhs: Vec<f64>,
}

/// A solve at given settings.
pub(crate) struct Solved {
    pub x: Vec<f64>,
    pub rhs: Vec<f64>,
    pub gains: Vec<f64>,
    pub regulations: Vec<Regulation>,
}

/// The regulated supplies of a problem, on its factorization.
pub(crate) struct Regulators<'a> {
    problem: &'a Problem<'a>,
    reduced: &'a Reduced,
    units: Vec<Unit>,
    /// Entry `(i, j)`: what one more of unit `j`'s setting adds to the
    /// voltage unit `i` senses.
    response: Mat<f64>,
}

impl<'a> Regulators<'a> {
    /// A supply whose sense pads stand on copper that no source reaches is
    /// left at its setting.
    pub fn new(
        problem: &'a Problem<'a>,
        reduced: &'a Reduced,
        factor: &dyn Factorization,
    ) -> Result<Self, EngineError> {
        let unity = vec![1.0; problem.supplies.len()];
        let base = rhs_for(problem, reduced, &[], &unity)?;
        let mut units: Vec<Unit> = Vec::new();
        for (i, supply) in problem.supplies.iter().enumerate() {
            let twin = |u: &&mut Unit| {
                let s = &problem.supplies[u.supplies[0]];
                (&s.sense, s.voltage_v) == (&supply.sense, supply.voltage_v)
            };
            if supply.sense.is_none() {
                continue;
            }
            match units.iter_mut().find(twin) {
                Some(unit) => unit.supplies.push(i),
                None => units.push(Unit {
                    supplies: vec![i],
                    x: Vec::new(),
                    rhs: Vec::new(),
                }),
            }
        }
        for unit in &mut units {
            let mut gains = unity.clone();
            unit.supplies.iter().for_each(|&i| gains[i] = 2.0);
            let raised = rhs_for(problem, reduced, &[], &gains)?;
            unit.rhs = raised.iter().zip(&base).map(|(a, b)| a - b).collect();
            unit.x = factor.solve(&unit.rhs);
        }
        let mut out = Self {
            problem,
            reduced,
            units: Vec::new(),
            response: Mat::new(),
        };
        for unit in units {
            if out.sensed(&unit, &unit.x)?.is_finite() {
                out.units.push(unit);
            }
        }
        let k = out.units.len();
        out.response = Mat::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                out.response[(i, j)] = out.sensed(&out.units[i], &out.units[j].x)?;
            }
        }
        Ok(out)
    }

    /// Back-substitutions it took to set up.
    pub fn solves(&self) -> usize {
        self.units.len()
    }

    fn sensed(&self, unit: &Unit, x: &[f64]) -> Result<f64, EngineError> {
        let supply = &self.problem.supplies[unit.supplies[0]];
        let Some(sense) = supply.sense.as_ref() else {
            return Ok(f64::NAN);
        };
        let against = supply
            .reference
            .as_ref()
            .map(|own| sense.reference.as_ref().unwrap_or(own));
        let voltages = expand(self.reduced, x, self.problem.mesh.unknowns as usize);
        sources::across(self.problem.mesh, &sense.pads, against, &voltages)
    }

    /// Moves the settings of `solved`, made with every supply at its rail's
    /// voltage, until each sensed voltage is on target.
    pub fn hold(&self, solved: &mut Solved) -> Result<(), EngineError> {
        let k = self.units.len();
        if k == 0 {
            return Ok(());
        }
        let target = |unit: &Unit| self.problem.supplies[unit.supplies[0]].voltage_v;
        let before = self
            .units
            .iter()
            .map(|unit| self.sensed(unit, &solved.x))
            .collect::<Result<Vec<f64>, _>>()?;
        let short = Mat::from_fn(k, 1, |i, _| target(&self.units[i]) - before[i]);
        let change = self.response.partial_piv_lu().solve(&short);
        for (i, unit) in self.units.iter().enumerate() {
            let step = change[(i, 0)];
            if !step.is_finite() || step.abs() > MAX_CHANGE {
                let id = &self.problem.supplies[unit.supplies[0]].pads.id;
                return Err(Unsupported {
                    path: "/sources".into(),
                    reason: format!(
                        "source {id} cannot hold the voltage at its sense terminal: it does not \
                         feed those pads, or another source holds them too"
                    ),
                }
                .into());
            }
            let add = |to: &mut [f64], by: &[f64]| {
                to.iter_mut().zip(by).for_each(|(a, b)| *a += step * b);
            };
            add(&mut solved.x, &unit.x);
            add(&mut solved.rhs, &unit.rhs);
            for &supply in &unit.supplies {
                solved.gains[supply] += step;
                solved.regulations.push(Regulation {
                    supply,
                    target_v: target(unit),
                    unregulated_v: before[i],
                    gain: solved.gains[supply],
                });
            }
        }
        Ok(())
    }
}
