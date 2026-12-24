//! Who heats whom: how much of a place's rise each part's heat and the
//! copper's loss is behind.
//!
//! The network at its final coefficients is linear and symmetric, so one solve
//! with a watt at a place gives how much a watt anywhere warms it. The
//! coefficients are those of the settled board: with much more or less heat
//! the air cools it differently.

use crate::engine::Solved;
use sim_contracts::{PartHeating, PartInfluence};

/// What warms one place on the board.
#[derive(Clone, Debug, PartialEq)]
pub struct Sources {
    /// Rise per watt in each part, K/W.
    pub per_watt: Vec<f64>,
    /// Rise by each part's own heat, K.
    pub by_part_k: Vec<f64>,
    pub by_copper_k: f64,
}

/// Places solved for at once.
const AT_ONCE: usize = 32;

/// What warms each of `nodes`; `None` when a solve does not converge.
#[must_use]
pub fn of(s: &Solved<'_>, nodes: &[usize]) -> Option<Vec<Sources>> {
    let net = &s.model.net.network;
    let extra = crate::steady::extra(net, s.environment, &s.steady.coefficients);
    let mut system = net.system(&extra, &vec![0.0; net.nodes]);
    let mut out = Vec::with_capacity(nodes.len());
    for nodes in nodes.chunks(AT_ONCE) {
        // The system is written negated: one watt in is -1 on the right.
        system.rhs = vec![0.0; nodes.len() * net.nodes];
        for (rhs, &node) in system.rhs.chunks_mut(net.nodes).zip(nodes) {
            rhs[node] = -1.0;
        }
        let start = vec![0.0; system.rhs.len()];
        let rises = s.solver?.near(&system, &start).ok()??;
        out.extend(rises.chunks(net.nodes).map(|rise| sources(s, rise)));
    }
    Some(out)
}

/// The sources behind a place that a watt at each node warms by `rise`.
fn sources(s: &Solved<'_>, rise: &[f64]) -> Sources {
    let watt = |heat: &[(usize, f64)]| heat.iter().map(|&(n, w)| w * rise[n]).sum::<f64>();
    let per_watt: Vec<f64> = s.model.placed.iter().map(|p| watt(&p.heat)).collect();
    let by_part_k: Vec<f64> = s
        .parts
        .iter()
        .zip(&per_watt)
        .map(|(part, r)| part.power_w.unwrap_or(0.0) * r)
        .collect();
    let all: f64 = s.heat_w.iter().zip(rise).map(|(q, r)| q * r).sum();
    Sources {
        by_copper_k: all - by_part_k.iter().sum::<f64>(),
        per_watt,
        by_part_k,
    }
}

/// Every part's rise by what is behind it: at its junction, else at the
/// hottest place of the board under it.
#[must_use]
pub fn parts(s: &Solved<'_>) -> Vec<PartHeating> {
    let t = &s.steady.temperature_c;
    let places: Vec<(usize, usize)> = s
        .model
        .placed
        .iter()
        .enumerate()
        .filter_map(|(i, placed)| {
            let under = placed.footprint.iter().map(|f| f.0);
            let hottest = under.max_by(|&a, &b| t[a].total_cmp(&t[b]));
            Some((i, placed.junction.or(hottest)?))
        })
        .collect();
    let nodes: Vec<usize> = places.iter().map(|p| p.1).collect();
    let behind = of(s, &nodes).unwrap_or_default();
    let one = |(&(index, node), sources): (&(usize, usize), Sources)| {
        let rise_k = t[node] - s.environment.ambient_c;
        let by_parts: f64 = sources.by_part_k.iter().sum();
        PartHeating {
            component: s.parts[index].reference.clone(),
            rise_k,
            by: s
                .parts
                .iter()
                .enumerate()
                .map(|(j, part)| PartInfluence {
                    component: part.reference.clone(),
                    k_per_w: sources.per_watt[j],
                    rise_k: sources.by_part_k[j],
                })
                .collect(),
            copper_loss_k: sources.by_copper_k,
            held_k: rise_k - by_parts - sources.by_copper_k,
        }
    };
    places.iter().zip(behind).map(one).collect()
}
