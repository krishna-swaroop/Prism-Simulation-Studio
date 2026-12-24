//! The setup ports a `dc-drop` analysis lists: the DC voltage across each
//! (the bias a decoupling capacitor sees) and the `R_dc` matrix between
//! them.
//!
//! A port meets the copper as a load does ([`crate::circuit::unknowns`]):
//! its current divides equally over its pads and each pad's share spreads
//! over the pad's unknowns, and its voltage is the share-weighted mean of
//! its positive pads less that of its reference pads (or the ideal return
//! when it has none). Measuring with the weights it is driven with makes
//! the matrix `R = W^T G^-1 W` symmetric and positive semi-definite.
//!
//! `R_dc` is the network's: every source's EMF is zero behind its pin
//! resistance, loads and converter inputs are open (no current), and no
//! remote-sense adjustment is applied. The voltages are the operating
//! point's.
//!
//! Grouping: a `uniform` port is driven as above, one right-hand side per
//! port. A `tie` port joins its positive pads by an ideal conductor and
//! likewise its reference pads. When any listed port ties, the network is
//! first reduced to its pads (one right-hand side per distinct pad), the
//! tied pads are merged in the pads' admittance matrix, and every port is
//! evaluated on that tied network: `R = C^T (S^T Z_p^-1 S)^-1 C` with
//! `S` the pad-to-node incidence and `C = S^T W`. The ties exist whichever
//! port is driven, as they would in the AC engine's port model. The
//! operating-point voltages are not tied: a capacitor at DC is open.

use crate::circuit::{PadSet, unknowns};
use crate::error::EngineError;
use crate::mesh::Mesh;
use crate::rails::pad_key;
use crate::settings::Unsupported;
use crate::sources;
use sim_contracts::{Analysis, Port, SimSetup};
use std::collections::BTreeMap;

/// One listed port, resolved to pad keys.
#[derive(Clone, Debug, PartialEq)]
pub struct DcPort {
    pub id: String,
    pub positive: PadSet,
    pub reference: Option<PadSet>,
    pub tie: bool,
}

/// What the ports report.
#[derive(Clone, Debug, PartialEq)]
pub struct PortOutputs {
    /// Operating-point voltage across each port, V, in the listed order.
    pub voltages_v: Vec<f64>,
    /// `R_dc`, ohms, row-major in the listed order, symmetrized.
    pub r_ohm: Vec<Vec<f64>>,
    /// Largest `|R_ij - R_ji|` before symmetrizing, over the largest `|R_ij|`.
    pub asymmetry: f64,
}

fn unsupported(reason: String) -> EngineError {
    Unsupported {
        path: "/ports".into(),
        reason,
    }
    .into()
}

/// The port ids `analysis` lists (its `ports` member), in order.
fn listed(analysis: &Analysis) -> Result<Vec<String>, EngineError> {
    match analysis.other.get("ports") {
        None => Ok(Vec::new()),
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|error| unsupported(format!("ports is not a list of port ids: {error}"))),
    }
}

fn set(id: &str, pins: &[String]) -> Option<PadSet> {
    (!pins.is_empty()).then(|| PadSet {
        id: id.to_owned(),
        pads: pins.iter().map(|p| pad_key(p)).collect(),
    })
}

fn resolve_one(setup: &SimSetup, port: &Port) -> Result<DcPort, EngineError> {
    let tie = match port.grouping.as_str() {
        "tie" => true,
        "uniform" => false,
        other => return Err(unsupported(format!("port {}: grouping {other:?}", port.id))),
    };
    let (positive, reference) = match (&port.terminal, &port.positive, &port.reference) {
        (Some(t), None, None) => {
            let terminal = setup
                .terminal(t)
                .ok_or_else(|| unsupported(format!("port {}: no terminal {t:?}", port.id)))?;
            (terminal.positive.clone(), terminal.reference.clone())
        }
        (None, Some(p), Some(r)) => (p.clone(), r.clone()),
        _ => {
            return Err(unsupported(format!(
                "port {}: give either a terminal or positive and reference pins",
                port.id
            )));
        }
    };
    let positive = set(&port.id, &positive)
        .ok_or_else(|| unsupported(format!("port {}: no positive pins", port.id)))?;
    Ok(DcPort {
        id: port.id.clone(),
        positive,
        reference: set(&port.id, &reference),
        tie,
    })
}

/// The ports `analysis` lists, from the setup's shared `ports`.
///
/// # Errors
/// A listed id the setup does not define, a port given both ways or
/// neither, or an unknown grouping.
pub fn resolve(setup: &SimSetup, analysis: &Analysis) -> Result<Vec<DcPort>, EngineError> {
    let defined = setup.ports.as_deref().unwrap_or_default();
    listed(analysis)?
        .iter()
        .map(|id| {
            let port = defined
                .iter()
                .find(|p| &p.id == id)
                .ok_or_else(|| EngineError::UnknownPort(id.clone()))?;
            resolve_one(setup, port)
        })
        .collect()
}

/// How the solver's responses become `R_dc`.
#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    /// One excitation per port: the responses are `R_dc`.
    PerPort,
    /// One excitation per distinct pad node; `weights[k]` is port `k`'s
    /// current share per node, `group[n]` the tied node group of node `n`.
    PerPad {
        weights: Vec<Vec<f64>>,
        group: Vec<usize>,
        groups: usize,
    },
}

fn port_weights(mesh: &Mesh, port: &DcPort) -> Result<Vec<(u32, f64)>, EngineError> {
    let mut out = unknowns(mesh, &port.positive)?;
    if let Some(reference) = &port.reference {
        out.extend(unknowns(mesh, reference)?.into_iter().map(|(u, w)| (u, -w)));
    }
    Ok(out)
}

/// The spread of one pad, as a key comparing equal for identical spreads.
type SpreadKey = Vec<(u32, u64)>;

fn spread_key(mesh: &Mesh, port: &str, pad: &str) -> Result<SpreadKey, EngineError> {
    let one = PadSet {
        id: port.to_owned(),
        pads: vec![pad.to_owned()],
    };
    let mut key: SpreadKey = unknowns(mesh, &one)?
        .into_iter()
        .map(|(u, w)| (u, w.to_bits()))
        .collect();
    key.sort_unstable();
    Ok(key)
}

/// Pad nodes (pads with identical spreads are one node) and the excitation
/// of each, plus each port's per-node weights.
struct Nodes {
    keys: Vec<SpreadKey>,
    weights: Vec<Vec<f64>>,
    /// Per port, the nodes of its positive and of its reference pads.
    sides: Vec<[Vec<usize>; 2]>,
}

fn nodes(mesh: &Mesh, ports: &[DcPort]) -> Result<Nodes, EngineError> {
    let mut index: BTreeMap<SpreadKey, usize> = BTreeMap::new();
    let mut keys = Vec::new();
    let mut entries: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut sides = Vec::new();
    for port in ports {
        let mut entry = Vec::new();
        let mut side = [Vec::new(), Vec::new()];
        for (s, (pads, sign)) in [(Some(&port.positive), 1.0), (port.reference.as_ref(), -1.0)]
            .into_iter()
            .enumerate()
        {
            let Some(pads) = pads else { continue };
            let share = sign / pads.pads.len() as f64;
            for pad in &pads.pads {
                let key = spread_key(mesh, &port.id, pad)?;
                let next = keys.len();
                let n = *index.entry(key.clone()).or_insert(next);
                if n == next {
                    keys.push(key);
                }
                entry.push((n, share));
                side[s].push(n);
            }
        }
        entries.push(entry);
        sides.push(side);
    }
    let weights = entries
        .into_iter()
        .map(|entry| {
            let mut w = vec![0.0; keys.len()];
            for (n, share) in entry {
                w[n] += share;
            }
            w
        })
        .collect();
    Ok(Nodes {
        keys,
        weights,
        sides,
    })
}

fn find(parent: &mut [usize], mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

/// Tied node groups: a tie port joins its positive nodes, and its reference
/// nodes. Returns each node's group (numbered in first-seen order) and the
/// group count.
fn tie_groups(ports: &[DcPort], nodes: &Nodes) -> (Vec<usize>, usize) {
    let mut parent: Vec<usize> = (0..nodes.keys.len()).collect();
    for (port, sides) in ports.iter().zip(&nodes.sides) {
        if !port.tie {
            continue;
        }
        for side in sides {
            for pair in side.windows(2) {
                let (a, b) = (find(&mut parent, pair[0]), find(&mut parent, pair[1]));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut number: BTreeMap<usize, usize> = BTreeMap::new();
    let mut group = Vec::with_capacity(parent.len());
    for n in 0..parent.len() {
        let root = find(&mut parent, n);
        let next = number.len();
        group.push(*number.entry(root).or_insert(next));
    }
    (group, number.len())
}

/// Per excitation, `(unknown, weight)` pairs ([`crate::circuit::solve_with_responses`]).
pub type Excitations = Vec<Vec<(u32, f64)>>;

/// The excitations to solve for `ports` and how to reduce their responses.
///
/// # Errors
/// A port pad that is not on the solved copper.
pub fn excitations(mesh: &Mesh, ports: &[DcPort]) -> Result<(Excitations, Plan), EngineError> {
    if !ports.iter().any(|p| p.tie) {
        let per_port = ports
            .iter()
            .map(|p| port_weights(mesh, p))
            .collect::<Result<_, _>>()?;
        return Ok((per_port, Plan::PerPort));
    }
    let nodes = nodes(mesh, ports)?;
    let (group, groups) = tie_groups(ports, &nodes);
    let per_node = nodes
        .keys
        .iter()
        .map(|key| {
            key.iter()
                .map(|&(u, bits)| (u, f64::from_bits(bits)))
                .collect()
        })
        .collect();
    Ok((
        per_node,
        Plan::PerPad {
            weights: nodes.weights,
            group,
            groups,
        },
    ))
}

/// Cholesky factor of a symmetric positive definite matrix, lower, row-major.
fn cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            let v = a[i][j] - dot;
            if i == j {
                if !(v > 0.0 && v.is_finite()) {
                    return None;
                }
                l[i][i] = v.sqrt();
            } else {
                l[i][j] = v / l[j][j];
            }
        }
    }
    Some(l)
}

/// `A^-1` from its Cholesky factor `l`.
fn inverse(l: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = l.len();
    // Column c of the inverse: L y = e_c, then L^T x = y; the inverse is
    // symmetric, so the columns are stored as rows.
    (0..n)
        .map(|c| {
            let mut y = vec![0.0; n];
            for i in 0..n {
                let e = if i == c { 1.0 } else { 0.0 };
                y[i] = (e - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
            }
            for i in (0..n).rev() {
                y[i] = (y[i] - (i + 1..n).map(|k| l[k][i] * y[k]).sum::<f64>()) / l[i][i];
            }
            y
        })
        .collect()
}

fn singular() -> EngineError {
    unsupported("the tied port pads do not give a positive definite pad network".into())
}

/// `R = C^T (S^T Z_p^-1 S)^-1 C` on the tied pad network.
fn tied(
    z_pad: &[Vec<f64>],
    weights: &[Vec<f64>],
    group: &[usize],
    groups: usize,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let y_pad = inverse(&cholesky(z_pad).ok_or_else(singular)?);
    let mut y_group = vec![vec![0.0; groups]; groups];
    for (a, row) in y_pad.iter().enumerate() {
        for (b, v) in row.iter().enumerate() {
            y_group[group[a]][group[b]] += v;
        }
    }
    let z_group = inverse(&cholesky(&y_group).ok_or_else(singular)?);
    let c: Vec<Vec<f64>> = weights
        .iter()
        .map(|w| {
            let mut g = vec![0.0; groups];
            for (n, v) in w.iter().enumerate() {
                g[group[n]] += v;
            }
            g
        })
        .collect();
    let quad = |x: &[f64], y: &[f64]| -> f64 {
        x.iter()
            .enumerate()
            .map(|(a, xa)| xa * (0..groups).map(|b| z_group[a][b] * y[b]).sum::<f64>())
            .sum()
    };
    Ok(c.iter()
        .map(|ci| c.iter().map(|cj| quad(ci, cj)).collect())
        .collect())
}

/// `R_dc` from the solver's `responses` to the [`excitations`], made
/// symmetric, with the asymmetry it had.
///
/// # Errors
/// Tied pads whose network is not positive definite.
pub fn matrix(plan: &Plan, responses: &[Vec<f64>]) -> Result<(Vec<Vec<f64>>, f64), EngineError> {
    let raw = match plan {
        Plan::PerPort => responses.to_vec(),
        Plan::PerPad {
            weights,
            group,
            groups,
        } => tied(responses, weights, group, *groups)?,
    };
    let n = raw.len();
    let (mut skew, mut scale) = (0.0f64, 0.0f64);
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            skew = skew.max((raw[i][j] - raw[j][i]).abs());
            scale = scale.max(raw[i][j].abs());
            out[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
        }
    }
    Ok((out, if scale > 0.0 { skew / scale } else { 0.0 }))
}

/// Operating-point voltage across each port, V.
///
/// # Errors
/// A port pad that is not on the solved copper.
pub fn voltages(mesh: &Mesh, ports: &[DcPort], voltages: &[f64]) -> Result<Vec<f64>, EngineError> {
    ports
        .iter()
        .map(|p| sources::across(mesh, &p.positive, p.reference.as_ref(), voltages))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_inverse_recovers_the_identity() {
        let a = vec![
            vec![4.0, 2.0, 0.6],
            vec![2.0, 5.0, 1.0],
            vec![0.6, 1.0, 3.0],
        ];
        let inv = inverse(&cholesky(&a).expect("spd"));
        for (i, row) in a.iter().enumerate() {
            for j in 0..3 {
                let v: f64 = row.iter().zip(&inv).map(|(x, col)| x * col[j]).sum();
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((v - e).abs() < 1e-14, "{i} {j} {v}");
            }
        }
        assert!(cholesky(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_none());
    }

    #[test]
    fn tying_two_pads_of_a_diagonal_network_puts_them_in_parallel() {
        // Two pads, each 2 ohm to ground, no coupling; one tie port over both.
        let z = vec![vec![2.0, 0.0], vec![0.0, 2.0]];
        let r = tied(&z, &[vec![0.5, 0.5]], &[0, 0], 1).expect("tied");
        assert!((r[0][0] - 1.0).abs() < 1e-15);
    }
}
