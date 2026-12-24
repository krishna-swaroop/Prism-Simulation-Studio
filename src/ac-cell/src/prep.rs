//! The circuit's elements before the solve: the section network's
//! elements, reduced by the circuit passes ([`crate::circuit`]).

use crate::cells::Cells;
use crate::circuit::Val;
use crate::material::Stack;
use crate::network::Winding;
use crate::solve::{Cav, Group, Kind, Post, cell_branches};
use crate::structure::Structure;
use sim_numerics::sparse::SparseError;

/// A leaf admittance of the prepared circuit: a branch kind, or an arm's
/// inductance `L_k` (its one leg's group).
pub(crate) enum Leaf {
    Kind(Kind),
    Arm(Group),
}

impl Leaf {
    /// Whether it conducts at DC: all but the cavities' shunts.
    pub(crate) fn conducts(&self) -> bool {
        !matches!(self, Self::Kind(Kind::Shunt { .. }))
    }
}

/// Coupled via groups: their posts and partial inductance matrix.
pub(crate) type Vias = Vec<(Vec<usize>, Vec<Vec<f64>>)>;

/// The elements, prepared.
pub(crate) struct Prep {
    pub branches: Vec<(Vec<(u32, f64)>, Kind)>,
    pub stacks: Vec<Stack>,
    pub leaves: Vec<Leaf>,
    /// Coupled via groups (two or more live posts) and their inductance.
    pub vias: Vias,
    /// Each prepared node's unknown (`u32::MAX`: none).
    pub index: Vec<u32>,
    pub unknowns: usize,
    /// Per post, its winding on the prepared nodes (empty: removed).
    pub inc: Vec<Winding>,
    /// Each structure node's prepared node.
    pub alias: Vec<u32>,
}

/// What the preparation reads.
pub(crate) struct Parts<'a> {
    pub cells: &'a Cells,
    pub s: &'a Structure,
    pub posts: &'a [Post],
    pub ports: usize,
    pub at: &'a [[u32; 2]],
    pub chains: &'a [(Vec<usize>, f64)],
    pub stack: &'a crate::solve::StackFn<'a>,
    /// The frequency (Hz) at which the joins' shorts are judged (`None`:
    /// none shorted).
    pub short_at: Option<f64>,
}

/// Whether a lateral of `kind` is a short at `f`: its plate's mutual
/// impedance below the cut (`|Zm| < 1e-5 |Zs|`), so its nodes are
/// merged.
fn shorted(kind: &Kind, f: f64, stack: &crate::solve::StackFn<'_>) -> bool {
    let Kind::Lateral { pair, upper, .. } = *kind else {
        return false;
    };
    let w = std::f64::consts::TAU * f;
    stack(pair[0], pair[1]).is_some_and(|s| {
        let (zs, zm) = crate::series::metal(&s, usize::from(!upper), w);
        zm.norm() == 0.0 && zs.norm() > 0.0
    })
}

/// The plates (cavity and side) the joins use, sorted, each once: what
/// [`short_key`] judges.
#[must_use]
pub(crate) fn plates(s: &Structure) -> Vec<([usize; 2], bool)> {
    let mut plates: Vec<([usize; 2], bool)> = cell_branches(s)
        .iter()
        .filter_map(|(_, k)| match *k {
            Kind::Lateral { pair, upper, .. } => Some((pair, upper)),
            _ => None,
        })
        .collect();
    plates.sort_unstable();
    plates.dedup();
    plates
}

/// The joins' short state at `f`, per plate of [`plates`]: the circuit is
/// prepared again when it changes.
#[must_use]
pub(crate) fn short_key(
    plates: &[([usize; 2], bool)],
    stack: &crate::solve::StackFn<'_>,
    f: f64,
) -> Vec<bool> {
    plates
        .iter()
        .map(|&(pair, upper)| {
            let k = Kind::Lateral {
                pair,
                upper,
                k: 1.0,
            };
            shorted(&k, f, stack)
        })
        .collect()
}

/// The coupled via groups of `posts` with their inductance, and the posts
/// standing alone (rods).
fn via_groups(x: &Parts, live: &dyn Fn(usize) -> bool) -> (Vias, Vec<usize>) {
    let (mut vias, mut single) = (Vec::new(), Vec::new());
    for g in crate::vias::groups(x.posts, x.ports) {
        let keep: Vec<usize> = (0..g.len()).filter(|&i| live(g[i])).collect();
        match keep[..] {
            [] => {}
            [i] if g.len() == 1 => single.push(g[i]),
            _ => {
                let l = crate::vias::inductance(x.posts, &g);
                let sub = keep
                    .iter()
                    .map(|&a| keep.iter().map(|&b| l[a][b]).collect())
                    .collect();
                vias.push((keep.iter().map(|&i| g[i]).collect(), sub));
            }
        }
    }
    (vias, single)
}

/// The arms' inductances as leaves (`L_k`, or an open), with the stacks
/// they use.
fn arms(x: &Parts, leaves: &mut Vec<Leaf>) -> (Vec<([u32; 4], Val)>, Vec<Stack>) {
    let none = crate::structure::Half {
        l: 0.0,
        w: 1.0,
        p: 0.0,
        f: 1.0,
    };
    let mut stacks: Vec<Stack> = Vec::new();
    let mut at: std::collections::HashMap<[usize; 2], Option<usize>> = Default::default();
    let mut out = Vec::new();
    for arm in &x.s.sn.arms {
        let id = *at.entry(arm.layers).or_insert_with(|| {
            (x.stack)(arm.layers[0], arm.layers[1]).map(|st| {
                stacks.push(st);
                stacks.len() - 1
            })
        });
        let l = match (arm.half, id) {
            (Some(h), Some(id)) => {
                let st = &stacks[id];
                leaves.push(Leaf::Arm(Group {
                    cavs: vec![Cav {
                        stack: id,
                        k: h.l / h.w,
                        l: crate::series::leg_inductance(
                            st,
                            &[h, none],
                            crate::series::fringe_depth(st),
                            true,
                        ),
                        layers: arm.layers,
                    }],
                    links: Vec::new(),
                }));
                Val::Leaf(leaves.len() as u32 - 1)
            }
            _ => Val::Zero,
        };
        out.push((arm.nodes, l));
    }
    (out, stacks)
}

/// The group connections on the prepared nodes: each a fixed conductance
/// on its two chains' winding difference (a tie whose chain the passes
/// removed is left out).
fn group_branches(
    x: &Parts,
    out: &[Option<Vec<[u32; 2]>>],
    signs: &[(Vec<[u32; 2]>, f64)],
) -> Vec<(Vec<(u32, f64)>, Kind)> {
    let ys = x.s.tie_steps.iter().map(|t| t.1);
    let mut res = Vec::new();
    for (k, y) in ys.enumerate().take(out.len() / 2) {
        let (Some(u), Some(v)) = (&out[2 * k], &out[2 * k + 1]) else {
            continue;
        };
        let mut acc: std::collections::HashMap<u32, f64> = Default::default();
        for (st, sign) in [(u, signs[2 * k].1), (v, signs[2 * k + 1].1)] {
            for &[a, b] in st {
                *acc.entry(a).or_default() += sign;
                *acc.entry(b).or_default() -= sign;
            }
        }
        let mut w: Vec<(u32, f64)> = acc.into_iter().filter(|e| e.1 != 0.0).collect();
        w.sort_unstable_by_key(|e| e.0);
        if !w.is_empty() {
            res.push((w, Kind::Fixed { y }));
        }
    }
    res
}

/// Per post, its steps and direction: its sections in the network, else
/// its two nodes as one step.
fn post_steps(x: &Parts) -> Vec<(Vec<[u32; 2]>, f64)> {
    x.posts
        .iter()
        .zip(x.at)
        .map(|(p, a)| {
            crate::solve::locate(x.cells, p.centre)
                .and_then(|leaf| crate::network::steps(&x.s.sn, leaf, p.layers))
                .unwrap_or_else(|| (vec![*a], 1.0))
        })
        .collect()
}

/// The section network's elements, reduced by the circuit passes.
///
/// # Errors
/// A transformer left unabsorbed.
pub(crate) fn passes(x: &Parts) -> Result<Prep, SparseError> {
    let mut leaves = Vec::new();
    let mut ones = Vec::new();
    let mut ties = Vec::new();
    for (terms, kind) in cell_branches(x.s) {
        if let [(a, _), (b, _)] = terms[..] {
            if x.short_at.is_some_and(|f| shorted(&kind, f, x.stack)) {
                ties.push([a, b]);
                continue;
            }
            leaves.push(Leaf::Kind(kind));
            ones.push(([a, b], Val::Leaf(leaves.len() as u32 - 1)));
        }
    }
    let (arms, stacks) = arms(x, &mut leaves);
    let steps = post_steps(x);
    // the group connections' chains ride the passes as steps of their own
    let tie_steps: Vec<(Vec<[u32; 2]>, f64)> =
        x.s.tie_steps
            .iter()
            .flat_map(|([u, v], _)| [(u.clone(), 1.0), (v.clone(), -1.0)])
            .collect();
    let mut strings: Vec<(Vec<usize>, bool)> = crate::vias::groups(x.posts, x.ports)
        .into_iter()
        .map(|g| (g, false))
        .collect();
    strings.extend(x.chains.iter().map(|(p, _)| (p.clone(), true)));
    let dc = leaves.iter().map(Leaf::conducts).collect();
    let out = crate::circuit::prepare(crate::circuit::Input {
        nodes: x.s.nodes,
        ones,
        arms,
        steps: steps
            .iter()
            .chain(&tie_steps)
            .map(|s| s.0.clone())
            .collect(),
        strings,
        ties,
        dc,
    })
    .map_err(SparseError::Backend)?;
    let inc: Vec<Winding> = out
        .steps
        .iter()
        .zip(&steps)
        .map(|(st, (_, sign))| {
            st.as_ref()
                .and_then(|st| crate::network::winding(st, *sign))
                .unwrap_or_default()
        })
        .collect();
    for (c, (posts, _)) in x.chains.iter().enumerate() {
        if posts.iter().any(|&p| inc[p].is_empty()) {
            return Err(SparseError::Backend(format!(
                "passes: port {c}'s string was removed"
            )));
        }
    }
    let mut branches: Vec<(Vec<(u32, f64)>, Kind)> = Vec::new();
    for ([a, b], v) in out.ones {
        branches.push((vec![(a, 1.0), (b, -1.0)], Kind::Net(v)));
    }
    for (t, v) in out.twos {
        let u = vec![(t[0], 1.0), (t[1], -1.0), (t[2], -1.0), (t[3], 1.0)];
        branches.push((u, Kind::Net(v)));
    }
    branches.extend(group_branches(x, &out.steps[steps.len()..], &tie_steps));
    let (vias, single) = via_groups(x, &|k| !inc[k].is_empty());
    for k in single {
        branches.push((inc[k].clone(), Kind::Barrel { post: k }));
    }
    Ok(Prep {
        branches,
        stacks,
        leaves,
        vias,
        index: out.index,
        unknowns: out.unknowns,
        inc,
        alias: out.alias,
    })
}

/// Each port chain's column: its posts' windings, signed, on their unknowns.
pub(crate) fn port_columns(
    chains: &[(Vec<usize>, f64)],
    inc: &[Vec<(u32, f64)>],
    index: &[u32],
) -> Vec<Vec<(usize, sim_numerics::Complex64)>> {
    chains
        .iter()
        .map(|(posts, sign)| {
            let mut acc: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
            for &k in posts {
                for &(n, s) in &inc[k] {
                    if index[n as usize] != u32::MAX {
                        *acc.entry(index[n as usize] as usize).or_default() += s * sign;
                    }
                }
            }
            acc.into_iter()
                .filter(|(_, v)| *v != 0.0)
                .map(|(i, v)| (i, sim_numerics::Complex64::new(v, 0.0)))
                .collect()
        })
        .collect()
}
