//! Which copper lies between each part and the first plane
//! ([`crate::padpath`]), read from the board.
//!
//! The pads, the tracks and the barrels are the board's own: a via in the
//! pad and a via at the end of a short track are the same case. Parts of up
//! to [`TOGETHER`] pads are solved whole. In larger ones each group of pads
//! on shared barrels is solved with the nearest pads of the other net, as the
//! plane under them ends their coupling within a few heights.

use crate::board::Barrel;
use crate::kernel::curve::{Pt, dist};
use crate::kernel::shape::Conductor;
use crate::padpath::{Foot, PadPath, Terminal};
use pi_board as cell;

/// Most pads of a part solved in one piece.
const TOGETHER: usize = 8;

/// A pad path and the chains it adds to, one per crossing barrel.
pub struct Zone {
    pub path: PadPath,
    pub chains: Vec<usize>,
}

/// Where a chain ends under its part.
#[derive(Clone, Copy, Debug)]
pub struct End {
    pub barrel: usize,
    /// The first plane, the plane across its cavity and the clearance.
    pub plane: usize,
    pub next: usize,
    pub hole: f64,
}

/// A pad and the barrels its copper reaches.
pub struct Reach {
    pub on: usize,
    pub bounds: [Pt; 2],
    pub barrels: Vec<usize>,
    /// Its copper is a plane.
    pub pour: bool,
}

pub struct Copper<'a> {
    pub layers: &'a [(String, String)],
    pub conductors: &'a [Conductor],
    pub barrels: &'a [Barrel],
    pub stack: &'a [board_model::model::ConductorSlice],
}

/// The box of a pad's copper, m.
pub fn bounds(pad: &[Vec<Vec<[f64; 2]>>]) -> [Pt; 2] {
    let mut b = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
    for p in pad.iter().flatten().flatten() {
        for k in 0..2 {
            b[0][k] = b[0][k].min(p[k] * cell::rail::NM);
            b[1][k] = b[1][k].max(p[k] * cell::rail::NM);
        }
    }
    b
}

fn centre(b: &[Pt; 2]) -> Pt {
    [0, 1].map(|k| 0.5 * (b[0][k] + b[1][k]))
}

impl Copper<'_> {
    /// Depth and thickness of conductor `k`'s slice.
    fn slice(&self, k: usize) -> Option<(f64, f64)> {
        let s = self.stack.iter().find(|s| s.key == self.layers[k].0)?;
        Some((s.mid_depth_m, s.thickness_m?))
    }

    /// The dielectric between the slices of two conductors.
    fn between(&self, a: usize, b: usize) -> Option<f64> {
        let ((za, ta), (zb, tb)) = (self.slice(a)?, self.slice(b)?);
        Some((za - zb).abs() - 0.5 * (ta + tb)).filter(|h| *h > 0.0)
    }

    /// Radius of a barrel's land on the slice of plane `k`.
    fn land(&self, b: &Barrel, k: usize) -> f64 {
        let own = (0..self.layers.len())
            .find(|&o| self.layers[o].0 == self.layers[k].0 && self.layers[o].1 == b.net);
        let step = 10e-6;
        let mut r = b.r;
        if let Some(c) = own.map(|o| &self.conductors[o]) {
            let on = |r: f64| {
                (0..8).all(|i| {
                    let t = std::f64::consts::TAU * f64::from(i) / 8.0;
                    c.contains([b.centre[0] + r * t.cos(), b.centre[1] + r * t.sin()])
                })
            };
            while r < 10.0 * b.r && on(r + step) {
                r += step;
            }
        }
        r
    }

    /// The zones of a part whose `near` pads' barrels carry `chains`.
    ///
    /// # Errors
    /// Why the path between pads and planes is not modelled.
    pub fn zones(
        &self,
        (near, far): (&[Reach], &[Reach]),
        chains: &[(usize, End)],
    ) -> Result<Vec<Zone>, String> {
        let near: Vec<&Reach> = near
            .iter()
            .filter(|p| {
                p.barrels
                    .iter()
                    .any(|b| chains.iter().any(|c| c.1.barrel == *b))
            })
            .collect();
        let far: Vec<&Reach> = far.iter().filter(|p| !p.barrels.is_empty()).collect();
        let on = near.first().ok_or("no pad reaches its barrels")?.on;
        if far.is_empty() {
            return Err("no pad of the other net reaches a barrel".into());
        }
        let slice = &self.layers[on].0;
        if near
            .iter()
            .chain(&far)
            .any(|p| self.layers[p.on].0 != *slice)
        {
            return Err("its pads are on several layers".into());
        }
        let groups = if near.len() + far.len() <= TOGETHER {
            vec![near]
        } else {
            by_barrel(near)
        };
        groups
            .iter()
            .map(|g| {
                let mut others: Vec<&Reach> = if g.len() + far.len() <= TOGETHER {
                    far.clone()
                } else {
                    g.iter()
                        .filter_map(|p| {
                            let d = |q: &Reach| dist(centre(&q.bounds), centre(&p.bounds));
                            far.iter().min_by(|a, b| d(a).total_cmp(&d(b))).copied()
                        })
                        .collect()
                };
                others.sort_by(|a, b| {
                    a.bounds
                        .partial_cmp(&b.bounds)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                others.dedup_by(|a, b| a.bounds == b.bounds);
                self.zone((g, &others), chains)
            })
            .collect()
    }

    fn zone(
        &self,
        (near, far): (&[&Reach], &[&Reach]),
        chains: &[(usize, End)],
    ) -> Result<Zone, String> {
        let mine: Vec<&(usize, End)> = chains
            .iter()
            .filter(|c| near.iter().any(|p| p.barrels.contains(&c.1.barrel)))
            .collect();
        let first = mine.first().ok_or("no barrel")?.1;
        if mine
            .iter()
            .any(|c| (c.1.plane, c.1.next) != (first.plane, first.next))
        {
            return Err("its barrels cross different planes first".into());
        }
        let on = near[0].on;
        let thin = "the stack gives no depth or thickness";
        let height = self.between(on, first.plane).ok_or(thin)?;
        let cavity = self.between(first.plane, first.next).ok_or(thin)?;
        let thickness = [on, first.plane].map(|k| self.slice(k).map(|s| s.1));
        let [Some(pad), Some(plane)] = thickness else {
            return Err(thin.into());
        };
        let feet = mine
            .iter()
            .map(|(_, e)| {
                let b = &self.barrels[e.barrel];
                Foot {
                    centre: b.centre,
                    r: b.r,
                    hole: (e.hole > 0.0).then(|| (e.hole, self.land(b, e.plane).min(e.hole))),
                }
            })
            .collect();
        let mut landed: Vec<usize> = far.iter().flat_map(|p| p.barrels.clone()).collect();
        landed.sort_unstable();
        landed.dedup();
        let landed = landed.iter().map(|&b| Foot {
            centre: self.barrels[b].centre,
            r: self.barrels[b].r,
            hole: None,
        });
        let side = |pads: &[&Reach], feet: Vec<Foot>| {
            let pads: Vec<[Pt; 2]> = pads.iter().map(|p| p.bounds).collect();
            (pads, feet)
        };
        let ends = [side(near, feet), side(far, landed.collect())];
        let window = window(&ends);
        let mut copper = [on, far[0].on].map(|k| self.conductors[k].within(&window));
        let [a, b] = ends;
        let [ca, cb] = &mut copper;
        let terminal = |c: &mut Conductor, (pads, feet)| Terminal {
            copper: std::mem::replace(c, Conductor::new(Vec::new())),
            pads,
            feet,
        };
        Ok(Zone {
            path: PadPath {
                sides: [terminal(ca, a), terminal(cb, b)],
                height,
                cavity,
                thickness: [pad, plane],
            },
            chains: mine.iter().map(|c| c.0).collect(),
        })
    }
}

/// The pads grouped by the barrels they share.
fn by_barrel(pads: Vec<&Reach>) -> Vec<Vec<&Reach>> {
    let mut out: Vec<Vec<&Reach>> = Vec::new();
    for p in pads {
        let shares = |g: &Vec<&Reach>| {
            g.iter()
                .any(|q| q.barrels.iter().any(|b| p.barrels.contains(b)))
        };
        let (joined, mut rest): (Vec<_>, Vec<_>) = out.into_iter().partition(shares);
        let mut g: Vec<&Reach> = joined.into_iter().flatten().collect();
        g.push(p);
        rest.push(g);
        out = rest;
    }
    out
}

/// The box of the pads and barrels, with room for a land round each barrel.
fn window(ends: &[(Vec<[Pt; 2]>, Vec<Foot>); 2]) -> [Pt; 2] {
    let mut b = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
    let mut take = |p: Pt, r: f64| {
        for k in 0..2 {
            b[0][k] = b[0][k].min(p[k] - r);
            b[1][k] = b[1][k].max(p[k] + r);
        }
    };
    for (pads, feet) in ends {
        pads.iter().flatten().for_each(|p| take(*p, 1e-6));
        feet.iter().for_each(|f| take(f.centre, 4.0 * f.r));
    }
    b
}
