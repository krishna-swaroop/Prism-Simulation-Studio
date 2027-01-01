//! Barrels as strips round their walls.
//!
//! Current that arrives on one side of a barrel has to go round it, in the
//! copper, to use the other. A barrel tied into one node would let it cross
//! for nothing and read a loop's inductance low.

use super::{COPPER_SIGMA, COPPER_THICKNESS, Circuit, Inner, LEAD, Link, text};
use board_model::model::{Barrel, BoardModel};
use board_model::poly::Rect;
use dc_grid::circuit::Plating;
use dc_grid::cutcell::cell_rect;
use dc_grid::mesh::Mesh;
use peec_loop::kernel::{Axis, Bar};
use peec_loop::multiport::Skin;
use peec_loop::region::NM;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Strips a wall is cut into.
const STRIPS: usize = 8;
/// Side of the squares the copper is looked up by (nm).
const SQUARE: f64 = 0.8e6;
/// A strip joins copper no farther from it than this (nm).
const REACH: f64 = 0.05e6;

/// The pieces of copper by plane and place.
pub(super) struct Places<'a> {
    mesh: &'a Mesh,
    at: BTreeMap<(usize, [i64; 2]), Vec<(usize, Rect)>>,
}

fn square(p: [f64; 2]) -> [i64; 2] {
    p.map(|v| (v / SQUARE).floor() as i64)
}

impl<'a> Places<'a> {
    pub(super) fn new(mesh: &'a Mesh) -> Self {
        let mut at: BTreeMap<(usize, [i64; 2]), Vec<(usize, Rect)>> = BTreeMap::new();
        for (k, f) in mesh.fragments.iter().enumerate() {
            let r = cell_rect(&mesh.grid, f.level, f.cell);
            let (lo, hi) = (square([r.min_x, r.min_y]), square([r.max_x, r.max_y]));
            for i in lo[0]..=hi[0] {
                for j in lo[1]..=hi[1] {
                    let here = at.entry((f.plane as usize, [i, j])).or_default();
                    here.push((k, r));
                }
            }
        }
        Self { mesh, at }
    }

    /// Width of piece `f`'s cell (m).
    fn wide(&self, f: usize) -> f64 {
        let cell = self.mesh.grid.at(self.mesh.fragments[f].level);
        (cell.dx_m * cell.dy_m).sqrt()
    }

    /// The piece on one of `planes` whose cell has the point `p` (nm), or is
    /// next to it.
    pub(super) fn nearest(&self, planes: &[usize], p: [f64; 2]) -> Option<usize> {
        let all = planes.iter().filter_map(|&l| self.at.get(&(l, square(p))));
        let far = |&(k, r): &(usize, Rect)| {
            let dx = (r.min_x - p[0]).max(p[0] - r.max_x).max(0.0);
            let dy = (r.min_y - p[1]).max(p[1] - r.max_y).max(0.0);
            let m = self.mesh.fragments[k].point_m;
            let own = (m[0] * NM - p[0]).hypot(m[1] * NM - p[1]);
            (k, dx.hypot(dy), own)
        };
        let near = all.flatten().map(far).filter(|x| x.1 < REACH);
        let first = near.min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)));
        first.map(|x| x.0)
    }
}

/// A cell's potential is that of the copper this far from a well in its
/// middle, over its width (Peaceman 1978, doi 10.2118/6893-PA).
const WELL: f64 = 0.198;

/// Of a plane's foil (ohm per square).
fn sheet_of(model: &BoardModel, plane: usize) -> f64 {
    let foil = model.conductor(&model.planes[plane].slice_key);
    let thick = foil.and_then(|c| c.thickness_m);
    1.0 / (COPPER_SIGMA * thick.unwrap_or(COPPER_THICKNESS))
}

impl Circuit {
    /// Adds every barrel, each strip joined to the copper on its own side.
    pub(super) fn barrels(
        &mut self,
        model: &BoardModel,
        mesh: &Mesh,
        plating: &Plating,
    ) -> Result<(), String> {
        let places = Places::new(mesh);
        for barrel in &model.barrels {
            self.barrel(model, &places, (barrel, plating))?;
        }
        Ok(())
    }

    fn barrel(
        &mut self,
        model: &BoardModel,
        places: &Places,
        (barrel, plating): (&Barrel, &Plating),
    ) -> Result<(), String> {
        let Some(wall) = &barrel.wall else {
            return Ok(());
        };
        let own = barrel.electrics.as_ref().and_then(|e| e.plating_m);
        let t = own
            .or(plating.override_thickness_m)
            .or(barrel.plating_m)
            .unwrap_or(plating.default_thickness_m);
        let rho = plating.resistivity_ohm_m;
        let w = wall.bounds;
        let centre = [0.5 * (w.min_x + w.max_x), 0.5 * (w.min_y + w.max_y)];
        let drill = 0.5 * (w.max_x - w.min_x);
        let mid = barrel.radius_m + 0.5 * t;
        // a flat strip is as far from itself as a square bar half as wide
        let half = 0.125 * TAU * mid / STRIPS as f64;
        let area = TAU * mid * t / STRIPS as f64;
        // the barrel's layers, from the top, each with its planes
        let layers: Vec<(f64, Vec<usize>)> = barrel
            .slices
            .iter()
            .filter_map(|slice| {
                let z = -model.conductor(slice)?.mid_depth_m;
                let on = |p: &usize| {
                    let plane = &model.planes[*p];
                    plane.net_key == barrel.net_key && &plane.slice_key == slice
                };
                Some((z, (0..model.planes.len()).filter(on).collect()))
            })
            .collect();
        // the copper each strip meets, layer by layer; strips that meet the
        // same are one
        let mut groups: Vec<(Vec<Option<usize>>, Vec<[f64; 2]>)> = Vec::new();
        for k in 0..STRIPS {
            let (s, c) = (TAU * (k as f64 + 0.5) / STRIPS as f64).sin_cos();
            let on_wall = [centre[0] + drill * c, centre[1] + drill * s];
            let at = [centre[0] / NM + mid * c, centre[1] / NM + mid * s];
            let meets: Vec<Option<usize>> = layers
                .iter()
                .map(|(_, planes)| places.nearest(planes, on_wall))
                .collect();
            match groups.iter_mut().find(|g| g.0 == meets) {
                Some(g) => g.1.push(at),
                None => groups.push((meets, vec![at])),
            }
        }
        for (meets, strips) in groups {
            let n = strips.len() as f64;
            let at = [0, 1].map(|k| strips.iter().map(|s| s[k]).sum::<f64>() / n);
            // a square as far from itself as the strips are from each other:
            // along the arc, and the whole ring at last
            let half = if strips.len() == STRIPS {
                0.8472 * mid
            } else {
                half * n
            };
            let mut above: Option<(usize, f64)> = None;
            for ((z, _), f) in layers.iter().zip(meets) {
                let Some(f) = f else { continue };
                let copper = places.mesh.unknown_of[f] as usize;
                let from = places.mesh.fragments[f].point_m;
                let plane = places.mesh.fragments[f].plane as usize;
                let away = if strips.len() == STRIPS {
                    WELL * places.wide(f)
                } else {
                    (from[0] - centre[0] / NM).hypot(from[1] - centre[1] / NM)
                };
                let sector = TAU * n / STRIPS as f64;
                let way = sheet_of(model, plane) * (away * NM / drill).ln().max(0.0) / sector;
                let wall = self.nodes;
                self.nodes += 1;
                self.links.push(Link {
                    a: copper,
                    b: wall,
                    r: way.max(LEAD),
                    element: None,
                    skin: None,
                });
                let node = self.leads(wall, (from, at), (*z, 2.0 * half))?;
                if let Some((up, top)) = above {
                    let min = [at[0] - half, at[1] - half, z.min(top)];
                    let max = [at[0] + half, at[1] + half, z.max(top)];
                    // from the lower end to the upper
                    let (a, b) = if *z < top { (node, up) } else { (up, node) };
                    self.links.push(Link {
                        a,
                        b,
                        r: rho * (top - z).abs() / (n * area),
                        element: Some(Bar::new(min, max, Axis::Z).map_err(text)?.into()),
                        skin: Some(Inner {
                            skin: Skin::wall(t, rho),
                            counted: 1.0 / 3.0,
                        }),
                    });
                }
                above = Some((node, *z));
            }
        }
        Ok(())
    }
}
