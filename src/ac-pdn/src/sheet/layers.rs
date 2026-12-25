//! Which triangles of the mesh each layer has copper on.

use super::plan::{NONE, Plan};
use crate::assembly::Gap;
use crate::kernel::curve::Curve;
use crate::kernel::region::{Clause, Region, scale_of};
use crate::kernel::shape::Conductor;
use crate::policy::COPPER_THICKNESS;
use pi_board::material::Stack;

/// The copper layers from the top and the cavities between them.
pub struct Layers {
    pub slices: Vec<String>,
    /// The layer of each conductor.
    pub of: Vec<usize>,
    /// Between layer `c` and the next.
    pub cavities: Vec<Stack>,
    pub thickness: Vec<f64>,
}

impl Layers {
    /// # Errors
    /// Neighbouring layers without a known gap.
    pub fn new(planes: &[(String, String)], gaps: &[Gap]) -> Result<Self, String> {
        let mut slices: Vec<String> = Vec::new();
        let mut of = Vec::new();
        for (slice, _) in planes {
            if slices.last() != Some(slice) {
                slices.push(slice.clone());
            }
            of.push(slices.len() - 1);
        }
        let between = |c: usize| {
            let found = gaps
                .iter()
                .find(|g| (of[g.upper], of[g.lower]) == (c, c + 1));
            found
                .map(|g| g.stack.clone())
                .ok_or(format!("no gap between {} and {}", slices[c], slices[c + 1]))
        };
        let cavities: Vec<Stack> = (0..slices.len().saturating_sub(1))
            .map(between)
            .collect::<Result<_, _>>()?;
        let thickness = (0..slices.len())
            .map(|l| {
                let above = l.checked_sub(1).and_then(|c| cavities[c].thickness[1]);
                let below = cavities.get(l).and_then(|c| c.thickness[0]);
                above.or(below).unwrap_or(COPPER_THICKNESS)
            })
            .collect();
        Ok(Self {
            slices,
            of,
            cavities,
            thickness,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.slices.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// The widest triangle without copper on layer `l` that tells the field
    /// between two planes.
    fn widest(&self, l: usize) -> f64 {
        let beside = [l.checked_sub(1), Some(l)].into_iter().flatten();
        let heights = beside.filter_map(|c| self.cavities.get(c).map(|s| s.h));
        2.5 * heights.fold(f64::INFINITY, f64::min)
    }

    /// Whether a triangle has no copper on any layer and is too wide for the
    /// field between them to be told.
    #[must_use]
    pub fn is_through(&self, (plan, missing): (&Plan, &[Vec<bool>]), t: usize) -> bool {
        let least = (0..self.len()).map(|l| self.widest(l)).fold(f64::INFINITY, f64::min);
        missing.iter().all(|m| m[t]) && plan.area[t] > 0.43 * least * least
    }

    /// The size a triangle must have where some layers have copper and others
    /// not, if it is wider.
    #[must_use]
    pub fn too_wide(&self, (plan, missing): (&Plan, &[Vec<bool>]), t: usize) -> Option<f64> {
        if missing.iter().all(|m| m[t]) {
            return None;
        }
        let open = (0..self.len()).filter(|&l| missing[l][t]);
        let least = open.map(|l| self.widest(l)).fold(f64::INFINITY, f64::min);
        (plan.area[t] > 0.75 * least * least).then_some(least)
    }

    /// The copper edges of each layer.
    #[must_use]
    pub fn edges(&self, conductors: &[Conductor], threads: usize) -> Vec<Vec<Curve>> {
        let scale = scale_of(conductors);
        let all: Vec<usize> = (0..conductors.len()).collect();
        let one = |&k: &usize| {
            let clause = Clause {
                all: vec![k],
                ..Clause::default()
            };
            Region::union_of(conductors, &[clause], scale).curves
        };
        let found = crate::kernel::cut::par_map_items(&all, threads, &one);
        let mut out = vec![Vec::new(); self.len()];
        for (k, c) in found.into_iter().enumerate() {
            out[self.of[k]].extend(c);
        }
        out
    }

    /// Per layer, whether each triangle lacks copper there. Triangles that no
    /// copper edge parts are alike, so one of them is asked.
    #[must_use]
    pub fn missing(&self, plan: &Plan, conductors: &[Conductor]) -> Vec<Vec<bool>> {
        let mut part = vec![NONE; plan.t.len()];
        let mut largest: Vec<usize> = Vec::new();
        for first in 0..plan.t.len() {
            if part[first] != NONE {
                continue;
            }
            let n = largest.len() as u32;
            part[first] = n;
            let (mut queue, mut best) = (vec![first], first);
            while let Some(t) = queue.pop() {
                if plan.area[t] > plan.area[best] {
                    best = t;
                }
                for e in plan.t2e[t].map(|e| e as usize) {
                    if plan.rim[e] {
                        continue;
                    }
                    for o in plan.e2t[e] {
                        if o != NONE && part[o as usize] == NONE {
                            part[o as usize] = n;
                            queue.push(o as usize);
                        }
                    }
                }
            }
            largest.push(best);
        }
        (0..self.len())
            .map(|l| {
                let mine: Vec<&Conductor> = (0..conductors.len())
                    .filter(|&k| self.of[k] == l)
                    .map(|k| &conductors[k])
                    .collect();
                let open: Vec<bool> = largest
                    .iter()
                    .map(|&t| !mine.iter().any(|c| c.contains(plan.centre(t))))
                    .collect();
                part.iter().map(|&n| open[n as usize]).collect()
            })
            .collect()
    }
}
