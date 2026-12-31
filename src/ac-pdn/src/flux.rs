//! The flux that currents in a board's copper drive through each other.
//!
//! Every current is an element with a partial inductance ([`peec_loop::kernel`]).
//! Of two near ones the closed form is kept; a box of far ones acts as
//! currents at a few Chebyshev points that stand for it.

use crate::kernel::cut::par_map_items;
use crate::policy::MU0;
use peec_loop::kernel::{Axis, Bar, Element, evaluate};
use std::collections::HashMap;

/// Points of a box along each way that stand for what is in it.
const POINTS: [usize; 3] = [4, 4, 3];
const LEAF: usize = 24;
/// A box is seen as its points from further off than this many of its radii.
const FAR: f64 = 1.7;
/// Two elements are points to each other past this many of their sizes.
const APART: f64 = 5.0;
/// Two elements are a few points each past this many; nearer, the closed form.
const BESIDE: f64 = 1.5;
/// Targets one thread takes at a time.
const RUN: usize = 256;

/// A current element as others far off see it.
#[derive(Clone, Copy)]
struct Source {
    /// Its place in the caller's list.
    name: u32,
    at: [f64; 3],
    size: f64,
    long: f64,
    /// Gauss points, two along the current and two across.
    few: [[f64; 3]; 4],
}

struct Node {
    range: (usize, usize),
    centre: [f64; 3],
    radius: f64,
    /// Chebyshev points along each way.
    ways: [Vec<f64>; 3],
    parts: Option<(usize, usize)>,
}

/// Which others a target sees one by one and which boxes as points.
#[derive(Default)]
struct Seen {
    /// With the inductance and its slope as the target rises.
    near: Vec<(u32, f32, f32)>,
    far: Vec<u32>,
}

/// The currents along one axis.
struct Along {
    sources: Vec<Source>,
    nodes: Vec<Node>,
    seen: Vec<Seen>,
}

/// The flux through every element from the currents in all.
///
/// Sheets of one foil lie far closer together than anything else does: to
/// others they are one at their mean height with a slope for how far from it
/// each is, and only what is next to them needs more.
pub struct Flux {
    /// Per foil.
    foils: Foils,
    /// Each element's foil and its height over the foil's middle (m).
    of: Vec<(u32, f64)>,
    /// Per element others near it and what their pair has besides their
    /// foils'.
    besides: Vec<Vec<(u32, f32)>>,
}

/// Elements that lie apart from each other.
struct Foils {
    axes: Vec<Along>,
    count: usize,
    threads: usize,
}

/// Sheets as close as this (m) may be of one foil.
const FOIL: f64 = 50e-6;
/// Two foils tell each other's sheets apart up to this many of the sheets'
/// distances, and where their cells touch.
const TELLS: f64 = 10.0;

impl Flux {
    /// Of `elements`, by their place in the list; one without geometry has
    /// no flux.
    ///
    /// # Errors
    /// A pair the kernel cannot take.
    pub fn new(elements: &[Option<Element>], threads: usize) -> Result<Self, String> {
        // sheets of a foil follow each other
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for k in 0..elements.len() {
            let first = groups.last().map(|g| g[0]);
            let same = first.is_some_and(|f| match (&elements[f], &elements[k]) {
                (Some(Element::Bar(a)), Some(Element::Bar(b))) => sheets(a, b),
                _ => false,
            });
            match groups.last_mut() {
                Some(g) if same => g.push(k),
                _ => groups.push(vec![k]),
            }
        }
        let one = |g: &Vec<usize>| -> Result<Option<Element>, String> {
            let Some(Element::Bar(a)) = elements[g[0]].as_ref().filter(|_| g.len() > 1) else {
                return Ok(elements[g[0]]);
            };
            let height = |k: &usize| elements[*k].map_or(0.0, |e| middle(&e)[2]);
            let z = g.iter().map(height).sum::<f64>() / g.len() as f64;
            let c = a.centre();
            let end = |s: f64| [0, 1, 2].map(|k| if k == 2 { z } else { c[k] + s * a.extent(k) });
            let bar = Bar::new(end(-0.5), end(0.5), a.axis()).map_err(|e| e.to_string())?;
            Ok(Some(bar.into()))
        };
        let means = groups.iter().map(one).collect::<Result<Vec<_>, _>>()?;
        let foils = Foils::new(&means, threads)?;
        let height = |k: usize| elements[k].map_or(0.0, |e| middle(&e)[2]);
        let mut of = vec![(0, 0.0); elements.len()];
        for (n, g) in groups.iter().enumerate() {
            let mean = g.iter().map(|&k| height(k)).sum::<f64>() / g.len() as f64;
            for &k in g {
                of[k] = (n as u32, height(k) - mean);
            }
        }
        let near = foils.near();
        let every: Vec<usize> = (0..elements.len()).collect();
        let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
        let tell = |some: &&[usize]| {
            let one = |&i: &usize| -> Result<Vec<(u32, f32)>, String> {
                let mine = &groups[of[i].0 as usize];
                let Some(me) = &elements[i] else {
                    return Ok(Vec::new());
                };
                let at = middle(me);
                let mut out = Vec::new();
                for &(m, own, slope) in near.get(&of[i].0).copied().unwrap_or_default() {
                    let others = &groups[m as usize];
                    if mine.len() < 2 || others.len() < 2 {
                        continue;
                    }
                    let apart = (height(others[0]) - height(others[1])).abs();
                    let far = means[m as usize].map_or(f64::INFINITY, |e| away(at, middle(&e)));
                    // those that touch, too, if only at a corner
                    let size = match me {
                        Element::Bar(b) => b.extent(0).hypot(b.extent(1)),
                        Element::Barrel(_) => 0.0,
                    };
                    if far > (1.01 * size).max(TELLS * apart) {
                        continue;
                    }
                    for &j in others {
                        if let Some(it) = &elements[j] {
                            let v = evaluate(me, it).map_err(|e| e.to_string())?.value;
                            let told = f64::from(own) + f64::from(slope) * (of[i].1 - of[j].1);
                            out.push((j as u32, (v - told) as f32));
                        }
                    }
                }
                Ok(out)
            };
            some.iter().map(one).collect::<Result<Vec<_>, String>>()
        };
        let found = par_map_items(&chunks, threads, &tell).into_iter();
        let besides = found.collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            besides: besides.into_iter().flatten().collect(),
            foils,
            of,
        })
    }

    /// `L x` for `q` patterns of current, `x` with an element's side by side.
    #[must_use]
    pub fn times(&self, x: &[f64], q: usize) -> Vec<f64> {
        // per foil its current, and that times its height over the middle
        let mut sums = vec![0.0; self.foils.count * 2 * q];
        for (x, &(f, dz)) in x.chunks(q).zip(&self.of) {
            let to = &mut sums[f as usize * 2 * q..(f as usize + 1) * 2 * q];
            for (n, v) in x.iter().enumerate() {
                to[n] += v;
                to[q + n] += dz * v;
            }
        }
        let all = self.foils.times(&sums, q);
        let mut out = vec![0.0; x.len()];
        for ((to, &(f, dz)), more) in out.chunks_mut(q).zip(&self.of).zip(&self.besides) {
            let from = &all[f as usize * 2 * q..(f as usize + 1) * 2 * q];
            for (n, to) in to.iter_mut().enumerate() {
                *to = from[n] + dz * from[q + n];
            }
            for &(j, m) in more {
                let from = &x[j as usize * q..(j as usize + 1) * q];
                to.iter_mut()
                    .zip(from)
                    .for_each(|(t, v)| *t += f64::from(m) * v);
            }
        }
        out
    }

    /// Pairs told one by one, and boxes told as points.
    #[must_use]
    pub fn seen(&self) -> (usize, usize) {
        let (near, far) = self.foils.seen();
        (near + self.besides.iter().map(Vec::len).sum::<usize>(), far)
    }

    /// Each element's flux from its own current.
    #[must_use]
    pub fn own(&self) -> Vec<f64> {
        let foils = self.foils.own();
        let one = |(k, more): (usize, &Vec<(u32, f32)>)| {
            let me = more.iter().find(|m| m.0 as usize == k);
            foils[self.of[k].0 as usize] + me.map_or(0.0, |m| f64::from(m.1))
        };
        self.besides.iter().enumerate().map(one).collect()
    }
}

/// Whether two bars are sheets of one foil.
fn sheets(a: &Bar, b: &Bar) -> bool {
    let (p, q) = (a.centre(), b.centre());
    let same = |k: usize| (p[k] - q[k]).abs() < 1e-9 && (a.extent(k) - b.extent(k)).abs() < 1e-9;
    a.axis() == b.axis()
        && a.axis() != Axis::Z
        && a.extent(2) == 0.0
        && same(0)
        && same(1)
        && (p[2] - q[2]).abs() < FOIL
}

fn middle(e: &Element) -> [f64; 3] {
    match e {
        Element::Bar(b) => b.centre(),
        Element::Barrel(b) => {
            let [x, y] = b.centre();
            [x, y, 0.0]
        }
    }
}

impl Foils {
    /// Of `elements`, by their place in the list; one without geometry has
    /// no flux.
    ///
    /// # Errors
    /// A pair the kernel cannot take.
    fn new(elements: &[Option<Element>], threads: usize) -> Result<Self, String> {
        let mut axes = Vec::new();
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            let of = |(k, e): (usize, &Option<Element>)| source(k, e.as_ref()?, axis);
            let mut sources: Vec<Source> = elements.iter().enumerate().filter_map(of).collect();
            if sources.is_empty() {
                continue;
            }
            let mut nodes = Vec::new();
            let n = sources.len();
            split(&mut sources, (0, n), &mut nodes);
            let every: Vec<usize> = (0..n).collect();
            let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
            let seen = par_map_items(&chunks, threads, &|some| {
                let one = |&i: &usize| look(i, (&sources, &nodes), elements);
                some.iter().map(one).collect::<Result<Vec<_>, String>>()
            });
            let seen = seen.into_iter().collect::<Result<Vec<_>, _>>()?;
            axes.push(Along {
                sources,
                nodes,
                seen: seen.into_iter().flatten().collect(),
            });
        }
        Ok(Self {
            axes,
            count: elements.len(),
            threads,
        })
    }

    /// Per foil, for `q` patterns, the flux and then its slope as the foil
    /// rises, from the currents and then the currents times their height.
    fn times(&self, x: &[f64], q: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.count * 2 * q];
        for axis in &self.axes {
            let moments = axis.moments(x, q, self.threads);
            let every: Vec<usize> = (0..axis.sources.len()).collect();
            let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
            let parts = par_map_items(&chunks, self.threads, &|some| {
                let mut to = vec![0.0; some.len() * 2 * q];
                for (&i, to) in some.iter().zip(to.chunks_mut(2 * q)) {
                    axis.at(i, (x, &moments), to);
                }
                to
            });
            for (some, part) in chunks.iter().zip(parts) {
                for (&i, v) in some.iter().zip(part.chunks(2 * q)) {
                    let k = axis.sources[i].name as usize;
                    out[k * 2 * q..(k + 1) * 2 * q].copy_from_slice(v);
                }
            }
        }
        out
    }

    /// Pairs told one by one, and boxes told as points.
    fn seen(&self) -> (usize, usize) {
        let all = || self.axes.iter().flat_map(|a| &a.seen);
        (
            all().map(|s| s.near.len()).sum(),
            all().map(|s| s.far.len()).sum(),
        )
    }

    /// Each element's flux from its own current.
    fn own(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.count];
        for axis in &self.axes {
            for (s, seen) in axis.sources.iter().zip(&axis.seen) {
                let me = seen.near.iter().find(|x| x.0 == s.name);
                out[s.name as usize] = me.map_or(0.0, |x| f64::from(x.1));
            }
        }
        out
    }

    /// Per element the pairs told one by one.
    fn near(&self) -> HashMap<u32, &[(u32, f32, f32)]> {
        let all = self.axes.iter().flat_map(|a| a.sources.iter().zip(&a.seen));
        all.map(|(s, seen)| (s.name, &seen.near[..])).collect()
    }
}

impl Along {
    /// Per node, the currents at its points that stand for what is in it.
    fn moments(&self, x: &[f64], q: usize, threads: usize) -> Vec<Vec<f64>> {
        let every: Vec<usize> = (0..self.nodes.len()).collect();
        let leaves = par_map_items(&every, threads, &|&k| {
            let node = &self.nodes[k];
            if node.parts.is_some() {
                return Vec::new();
            }
            let mut to = vec![0.0; node.count() * q];
            for s in &self.sources[node.range.0..node.range.1] {
                let from = &x[s.name as usize * 2 * q..(s.name as usize + 1) * 2 * q];
                let (sum, height) = from.split_at(q);
                let mut give = |at: [f64; 3], times: f64, from: &[f64]| {
                    node.shares(at, |n, w| {
                        let to = to[n * q..(n + 1) * q].iter_mut().zip(from);
                        to.for_each(|(t, v)| *t += times * w * s.long * v);
                    });
                };
                give(s.at, 1.0, sum);
                // a pair of currents a little above and below
                if node.ways[2].len() > 1 && height.iter().any(|v| *v != 0.0) {
                    for side in [-STEP, STEP] {
                        let at = [s.at[0], s.at[1], s.at[2] + side];
                        give(at, 0.5 / side, height);
                    }
                }
            }
            to
        });
        let mut all = leaves;
        // a box comes before its two halves
        for k in (0..self.nodes.len()).rev() {
            let Some((a, b)) = self.nodes[k].parts else {
                continue;
            };
            let node = &self.nodes[k];
            let mut to = vec![0.0; node.count() * q];
            for part in [a, b] {
                let from = &all[part];
                for (m, at) in self.nodes[part].points().enumerate() {
                    node.shares(at, |n, w| {
                        let to = to[n * q..(n + 1) * q].iter_mut();
                        to.zip(&from[m * q..(m + 1) * q])
                            .for_each(|(t, v)| *t += w * v);
                    });
                }
            }
            all[k] = to;
        }
        all
    }

    /// The flux through source `i`, added to `to`.
    fn at(&self, i: usize, (x, moments): (&[f64], &[Vec<f64>]), to: &mut [f64]) {
        let (s, seen, q) = (&self.sources[i], &self.seen[i], to.len() / 2);
        let (flux, slope) = to.split_at_mut(q);
        for &(k, m, g) in &seen.near {
            let from = &x[k as usize * 2 * q..(k as usize + 1) * 2 * q];
            let (m, g) = (f64::from(m), f64::from(g));
            for n in 0..q {
                flux[n] += m * from[n] - g * from[q + n];
                slope[n] += g * from[n];
            }
        }
        let unit = MU0 / (4.0 * std::f64::consts::PI) * s.long;
        for &k in &seen.far {
            let node = &self.nodes[k as usize];
            for (at, m) in node.points().zip(moments[k as usize].chunks(q)) {
                let r = away(s.at, at);
                let w = unit / r;
                let g = -w * (s.at[2] - at[2]) / (r * r);
                for n in 0..q {
                    flux[n] += w * m[n];
                    slope[n] += g * m[n];
                }
            }
        }
    }
}

impl Node {
    fn count(&self) -> usize {
        self.ways.iter().map(Vec::len).product()
    }

    fn points(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        let [x, y, z] = &self.ways;
        x.iter().flat_map(move |&x| {
            y.iter()
                .flat_map(move |&y| z.iter().map(move |&z| [x, y, z]))
        })
    }

    /// What part of a current at `at` each point takes.
    fn shares(&self, at: [f64; 3], mut give: impl FnMut(usize, f64)) {
        let mut each = [[1.0; 4]; 3];
        for k in 0..3 {
            let w = &self.ways[k];
            for i in 0..w.len() {
                each[k][i] = (0..w.len())
                    .filter(|&j| j != i)
                    .map(|j| (at[k] - w[j]) / (w[i] - w[j]))
                    .product();
            }
        }
        let mut n = 0;
        for x in &each[0][..self.ways[0].len()] {
            for y in &each[1][..self.ways[1].len()] {
                for z in &each[2][..self.ways[2].len()] {
                    give(n, x * y * z);
                    n += 1;
                }
            }
        }
    }
}

fn source(name: usize, element: &Element, axis: Axis) -> Option<Source> {
    let (at, long, wide, flat) = match element {
        Element::Bar(b) if b.axis() == axis => {
            let k = axis.index();
            let across = (0..3).filter(|&i| i != k);
            let wide = across.clone().map(|i| b.extent(i)).fold(0.0, f64::max);
            let flat = across.clone().find(|&i| b.extent(i) > 0.0);
            (b.centre(), b.length(), wide, flat)
        }
        Element::Barrel(b) if axis == Axis::Z => {
            let ([x, y], [low, high]) = (b.centre(), b.z());
            let at = [x, y, 0.5 * (low + high)];
            (at, b.length(), 2.0 * b.r_outer(), Some(0))
        }
        _ => return None,
    };
    let off = 0.5 / 3f64.sqrt();
    let few = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(a, b)| {
        let mut p = at;
        p[axis.index()] += a * off * long;
        if let Some(k) = flat {
            p[k] += b * off * wide;
        }
        p
    });
    Some(Source {
        name: u32::try_from(name).ok()?,
        at,
        size: long.hypot(wide),
        long,
        few,
    })
}

fn split(all: &mut [Source], (from, to): (usize, usize), nodes: &mut Vec<Node>) -> usize {
    let mine = &mut all[from..to];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for s in mine.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(s.at[k]);
            hi[k] = hi[k].max(s.at[k]);
        }
    }
    let centre = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let half = [0, 1, 2].map(|k| 0.5 * (hi[k] - lo[k]));
    let ways = [0, 1, 2].map(|k| {
        // a box of one height still tells sheets a little above from those
        // below
        let (n, half) = match half[k] > 1e-9 {
            true => (POINTS[k], half[k]),
            false if k == 2 => (2, 2.0 * STEP),
            false => (1, 0.0),
        };
        let one = |i: usize| ((2 * i + 1) as f64 * std::f64::consts::PI / (2 * n) as f64).cos();
        let at = |i: usize| centre[k] + if n > 1 { half * one(i) } else { 0.0 };
        (0..n).map(at).collect::<Vec<f64>>()
    });
    let longest = (0..3).max_by(|&a, &b| half[a].total_cmp(&half[b]));
    let k = longest.unwrap_or(0);
    let me = nodes.len();
    nodes.push(Node {
        range: (from, to),
        centre,
        radius: half[0].hypot(half[1]).hypot(half[2]),
        ways,
        parts: None,
    });
    if to - from > LEAF && half[k] > 1e-9 {
        let mid = (to - from) / 2;
        mine.select_nth_unstable_by(mid, |a, b| a.at[k].total_cmp(&b.at[k]));
        let a = split(all, (from, from + mid), nodes);
        let b = split(all, (from + mid, to), nodes);
        nodes[me].parts = Some((a, b));
    }
    me
}

fn away(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| a[k] - b[k]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// What source `i` sees one by one, and what as boxes.
fn look(
    i: usize,
    (sources, nodes): (&[Source], &[Node]),
    elements: &[Option<Element>],
) -> Result<Seen, String> {
    let s = &sources[i];
    let mut out = Seen::default();
    let mut stack = vec![0];
    while let Some(k) = stack.pop() {
        let node = &nodes[k];
        if away(s.at, node.centre) > FAR * node.radius + APART * s.size {
            out.far.push(k as u32);
        } else if let Some((a, b)) = node.parts {
            stack.extend([a, b]);
        } else {
            for o in &sources[node.range.0..node.range.1] {
                let (m, g) = pair(s, o, elements)?;
                out.near.push((o.name, m as f32, g as f32));
            }
        }
    }
    Ok(out)
}

/// The partial inductance of two sources and its slope as the first rises.
fn pair(s: &Source, o: &Source, elements: &[Option<Element>]) -> Result<(f64, f64), String> {
    let (r, size) = (away(s.at, o.at), s.size.max(o.size));
    let unit = MU0 / (4.0 * std::f64::consts::PI) * s.long * o.long;
    let up = s.at[2] - o.at[2];
    if r > APART * size {
        return Ok((unit / r, -unit * up / (r * r * r)));
    }
    if r > BESIDE * size {
        let all = || {
            s.few
                .iter()
                .flat_map(|a| o.few.iter().map(|b| away(*a, *b)))
        };
        let m = all().map(f64::recip).sum::<f64>() / 16.0;
        let g = all().map(|r| (r * r * r).recip()).sum::<f64>() / 16.0;
        return Ok((unit * m, -unit * up * g));
    }
    let (Some(a), Some(b)) = (&elements[s.name as usize], &elements[o.name as usize]) else {
        return Ok((0.0, 0.0));
    };
    let of = |a: &Element| Ok::<f64, String>(evaluate(a, b).map_err(|e| e.to_string())?.value);
    let slope = match a {
        // sheets at one height have none
        Element::Bar(a) if a.axis() != Axis::Z && up.abs() > 2.0 * STEP => {
            (of(&raised(a, STEP)?)? - of(&raised(a, -STEP)?)?) / (2.0 * STEP)
        }
        _ => 0.0,
    };
    Ok((of(a)?, slope))
}

/// Half the step (m) a slope is taken over.
const STEP: f64 = 5e-6;

fn raised(a: &Bar, by: f64) -> Result<Element, String> {
    let c = a.centre();
    let end = |s: f64| {
        let up = |k: usize| if k == 2 { by } else { 0.0 };
        [0, 1, 2].map(|k| c[k] + s * a.extent(k) + up(k))
    };
    let bar = Bar::new(end(-0.5), end(0.5), a.axis()).map_err(|e| e.to_string())?;
    Ok(bar.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_boxes_give_the_flux_of_every_pair() -> Result<(), String> {
        // two sheets of 24 × 24 pieces and two patterns of current
        let mut all = Vec::new();
        let mut x = Vec::new();
        for (z, sign) in [(0.0, 1.0), (-0.2e-3, -1.0)] {
            for (k, t) in (0..576).flat_map(|k| [(k, 9e-6), (k, -9e-6)]) {
                let z: f64 = z + t;
                let (i, j, d) = (f64::from(k % 24), f64::from(k / 24), 0.5e-3);
                let lo = [i * d, (j - 0.5) * d, z];
                let hi = [(i + 1.0) * d, (j + 0.5) * d, z];
                let bar = Bar::new(lo, hi, Axis::X).map_err(|e| e.to_string())?;
                all.push(Some(bar.into()));
                // more of it in the sheets that face
                let more = if t * sign < 0.0 { 1.5 } else { 0.5 };
                x.extend([more * sign, more * sign * (j - 11.5)]);
            }
        }
        let fast = Flux::new(&all, 2)?.times(&x, 2);
        for n in 0..2 {
            let mut top: f64 = 0.0;
            let mut off: f64 = 0.0;
            for (k, a) in all.iter().enumerate().step_by(37) {
                let mut sum = 0.0;
                for (m, b) in all.iter().enumerate() {
                    if let (Some(a), Some(b)) = (a, b) {
                        let v = evaluate(a, b).map_err(|e| e.to_string())?.value;
                        sum += v * x[2 * m + n];
                    }
                }
                top = top.max(sum.abs());
                off = off.max((fast[2 * k + n] - sum).abs());
            }
            assert!(off < 2e-3 * top, "{off:e} of {top:e}");
        }
        Ok(())
    }
}
