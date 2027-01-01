//! The flux that currents in a board's copper drive through each other.
//!
//! Every current is an element with a partial inductance ([`peec_loop::kernel`]).
//! Of two near ones the closed form is kept; a box of far ones acts as
//! currents at a few Chebyshev points that stand for it.

use crate::kernel::cut::par_map_items;
use crate::policy::MU0;
use peec_loop::kernel::{Axis, Bar, Element, evaluate};

/// Points of a box along each way that stand for what is in it, by how far
/// off it is seen from: as an error falls with the ratio of radius to distance
/// to the power of the points, fewer do as well.
const POINTS: [[usize; 3]; 3] = [[4, 4, 3], [3, 3, 3], [2, 2, 2]];
/// Radii off from which the second and the third do.
const COARSE: [f64; 2] = [2.1, 3.2];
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
    /// Its points, fine ones first.
    grids: [Grid; 3],
    parts: Option<(usize, usize)>,
}

/// Points that stand for what is in a box.
struct Grid {
    /// Chebyshev points along each way.
    ways: [Vec<f64>; 3],
    /// All of them, from the box's centre, by way.
    all: [Vec<f32>; 3],
}

/// Which others a target sees one by one and which boxes as points.
#[derive(Default)]
struct Seen {
    /// Sources that follow each other, from one to before another.
    near: Vec<(u32, u32)>,
    /// Theirs in turn: the inductance and its slope as the target rises.
    pairs: Vec<[f32; 2]>,
    /// Boxes and which of their grids.
    far: Vec<(u32, u8)>,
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
        let place = foils.places();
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
                let (axis, at_axis) = place[of[i].0 as usize];
                let near = foils.axes.get(axis as usize);
                let near = near.into_iter().flat_map(|a| a.near(at_axis as usize));
                for (m, own, slope) in near {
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
        self.as_told(x, q, 0)
    }

    /// The same within a few percent, for much less work.
    #[must_use]
    pub fn nearly(&self, x: &[f64], q: usize) -> Vec<f64> {
        self.as_told(x, q, 2)
    }

    /// With far boxes' grid no finer than the one of this number.
    fn as_told(&self, x: &[f64], q: usize, grid: u8) -> Vec<f64> {
        // per foil its current, and that times its height over the middle
        let mut sums = vec![0.0; self.foils.count * 2 * q];
        for (x, &(f, dz)) in x.chunks(q).zip(&self.of) {
            let to = &mut sums[f as usize * 2 * q..(f as usize + 1) * 2 * q];
            for (n, v) in x.iter().enumerate() {
                to[n] += v;
                to[q + n] += dz * v;
            }
        }
        let all = self.foils.times(&sums, q, grid);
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
    fn times(&self, x: &[f64], q: usize, grid: u8) -> Vec<f64> {
        let mut out = vec![0.0; self.count * 2 * q];
        let mut from = 0;
        while from < q {
            let to = (from + 8).min(q);
            if to - from > 4 {
                self.some::<8>(x, (from..to, q, grid), &mut out);
            } else {
                self.some::<4>(x, (from..to, q, grid), &mut out);
            }
            from = to;
        }
        out
    }

    /// [`Self::times`] for the patterns `which` of `q`, no more than `Q`.
    fn some<const Q: usize>(
        &self,
        x: &[f64],
        (which, q, grid): (std::ops::Range<usize>, usize, u8),
        out: &mut [f64],
    ) {
        for axis in &self.axes {
            // the currents as the sources follow each other
            let one = |s: &Source| {
                let from = &x[s.name as usize * 2 * q..(s.name as usize + 1) * 2 * q];
                let mut to = [[0.0f32; Q]; 2];
                for (n, k) in which.clone().enumerate() {
                    (to[0][n], to[1][n]) = (from[k] as f32, from[q + k] as f32);
                }
                to
            };
            let own: Vec<[[f32; Q]; 2]> = axis.sources.iter().map(one).collect();
            let moments = axis.moments(&own, self.threads);
            let every: Vec<usize> = (0..axis.sources.len()).collect();
            let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
            let parts = par_map_items(&chunks, self.threads, &|some| {
                let one = |&i: &usize| axis.at(i, (&own, &moments, grid));
                some.iter().map(one).collect::<Vec<_>>()
            });
            for (s, [flux, slope]) in axis.sources.iter().zip(parts.into_iter().flatten()) {
                let to = &mut out[s.name as usize * 2 * q..(s.name as usize + 1) * 2 * q];
                for (n, k) in which.clone().enumerate() {
                    (to[k], to[q + k]) = (f64::from(flux[n]), f64::from(slope[n]));
                }
            }
        }
    }

    /// Pairs told one by one, and boxes told as points.
    fn seen(&self) -> (usize, usize) {
        let all = || self.axes.iter().flat_map(|a| &a.seen);
        (
            all().map(|s| s.pairs.len()).sum(),
            all().map(|s| s.far.len()).sum(),
        )
    }

    /// Each element's flux from its own current.
    fn own(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.count];
        for axis in &self.axes {
            for (i, s) in axis.sources.iter().enumerate() {
                let me = axis.near(i).find(|x| x.0 == s.name);
                out[s.name as usize] = me.map_or(0.0, |x| f64::from(x.1));
            }
        }
        out
    }

    /// Per element its axis and its place there; past all axes for one without
    /// geometry.
    fn places(&self) -> Vec<(u32, u32)> {
        let mut out = vec![(u32::MAX, 0); self.count];
        for (k, axis) in self.axes.iter().enumerate() {
            for (i, s) in axis.sources.iter().enumerate() {
                out[s.name as usize] = (k as u32, i as u32);
            }
        }
        out
    }
}

impl Along {
    /// The others source `i` sees one by one: name, inductance and slope.
    fn near(&self, i: usize) -> impl Iterator<Item = (u32, f32, f32)> + '_ {
        let seen = &self.seen[i];
        let others = seen.near.iter().flat_map(|r| r.0..r.1);
        others
            .zip(&seen.pairs)
            .map(|(k, [m, g])| (self.sources[k as usize].name, *m, *g))
    }

    /// Per node, the currents at the points of each of its grids that stand for
    /// what is in it.
    fn moments<const Q: usize>(
        &self,
        x: &[[[f32; Q]; 2]],
        threads: usize,
    ) -> Vec<[Vec<[f32; Q]>; 3]> {
        let every: Vec<usize> = (0..self.nodes.len()).collect();
        let add = |to: &mut [f32; Q], w: f64, from: &[f32; Q]| {
            let w = w as f32;
            to.iter_mut().zip(from).for_each(|(t, v)| *t += w * v);
        };
        let leaves = par_map_items(&every, threads, &|&k| {
            let (node, grid) = (&self.nodes[k], &self.nodes[k].grids[0]);
            if node.parts.is_some() {
                return Vec::new();
            }
            let mut to = vec![[0.0f32; Q]; grid.count()];
            let (from, end) = node.range;
            for (s, [sum, height]) in self.sources[from..end].iter().zip(&x[from..end]) {
                grid.shares(s.at, |n, w| add(&mut to[n], w * s.long, sum));
                // a pair of currents a little above and below
                if grid.ways[2].len() > 1 && height.iter().any(|v| *v != 0.0) {
                    for side in [-STEP, STEP] {
                        let at = [s.at[0], s.at[1], s.at[2] + side];
                        let times = 0.5 / side * s.long;
                        grid.shares(at, |n, w| add(&mut to[n], w * times, height));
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
            let grid = &self.nodes[k].grids[0];
            let mut to = vec![[0.0f32; Q]; grid.count()];
            for part in [a, b] {
                for (at, from) in self.nodes[part].grids[0].points().zip(&all[part]) {
                    grid.shares(at, |n, w| add(&mut to[n], w, from));
                }
            }
            all[k] = to;
        }
        let fewer = |&k: &usize| {
            let node = &self.nodes[k];
            let onto = |grid: &Grid| {
                let mut to = vec![[0.0f32; Q]; grid.count()];
                for (at, from) in node.grids[0].points().zip(&all[k]) {
                    grid.shares(at, |n, w| add(&mut to[n], w, from));
                }
                to
            };
            [onto(&node.grids[1]), onto(&node.grids[2])]
        };
        let fewer = par_map_items(&every, threads, &fewer);
        let both = all.into_iter().zip(fewer);
        both.map(|(a, [b, c])| [a, b, c]).collect()
    }

    /// The flux through source `i` from `x`, the currents in the sources' own
    /// order, and the boxes' `moments`, of `Q` patterns: first the flux, then
    /// its slope. Single precision holds far more digits than the boxes do.
    fn at<const Q: usize>(
        &self,
        i: usize,
        (x, moments, least): (&[[[f32; Q]; 2]], &[[Vec<[f32; Q]>; 3]], u8),
    ) -> [[f32; Q]; 2] {
        let (s, seen) = (&self.sources[i], &self.seen[i]);
        let (mut flux, mut slope) = ([0.0f32; Q], [0.0f32; Q]);
        let mut pairs = &seen.pairs[..];
        for &(a, b) in &seen.near {
            let from = &x[a as usize..b as usize];
            let (mine, rest) = pairs.split_at(from.len());
            pairs = rest;
            for ([sum, height], [m, g]) in from.iter().zip(mine) {
                for n in 0..Q {
                    flux[n] += m * sum[n] - g * height[n];
                    slope[n] += g * sum[n];
                }
            }
        }
        const MOST: usize = POINTS[0][0] * POINTS[0][1] * POINTS[0][2];
        let unit = (MU0 / (4.0 * std::f64::consts::PI) * s.long) as f32;
        let (mut w, mut g) = ([0.0f32; MOST], [0.0f32; MOST]);
        for &(k, grid) in &seen.far {
            let grid = grid.max(least);
            let node = &self.nodes[k as usize];
            let d = [0, 1, 2].map(|k| (s.at[k] - node.centre[k]) as f32);
            let from = &moments[k as usize][grid as usize][..];
            let n = from.len().min(MOST);
            let [x, y, z] = node.grids[grid as usize].all.each_ref().map(|x| &x[..n]);
            let (w, g) = (&mut w[..n], &mut g[..n]);
            for i in 0..n {
                let (x, y, z) = (d[0] - x[i], d[1] - y[i], d[2] - z[i]);
                let r2 = x * x + y * y + z * z;
                let one = r2.sqrt().recip();
                (w[i], g[i]) = (unit * one, -unit * one * one * one * z);
            }
            for (m, (w, g)) in from.iter().zip(w.iter().zip(&*g)) {
                for n in 0..Q {
                    flux[n] += w * m[n];
                    slope[n] += g * m[n];
                }
            }
        }
        [flux, slope]
    }
}

impl Grid {
    fn new((centre, half): ([f64; 3], [f64; 3]), points: [usize; 3]) -> Self {
        let ways = [0, 1, 2].map(|k| {
            // a box of one height still tells sheets a little above from those
            // below
            let (n, half) = match half[k] > 1e-9 {
                true => (points[k], half[k]),
                false if k == 2 => (2, 2.0 * STEP),
                false => (1, 0.0),
            };
            let one = |i: usize| ((2 * i + 1) as f64 * std::f64::consts::PI / (2 * n) as f64).cos();
            let at = |i: usize| centre[k] + if n > 1 { half * one(i) } else { 0.0 };
            (0..n).map(at).collect::<Vec<f64>>()
        });
        let mut all: [Vec<f32>; 3] = Default::default();
        for x in &ways[0] {
            for y in &ways[1] {
                for z in &ways[2] {
                    let at = [x, y, z];
                    (0..3).for_each(|k| all[k].push((at[k] - centre[k]) as f32));
                }
            }
        }
        Self { ways, all }
    }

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
    let longest = (0..3).max_by(|&a, &b| half[a].total_cmp(&half[b]));
    let k = longest.unwrap_or(0);
    let me = nodes.len();
    nodes.push(Node {
        range: (from, to),
        centre,
        radius: half[0].hypot(half[1]).hypot(half[2]),
        grids: POINTS.map(|n| Grid::new((centre, half), n)),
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
        let off = (away(s.at, node.centre) - APART * s.size) / node.radius;
        let grid = COARSE.iter().filter(|c| off > **c).count();
        // what is in a small box is less work than the points that stand for it
        let small = node.parts.is_none() && grid < COARSE.len();
        if off > FAR && !small {
            out.far.push((k as u32, grid as u8));
        } else if let Some((a, b)) = node.parts {
            stack.extend([a, b]);
        } else {
            out.near.push((node.range.0 as u32, node.range.1 as u32));
            for o in &sources[node.range.0..node.range.1] {
                let (m, g) = pair(s, o, elements)?;
                out.pairs.push([m as f32, g as f32]);
            }
        }
    }
    out.pairs.shrink_to_fit();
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
