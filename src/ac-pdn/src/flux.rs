//! The flux that currents in a board's copper drive through each other.
//!
//! Every current is an element with a partial inductance ([`peec_loop::kernel`]).
//! Close pairs use the closed form or 4-point Gauss; medium pairs use the point
//! `1/r` kernel matrix-free; well-separated boxes interact via dual-tree
//! Chebyshev FMM ([`fmm`]).

mod fmm;
mod gpu;

use crate::kernel::cut::par_map_items;
use crate::policy::MU0;
use fmm::Along;
use gpu::GpuContext;
use peec_loop::kernel::{Axis, Bar, Element, evaluate};

/// Points of a box along each way that stand for what is in it, by how far
/// off it is seen from: as an error falls with the ratio of radius to distance
/// to the power of the points, fewer do as well.
pub(super) const POINTS: [[usize; 3]; 3] = [[4, 4, 3], [3, 3, 3], [2, 2, 2]];
/// Two elements are points to each other past this many of their sizes.
pub(super) const APART: f64 = 5.0;
/// Two elements are a few points each past this many; nearer, the closed form.
pub(super) const BESIDE: f64 = 1.5;
/// Targets one thread takes at a time.
const RUN: usize = 256;

/// A current element as others far off see it.
#[derive(Clone, Copy)]
pub(super) struct Source {
    /// Its place in the caller's list.
    pub name: u32,
    pub at: [f64; 3],
    pub size: f64,
    pub long: f64,
    /// Gauss points, two along the current and two across.
    pub few: [[f64; 3]; 4],
    /// How far those lie from its middle along each axis.
    pub off: [f64; 3],
}

/// Whether the GPU has failed in this process, which then does without.
#[must_use]
pub fn gpu_failed() -> bool {
    gpu::failed()
}

/// The flux through every element from the currents in all.
///
/// Sheets of one foil lie far closer together than anything else does: to
/// others they are one at their mean height with a slope for how far from it
/// each is, and only what is next to them needs more.
pub struct Flux {
    /// Per foil.
    foils: Foils,
    /// Contiguous element range `[ptr[f], ptr[f + 1])` of each foil.
    foil_ptr: Vec<usize>,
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
        let mut foil_ptr = Vec::with_capacity(groups.len() + 1);
        let mut pos = 0;
        foil_ptr.push(0);
        for g in &groups {
            pos += g.len();
            foil_ptr.push(pos);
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
        let mut foils = Foils::new_cpu(&means, threads)?;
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
                let near = near.into_iter().flat_map(|a| a.near_iter(at_axis as usize));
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
        if let Some(ctx) = GpuContext::get() {
            foils.upload_gpu(ctx, gpu::budget_bytes(), true);
        }
        Ok(Self {
            besides: besides.into_iter().flatten().collect(),
            foils,
            foil_ptr,
            of,
        })
    }

    /// `L x` for `q` patterns of current, `x` with an element's side by side.
    ///
    /// # Errors
    /// The GPU failed; a [`Flux`] built anew does without.
    pub fn times(&self, x: &[f64], q: usize) -> Result<Vec<f64>, String> {
        self.as_told(x, q, 0, true)
    }

    /// The same within a few percent, for much less work.
    ///
    /// # Errors
    /// As [`Self::times`].
    pub fn nearly(&self, x: &[f64], q: usize) -> Result<Vec<f64>, String> {
        self.as_told(x, q, 2, true)
    }

    /// With far boxes' grid no finer than the one of this number.
    fn as_told(&self, x: &[f64], q: usize, grid: u8, use_gpu: bool) -> Result<Vec<f64>, String> {
        let nf = self.foils.count;
        let threads = self.foils.threads;
        // per foil its current, and that times its height over the middle
        let foil_ranges: Vec<(usize, usize)> = (0..nf)
            .step_by(4096)
            .map(|lo| (lo, (lo + 4096).min(nf)))
            .collect();
        let sum_chunks = par_map_items(&foil_ranges, threads, &|&(lo, hi)| {
            let mut part = vec![0.0; (hi - lo) * 2 * q];
            for f in lo..hi {
                let to = &mut part[(f - lo) * 2 * q..(f - lo + 1) * 2 * q];
                for k in self.foil_ptr[f]..self.foil_ptr[f + 1] {
                    let dz = self.of[k].1;
                    let from = &x[k * q..(k + 1) * q];
                    for (n, &v) in from.iter().enumerate() {
                        to[n] += v;
                        to[q + n] += dz * v;
                    }
                }
            }
            part
        });
        let mut sums = Vec::with_capacity(nf * 2 * q);
        for chunk in sum_chunks {
            sums.extend_from_slice(&chunk);
        }
        let all = self.foils.times(&sums, q, grid, use_gpu)?;
        let ne = self.of.len();
        let elem_ranges: Vec<(usize, usize)> = (0..ne)
            .step_by(4096)
            .map(|lo| (lo, (lo + 4096).min(ne)))
            .collect();
        let out_chunks = par_map_items(&elem_ranges, threads, &|&(lo, hi)| {
            let mut part = vec![0.0; (hi - lo) * q];
            for k in lo..hi {
                let (f, dz) = self.of[k];
                let from = &all[f as usize * 2 * q..(f as usize + 1) * 2 * q];
                let to = &mut part[(k - lo) * q..(k - lo + 1) * q];
                for (n, to) in to.iter_mut().enumerate() {
                    *to = from[n] + dz * from[q + n];
                }
                for &(j, m) in &self.besides[k] {
                    let src = &x[j as usize * q..(j as usize + 1) * q];
                    let m = f64::from(m);
                    to.iter_mut().zip(src).for_each(|(t, &v)| *t += m * v);
                }
            }
            part
        });
        let mut out = Vec::with_capacity(x.len());
        for chunk in out_chunks {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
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
    fn new_cpu(elements: &[Option<Element>], threads: usize) -> Result<Self, String> {
        let mut axes = Vec::new();
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            let of = |(k, e): (usize, &Option<Element>)| source(k, e.as_ref()?, axis);
            let sources: Vec<Source> = elements.iter().enumerate().filter_map(of).collect();
            if sources.is_empty() {
                continue;
            }
            axes.push(Along::new_cpu(sources, elements, threads)?);
        }
        Ok(Self {
            axes,
            count: elements.len(),
            threads,
        })
    }

    fn upload_gpu(&mut self, ctx: &'static GpuContext, mut gpu_budget: u64, trim_host: bool) {
        for axis in &mut self.axes {
            axis.upload_gpu(ctx, &mut gpu_budget, trim_host);
        }
        if std::env::var_os("TIMES").is_some() && self.axes.iter().any(Along::uses_gpu) {
            eprintln!("  flux gpu: {}", ctx.adapter_name());
        }
    }

    /// Per foil, for `q` patterns, the flux and then its slope as the foil
    /// rises, from the currents and then the currents times their height.
    fn times(&self, x: &[f64], q: usize, grid: u8, use_gpu: bool) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; self.count * 2 * q];
        let mut from = 0;
        while from < q {
            let to = (from + 8).min(q);
            if to - from > 4 {
                self.some::<8>(x, (from..to, q, grid, use_gpu), &mut out)?;
            } else {
                self.some::<4>(x, (from..to, q, grid, use_gpu), &mut out)?;
            }
            from = to;
        }
        Ok(out)
    }

    /// [`Self::times`] for the patterns `which` of `q`, no more than `Q`.
    fn some<const Q: usize>(
        &self,
        x: &[f64],
        (which, q, grid, use_gpu): (std::ops::Range<usize>, usize, u8, bool),
        out: &mut [f64],
    ) -> Result<(), String> {
        for axis in &self.axes {
            let one = |s: &Source| {
                let from = &x[s.name as usize * 2 * q..(s.name as usize + 1) * 2 * q];
                let mut to = [[0.0f32; Q]; 2];
                for (n, k) in which.clone().enumerate() {
                    (to[0][n], to[1][n]) = (from[k] as f32, from[q + k] as f32);
                }
                to
            };
            let own: Vec<[[f32; Q]; 2]> = axis.sources.iter().map(one).collect();
            let parts = axis.eval(&own, grid, self.threads, use_gpu)?;
            for (s, [flux, slope]) in axis.sources.iter().zip(parts) {
                let to = &mut out[s.name as usize * 2 * q..(s.name as usize + 1) * 2 * q];
                for (n, k) in which.clone().enumerate() {
                    (to[k], to[q + k]) = (f64::from(flux[n]), f64::from(slope[n]));
                }
            }
        }
        Ok(())
    }

    /// Pairs told one by one, and boxes told as points.
    fn seen(&self) -> (usize, usize) {
        self.axes
            .iter()
            .map(Along::seen)
            .fold((0, 0), |(a, b), (c, d)| (a + c, b + d))
    }

    /// Each element's flux from its own current.
    fn own(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.count];
        for axis in &self.axes {
            for (s, &v) in axis.sources.iter().zip(&axis.self_flux) {
                out[s.name as usize] = v;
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
    let mut from_middle = [0.0; 3];
    from_middle[axis.index()] = off * long;
    if let Some(k) = flat {
        from_middle[k] = off * wide;
    }
    Some(Source {
        off: from_middle,
        name: u32::try_from(name).ok()?,
        at,
        size: long.hypot(wide),
        long,
        few,
    })
}

pub(super) fn away(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| a[k] - b[k]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The partial inductance of two sources and its slope as the first rises.
pub(super) fn pair(
    s: &Source,
    o: &Source,
    elements: &[Option<Element>],
) -> Result<(f64, f64), String> {
    let (r, size) = (away(s.at, o.at), s.size.max(o.size));
    let unit = MU0 / (4.0 * std::f64::consts::PI) * s.long * o.long;
    let up = s.at[2] - o.at[2];
    if r > APART * size {
        return Ok((unit / r, -unit * up / (r * r * r)));
    }
    if r > BESIDE * size {
        let mut m = 0.0;
        let mut g = 0.0;
        for a in &s.few {
            for b in &o.few {
                let inv = away(*a, *b).recip();
                m += inv;
                g += inv * inv * inv;
            }
        }
        return Ok((unit * m / 16.0, -unit * up * g / 16.0));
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
pub(super) const STEP: f64 = 5e-6;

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
        let fast = Flux::new(&all, 2)?.times(&x, 2)?;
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

    /// Fine cells beside long ones, as tracks meet planes: what a long piece
    /// drives through a small one is no more a point's than the other way.
    #[test]
    fn long_pieces_far_off_are_no_points_to_small_ones() -> Result<(), String> {
        let mut all = Vec::new();
        let mut add = |lo: [f64; 3], hi: [f64; 3]| -> Result<(), String> {
            let bar = Bar::new(lo, hi, Axis::X).map_err(|e| e.to_string())?;
            all.push(Some(bar.into()));
            Ok(())
        };
        // 40 x 40 cells of 0.1 mm beside 12 x 24 pieces of 4 mm x 0.5 mm
        for (i, j) in (0..1600).map(|k| (f64::from(k % 40), f64::from(k / 40))) {
            let d = 0.1e-3;
            add([i * d, j * d, 0.0], [(i + 1.0) * d, (j + 1.0) * d, 0.0])?;
        }
        for (i, j) in (0..288).map(|k| (f64::from(k % 12), f64::from(k / 12))) {
            let (x, y) = (5e-3 + 4e-3 * i, -4e-3 + 0.5e-3 * j);
            add([x, y, 0.0], [x + 4e-3, y + 0.5e-3, 0.0])?;
        }
        let x: Vec<f64> = (0..all.len())
            .map(|k| if k < 1600 { 0.0 } else { 1.0 })
            .collect();
        let fast = Flux::new(&all, 2)?.times(&x, 1)?;
        let mut worst: f64 = 0.0;
        for (k, a) in all.iter().enumerate().take(1600).step_by(37) {
            let mut sum = 0.0;
            for b in &all[1600..] {
                if let (Some(a), Some(b)) = (a, b) {
                    sum += evaluate(a, b).map_err(|e| e.to_string())?.value;
                }
            }
            worst = worst.max((fast[k] / sum - 1.0).abs());
        }
        assert!(worst < 2e-3, "{worst:e}");
        Ok(())
    }

    #[test]
    fn gpu_and_cpu_give_the_same_product() -> Result<(), String> {
        let Some(ctx) = GpuContext::probe_for_test() else {
            return Ok(());
        };
        let mut all = Vec::new();
        for (z, _) in [(0.0, 1.0), (-0.2e-3, -1.0)] {
            for (k, t) in (0..576).flat_map(|k| [(k, 9e-6), (k, -9e-6)]) {
                let (i, j, d) = (f64::from(k % 24), f64::from(k / 24), 0.5e-3);
                let lo = [i * d, (j - 0.5) * d, z + t];
                let hi = [(i + 1.0) * d, (j + 0.5) * d, z + t];
                let bar = Bar::new(lo, hi, Axis::X).map_err(|e| e.to_string())?;
                all.push(Some(bar.into()));
            }
        }
        let mut flux = Flux::new(&all, 2)?;
        // Build fresh CPU foils and force GPU upload even if AC_PDN_NO_GPU is set.
        let means: Vec<Option<Element>> = (0..flux.foils.count)
            .map(|f| {
                let g = &all[flux.foil_ptr[f]..flux.foil_ptr[f + 1]];
                let Some(Element::Bar(a)) = g[0].as_ref() else {
                    return g[0];
                };
                let z = g
                    .iter()
                    .map(|e| e.map_or(0.0, |e| middle(&e)[2]))
                    .sum::<f64>()
                    / g.len() as f64;
                let c = a.centre();
                let end =
                    |s: f64| [0, 1, 2].map(|k| if k == 2 { z } else { c[k] + s * a.extent(k) });
                Bar::new(end(-0.5), end(0.5), a.axis())
                    .ok()
                    .map(Element::from)
            })
            .collect();
        flux.foils = Foils::new_cpu(&means, 2)?;
        flux.foils.upload_gpu(ctx, gpu::budget_bytes(), false);
        assert!(flux.foils.axes.iter().any(Along::uses_gpu));
        // Exercise both Q=4 (q=2) and Q=8 (q=6) and both full and coarse grids,
        // before and after trimming resident host buffers.
        let mut cpus = Vec::new();
        for (q, grid) in [(2usize, 0u8), (6, 0), (2, 2), (6, 2)] {
            let x: Vec<f64> = (0..all.len() * q)
                .map(|idx| ((idx * 37 + 13) % 97) as f64 / 48.0 - 1.0)
                .collect();
            let cpu = flux.as_told(&x, q, grid, false)?;
            let gpu = flux.as_told(&x, q, grid, true)?;
            let top = cpu.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let off = cpu
                .iter()
                .zip(&gpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                off < 1e-5 * top,
                "q={q} grid={grid}: gpu vs cpu off by {off:e} of {top:e}"
            );
            cpus.push((q, grid, x, cpu, top));
        }
        flux.foils = Foils::new_cpu(&means, 2)?;
        flux.foils.upload_gpu(ctx, gpu::budget_bytes(), true);
        assert!(flux.foils.axes.iter().all(|a| a.near.pairs.is_empty()));
        for (q, grid, x, cpu, top) in cpus {
            let gpu = flux.as_told(&x, q, grid, true)?;
            let off = cpu
                .iter()
                .zip(&gpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                off < 1e-5 * top,
                "trimmed q={q} grid={grid}: gpu vs cpu off by {off:e} of {top:e}"
            );
        }
        Ok(())
    }
}
