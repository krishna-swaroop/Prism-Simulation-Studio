//! Hybrid dual-tree Chebyshev FMM (M2L + M2P) and flat near-field for
//! [`super::Flux`].
//!
//! Far box pairs interact once via M2L with precomputed 1D tensor-product
//! P2M/M2M/L2L/L2P; medium boxes near a leaf fall back to per-target M2P so
//! the near-pair list never expands beyond the direct neighborhood; near pairs
//! are packed into flat contiguous arrays for cache locality and GPU upload.

use super::gpu::{GpuAxis, GpuContext};
use super::{APART, BESIDE, POINTS, STEP, Source, away, pair};
use crate::kernel::cut::par_map_items;
use crate::policy::MU0;
use peec_loop::kernel::Element;

/// Maximum sources per leaf box.
const LEAF: usize = 24;
/// A box is seen as its points from further off than this many of its radii.
const FAR: f64 = 1.7;
/// Radii off from which the medium and coarse grids apply.
const COARSE: [f64; 2] = [2.1, 3.2];
const MOST: usize = POINTS[0][0] * POINTS[0][1] * POINTS[0][2];
/// Targets per parallel task during setup and evaluation.
const RUN: usize = 256;

/// Chebyshev points of a box along each axis.
pub(super) struct Grid {
    pub ways: [Vec<f64>; 3],
    /// Offsets from box centre, SoA by axis.
    pub all: [Vec<f32>; 3],
}

impl Grid {
    fn new((centre, half): ([f64; 3], [f64; 3]), points: [usize; 3]) -> Self {
        let ways = [0, 1, 2].map(|k| {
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

    pub(super) fn count(&self) -> usize {
        self.ways.iter().map(Vec::len).product()
    }

    fn dims(&self) -> [usize; 3] {
        [self.ways[0].len(), self.ways[1].len(), self.ways[2].len()]
    }
}

/// 1D Lagrange interpolation weights from a source 3D grid onto a target 3D grid.
/// `w[axis][dst * ns + src]`.
struct Tensor3 {
    ns: [usize; 3],
    nd: [usize; 3],
    w: [[f32; 16]; 3],
}

impl Tensor3 {
    fn new(src: &Grid, dst: &Grid) -> Self {
        let (ns, nd) = (src.dims(), dst.dims());
        let mut w = [[0.0f32; 16]; 3];
        for axis in 0..3 {
            let sw = &src.ways[axis];
            let dw = &dst.ways[axis];
            for (j, &x) in sw.iter().enumerate() {
                for i in 0..dw.len() {
                    let val: f64 = (0..dw.len())
                        .filter(|&m| m != i)
                        .map(|m| (x - dw[m]) / (dw[i] - dw[m]))
                        .product();
                    w[axis][i * ns[axis] + j] = val as f32;
                }
            }
        }
        Self { ns, nd, w }
    }

    /// Forward M2M / coarsen: `dst += T * src`.
    fn forward<const Q: usize>(&self, src: &[[f32; Q]], dst: &mut [[f32; Q]]) {
        let [nx_s, ny_s, nz_s] = self.ns;
        let [nx_d, ny_d, nz_d] = self.nd;
        let mut t1 = [[0.0f32; Q]; MOST];
        for ix in 0..nx_s {
            for iy in 0..ny_s {
                for iz_d in 0..nz_d {
                    let mut acc = [0.0f32; Q];
                    for iz_s in 0..nz_s {
                        let c = self.w[2][iz_d * nz_s + iz_s];
                        let v = &src[(ix * ny_s + iy) * nz_s + iz_s];
                        for n in 0..Q {
                            acc[n] += c * v[n];
                        }
                    }
                    t1[(ix * ny_s + iy) * nz_d + iz_d] = acc;
                }
            }
        }
        let mut t2 = [[0.0f32; Q]; MOST];
        for ix in 0..nx_s {
            for iy_d in 0..ny_d {
                for iz_d in 0..nz_d {
                    let mut acc = [0.0f32; Q];
                    for iy_s in 0..ny_s {
                        let c = self.w[1][iy_d * ny_s + iy_s];
                        let v = &t1[(ix * ny_s + iy_s) * nz_d + iz_d];
                        for n in 0..Q {
                            acc[n] += c * v[n];
                        }
                    }
                    t2[(ix * ny_d + iy_d) * nz_d + iz_d] = acc;
                }
            }
        }
        for ix_d in 0..nx_d {
            for iy_d in 0..ny_d {
                for iz_d in 0..nz_d {
                    let out = &mut dst[(ix_d * ny_d + iy_d) * nz_d + iz_d];
                    for ix_s in 0..nx_s {
                        let c = self.w[0][ix_d * nx_s + ix_s];
                        let v = &t2[(ix_s * ny_d + iy_d) * nz_d + iz_d];
                        for n in 0..Q {
                            out[n] += c * v[n];
                        }
                    }
                }
            }
        }
    }

    /// Adjoint L2L / refine: `src += Tᵀ * dst`.
    fn adjoint<const Q: usize>(&self, dst: &[[f32; Q]], src: &mut [[f32; Q]]) {
        let [nx_s, ny_s, nz_s] = self.ns;
        let [nx_d, ny_d, nz_d] = self.nd;
        let mut t1 = [[0.0f32; Q]; MOST];
        for ix_s in 0..nx_s {
            for iy_d in 0..ny_d {
                for iz_d in 0..nz_d {
                    let mut acc = [0.0f32; Q];
                    for ix_d in 0..nx_d {
                        let c = self.w[0][ix_d * nx_s + ix_s];
                        let v = &dst[(ix_d * ny_d + iy_d) * nz_d + iz_d];
                        for n in 0..Q {
                            acc[n] += c * v[n];
                        }
                    }
                    t1[(ix_s * ny_d + iy_d) * nz_d + iz_d] = acc;
                }
            }
        }
        let mut t2 = [[0.0f32; Q]; MOST];
        for ix_s in 0..nx_s {
            for iy_s in 0..ny_s {
                for iz_d in 0..nz_d {
                    let mut acc = [0.0f32; Q];
                    for iy_d in 0..ny_d {
                        let c = self.w[1][iy_d * ny_s + iy_s];
                        let v = &t1[(ix_s * ny_d + iy_d) * nz_d + iz_d];
                        for n in 0..Q {
                            acc[n] += c * v[n];
                        }
                    }
                    t2[(ix_s * ny_s + iy_s) * nz_d + iz_d] = acc;
                }
            }
        }
        for ix_s in 0..nx_s {
            for iy_s in 0..ny_s {
                for iz_s in 0..nz_s {
                    let out = &mut src[(ix_s * ny_s + iy_s) * nz_s + iz_s];
                    for iz_d in 0..nz_d {
                        let c = self.w[2][iz_d * nz_s + iz_s];
                        let v = &t2[(ix_s * ny_s + iy_s) * nz_d + iz_d];
                        for n in 0..Q {
                            out[n] += c * v[n];
                        }
                    }
                }
            }
        }
    }
}

/// Precomputed 1D Lagrange weights and Z-derivative weights of one source on
/// its leaf's finest grid.
#[derive(Clone, Copy)]
struct P2mWeights {
    wx: [f32; 4],
    wy: [f32; 4],
    wz: [f32; 3],
    dwz: [f32; 3],
}

impl P2mWeights {
    /// The mean over the source's Gauss points: as they lie in a rectangle
    /// along the axes, that of a product is the product of each axis's.
    fn new(source: &Source, grid: &Grid) -> Self {
        let mut all = Self {
            wx: [0.0; 4],
            wy: [0.0; 4],
            wz: [0.0; 3],
            dwz: [0.0; 3],
        };
        for side in [-1.0, 1.0] {
            let at = |k: usize| source.at[k] + side * source.off[k];
            let (mut x, mut y, mut z, mut dz) = ([0.0; 4], [0.0; 4], [0.0; 3], [0.0; 3]);
            fill_1d(at(0), &grid.ways[0], &mut x);
            fill_1d(at(1), &grid.ways[1], &mut y);
            fill_1d_and_deriv(at(2), &grid.ways[2], &mut z, &mut dz);
            let add = |to: &mut [f32], v: &[f32]| {
                to.iter_mut().zip(v).for_each(|(t, v)| *t += 0.5 * v);
            };
            add(&mut all.wx, &x);
            add(&mut all.wy, &y);
            add(&mut all.wz, &z);
            add(&mut all.dwz, &dz);
        }
        all
    }
}

fn fill_1d(x: f64, w: &[f64], out: &mut [f32]) {
    for i in 0..w.len() {
        let val: f64 = (0..w.len())
            .filter(|&j| j != i)
            .map(|j| (x - w[j]) / (w[i] - w[j]))
            .product();
        out[i] = val as f32;
    }
}

fn fill_1d_and_deriv(x: f64, w: &[f64], val_out: &mut [f32], der_out: &mut [f32]) {
    fill_1d(x, w, val_out);
    let n = w.len();
    if n <= 1 {
        return;
    }
    for i in 0..n {
        let denom: f64 = (0..n).filter(|&j| j != i).map(|j| w[i] - w[j]).product();
        let mut num = 0.0;
        for m in 0..n {
            if m == i {
                continue;
            }
            let prod: f64 = (0..n)
                .filter(|&j| j != i && j != m)
                .map(|j| x - w[j])
                .product();
            num += prod;
        }
        der_out[i] = (num / denom) as f32;
    }
}

pub(super) struct Node {
    pub range: (usize, usize),
    pub centre: [f64; 3],
    pub radius: f64,
    pub max_size: f64,
    pub grids: [Grid; 3],
    pub parts: Option<(usize, usize)>,
    pub leaf_id: Option<usize>,
    m2m_parent: Option<Tensor3>,
    coarsen: [Tensor3; 2],
}

/// Flattened near-pair ranges and values across all targets of an axis.
pub(super) struct NearFlat {
    /// Per target `i`: range in `segs` (`seg_ptr[i]..seg_ptr[i+1]`).
    pub seg_ptr: Vec<u32>,
    /// Per target `i`: starting offset in `pairs`.
    pub pair_ptr: Vec<usize>,
    /// Base indices trimmed off the front after resident GPU upload.
    pub seg_base: usize,
    pub pair_base: usize,
    /// Each segment: `(source_start, source_end)`.
    pub segs: Vec<[u32; 2]>,
    /// Flat `[m, g]` values for every segment in order.
    pub pairs: Vec<[f32; 2]>,
}

impl NearFlat {
    fn empty() -> Self {
        Self {
            seg_ptr: Vec::new(),
            pair_ptr: Vec::new(),
            seg_base: 0,
            pair_base: 0,
            segs: Vec::new(),
            pairs: Vec::new(),
        }
    }
}

/// The currents along one axis, organized for hybrid M2L + M2P and flat near.
pub(super) struct Along {
    pub sources: Vec<Source>,
    pub nodes: Vec<Node>,
    leaves: Vec<usize>,
    leaf_of: Vec<u32>,
    levels: Vec<Vec<usize>>,
    longs: Vec<f32>,
    p2m: Vec<P2mWeights>,
    /// Cached self-inductance per source (survives host `near` trim).
    pub self_flux: Vec<f64>,
    /// Per node: M2L source nodes and their grid index.
    m2l: Vec<Vec<(u32, u8)>>,
    m2l_active: Vec<bool>,
    /// Per target: remaining medium boxes evaluated via M2P.
    m2p_ptr: Vec<u32>,
    m2p: Vec<(u32, u8)>,
    near_count: usize,
    far_count: usize,
    /// Flat near segments and pair values.
    pub near: NearFlat,
    /// Optional GPU backend for near + M2P + M2L evaluation.
    gpu: Option<GpuAxis>,
}

impl Along {
    pub(super) fn new_cpu(
        mut sources: Vec<Source>,
        elements: &[Option<Element>],
        threads: usize,
    ) -> Result<Self, String> {
        let n = sources.len();
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        let mut levels = Vec::new();
        split(
            &mut sources,
            (0, n),
            0,
            &mut nodes,
            &mut leaves,
            &mut levels,
        );
        for k in 0..nodes.len() {
            if let Some((a, b)) = nodes[k].parts {
                let ta = Tensor3::new(&nodes[a].grids[0], &nodes[k].grids[0]);
                let tb = Tensor3::new(&nodes[b].grids[0], &nodes[k].grids[0]);
                nodes[a].m2m_parent = Some(ta);
                nodes[b].m2m_parent = Some(tb);
            }
        }
        let mut leaf_of = vec![0u32; n];
        let mut longs = vec![0.0f32; n];
        let mut p2m = vec![
            P2mWeights {
                wx: [0.0; 4],
                wy: [0.0; 4],
                wz: [0.0; 3],
                dwz: [0.0; 3],
            };
            n
        ];
        for (tl, &node_id) in leaves.iter().enumerate() {
            let node = &nodes[node_id];
            for i in node.range.0..node.range.1 {
                leaf_of[i] = tl as u32;
                longs[i] = sources[i].long as f32;
                p2m[i] = P2mWeights::new(&sources[i], &node.grids[0]);
            }
        }
        let mut m2l = vec![Vec::new(); nodes.len()];
        let mut leaf_cands = vec![Vec::new(); leaves.len()];
        dual_walk(&nodes, (0, 0), &mut m2l, &mut leaf_cands);
        // First pass: collect near leaf ranges and residual M2P boxes per
        // target (small), then allocate `pairs` once and fill it in parallel.
        let every: Vec<usize> = (0..n).collect();
        let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
        let plans = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&i| plan_cands(i, &leaf_cands[leaf_of[i] as usize], (&sources, &nodes)))
                .collect::<Vec<_>>()
        });
        let mut seg_ptr = Vec::with_capacity(n + 1);
        let mut m2p_ptr = Vec::with_capacity(n + 1);
        let mut segs = Vec::new();
        let mut m2p = Vec::new();
        let mut pair_ptr = Vec::with_capacity(n + 1);
        seg_ptr.push(0u32);
        m2p_ptr.push(0u32);
        pair_ptr.push(0usize);
        let mut total_pairs = 0usize;
        for chunk in plans {
            for (near_ranges, far_boxes) in chunk {
                for (a, b) in near_ranges {
                    segs.push([a, b]);
                    total_pairs += (b - a) as usize;
                }
                m2p.extend_from_slice(&far_boxes);
                seg_ptr.push(segs.len() as u32);
                m2p_ptr.push(m2p.len() as u32);
                pair_ptr.push(total_pairs);
            }
        }
        let mut pairs = vec![[0.0f32; 2]; total_pairs];
        let fill_result: Result<(), String> = std::thread::scope(|scope| {
            let chunk_targets = n.div_ceil(threads.max(1)).max(1);
            let mut rest = &mut pairs[..];
            let mut handles = Vec::new();
            let mut lo = 0;
            while lo < n {
                let hi = (lo + chunk_targets).min(n);
                let p0 = pair_ptr[lo];
                let p1 = pair_ptr[hi];
                let (mine, others) = rest.split_at_mut(p1 - p0);
                rest = others;
                let (sources, seg_ptr, pair_ptr, segs) = (&sources, &seg_ptr, &pair_ptr, &segs);
                handles.push(scope.spawn(move || -> Result<(), String> {
                    for i in lo..hi {
                        let s = &sources[i];
                        let s0 = seg_ptr[i] as usize;
                        let s1 = seg_ptr[i + 1] as usize;
                        let mut dst = pair_ptr[i] - p0;
                        for &[a, b] in &segs[s0..s1] {
                            for o in &sources[a as usize..b as usize] {
                                let (m, g) = pair(s, o, elements)?;
                                mine[dst] = [m as f32, g as f32];
                                dst += 1;
                            }
                        }
                    }
                    Ok(())
                }));
                lo = hi;
            }
            for h in handles {
                h.join()
                    .map_err(|_| "flux setup thread panicked".to_string())??;
            }
            Ok(())
        });
        fill_result?;
        let near_count = pairs.len();
        let m2l_count: usize = m2l.iter().map(Vec::len).sum();
        let far_count = m2l_count + m2p.len();
        let m2l_active: Vec<bool> = m2l.iter().map(|v| !v.is_empty()).collect();
        let near = NearFlat {
            seg_ptr,
            pair_ptr,
            seg_base: 0,
            pair_base: 0,
            segs,
            pairs,
        };
        let self_flux: Vec<f64> = (0..n)
            .map(|i| {
                let s0 = near.seg_ptr[i] as usize;
                let s1 = near.seg_ptr[i + 1] as usize;
                let mut p = near.pair_ptr[i];
                for &[a, b] in &near.segs[s0..s1] {
                    if (a as usize..b as usize).contains(&i) {
                        return f64::from(near.pairs[p + (i - a as usize)][0]);
                    }
                    p += (b - a) as usize;
                }
                0.0
            })
            .collect();
        Ok(Self {
            sources,
            nodes,
            leaves,
            leaf_of,
            levels,
            longs,
            p2m,
            self_flux,
            m2l,
            m2l_active,
            m2p_ptr,
            m2p,
            near_count,
            far_count,
            near,
            gpu: None,
        })
    }

    /// Uploads this axis to `ctx` within `gpu_budget`, and when `trim_host` is
    /// set immediately drops host arrays that are resident on the GPU so
    /// unified-memory peak RSS does not double.
    pub(super) fn upload_gpu(
        &mut self,
        ctx: &'static GpuContext,
        gpu_budget: &mut u64,
        trim_host: bool,
    ) {
        let unit = (MU0 / (4.0 * std::f64::consts::PI)) as f32;
        let Some(gpu) = GpuAxis::new(
            ctx,
            &self.sources,
            &self.nodes,
            &self.near,
            (&self.m2p_ptr, &self.m2p),
            &self.m2l,
            unit,
            gpu_budget,
        ) else {
            return;
        };
        if trim_host {
            if gpu.has_m2p() {
                self.m2p = Vec::new();
                self.m2p_ptr = Vec::new();
            }
            if gpu.has_m2l() {
                self.m2l = Vec::new();
            }
            match gpu.streamed_starts() {
                None => self.near = NearFlat::empty(),
                Some((seg_keep, pair_keep)) => {
                    if seg_keep > self.near.seg_base {
                        self.near.segs = self.near.segs[seg_keep - self.near.seg_base..].to_vec();
                        self.near.seg_base = seg_keep;
                    }
                    if pair_keep > self.near.pair_base {
                        self.near.pairs =
                            self.near.pairs[pair_keep - self.near.pair_base..].to_vec();
                        self.near.pair_base = pair_keep;
                    }
                }
            }
        }
        self.gpu = Some(gpu);
    }

    pub(super) fn uses_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Near neighbors of source `i`: `(name, m, g)`.
    pub(super) fn near_iter(&self, i: usize) -> impl Iterator<Item = (u32, f32, f32)> + '_ {
        let s0 = self.near.seg_ptr[i] as usize;
        let s1 = self.near.seg_ptr[i + 1] as usize;
        let p0 = self.near.pair_ptr[i];
        let p1 = self.near.pair_ptr[i + 1];
        let others = self.near.segs[s0..s1].iter().flat_map(|&[a, b]| a..b);
        others
            .zip(&self.near.pairs[p0..p1])
            .map(|(k, &[m, g])| (self.sources[k as usize].name, m, g))
    }

    /// Near pairs stored and far box interactions (M2L + M2P).
    pub(super) fn seen(&self) -> (usize, usize) {
        (self.near_count, self.far_count)
    }

    /// Flux and vertical slope for every source on this axis, `Q` patterns.
    pub(super) fn eval<const Q: usize>(
        &self,
        own: &[[[f32; Q]; 2]],
        least: u8,
        threads: usize,
        use_gpu: bool,
    ) -> Result<Vec<[[f32; Q]; 2]>, String> {
        let moments = self.upward(own, least, threads);
        let unit = (MU0 / (4.0 * std::f64::consts::PI)) as f32;
        if use_gpu
            && (Q == 4 || Q == 8)
            && let Some(gpu) = &self.gpu
        {
            // what it holds may be gone from here, so the caller starts anew
            let mut gpu_out = gpu
                .eval(own, &moments, &self.nodes, &self.near, least)
                .ok_or("the GPU stopped answering")?;
            let locals = if gpu.has_m2l()
                && let (Some(raw), Some(offsets)) = (&gpu_out.m2l_locals, gpu.m2l_offsets())
            {
                self.downward_from_raw(raw, offsets, least, threads)
            } else {
                self.m2l_and_downward(&moments, least, threads)
            };
            self.add_post_gpu(
                &mut gpu_out.targets,
                (&moments, &locals),
                (least, unit, !gpu.has_m2p(), threads),
            );
            return Ok(gpu_out.targets);
        }
        let locals = self.m2l_and_downward(&moments, least, threads);
        let every: Vec<usize> = (0..self.sources.len()).collect();
        let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
        let parts = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&i| self.eval_target(i, own, &moments, &locals, least, unit))
                .collect::<Vec<_>>()
        });
        Ok(parts.into_iter().flatten().collect())
    }

    /// Refines GPU-computed M2L grids onto each node's grid 0 and runs
    /// top-down L2L to all leaves.
    fn downward_from_raw<const Q: usize>(
        &self,
        raw: &[[f32; Q]],
        offsets: &[[(usize, usize); 3]],
        least: u8,
        threads: usize,
    ) -> Vec<Vec<[f32; Q]>> {
        let ids: Vec<usize> = (0..self.nodes.len()).collect();
        let chunks: Vec<&[usize]> = ids.chunks(32).collect();
        let built = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&k| {
                    if !self.m2l_active[k] {
                        return Vec::new();
                    }
                    let node = &self.nodes[k];
                    let mut l0 = if least == 0 {
                        let (off, len) = offsets[k][0];
                        raw[off..off + len].to_vec()
                    } else {
                        vec![[0.0f32; Q]; node.grids[0].count()]
                    };
                    if least <= 1 {
                        let (off, len) = offsets[k][1];
                        node.coarsen[0].adjoint(&raw[off..off + len], &mut l0);
                    }
                    let (off, len) = offsets[k][2];
                    node.coarsen[1].adjoint(&raw[off..off + len], &mut l0);
                    l0
                })
                .collect::<Vec<_>>()
        });
        let mut locals: Vec<Vec<[f32; Q]>> = built.into_iter().flatten().collect();
        self.downward_l2l(&mut locals, threads);
        locals
    }

    /// Adds L2P (and CPU M2P if M2P did not fit on GPU) onto the GPU result.
    fn add_post_gpu<const Q: usize>(
        &self,
        out: &mut [[[f32; Q]; 2]],
        (moments, locals): (&[[Vec<[f32; Q]>; 3]], &[Vec<[f32; Q]>]),
        (least, unit, need_m2p, threads): (u8, f32, bool, usize),
    ) {
        let n = self.sources.len();
        let every: Vec<usize> = (0..n).collect();
        let chunks: Vec<&[usize]> = every.chunks(RUN).collect();
        let deltas = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&i| self.eval_far_target(i, moments, locals, least, unit, need_m2p))
                .collect::<Vec<_>>()
        });
        for (dst, [df, dg]) in out.iter_mut().zip(deltas.into_iter().flatten()) {
            for c in 0..Q {
                dst[0][c] += df[c];
                dst[1][c] += dg[c];
            }
        }
    }

    fn eval_far_target<const Q: usize>(
        &self,
        i: usize,
        moments: &[[Vec<[f32; Q]>; 3]],
        locals: &[Vec<[f32; Q]>],
        least: u8,
        unit: f32,
        need_m2p: bool,
    ) -> [[f32; Q]; 2] {
        let (mut flux, mut slope) = ([0.0f32; Q], [0.0f32; Q]);
        let u = unit * self.longs[i];
        if need_m2p {
            let s = &self.sources[i];
            let m0 = self.m2p_ptr[i] as usize;
            let m1 = self.m2p_ptr[i + 1] as usize;
            let (mut w_buf, mut g_buf) = ([0.0f32; MOST], [0.0f32; MOST]);
            for &(k, raw_grid) in &self.m2p[m0..m1] {
                let grid = raw_grid.max(least) as usize;
                let node = &self.nodes[k as usize];
                let d = [0, 1, 2].map(|c| (s.at[c] - node.centre[c]) as f32);
                let from = &moments[k as usize][grid];
                let n = from.len().min(MOST);
                let [xs, ys, zs] = node.grids[grid].all.each_ref().map(|v| &v[..n]);
                for j in 0..n {
                    let (x, y, z) = (d[0] - xs[j], d[1] - ys[j], d[2] - zs[j]);
                    let one = (x * x + y * y + z * z).sqrt().recip();
                    w_buf[j] = u * one;
                    g_buf[j] = -u * one * one * one * z;
                }
                for (m, (&w, &g)) in from.iter().zip(w_buf[..n].iter().zip(&g_buf[..n])) {
                    for c in 0..Q {
                        flux[c] += w * m[c];
                        slope[c] += g * m[c];
                    }
                }
            }
        }
        let leaf_node = self.leaves[self.leaf_of[i] as usize];
        let local = &locals[leaf_node];
        if !local.is_empty() {
            let [nx, ny, nz] = self.nodes[leaf_node].grids[0].dims();
            let pw = &self.p2m[i];
            let (mut af, mut ag) = ([0.0f32; Q], [0.0f32; Q]);
            for ix in 0..nx {
                let wx = pw.wx[ix];
                for iy in 0..ny {
                    let wxy = wx * pw.wy[iy];
                    let base = (ix * ny + iy) * nz;
                    for iz in 0..nz {
                        let (cf, cg) = (wxy * pw.wz[iz], wxy * pw.dwz[iz]);
                        let lv = &local[base + iz];
                        for c in 0..Q {
                            af[c] += cf * lv[c];
                            ag[c] += cg * lv[c];
                        }
                    }
                }
            }
            for c in 0..Q {
                flux[c] += u * af[c];
                slope[c] += u * ag[c];
            }
        }
        [flux, slope]
    }

    /// Upward pass: P2M at leaves, level-parallel M2M up the tree, and
    /// coarsening onto grids 1 and 2.
    fn upward<const Q: usize>(
        &self,
        own: &[[[f32; Q]; 2]],
        least: u8,
        threads: usize,
    ) -> Vec<[Vec<[f32; Q]>; 3]> {
        let leaf_ids: Vec<usize> = (0..self.leaves.len()).collect();
        let leaf_chunks: Vec<&[usize]> = leaf_ids.chunks(16).collect();
        let leaf_moms = par_map_items(&leaf_chunks, threads, &|some| {
            some.iter()
                .map(|&tl| {
                    let node_id = self.leaves[tl];
                    let node = &self.nodes[node_id];
                    let [nx, ny, nz] = node.grids[0].dims();
                    let mut m0 = vec![[0.0f32; Q]; nx * ny * nz];
                    for i in node.range.0..node.range.1 {
                        let w = &self.p2m[i];
                        let l = self.longs[i];
                        let [sum, height] = &own[i];
                        let mut sz = [[0.0f32; Q]; 3];
                        for iz in 0..nz {
                            let (a, b) = (l * w.wz[iz], l * w.dwz[iz]);
                            for n in 0..Q {
                                sz[iz][n] = a * sum[n] + b * height[n];
                            }
                        }
                        for ix in 0..nx {
                            let wx = w.wx[ix];
                            for iy in 0..ny {
                                let wxy = wx * w.wy[iy];
                                let base = (ix * ny + iy) * nz;
                                for iz in 0..nz {
                                    for n in 0..Q {
                                        m0[base + iz][n] += wxy * sz[iz][n];
                                    }
                                }
                            }
                        }
                    }
                    (node_id, m0)
                })
                .collect::<Vec<_>>()
        });
        let mut m0_all: Vec<Vec<[f32; Q]>> = vec![Vec::new(); self.nodes.len()];
        for chunk in leaf_moms {
            for (k, v) in chunk {
                m0_all[k] = v;
            }
        }
        for level in self.levels.iter().rev() {
            let chunks: Vec<&[usize]> = level.chunks(16).collect();
            let built = par_map_items(&chunks, threads, &|some| {
                some.iter()
                    .filter_map(|&k| {
                        let (a, b) = self.nodes[k].parts?;
                        let mut to = vec![[0.0f32; Q]; self.nodes[k].grids[0].count()];
                        for child in [a, b] {
                            if let Some(t) = &self.nodes[child].m2m_parent {
                                t.forward(&m0_all[child], &mut to);
                            }
                        }
                        Some((k, to))
                    })
                    .collect::<Vec<_>>()
            });
            for chunk in built {
                for (k, v) in chunk {
                    m0_all[k] = v;
                }
            }
        }
        let ids: Vec<usize> = (0..self.nodes.len()).collect();
        let chunks: Vec<&[usize]> = ids.chunks(32).collect();
        let coarse = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&k| {
                    let node = &self.nodes[k];
                    let mut m1 = Vec::new();
                    if least <= 1 {
                        m1.resize(node.grids[1].count(), [0.0f32; Q]);
                        node.coarsen[0].forward(&m0_all[k], &mut m1);
                    }
                    let mut m2 = vec![[0.0f32; Q]; node.grids[2].count()];
                    node.coarsen[1].forward(&m0_all[k], &mut m2);
                    [m1, m2]
                })
                .collect::<Vec<_>>()
        });
        m0_all
            .into_iter()
            .zip(coarse.into_iter().flatten())
            .map(|(a, [b, c])| [a, b, c])
            .collect()
    }

    /// M2L at every node, coarsened locals refined onto grid 0, and top-down
    /// L2L down to every leaf.
    fn m2l_and_downward<const Q: usize>(
        &self,
        moments: &[[Vec<[f32; Q]>; 3]],
        least: u8,
        threads: usize,
    ) -> Vec<Vec<[f32; Q]>> {
        let ids: Vec<usize> = (0..self.nodes.len()).collect();
        let chunks: Vec<&[usize]> = ids.chunks(16).collect();
        let built = par_map_items(&chunks, threads, &|some| {
            some.iter()
                .map(|&t| self.m2l_node(t, moments, least))
                .collect::<Vec<_>>()
        });
        let mut locals: Vec<Vec<[f32; Q]>> = built.into_iter().flatten().collect();
        self.downward_l2l(&mut locals, threads);
        locals
    }

    fn downward_l2l<const Q: usize>(&self, locals: &mut [Vec<[f32; Q]>], threads: usize) {
        for level in &self.levels {
            let chunks: Vec<&[usize]> = level.chunks(16).collect();
            let updates = par_map_items(&chunks, threads, &|some| {
                let mut out = Vec::new();
                for &k in *some {
                    let Some((a, b)) = self.nodes[k].parts else {
                        continue;
                    };
                    if locals[k].is_empty() {
                        continue;
                    }
                    for child in [a, b] {
                        if let Some(tr) = &self.nodes[child].m2m_parent {
                            let mut add = vec![[0.0f32; Q]; self.nodes[child].grids[0].count()];
                            tr.adjoint(&locals[k], &mut add);
                            out.push((child, add));
                        }
                    }
                }
                out
            });
            for chunk in updates {
                for (child, add) in chunk {
                    if locals[child].is_empty() {
                        locals[child] = add;
                    } else {
                        for (dst, src) in locals[child].iter_mut().zip(add) {
                            for n in 0..Q {
                                dst[n] += src[n];
                            }
                        }
                    }
                }
            }
        }
    }

    fn m2l_node<const Q: usize>(
        &self,
        t: usize,
        moments: &[[Vec<[f32; Q]>; 3]],
        least: u8,
    ) -> Vec<[f32; Q]> {
        let list = &self.m2l[t];
        if list.is_empty() {
            return Vec::new();
        }
        let tn = &self.nodes[t];
        let mut l0 = vec![[0.0f32; Q]; tn.grids[0].count()];
        let mut l1 = Vec::new();
        let mut l2 = Vec::new();
        for &(s, raw_grid) in list {
            let g = raw_grid.max(least) as usize;
            let sn = &self.nodes[s as usize];
            let dst = match g {
                0 => &mut l0,
                1 => {
                    if l1.is_empty() {
                        l1.resize(tn.grids[1].count(), [0.0f32; Q]);
                    }
                    &mut l1
                }
                _ => {
                    if l2.is_empty() {
                        l2.resize(tn.grids[2].count(), [0.0f32; Q]);
                    }
                    &mut l2
                }
            };
            let shift = [0, 1, 2].map(|d| (tn.centre[d] - sn.centre[d]) as f32);
            let [txs, tys, tzs] = &tn.grids[g].all;
            let [sxs, sys, szs] = &sn.grids[g].all;
            let src = &moments[s as usize][g];
            let ns = src.len();
            let mut sm = [[0.0f32; MOST]; Q];
            for j in 0..ns {
                for n in 0..Q {
                    sm[n][j] = src[j][n];
                }
            }
            for i in 0..dst.len() {
                let (tx, ty, tz) = (shift[0] + txs[i], shift[1] + tys[i], shift[2] + tzs[i]);
                let mut acc = [0.0f32; Q];
                for j in 0..ns {
                    let (dx, dy, dz) = (tx - sxs[j], ty - sys[j], tz - szs[j]);
                    let inv = (dx * dx + dy * dy + dz * dz).sqrt().recip();
                    for n in 0..Q {
                        acc[n] += inv * sm[n][j];
                    }
                }
                for n in 0..Q {
                    dst[i][n] += acc[n];
                }
            }
        }
        if !l1.is_empty() {
            tn.coarsen[0].adjoint(&l1, &mut l0);
        }
        if !l2.is_empty() {
            tn.coarsen[1].adjoint(&l2, &mut l0);
        }
        l0
    }

    fn eval_target<const Q: usize>(
        &self,
        i: usize,
        own: &[[[f32; Q]; 2]],
        moments: &[[Vec<[f32; Q]>; 3]],
        locals: &[Vec<[f32; Q]>],
        least: u8,
        unit: f32,
    ) -> [[f32; Q]; 2] {
        let (mut flux, mut slope) = ([0.0f32; Q], [0.0f32; Q]);
        let s0 = self.near.seg_ptr[i] as usize;
        let s1 = self.near.seg_ptr[i + 1] as usize;
        let mut pairs = &self.near.pairs[self.near.pair_ptr[i]..self.near.pair_ptr[i + 1]];
        for &[a, b] in &self.near.segs[s0..s1] {
            let from = &own[a as usize..b as usize];
            let (mine, rest) = pairs.split_at(from.len());
            pairs = rest;
            for ([sum, height], [m, g]) in from.iter().zip(mine) {
                for n in 0..Q {
                    flux[n] += m * sum[n] - g * height[n];
                    slope[n] += g * sum[n];
                }
            }
        }
        let s = &self.sources[i];
        let u = unit * self.longs[i];
        // Residual medium boxes via M2P.
        let m0 = self.m2p_ptr[i] as usize;
        let m1 = self.m2p_ptr[i + 1] as usize;
        let (mut w_buf, mut g_buf) = ([0.0f32; MOST], [0.0f32; MOST]);
        for &(k, raw_grid) in &self.m2p[m0..m1] {
            let grid = raw_grid.max(least) as usize;
            let node = &self.nodes[k as usize];
            let d = [0, 1, 2].map(|c| (s.at[c] - node.centre[c]) as f32);
            let from = &moments[k as usize][grid];
            let n = from.len().min(MOST);
            let [xs, ys, zs] = node.grids[grid].all.each_ref().map(|v| &v[..n]);
            for j in 0..n {
                let (x, y, z) = (d[0] - xs[j], d[1] - ys[j], d[2] - zs[j]);
                let one = (x * x + y * y + z * z).sqrt().recip();
                w_buf[j] = u * one;
                g_buf[j] = -u * one * one * one * z;
            }
            for (m, (&w, &g)) in from.iter().zip(w_buf[..n].iter().zip(&g_buf[..n])) {
                for c in 0..Q {
                    flux[c] += w * m[c];
                    slope[c] += g * m[c];
                }
            }
        }
        // L2P from the target's leaf local expansion.
        let leaf_node = self.leaves[self.leaf_of[i] as usize];
        let local = &locals[leaf_node];
        if !local.is_empty() {
            let [nx, ny, nz] = self.nodes[leaf_node].grids[0].dims();
            let pw = &self.p2m[i];
            let (mut af, mut ag) = ([0.0f32; Q], [0.0f32; Q]);
            for ix in 0..nx {
                let wx = pw.wx[ix];
                for iy in 0..ny {
                    let wxy = wx * pw.wy[iy];
                    let base = (ix * ny + iy) * nz;
                    for iz in 0..nz {
                        let (cf, cg) = (wxy * pw.wz[iz], wxy * pw.dwz[iz]);
                        let lv = &local[base + iz];
                        for c in 0..Q {
                            af[c] += cf * lv[c];
                            ag[c] += cg * lv[c];
                        }
                    }
                }
            }
            for c in 0..Q {
                flux[c] += u * af[c];
                slope[c] += u * ag[c];
            }
        }
        [flux, slope]
    }
}

fn split(
    all: &mut [Source],
    (from, to): (usize, usize),
    depth: usize,
    nodes: &mut Vec<Node>,
    leaves: &mut Vec<usize>,
    levels: &mut Vec<Vec<usize>>,
) -> usize {
    let mine = &mut all[from..to];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut max_size: f64 = 0.0;
    for s in mine.iter() {
        max_size = max_size.max(s.size);
        for k in 0..3 {
            lo[k] = lo[k].min(s.at[k] - s.off[k]);
            hi[k] = hi[k].max(s.at[k] + s.off[k]);
        }
    }
    let centre = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let half = [0, 1, 2].map(|k| 0.5 * (hi[k] - lo[k]));
    let longest = (0..3).max_by(|&a, &b| half[a].total_cmp(&half[b]));
    let k = longest.unwrap_or(0);
    let me = nodes.len();
    let grids = POINTS.map(|n| Grid::new((centre, half), n));
    let coarsen = [
        Tensor3::new(&grids[0], &grids[1]),
        Tensor3::new(&grids[0], &grids[2]),
    ];
    nodes.push(Node {
        range: (from, to),
        centre,
        radius: half[0].hypot(half[1]).hypot(half[2]),
        max_size,
        grids,
        parts: None,
        leaf_id: None,
        m2m_parent: None,
        coarsen,
    });
    if to - from > LEAF && half[k] > 1e-9 {
        let mid = (to - from) / 2;
        mine.select_nth_unstable_by(mid, |a, b| a.at[k].total_cmp(&b.at[k]));
        let a = split(all, (from, from + mid), depth + 1, nodes, leaves, levels);
        let b = split(all, (from + mid, to), depth + 1, nodes, leaves, levels);
        nodes[me].parts = Some((a, b));
        if levels.len() <= depth {
            levels.resize_with(depth + 1, Vec::new);
        }
        levels[depth].push(me);
    } else {
        let id = leaves.len();
        leaves.push(me);
        nodes[me].leaf_id = Some(id);
    }
    me
}

/// Dual-tree traversal assigning well-separated box pairs to M2L and passing
/// only nearby boxes down to each target leaf for per-target M2P / near lookup.
fn dual_walk(
    nodes: &[Node],
    (t, s): (usize, usize),
    m2l: &mut [Vec<(u32, u8)>],
    leaf_cands: &mut [Vec<usize>],
) {
    let (tn, sn) = (&nodes[t], &nodes[s]);
    let d = away(tn.centre, sn.centre);
    // both sides' pieces are a few points each, as in `pair`
    let apart = BESIDE * tn.max_size.max(sn.max_size);
    let off_s = if sn.radius > 0.0 {
        (d - tn.radius - apart) / sn.radius
    } else {
        f64::INFINITY
    };
    let off_t = if tn.radius > 0.0 {
        (d - sn.radius - apart) / tn.radius
    } else {
        f64::INFINITY
    };
    let off = off_s.min(off_t);
    if off > FAR {
        let grid = COARSE.iter().filter(|&&c| off > c).count();
        let both_leaves = tn.parts.is_none() && sn.parts.is_none();
        // M2L always pays when the target box is internal or when using the
        // coarse grid on leaves; otherwise M2P/near at the leaf is cheaper.
        if !both_leaves || grid == COARSE.len() {
            m2l[t].push((s as u32, grid as u8));
            return;
        }
    }
    match (tn.parts, sn.parts) {
        (None, _) => {
            if let Some(tl) = tn.leaf_id {
                leaf_cands[tl].push(s);
            }
        }
        (Some((ta, tb)), Some((sa, sb))) => {
            if t == s {
                for pair_ts in [(ta, ta), (ta, tb), (tb, ta), (tb, tb)] {
                    dual_walk(nodes, pair_ts, m2l, leaf_cands);
                }
            } else if off_s > FAR || tn.radius >= sn.radius {
                // Never split a source box that is already far from `tn`:
                // splitting `tn` preserves M2L at the coarsest source box.
                dual_walk(nodes, (ta, s), m2l, leaf_cands);
                dual_walk(nodes, (tb, s), m2l, leaf_cands);
            } else {
                dual_walk(nodes, (t, sa), m2l, leaf_cands);
                dual_walk(nodes, (t, sb), m2l, leaf_cands);
            }
        }
        (Some((ta, tb)), None) => {
            dual_walk(nodes, (ta, s), m2l, leaf_cands);
            dual_walk(nodes, (tb, s), m2l, leaf_cands);
        }
    }
}

/// Per-target walk over the remaining candidate boxes of its leaf, collecting
/// near source ranges and residual M2P boxes without evaluating pairs yet.
fn plan_cands(
    i: usize,
    cands: &[usize],
    (sources, nodes): (&[Source], &[Node]),
) -> (Vec<(u32, u32)>, Vec<(u32, u8)>) {
    let s = &sources[i];
    let mut near = Vec::new();
    let mut far = Vec::new();
    let mut stack = cands.to_vec();
    while let Some(k) = stack.pop() {
        let node = &nodes[k];
        // the target is one point here, what the box holds a few each
        let apart = (APART * s.size).max(BESIDE * node.max_size);
        let off = (away(s.at, node.centre) - apart) / node.radius;
        let grid = COARSE.iter().filter(|c| off > **c).count();
        let small = node.parts.is_none() && grid < COARSE.len();
        if off > FAR && !small {
            far.push((k as u32, grid as u8));
        } else if let Some((a, b)) = node.parts {
            stack.extend([a, b]);
        } else {
            near.push((node.range.0 as u32, node.range.1 as u32));
        }
    }
    (near, far)
}
