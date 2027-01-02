//! `wgpu` compute backend for [`super::fmm::Along`] near-pair and M2P products.
//!
//! Runs the exact `f32` near and M2P kernels in WGSL on Vulkan (Linux/Windows)
//! and Metal (macOS) with zero `unsafe`, strictly bounded GPU memory (chunked
//! target slices with streaming overflow), and clean fallback to CPU when no
//! hardware GPU is available or `AC_PDN_NO_GPU` is set.

use super::Source;
use super::fmm::{NearFlat, Node};
use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::util::DeviceExt;

/// Default total GPU memory budget per [`super::Flux`] instance (bytes).
const DEFAULT_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Upper cap per storage buffer binding (bytes) for broad Vulkan/Metal safety.
const MAX_CHUNK_BYTES: u64 = 128 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NearParams {
    target_count: u32,
    dispatch_x: u32,
    out_offset: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M2pParams {
    target_count: u32,
    dispatch_x_threads: u32,
    least_grid: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M2lParams {
    active_count: u32,
    dispatch_x: u32,
    least_grid: u32,
    _pad: u32,
}

/// Shared `wgpu` device, queue, and compiled compute pipelines.
pub(super) struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    near_layout: wgpu::BindGroupLayout,
    near_q4: wgpu::ComputePipeline,
    near_q8: wgpu::ComputePipeline,
    m2p_layout: wgpu::BindGroupLayout,
    m2p_q4: wgpu::ComputePipeline,
    m2p_q8: wgpu::ComputePipeline,
    m2l_layout: wgpu::BindGroupLayout,
    m2l_q4: wgpu::ComputePipeline,
    m2l_q8: wgpu::ComputePipeline,
    max_binding: u64,
    max_wg_x: u32,
    adapter_name: String,
}

static GPU_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
/// Set when the GPU refuses memory or stops answering; from then on this
/// process uses the CPU.
static FAILED: AtomicBool = AtomicBool::new(false);

/// Whether the GPU has failed in this process.
pub(super) fn failed() -> bool {
    FAILED.load(Ordering::SeqCst)
}

impl GpuContext {
    /// Returns the shared hardware GPU context, or `None` if disabled or
    /// unavailable.
    pub(super) fn get() -> Option<&'static Self> {
        if gpu_disabled() || failed() {
            return None;
        }
        GPU_CTX.get_or_init(Self::init).as_ref()
    }

    /// Always probes the hardware GPU ignoring `AC_PDN_NO_GPU` (for tests).
    #[cfg(test)]
    pub(super) fn probe_for_test() -> Option<&'static Self> {
        GPU_CTX.get_or_init(Self::init).as_ref()
    }

    pub(super) fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    fn init() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ac-pdn-flux"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .ok()?;
        // without these a full or lost GPU ends the process
        device.on_uncaptured_error(Arc::new(|_| FAILED.store(true, Ordering::SeqCst)));
        device.set_device_lost_callback(|_, _| FAILED.store(true, Ordering::SeqCst));

        let near_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flux-near"),
            source: wgpu::ShaderSource::Wgsl(include_str!("near.wgsl").into()),
        });
        let near_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flux-near-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });
        let near_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flux-near-pl"),
            bind_group_layouts: &[Some(&near_layout)],
            immediate_size: 0,
        });
        let near_q4 = make_pipeline(&device, &near_pl, &near_shader, "near_q4");
        let near_q8 = make_pipeline(&device, &near_pl, &near_shader, "near_q8");

        let m2p_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flux-m2p"),
            source: wgpu::ShaderSource::Wgsl(include_str!("m2p.wgsl").into()),
        });
        let m2p_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flux-m2p-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        });
        let m2p_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flux-m2p-pl"),
            bind_group_layouts: &[Some(&m2p_layout)],
            immediate_size: 0,
        });
        let m2p_q4 = make_pipeline(&device, &m2p_pl, &m2p_shader, "m2p_q4");
        let m2p_q8 = make_pipeline(&device, &m2p_pl, &m2p_shader, "m2p_q8");

        let m2l_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flux-m2l"),
            source: wgpu::ShaderSource::Wgsl(include_str!("m2l.wgsl").into()),
        });
        let m2l_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flux-m2l-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        });
        let m2l_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flux-m2l-pl"),
            bind_group_layouts: &[Some(&m2l_layout)],
            immediate_size: 0,
        });
        let m2l_q4 = make_pipeline(&device, &m2l_pl, &m2l_shader, "m2l_q4");
        let m2l_q8 = make_pipeline(&device, &m2l_pl, &m2l_shader, "m2l_q8");

        if failed() {
            return None;
        }
        let max_binding = limits.max_storage_buffer_binding_size.min(MAX_CHUNK_BYTES);
        let max_wg_x = limits.max_compute_workgroups_per_dimension.min(65_535);
        Some(Self {
            device,
            queue,
            near_layout,
            near_q4,
            near_q8,
            m2p_layout,
            m2p_q4,
            m2p_q8,
            m2l_layout,
            m2l_q4,
            m2l_q8,
            max_binding,
            max_wg_x,
            adapter_name: info.name,
        })
    }
}

fn gpu_disabled() -> bool {
    if std::env::var_os("AC_PDN_NO_GPU").is_some() {
        return true;
    }
    std::env::var("AC_PDN_GPU").is_ok_and(|v| v == "0")
}

/// Configured GPU memory budget in bytes.
pub(super) fn budget_bytes() -> u64 {
    if let Ok(v) = std::env::var("AC_PDN_GPU_MB")
        && let Ok(mb) = v.trim().parse::<u64>()
    {
        return mb.saturating_mul(1024 * 1024);
    }
    DEFAULT_BUDGET_BYTES
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

enum NearChunk {
    Resident {
        dispatch_x: u32,
        dispatch_y: u32,
        bind_group: wgpu::BindGroup,
    },
    Streamed {
        target_start: usize,
        target_count: usize,
        seg_start: usize,
        seg_end: usize,
        pair_start: usize,
        pair_end: usize,
    },
}

struct StreamScratch {
    params_buf: wgpu::Buffer,
    seg_ptr_buf: wgpu::Buffer,
    pair_ptr_buf: wgpu::Buffer,
    segs_buf: wgpu::Buffer,
    pairs_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuM2l {
    params_buf: wgpu::Buffer,
    locals_buf: wgpu::Buffer,
    locals_readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    active_count: u32,
    dispatch_x: u32,
    dispatch_y: u32,
    /// Per `(node, grid)`: `(offset, len)` inside the returned flat locals array.
    grid_offsets: Vec<[(usize, usize); 3]>,
}

struct GpuFar {
    moments_buf: wgpu::Buffer,
    grid2_pts: usize,
    all_pts: usize,
    m2p: Option<GpuM2p>,
    m2l: Option<GpuM2l>,
}

struct GpuM2p {
    params_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_x_threads: u32,
}

struct DynamicBufs {
    own_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

/// GPU-resident (or bounded-streaming) buffers for one [`super::fmm::Along`]
/// axis.
pub(super) struct GpuAxis {
    ctx: &'static GpuContext,
    n: usize,
    chunks: Vec<NearChunk>,
    stream: Option<StreamScratch>,
    far: Option<GpuFar>,
    dyn_bufs: Mutex<DynamicBufs>,
}

/// Result of a GPU evaluation: near (+ M2P) outputs per target, and optional
/// per-node M2L local grids `(node_idx, grid_idx)` layout metadata.
pub(super) struct GpuEvalOut<const Q: usize> {
    pub targets: Vec<[[f32; Q]; 2]>,
    pub m2l_locals: Option<Vec<[f32; Q]>>,
}

impl GpuAxis {
    /// Uploads an axis to the GPU within `budget` remaining bytes, or returns
    /// `None` if it cannot fit even the working buffers.
    #[allow(clippy::too_many_arguments, reason = "internal GPU axis builder")]
    pub(super) fn new(
        ctx: &'static GpuContext,
        sources: &[Source],
        nodes: &[Node],
        near: &NearFlat,
        (m2p_ptr, m2p_list): (&[u32], &[(u32, u8)]),
        m2l: &[Vec<(u32, u8)>],
        unit: f32,
        budget: &mut u64,
    ) -> Option<Self> {
        let n = sources.len();
        if n == 0 {
            return None;
        }
        let max_io_bytes = (n as u64).checked_mul(64)?.max(64);
        // Need own + out + readback buffers at minimum.
        let base_need = max_io_bytes.checked_mul(3)?;
        if base_need > *budget || max_io_bytes > ctx.max_binding {
            return None;
        }
        *budget -= base_need;
        let own_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flux-own"),
            size: max_io_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flux-out"),
            size: max_io_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flux-readback"),
            size: max_io_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let has_m2l = m2l.iter().any(|l| !l.is_empty());
        let far = if !m2p_list.is_empty() || has_m2l {
            build_far(
                ctx, sources, nodes, m2p_ptr, m2p_list, m2l, unit, &out_buf, budget,
            )
        } else {
            None
        };

        let (chunks, stream) = build_near_chunks(ctx, n, near, &own_buf, &out_buf, budget)?;
        // Flush buffer creation before the caller may trim host copies.
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        if failed() {
            return None;
        }
        Some(Self {
            ctx,
            n,
            chunks,
            stream,
            far,
            dyn_bufs: Mutex::new(DynamicBufs {
                own_buf,
                out_buf,
                readback_buf,
            }),
        })
    }

    pub(super) fn has_m2p(&self) -> bool {
        self.far.as_ref().is_some_and(|f| f.m2p.is_some())
    }

    pub(super) fn has_m2l(&self) -> bool {
        self.far.as_ref().is_some_and(|f| f.m2l.is_some())
    }

    pub(super) fn m2l_offsets(&self) -> Option<&[[(usize, usize); 3]]> {
        self.far
            .as_ref()
            .and_then(|f| f.m2l.as_ref())
            .map(|m| m.grid_offsets.as_slice())
    }

    /// Earliest `(seg_start, pair_start)` needed on host for streamed near
    /// chunks, or `None` if every near chunk is resident on GPU.
    pub(super) fn streamed_starts(&self) -> Option<(usize, usize)> {
        let mut out: Option<(usize, usize)> = None;
        for c in &self.chunks {
            if let NearChunk::Streamed {
                seg_start,
                pair_start,
                ..
            } = *c
            {
                out = Some(match out {
                    Some((s, p)) => (s.min(seg_start), p.min(pair_start)),
                    None => (seg_start, pair_start),
                });
            }
        }
        out
    }

    /// Evaluates near pairs (and M2P + M2L if resident on GPU) for `Q` = 4 or 8.
    pub(super) fn eval<const Q: usize>(
        &self,
        own: &[[[f32; Q]; 2]],
        moments: &[[Vec<[f32; Q]>; 3]],
        nodes: &[Node],
        near: &NearFlat,
        least: u8,
    ) -> Option<GpuEvalOut<Q>> {
        let bufs = self.dyn_bufs.lock().ok()?;
        let own_bytes: &[u8] = bytemuck::cast_slice(own);
        self.ctx.queue.write_buffer(&bufs.own_buf, 0, own_bytes);

        let mut m2l_read_pts = 0usize;
        if let Some(far) = &self.far {
            let count = if least >= 2 {
                far.grid2_pts
            } else {
                far.all_pts
            };
            let mut packed: Vec<[f32; Q]> = Vec::with_capacity(count);
            for m in moments {
                packed.extend_from_slice(&m[2]);
            }
            if least < 2 {
                for (m, node) in moments.iter().zip(nodes) {
                    packed.extend_from_slice(&m[0]);
                    if m[1].is_empty() {
                        packed.resize(packed.len() + node.grids[1].count(), [0.0; Q]);
                    } else {
                        packed.extend_from_slice(&m[1]);
                    }
                }
            }
            self.ctx
                .queue
                .write_buffer(&far.moments_buf, 0, bytemuck::cast_slice(&packed));
            if let Some(m2p) = &far.m2p {
                let params = M2pParams {
                    target_count: self.n as u32,
                    dispatch_x_threads: m2p.dispatch_x_threads,
                    least_grid: u32::from(least),
                    _pad: 0,
                };
                self.ctx
                    .queue
                    .write_buffer(&m2p.params_buf, 0, bytemuck::bytes_of(&params));
            }
            if let Some(m2l) = &far.m2l {
                m2l_read_pts = count;
                let params = M2lParams {
                    active_count: m2l.active_count,
                    dispatch_x: m2l.dispatch_x,
                    least_grid: u32::from(least),
                    _pad: 0,
                };
                self.ctx
                    .queue
                    .write_buffer(&m2l.params_buf, 0, bytemuck::bytes_of(&params));
            }
        }

        let near_pipe = if Q == 8 {
            &self.ctx.near_q8
        } else {
            &self.ctx.near_q4
        };
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flux-eval"),
            });
        // Dispatch all resident near chunks in one command buffer.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flux-near-res"),
                timestamp_writes: None,
            });
            pass.set_pipeline(near_pipe);
            for chunk in &self.chunks {
                if let NearChunk::Resident {
                    dispatch_x,
                    dispatch_y,
                    bind_group,
                } = chunk
                {
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(*dispatch_x, *dispatch_y, 1);
                }
            }
        }
        // Submit resident work before reusing scratch buffers for any streamed chunks.
        let has_streamed = self
            .chunks
            .iter()
            .any(|c| matches!(c, NearChunk::Streamed { .. }));
        if has_streamed {
            self.ctx.queue.submit(Some(encoder.finish()));
            if let Some(sc) = &self.stream {
                for chunk in &self.chunks {
                    let NearChunk::Streamed {
                        target_start,
                        target_count,
                        seg_start,
                        seg_end,
                        pair_start,
                        pair_end,
                    } = *chunk
                    else {
                        continue;
                    };
                    let (dx, dy) = dispatch_2d(target_count as u32, self.ctx.max_wg_x);
                    let params = NearParams {
                        target_count: target_count as u32,
                        dispatch_x: dx,
                        out_offset: target_start as u32,
                        _pad: 0,
                    };
                    let seg_ptr_local: Vec<u32> = near.seg_ptr
                        [target_start..=target_start + target_count]
                        .iter()
                        .map(|&s| s - seg_start as u32)
                        .collect();
                    let pair_ptr_local: Vec<u32> = near.pair_ptr
                        [target_start..target_start + target_count]
                        .iter()
                        .map(|&p| (p - pair_start) as u32)
                        .collect();
                    self.ctx
                        .queue
                        .write_buffer(&sc.params_buf, 0, bytemuck::bytes_of(&params));
                    self.ctx.queue.write_buffer(
                        &sc.seg_ptr_buf,
                        0,
                        bytemuck::cast_slice(&seg_ptr_local),
                    );
                    self.ctx.queue.write_buffer(
                        &sc.pair_ptr_buf,
                        0,
                        bytemuck::cast_slice(&pair_ptr_local),
                    );
                    if seg_end > seg_start {
                        self.ctx.queue.write_buffer(
                            &sc.segs_buf,
                            0,
                            bytemuck::cast_slice(
                                &near.segs[seg_start - near.seg_base..seg_end - near.seg_base],
                            ),
                        );
                    }
                    if pair_end > pair_start {
                        self.ctx.queue.write_buffer(
                            &sc.pairs_buf,
                            0,
                            bytemuck::cast_slice(
                                &near.pairs[pair_start - near.pair_base..pair_end - near.pair_base],
                            ),
                        );
                    }
                    let mut enc =
                        self.ctx
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("flux-near-stream"),
                            });
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("flux-near-stream-pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(near_pipe);
                        pass.set_bind_group(0, &sc.bind_group, &[]);
                        pass.dispatch_workgroups(dx, dy, 1);
                    }
                    self.ctx.queue.submit(Some(enc.finish()));
                }
            }
            encoder = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("flux-far-copy"),
                });
        }
        if let Some(far) = &self.far {
            if let Some(m2p) = &far.m2p {
                let m2p_pipe = if Q == 8 {
                    &self.ctx.m2p_q8
                } else {
                    &self.ctx.m2p_q4
                };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("flux-m2p-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(m2p_pipe);
                pass.set_bind_group(0, &m2p.bind_group, &[]);
                pass.dispatch_workgroups(m2p.dispatch_x, m2p.dispatch_y, 1);
            }
            if let Some(m2l) = &far.m2l {
                let m2l_pipe = if Q == 8 {
                    &self.ctx.m2l_q8
                } else {
                    &self.ctx.m2l_q4
                };
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("flux-m2l-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(m2l_pipe);
                    pass.set_bind_group(0, &m2l.bind_group, &[]);
                    pass.dispatch_workgroups(m2l.dispatch_x, m2l.dispatch_y, 1);
                }
                let l_bytes = (m2l_read_pts * Q * 4) as u64;
                if l_bytes > 0 {
                    encoder.copy_buffer_to_buffer(
                        &m2l.locals_buf,
                        0,
                        &m2l.locals_readback,
                        0,
                        l_bytes,
                    );
                }
            }
        }
        let out_bytes = own_bytes.len() as u64;
        encoder.copy_buffer_to_buffer(&bufs.out_buf, 0, &bufs.readback_buf, 0, out_bytes);
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = bufs.readback_buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let m2l_rx = self
            .far
            .as_ref()
            .and_then(|f| f.m2l.as_ref())
            .filter(|_| m2l_read_pts > 0)
            .map(|m2l| {
                let l_bytes = (m2l_read_pts * Q * 4) as u64;
                let ls = m2l.locals_readback.slice(0..l_bytes);
                let (ltx, lrx) = std::sync::mpsc::channel();
                ls.map_async(wgpu::MapMode::Read, move |res| {
                    let _ = ltx.send(res);
                });
                (m2l, l_bytes, lrx)
            });
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .ok()?;
        rx.recv().ok()?.ok()?;
        let mapped = slice.get_mapped_range().ok()?;
        let vals: &[[[f32; Q]; 2]] = bytemuck::cast_slice(&mapped);
        let targets = vals.to_vec();
        drop(mapped);
        bufs.readback_buf.unmap();

        let m2l_locals = if let Some((m2l, l_bytes, lrx)) = m2l_rx {
            lrx.recv().ok()?.ok()?;
            let ls = m2l.locals_readback.slice(0..l_bytes);
            let mapped = ls.get_mapped_range().ok()?;
            let lvals: &[[f32; Q]] = bytemuck::cast_slice(&mapped);
            let out = lvals.to_vec();
            drop(mapped);
            m2l.locals_readback.unmap();
            Some(out)
        } else {
            None
        };
        if failed() {
            return None;
        }
        Some(GpuEvalOut {
            targets,
            m2l_locals,
        })
    }
}

fn dispatch_2d(count: u32, max_x: u32) -> (u32, u32) {
    let dx = count.min(max_x).max(1);
    let dy = count.div_ceil(dx).max(1);
    (dx, dy)
}

fn split_hi_lo(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

#[allow(clippy::too_many_arguments, reason = "internal GPU buffer builder")]
fn build_far(
    ctx: &GpuContext,
    sources: &[Source],
    nodes: &[Node],
    m2p_ptr: &[u32],
    m2p_list: &[(u32, u8)],
    m2l_lists: &[Vec<(u32, u8)>],
    unit: f32,
    out_buf: &wgpu::Buffer,
    budget: &mut u64,
) -> Option<GpuFar> {
    let n = sources.len();
    let nn = nodes.len();
    let mut grid_meta: Vec<[u32; 4]> = vec![[0; 4]; nn * 3];
    let mut grid_offsets: Vec<[(usize, usize); 3]> = vec![[(0, 0); 3]; nn];
    let mut grid_pts: Vec<[f32; 4]> = Vec::new();
    // Put grid 2 moments first so `nearly()` uploads and reads only the grid 2 prefix.
    let mut mom_cursor = 0u32;
    for (k, node) in nodes.iter().enumerate() {
        let g = &node.grids[2];
        let p_off = grid_pts.len() as u32;
        let len = g.count();
        for j in 0..len {
            grid_pts.push([g.all[0][j], g.all[1][j], g.all[2][j], 0.0]);
        }
        grid_meta[k * 3 + 2] = [p_off, len as u32, mom_cursor, 0];
        grid_offsets[k][2] = (mom_cursor as usize, len);
        mom_cursor += len as u32;
    }
    let grid2_pts = mom_cursor as usize;
    for (k, node) in nodes.iter().enumerate() {
        for gi in [0usize, 1usize] {
            let g = &node.grids[gi];
            let p_off = grid_pts.len() as u32;
            let len = g.count();
            for j in 0..len {
                grid_pts.push([g.all[0][j], g.all[1][j], g.all[2][j], 0.0]);
            }
            grid_meta[k * 3 + gi] = [p_off, len as u32, mom_cursor, 0];
            grid_offsets[k][gi] = (mom_cursor as usize, len);
            mom_cursor += len as u32;
        }
    }
    let all_pts = mom_cursor as usize;
    let mom_bytes = ((all_pts as u64) * 32).max(32);
    let shared_need =
        (nn as u64) * 32 + (grid_meta.len() as u64) * 16 + (grid_pts.len() as u64) * 16 + mom_bytes;
    if shared_need > *budget || mom_bytes > ctx.max_binding {
        return None;
    }
    *budget -= shared_need;

    let mut node_pos: Vec<[f32; 8]> = Vec::with_capacity(nn);
    for node in nodes {
        let (x0, x1) = split_hi_lo(node.centre[0]);
        let (y0, y1) = split_hi_lo(node.centre[1]);
        let (z0, z1) = split_hi_lo(node.centre[2]);
        node_pos.push([x0, y0, z0, 0.0, x1, y1, z1, 0.0]);
    }
    let init_ro = |label: &str, bytes: &[u8]| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &[0u8; 16] } else { bytes },
                usage: wgpu::BufferUsages::STORAGE,
            })
    };
    let node_pos_buf = init_ro("far-npos", bytemuck::cast_slice(&node_pos));
    let meta_buf = init_ro("far-meta", bytemuck::cast_slice(&grid_meta));
    let pts_buf = init_ro("far-pts", bytemuck::cast_slice(&grid_pts));
    let moments_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("far-moments"),
        size: mom_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Optional M2P bind group.
    let m2p = if !m2p_list.is_empty() {
        let packed_list: Vec<u32> = m2p_list
            .iter()
            .map(|&(node, g)| (node << 2) | u32::from(g))
            .collect();
        let need =
            (n as u64) * 32 + (m2p_ptr.len() as u64) * 4 + (packed_list.len() as u64) * 4 + 16;
        if need <= *budget && (packed_list.len() as u64) * 4 <= ctx.max_binding {
            *budget -= need;
            let mut target_pos: Vec<[f32; 8]> = Vec::with_capacity(n);
            for s in sources {
                let (x0, x1) = split_hi_lo(s.at[0]);
                let (y0, y1) = split_hi_lo(s.at[1]);
                let (z0, z1) = split_hi_lo(s.at[2]);
                target_pos.push([x0, y0, z0, unit * s.long as f32, x1, y1, z1, 0.0]);
            }
            let wg_total = (n as u32).div_ceil(64).max(1);
            let (dispatch_x, dispatch_y) = dispatch_2d(wg_total, ctx.max_wg_x);
            let dispatch_x_threads = dispatch_x * 64;
            let params = M2pParams {
                target_count: n as u32,
                dispatch_x_threads,
                least_grid: 0,
                _pad: 0,
            };
            let params_buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m2p-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let target_pos_buf = init_ro("m2p-tpos", bytemuck::cast_slice(&target_pos));
            let ptr_buf = init_ro("m2p-ptr", bytemuck::cast_slice(m2p_ptr));
            let list_buf = init_ro("m2p-list", bytemuck::cast_slice(&packed_list));
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m2p-bg"),
                layout: &ctx.m2p_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: target_pos_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: node_pos_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: list_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: moments_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            Some(GpuM2p {
                params_buf,
                bind_group,
                dispatch_x,
                dispatch_y,
                dispatch_x_threads,
            })
        } else {
            None
        }
    } else {
        None
    };

    // Optional M2L bind group.
    let mut active_nodes = Vec::new();
    let mut m2l_ptr = Vec::with_capacity(nn + 1);
    let mut m2l_list = Vec::new();
    m2l_ptr.push(0u32);
    for (k, list) in m2l_lists.iter().enumerate() {
        if !list.is_empty() {
            active_nodes.push(k as u32);
            for &(s, g) in list {
                m2l_list.push((s << 2) | u32::from(g));
            }
        }
        m2l_ptr.push(m2l_list.len() as u32);
    }
    let m2l = if !active_nodes.is_empty() {
        let need = (active_nodes.len() as u64) * 4
            + (m2l_ptr.len() as u64) * 4
            + (m2l_list.len() as u64) * 4
            + mom_bytes * 2
            + 16;
        if need <= *budget && (m2l_list.len() as u64) * 4 <= ctx.max_binding {
            *budget -= need;
            let active_count = active_nodes.len() as u32;
            let (dispatch_x, dispatch_y) = dispatch_2d(active_count, ctx.max_wg_x);
            let params = M2lParams {
                active_count,
                dispatch_x,
                least_grid: 0,
                _pad: 0,
            };
            let params_buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m2l-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let active_buf = init_ro("m2l-active", bytemuck::cast_slice(&active_nodes));
            let ptr_buf = init_ro("m2l-ptr", bytemuck::cast_slice(&m2l_ptr));
            let list_buf = init_ro("m2l-list", bytemuck::cast_slice(&m2l_list));
            let locals_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m2l-locals"),
                size: mom_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let locals_readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m2l-readback"),
                size: mom_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m2l-bg"),
                layout: &ctx.m2l_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: active_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: node_pos_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: list_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: moments_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: locals_buf.as_entire_binding(),
                    },
                ],
            });
            Some(GpuM2l {
                params_buf,
                locals_buf,
                locals_readback,
                bind_group,
                active_count,
                dispatch_x,
                dispatch_y,
                grid_offsets,
            })
        } else {
            None
        }
    } else {
        None
    };

    if m2p.is_none() && m2l.is_none() {
        return None;
    }
    Some(GpuFar {
        moments_buf,
        grid2_pts,
        all_pts,
        m2p,
        m2l,
    })
}

fn build_near_chunks(
    ctx: &GpuContext,
    n: usize,
    near: &NearFlat,
    own_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
    budget: &mut u64,
) -> Option<(Vec<NearChunk>, Option<StreamScratch>)> {
    let max_pairs = (ctx.max_binding / 8).max(1) as usize;
    let max_segs = (ctx.max_binding / 8).max(1) as usize;
    let mut ranges = Vec::new();
    let mut lo = 0usize;
    while lo < n {
        let p0 = near.pair_ptr[lo];
        let s0 = near.seg_ptr[lo] as usize;
        let mut hi = lo + 1;
        while hi < n {
            let p_next = near.pair_ptr[hi + 1] - p0;
            let s_next = near.seg_ptr[hi + 1] as usize - s0;
            if p_next > max_pairs || s_next > max_segs {
                break;
            }
            hi += 1;
        }
        let p1 = near.pair_ptr[hi];
        let s1 = near.seg_ptr[hi] as usize;
        if p1 - p0 > max_pairs || s1 - s0 > max_segs {
            return None;
        }
        ranges.push((lo, hi, s0, s1, p0, p1));
        lo = hi;
    }

    // Reserve scratch space up front if not all chunks fit in `budget`.
    let total_need: u64 = ranges
        .iter()
        .map(|&(lo, hi, s0, s1, p0, p1)| chunk_bytes(hi - lo, s1 - s0, p1 - p0))
        .sum();
    let mut max_stream = (0usize, 0usize, 0usize);
    let mut chunks = Vec::with_capacity(ranges.len());
    let reserve_for_stream = if total_need > *budget {
        ranges
            .iter()
            .map(|&(lo, hi, s0, s1, p0, p1)| chunk_bytes(hi - lo, s1 - s0, p1 - p0))
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    if reserve_for_stream > *budget {
        return None;
    }
    let resident_limit = *budget - reserve_for_stream;
    let mut used_resident = 0u64;

    for (lo, hi, s0, s1, p0, p1) in ranges {
        let count = hi - lo;
        let need = chunk_bytes(count, s1 - s0, p1 - p0);
        if used_resident + need <= resident_limit {
            used_resident += need;
            let (dx, dy) = dispatch_2d(count as u32, ctx.max_wg_x);
            let params = NearParams {
                target_count: count as u32,
                dispatch_x: dx,
                out_offset: lo as u32,
                _pad: 0,
            };
            let seg_ptr_local: Vec<u32> = near.seg_ptr[lo..=hi]
                .iter()
                .map(|&s| s - s0 as u32)
                .collect();
            let pair_ptr_local: Vec<u32> = near.pair_ptr[lo..hi]
                .iter()
                .map(|&p| (p - p0) as u32)
                .collect();
            let params_buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("near-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let init_ro = |label: &str, bytes: &[u8]| {
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents: if bytes.is_empty() { &[0u8; 8] } else { bytes },
                        usage: wgpu::BufferUsages::STORAGE,
                    })
            };
            let seg_ptr_buf = init_ro("near-sptr", bytemuck::cast_slice(&seg_ptr_local));
            let pair_ptr_buf = init_ro("near-pptr", bytemuck::cast_slice(&pair_ptr_local));
            let segs_buf = init_ro("near-segs", bytemuck::cast_slice(&near.segs[s0..s1]));
            let pairs_buf = init_ro("near-pairs", bytemuck::cast_slice(&near.pairs[p0..p1]));
            let bind_group = make_near_bg(
                ctx,
                &params_buf,
                &seg_ptr_buf,
                &pair_ptr_buf,
                &segs_buf,
                &pairs_buf,
                own_buf,
                out_buf,
            );
            chunks.push(NearChunk::Resident {
                dispatch_x: dx,
                dispatch_y: dy,
                bind_group,
            });
        } else {
            max_stream.0 = max_stream.0.max(count);
            max_stream.1 = max_stream.1.max(s1 - s0);
            max_stream.2 = max_stream.2.max(p1 - p0);
            chunks.push(NearChunk::Streamed {
                target_start: lo,
                target_count: count,
                seg_start: s0,
                seg_end: s1,
                pair_start: p0,
                pair_end: p1,
            });
        }
    }
    *budget -= used_resident;

    let stream = if max_stream.0 > 0 {
        let scratch_need = chunk_bytes(max_stream.0, max_stream.1, max_stream.2);
        if scratch_need > *budget {
            return None;
        }
        *budget -= scratch_need;
        let params_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mk = |label: &str, bytes: u64| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(8),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let seg_ptr_buf = mk("stream-sptr", ((max_stream.0 + 1) as u64) * 4);
        let pair_ptr_buf = mk("stream-pptr", (max_stream.0 as u64) * 4);
        let segs_buf = mk("stream-segs", (max_stream.1 as u64) * 8);
        let pairs_buf = mk("stream-pairs", (max_stream.2 as u64) * 8);
        let bind_group = make_near_bg(
            ctx,
            &params_buf,
            &seg_ptr_buf,
            &pair_ptr_buf,
            &segs_buf,
            &pairs_buf,
            own_buf,
            out_buf,
        );
        Some(StreamScratch {
            params_buf,
            seg_ptr_buf,
            pair_ptr_buf,
            segs_buf,
            pairs_buf,
            bind_group,
        })
    } else {
        None
    };

    Some((chunks, stream))
}

fn chunk_bytes(targets: usize, segs: usize, pairs: usize) -> u64 {
    ((targets + 1) as u64) * 4 + (targets as u64) * 4 + (segs as u64) * 8 + (pairs as u64) * 8 + 16
}

#[allow(clippy::too_many_arguments, reason = "wgpu bind group entries")]
fn make_near_bg(
    ctx: &GpuContext,
    params_buf: &wgpu::Buffer,
    seg_ptr_buf: &wgpu::Buffer,
    pair_ptr_buf: &wgpu::Buffer,
    segs_buf: &wgpu::Buffer,
    pairs_buf: &wgpu::Buffer,
    own_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("near-bg"),
        layout: &ctx.near_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: seg_ptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: pair_ptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: segs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: pairs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: own_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}
