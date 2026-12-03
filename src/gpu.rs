//! Optional `wgpu` compute backend (feature `gpu`).
//!
//! The whole DFSMN stack runs as three generic WGSL kernels — a tiled GEMM
//! for every `Linear` layer (`dfsmn.wgsl`), a shared-memory-tiled depthwise FSMN
//! convolution (`fsmn.wgsl`, a separate module so no driver sums the two
//! workgroup-storage footprints), and the output sigmoid. Every dispatch for
//! one chunk is recorded into a **single** `ComputePass`; the only per-chunk
//! uploads are the feature matrix and the frame count, so the weights
//! (uploaded once) and per-layer uniforms stay static.
//!
//! Chunks of a long input are **double buffered**: two workspaces (`SLOTS`) are
//! rotated so chunk `i+1` uploads and executes while chunk `i`'s staging buffer
//! is mapped and copied out on the host.
//!
//! Everything here is deliberately vendor-neutral: the device is requested
//! with `Features::empty()` and `Limits::default()`, workgroups never exceed
//! 256 threads, and no kernel uses more than 16 KB of workgroup storage (GEMM
//! 8,448 B, FSMN 14,336 B, output 0 B). Two environment variables let a
//! multi-GPU machine pin the backend/adapter:
//!
//! - `FIRERED_BACKEND` = `vulkan` | `dx12` | `metal` | `gl` | `primary`
//! - `FIRERED_ADAPTER` = case-insensitive substring of the adapter
//!   name / device type / driver (e.g. `Intel`, `NVIDIA`)

use crate::model::{DetectModel, GpuFsmnView, GpuLinearView, GpuWeightsView, ModelMeta};
use anyhow::{Context, Result, anyhow, bail};
use ndarray::Array2;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::util::DeviceExt;

/// Workgroup shapes used by the WGSL kernels; must match the shaders.
const GEMM_TILE: usize = 64; // BM == BN
const FSMN_CHANNELS_PER_GROUP: usize = 64;
const FSMN_FRAMES_PER_GROUP: usize = 16;
const SIGMOID_FRAMES_PER_GROUP: usize = 64;

/// Workspaces kept in flight at once, so chunk `i+1` uploads and runs on the
/// GPU while chunk `i`'s staging buffer is mapped and read back on the host.
const SLOTS: usize = 2;

/// First-call workspace size. Short inputs cache a modest buffer; a long
/// utterance grows it once and then reuses it for every chunk.
const MIN_CAP_FRAMES: usize = 4096;

/// f32 slice -> little-endian bytes, with no extra crate dependency.
///
/// Little-endian hosts (every platform this runs on) borrow the slice
/// directly; a big-endian host falls back to an owned `to_le_bytes` copy.
fn f32_as_bytes(s: &[f32]) -> std::borrow::Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` has no padding or invalid bit patterns, and the
        // returned slice's lifetime is tied to `s`.
        std::borrow::Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        })
    }
    #[cfg(target_endian = "big")]
    {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(s));
        for v in s {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::borrow::Cow::Owned(bytes)
    }
}

/// `u32` slice -> little-endian bytes, for the dimension uniforms.
fn u32_as_bytes(s: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(s.len() * 4);
    for v in s {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Which workspace activation buffer a dispatch reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Buf {
    Feat,
    H,
    P,
    Mem,
    DnnA,
    DnnB,
}

/// One dispatch in the per-chunk schedule.
#[derive(Debug, Clone, Copy)]
enum Step {
    Gemm { layer: usize },
    Fsmn { layer: usize },
    Sigmoid,
}

/// Static per-`Linear` state: weight, bias (or a 4-byte dummy), dims, flags.
struct GemmLayer {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
    u_layer: wgpu::Buffer,
    n: usize,
}

/// Static state of the output projection, fused into `out_sigmoid`.
struct OutLayer {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
}

/// Static per-FSMN state: tap-major filters + dimensions.
struct FsmnLayer {
    lookback: wgpu::Buffer,
    lookahead: wgpu::Buffer,
    u_fsmn: wgpu::Buffer,
    p: usize,
}

/// The reusable activation buffers of one workspace.
struct Bufs {
    feat: wgpu::Buffer,
    h: wgpu::Buffer,
    p: wgpu::Buffer,
    mem: wgpu::Buffer,
    dnn_a: wgpu::Buffer,
    dnn_b: wgpu::Buffer,
    probs: wgpu::Buffer,
}

impl Bufs {
    fn get(&self, kind: Buf) -> &wgpu::Buffer {
        match kind {
            Buf::Feat => &self.feat,
            Buf::H => &self.h,
            Buf::P => &self.p,
            Buf::Mem => &self.mem,
            Buf::DnnA => &self.dnn_a,
            Buf::DnnB => &self.dnn_b,
        }
    }
}

/// Everything one in-flight chunk needs, duplicated per [`SLOTS`] slot so two
/// chunks never share a buffer, a uniform or a staging mapping.
struct Slot {
    bufs: Bufs,
    /// Read-back staging buffer, mapped while the next chunk runs.
    staging: wgpu::Buffer,
    /// Set by the staging map callback; reset before every `map_async`.
    mapped: std::sync::Arc<AtomicBool>,
    /// Per-chunk frame count; per slot because both slots can be dispatching.
    u_batch: wgpu::Buffer,
    gemm_bgs: Vec<wgpu::BindGroup>,
    fsmn_bgs: Vec<wgpu::BindGroup>,
    out_bg: wgpu::BindGroup,
}

/// Reusable per-device scratch, reused across chunks and calls.
struct Workspace {
    cap_t: usize,
    slots: Vec<Slot>,
}

/// One chunk of a pipelined run: which input frames it consumes and which
/// output rows it fills.
#[derive(Debug, Clone, Copy)]
struct ChunkJob {
    /// First input frame of the slice (a causal chunk starts at its halo).
    in_start: usize,
    /// Frames in the slice, halo prefix included.
    in_frames: usize,
    /// First output row to write.
    out_row: usize,
    /// Rows to drop from the start of the read-back (the halo prefix).
    skip: usize,
    /// Rows to keep after `skip`.
    keep: usize,
}

/// GPU-resident copy of one [`DetectModel`].
///
/// Weights are uploaded once in [`GpuModel::from_detect_model`]. The mutable
/// workspace is behind a `Mutex`, so every `forward_*` method takes `&self`
/// and the model is `Send + Sync` like the CPU one.
pub struct GpuModel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: String,
    meta: ModelMeta,
    /// Summed lookback padding of every FSMN layer (the causal halo).
    halo: usize,
    head_dim: usize,
    gemm_pipeline: wgpu::ComputePipeline,
    fsmn_pipeline: wgpu::ComputePipeline,
    out_pipeline: wgpu::ComputePipeline,
    gemm_bgl: wgpu::BindGroupLayout,
    fsmn_bgl: wgpu::BindGroupLayout,
    out_bgl: wgpu::BindGroupLayout,
    u_out: wgpu::Buffer,
    gemm_layers: Vec<GemmLayer>,
    gemm_io: Vec<(Buf, Buf)>,
    fsmn_layers: Vec<FsmnLayer>,
    fsmn_io: Vec<(Buf, Buf)>,
    /// Output projection weights, read by `out_sigmoid`.
    out: OutLayer,
    /// Activation buffer holding the last DNN layer's output.
    head_out: Buf,
    plan: Vec<Step>,
    ws: Mutex<Option<Workspace>>,
}

impl GpuModel {
    /// Upload `model` to the GPU.
    ///
    /// `require_hardware` selects the adapter policy: `true` (used by
    /// `Device::Auto`) only accepts a `DiscreteGpu`/`IntegratedGpu` adapter;
    /// `false` (used by `Device::Gpu`) falls back to `request_adapter` with
    /// `HighPerformance`. `FIRERED_BACKEND` / `FIRERED_ADAPTER` always win
    /// when set.
    pub fn from_detect_model(model: &DetectModel, require_hardware: bool) -> Result<Self> {
        let view = model.gpu_weights();

        let backends = backends_from_env()?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = select_adapter(&instance, backends, require_hardware)?;
        let info = adapter.get_info();
        let adapter_info = describe(&info);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fireredvad"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            ..Default::default()
        }))
        .with_context(|| format!("failed to create a wgpu device on {adapter_info}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fireredvad.dfsmn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("dfsmn.wgsl").into()),
        });
        // The FSMN convolution has its own module: its 14 KB shared tile and
        // the GEMM's 8 KB one must never be summed into a single module's
        // workgroup-storage total (`Limits::default()` allows 16 KB).
        let fsmn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fireredvad.fsmn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fsmn.wgsl").into()),
        });

        // Binding 0 is the shared per-chunk uniform; every kernel owns a
        // disjoint block of the remaining bindings (see the shader sources).
        let uniform = wgpu::BufferBindingType::Uniform;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let gemm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fireredvad.gemm"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, read),
                entry(3, read),
                entry(4, read),
                entry(5, write),
            ],
        });
        let fsmn_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fireredvad.fsmn"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, read),
                entry(3, read),
                entry(4, read),
                entry(5, write),
            ],
        });
        let out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fireredvad.out"),
            entries: &[
                entry(0, uniform),
                entry(11, uniform),
                entry(12, read),
                entry(13, read),
                entry(14, read),
                entry(15, write),
            ],
        });
        let pipeline = |label: &str,
                        module: &wgpu::ShaderModule,
                        bgl: &wgpu::BindGroupLayout,
                        entry_point: &str|
         -> wgpu::ComputePipeline {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let gemm_pipeline =
            pipeline("fireredvad.gemm_tiled", &shader, &gemm_bgl, "gemm_tiled");
        let fsmn_pipeline = pipeline(
            "fireredvad.fsmn_conv",
            &fsmn_shader,
            &fsmn_bgl,
            "fsmn_conv",
        );
        let out_pipeline = pipeline("fireredvad.out_sigmoid", &shader, &out_bgl, "out_sigmoid");

        let u_out = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fireredvad.u_out"),
            contents: &u32_as_bytes(&[view.out.k as u32, view.out.n as u32, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        // The output projection is fused into `out_sigmoid`, so its weights
        // stand alone instead of joining the GEMM layer list.
        let out = OutLayer {
            weight: weight_buffer(&device, view.out.weight),
            bias: bias_buffer(&device, view.out.bias),
        };

        let mut gpu = Self {
            device,
            queue,
            adapter_info,
            meta: view.meta.clone(),
            halo: 0,
            head_dim: view.p,
            gemm_pipeline,
            fsmn_pipeline,
            out_pipeline,
            gemm_bgl,
            fsmn_bgl,
            out_bgl,
            u_out,
            gemm_layers: Vec::new(),
            gemm_io: Vec::new(),
            fsmn_layers: Vec::new(),
            fsmn_io: Vec::new(),
            out,
            head_out: Buf::Mem,
            plan: Vec::new(),
            ws: Mutex::new(None),
        };
        gpu.build_plan(&view);
        Ok(gpu)
    }

    /// Description of the adapter in use, e.g.
    /// `Intel(R) Graphics [IntegratedGpu, Vulkan, driver ...]`.
    pub fn adapter_info(&self) -> String {
        self.adapter_info.clone()
    }

    /// Forward one contiguous `[t_max, idim]` feature slice.
    pub fn forward_slice(&self, feat: &[f32], t_max: usize) -> Result<Array2<f32>> {
        let (idim, odim) = (self.meta.idim, self.meta.odim);
        if t_max == 0 {
            return Ok(Array2::zeros((0, odim)));
        }
        if feat.len() != t_max * idim {
            bail!(
                "forward_slice: expected {} floats ({} frames x {} dims), got {}",
                t_max * idim,
                t_max,
                idim,
                feat.len()
            );
        }
        self.check_chunk_size(t_max)?;
        self.run(feat, t_max)
    }

    /// Forward `[T, idim]` features in non-overlapping chunks, keeping the
    /// exact `chunk_max_frame` split points of the CPU facades (every chunk is
    /// an independent forward pass, so boundaries matter).
    pub fn forward_chunked(
        &self,
        feat: &Array2<f32>,
        chunk_max_frame: usize,
    ) -> Result<Array2<f32>> {
        let chunk = chunk_max_frame.max(1);
        let total = feat.nrows();
        let (idim, odim) = (self.meta.idim, self.meta.odim);
        if total == 0 {
            return Ok(Array2::zeros((0, odim)));
        }
        if feat.ncols() != idim {
            bail!(
                "forward_chunked: expected {idim} feature dims, got {}",
                feat.ncols()
            );
        }
        let feat_std = feat.as_standard_layout();
        let feat_slice = feat_std.as_slice().expect("standard layout is contiguous");
        if total.div_ceil(chunk) <= 1 {
            return self.forward_slice(feat_slice, total);
        }
        let jobs: Vec<ChunkJob> = (0..total.div_ceil(chunk))
            .map(|ci| {
                let start = ci * chunk;
                let n = (start + chunk).min(total) - start;
                ChunkJob {
                    in_start: start,
                    in_frames: n,
                    out_row: start,
                    skip: 0,
                    keep: n,
                }
            })
            .collect();
        let mut out = vec![0.0f32; total * odim];
        self.run_chunks(feat_slice, &jobs, &mut out)?;
        Ok(Array2::from_shape_vec((total, odim), out).expect("chunked output shape"))
    }

    /// Causal chunked forward with the same split points and halo as
    /// [`DetectModel::forward_causal_chunked`], so a GPU Stream-VAD run keeps
    /// the exact probabilities of the frame-by-frame CPU stream.
    pub fn forward_causal_chunked(
        &self,
        feat: &[f32],
        t_max: usize,
        chunk_frames: usize,
    ) -> Result<Array2<f32>> {
        let (idim, odim) = (self.meta.idim, self.meta.odim);
        if t_max == 0 {
            return Ok(Array2::zeros((0, odim)));
        }
        if feat.len() != t_max * idim {
            bail!(
                "forward_causal_chunked: expected {} floats, got {}",
                t_max * idim,
                feat.len()
            );
        }
        let chunk_frames = chunk_frames.max(1);
        // Models with lookahead are not causal; the CPU path runs them whole.
        if self.meta.n2 > 0 || t_max <= chunk_frames {
            return self.forward_slice(feat, t_max);
        }

        let halo = self.halo;
        let jobs: Vec<ChunkJob> = (0..t_max.div_ceil(chunk_frames))
            .map(|ci| {
                let start = ci * chunk_frames;
                let end = (start + chunk_frames).min(t_max);
                let slice_start = start.saturating_sub(halo);
                ChunkJob {
                    in_start: slice_start,
                    in_frames: end - slice_start,
                    out_row: start,
                    skip: start - slice_start,
                    keep: end - start,
                }
            })
            .collect();
        let mut out = vec![0.0f32; t_max * odim];
        self.run_chunks(feat, &jobs, &mut out)?;
        Ok(Array2::from_shape_vec((t_max, odim), out).expect("chunked output shape"))
    }

    fn add_gemm(
        &mut self,
        plan: &mut Vec<Step>,
        w: &GpuLinearView<'_>,
        relu: bool,
        a: Buf,
        c: Buf,
    ) {
        let layer = self.gemm_layers.len();
        self.gemm_layers.push(gemm_layer(&self.device, w, relu));
        self.gemm_io.push((a, c));
        plan.push(Step::Gemm { layer });
    }

    fn add_fsmn(
        &mut self,
        plan: &mut Vec<Step>,
        f: &GpuFsmnView<'_>,
        add_to_dst: bool,
        x: Buf,
        dst: Buf,
    ) {
        let layer = self.fsmn_layers.len();
        self.fsmn_layers
            .push(fsmn_layer(&self.device, f, self.meta.p, add_to_dst));
        self.fsmn_io.push((x, dst));
        plan.push(Step::Fsmn { layer });
    }

    /// Build the static layer set and the per-chunk dispatch schedule.
    fn build_plan(&mut self, view: &GpuWeightsView<'_>) {
        let mut plan = Vec::new();
        self.add_gemm(&mut plan, &view.fc1, true, Buf::Feat, Buf::H);
        self.add_gemm(&mut plan, &view.fc2, true, Buf::H, Buf::P);
        self.add_fsmn(&mut plan, &view.fsmn1, false, Buf::P, Buf::Mem);

        for block in &view.blocks {
            self.add_gemm(&mut plan, &block.fc1, true, Buf::Mem, Buf::H);
            self.add_gemm(&mut plan, &block.fc2, false, Buf::H, Buf::P);
            self.add_fsmn(&mut plan, &block.fsmn, true, Buf::P, Buf::Mem);
        }

        // Head: the DNN stack reads the FSMN residual directly (the CPU copies
        // it into a tile buffer only as a scratch-management detail).
        let mut cur = Buf::Mem;
        for (i, d) in view.dnn.iter().enumerate() {
            self.head_dim = self.head_dim.max(d.n);
            let out = if i % 2 == 0 { Buf::DnnA } else { Buf::DnnB };
            self.add_gemm(&mut plan, d, true, cur, out);
            cur = out;
        }
        self.head_out = cur;
        plan.push(Step::Sigmoid);

        self.halo = std::iter::once(&view.fsmn1)
            .chain(view.blocks.iter().map(|b| &b.fsmn))
            .map(|f| f.n1.saturating_sub(1) * f.s1)
            .sum();
        self.plan = plan;
    }

    /// Reject a chunk whose activation buffer would exceed the device's
    /// storage-binding limit (the facades chunk well below it).
    fn check_chunk_size(&self, t_max: usize) -> Result<()> {
        let widest = self
            .meta
            .idim
            .max(self.meta.h)
            .max(self.meta.p)
            .max(self.head_dim) as u64;
        let bytes = widest * 4 * t_max as u64;
        let max = self.device.limits().max_storage_buffer_binding_size;
        if bytes > max {
            bail!(
                "GPU chunk of {t_max} frames needs {bytes} bytes per activation buffer, \
                 over the device limit of {max}; split the input into smaller chunks"
            );
        }
        Ok(())
    }

    /// Record every dispatch for one chunk into a single compute pass, submit
    /// once, and read the `[t_max, odim]` probabilities back.
    fn run(&self, feat: &[f32], t_max: usize) -> Result<Array2<f32>> {
        let odim = self.meta.odim;
        let job = ChunkJob {
            in_start: 0,
            in_frames: t_max,
            out_row: 0,
            skip: 0,
            keep: t_max,
        };
        let mut out = vec![0.0f32; t_max * odim];
        self.run_chunks(feat, &[job], &mut out)?;
        Ok(Array2::from_shape_vec((t_max, odim), out).expect("forward output shape"))
    }

    /// Pipeline `jobs` through the [`SLOTS`] workspaces.
    fn run_chunks(&self, feat: &[f32], jobs: &[ChunkJob], out: &mut [f32]) -> Result<()> {
        let (idim, odim) = (self.meta.idim, self.meta.odim);
        let cap = jobs.iter().map(|j| j.in_frames).max().unwrap_or(0);
        if cap == 0 {
            return Ok(());
        }
        self.check_chunk_size(cap)?;
        let mut guard = self.ws.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().map_or(true, |ws| ws.cap_t < cap) {
            *guard = Some(self.build_workspace(cap.max(MIN_CAP_FRAMES)));
        }
        let ws = guard.as_ref().expect("workspace just built");

        let mut pending: [Option<wgpu::SubmissionIndex>; SLOTS] = std::array::from_fn(|_| None);
        for (i, job) in jobs.iter().enumerate() {
            let slot = &ws.slots[i % SLOTS];
            let slice = &feat[job.in_start * idim..(job.in_start + job.in_frames) * idim];
            pending[i % SLOTS] = Some(self.submit_chunk(slot, slice, job.in_frames));

            // Tie this staging mapping to *this* submission: it resolves as
            // soon as this chunk finishes, even with a later chunk queued.
            let bytes = (job.in_frames * odim * 4) as u64;
            slot.mapped.store(false, Ordering::Relaxed);
            let flag = slot.mapped.clone();
            slot.staging
                .slice(..bytes)
                .map_async(wgpu::MapMode::Read, move |result| {
                    flag.store(result.is_ok(), Ordering::Relaxed);
                });

            if i > 0 {
                let prev = i - 1;
                let sub = pending[prev % SLOTS]
                    .take()
                    .expect("slot was submitted before draining it");
                self.drain_chunk(&ws.slots[prev % SLOTS], sub, &jobs[prev], out)?;
            }
        }
        let last = jobs.len() - 1;
        let sub = pending[last % SLOTS].take().expect("last slot submitted");
        self.drain_chunk(&ws.slots[last % SLOTS], sub, &jobs[last], out)
    }

    /// Upload one chunk, record its whole plan into a single compute pass and
    /// submit it. Returns the submission index to wait on before reading the
    /// staging buffer.
    fn submit_chunk(&self, slot: &Slot, feat: &[f32], t_max: usize) -> wgpu::SubmissionIndex {
        // The only per-chunk uploads: the features and the frame count. Weight
        // and layer uniforms were uploaded once at init.
        self.queue
            .write_buffer(&slot.bufs.feat, 0, &f32_as_bytes(feat));
        self.queue
            .write_buffer(&slot.u_batch, 0, &u32_as_bytes(&[t_max as u32, 0, 0, 0]));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fireredvad"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fireredvad.dfsmn"),
                timestamp_writes: None,
            });
            let t32 = t_max as u32;
            for step in &self.plan {
                match *step {
                    Step::Gemm { layer } => {
                        let l = &self.gemm_layers[layer];
                        pass.set_pipeline(&self.gemm_pipeline);
                        pass.set_bind_group(0, &slot.gemm_bgs[layer], &[]);
                        pass.dispatch_workgroups(
                            (l.n as u32).div_ceil(GEMM_TILE as u32),
                            t32.div_ceil(GEMM_TILE as u32),
                            1,
                        );
                    }
                    Step::Fsmn { layer } => {
                        let f = &self.fsmn_layers[layer];
                        pass.set_pipeline(&self.fsmn_pipeline);
                        pass.set_bind_group(0, &slot.fsmn_bgs[layer], &[]);
                        pass.dispatch_workgroups(
                            (f.p as u32).div_ceil(FSMN_CHANNELS_PER_GROUP as u32),
                            t32.div_ceil(FSMN_FRAMES_PER_GROUP as u32),
                            1,
                        );
                    }
                    Step::Sigmoid => {
                        pass.set_pipeline(&self.out_pipeline);
                        pass.set_bind_group(0, &slot.out_bg, &[]);
                        pass.dispatch_workgroups(
                            t32.div_ceil(SIGMOID_FRAMES_PER_GROUP as u32),
                            1,
                            1,
                        );
                    }
                }
            }
        }
        let bytes = (t_max * self.meta.odim * 4) as u64;
        encoder.copy_buffer_to_buffer(&slot.bufs.probs, 0, &slot.staging, 0, bytes);
        self.queue.submit([encoder.finish()])
    }

    /// Wait for one chunk's submission, then copy its kept rows out of the
    /// mapped staging buffer.
    fn drain_chunk(
        &self,
        slot: &Slot,
        sub: wgpu::SubmissionIndex,
        job: &ChunkJob,
        out: &mut [f32],
    ) -> Result<()> {
        let odim = self.meta.odim;
        let bytes = (job.in_frames * odim * 4) as u64;
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .map_err(|e| anyhow!("waiting for the GPU submission failed: {e}"))?;
        if !slot.mapped.load(Ordering::Relaxed) {
            // The map callback can trail the fence by one poll.
            self.device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| anyhow!("waiting for the staging read-back failed: {e}"))?;
        }
        if !slot.mapped.load(Ordering::Relaxed) {
            bail!("failed to map the GPU staging buffer for read-back");
        }

        let slice = slot.staging.slice(..bytes);
        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("mapping the staging buffer failed: {e}"))?;
        let src = &view[job.skip * odim * 4..];
        let dst = &mut out[job.out_row * odim..(job.out_row + job.keep) * odim];
        for (d, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        drop(view);
        slot.staging.unmap();
        Ok(())
    }

    /// Allocate the reusable workspace for `cap_t` frames: one [`Slot`] per
    /// in-flight chunk.
    fn build_workspace(&self, cap_t: usize) -> Workspace {
        Workspace {
            cap_t,
            slots: (0..SLOTS).map(|_| self.build_slot(cap_t)).collect(),
        }
    }

    /// Allocate one slot's activation buffers, staging buffer, per-chunk
    /// uniform and bind groups.
    fn build_slot(&self, cap_t: usize) -> Slot {
        let storage = wgpu::BufferUsages::STORAGE;
        let alloc = |label: &str, elems: usize, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (elems * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let (idim, h, p, odim) = (self.meta.idim, self.meta.h, self.meta.p, self.meta.odim);
        let dnn_b_used = self.gemm_io.iter().any(|(_, c)| *c == Buf::DnnB);
        let bufs = Bufs {
            feat: alloc(
                "fireredvad.feat",
                cap_t * idim,
                storage | wgpu::BufferUsages::COPY_DST,
            ),
            h: alloc("fireredvad.h", cap_t * h, storage),
            p: alloc("fireredvad.p", cap_t * p, storage),
            mem: alloc("fireredvad.mem", cap_t * p, storage),
            dnn_a: alloc("fireredvad.dnn_a", cap_t * self.head_dim, storage),
            // A single-layer DNN stack never binds the second buffer.
            dnn_b: alloc(
                "fireredvad.dnn_b",
                if dnn_b_used { cap_t * self.head_dim } else { 1 },
                storage,
            ),
            probs: alloc(
                "fireredvad.probs",
                cap_t * odim,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
        };
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fireredvad.staging"),
            size: (cap_t * odim * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let u_batch = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fireredvad.u_batch"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind = |label: &str, layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };

        let gemm_bgs = self
            .gemm_layers
            .iter()
            .zip(self.gemm_io.iter())
            .map(|(layer, (a, c))| {
                bind(
                    "fireredvad.gemm_bg",
                    &self.gemm_bgl,
                    &[
                        (0, &u_batch),
                        (1, &layer.u_layer),
                        (2, bufs.get(*a)),
                        (3, &layer.weight),
                        (4, &layer.bias),
                        (5, bufs.get(*c)),
                    ],
                )
            })
            .collect();
        let fsmn_bgs = self
            .fsmn_layers
            .iter()
            .zip(self.fsmn_io.iter())
            .map(|(layer, (x, dst))| {
                bind(
                    "fireredvad.fsmn_bg",
                    &self.fsmn_bgl,
                    &[
                        (0, &u_batch),
                        (1, &layer.u_fsmn),
                        (2, &layer.lookback),
                        (3, &layer.lookahead),
                        (4, bufs.get(*x)),
                        (5, bufs.get(*dst)),
                    ],
                )
            })
            .collect();
        let out_bg = bind(
            "fireredvad.out_bg",
            &self.out_bgl,
            &[
                (0, &u_batch),
                (11, &self.u_out),
                (12, &self.out.weight),
                (13, &self.out.bias),
                (14, bufs.get(self.head_out)),
                (15, &bufs.probs),
            ],
        );

        Slot {
            bufs,
            staging,
            mapped: std::sync::Arc::new(AtomicBool::new(false)),
            u_batch,
            gemm_bgs,
            fsmn_bgs,
            out_bg,
        }
    }
}

/// Upload a `[k, n]` weight matrix as a storage buffer.
fn weight_buffer(device: &wgpu::Device, weight: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.weight"),
        contents: &f32_as_bytes(weight),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Upload a bias, or a 4-byte `[0.0]` dummy so bias-less layers still have a
/// valid binding.
fn bias_buffer(device: &wgpu::Device, bias: Option<&[f32]>) -> wgpu::Buffer {
    const DUMMY: [f32; 1] = [0.0];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.bias"),
        contents: &f32_as_bytes(bias.unwrap_or(&DUMMY)),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// One `Linear` upload: `[k, n]` weight, bias (or a 4-byte dummy) and the
/// static dimension/flag uniform.
fn gemm_layer(device: &wgpu::Device, w: &GpuLinearView<'_>, relu: bool) -> GemmLayer {
    let weight = weight_buffer(device, w.weight);
    let bias = bias_buffer(device, w.bias);
    let mut flags = u32::from(w.bias.is_some()); // bit 0: has bias
    if relu {
        flags |= 2; // bit 1: relu
    }
    let u_layer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.u_layer"),
        contents: &u32_as_bytes(&[w.k as u32, w.n as u32, flags, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    GemmLayer {
        weight,
        bias,
        u_layer,
        n: w.n,
    }
}

/// One FSMN layer upload: tap-major filters (a dummy when `n2 == 0`) and the
/// static geometry uniform.
fn fsmn_layer(
    device: &wgpu::Device,
    f: &GpuFsmnView<'_>,
    p: usize,
    add_to_dst: bool,
) -> FsmnLayer {
    const DUMMY: [f32; 1] = [0.0];
    debug_assert_eq!(f.lookback_kp.len(), f.n1 * p);
    debug_assert_eq!(f.lookahead_kp.len(), f.n2 * p);
    let lookback = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.fsmn.lookback"),
        contents: &f32_as_bytes(f.lookback_kp),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let lookahead_slice: &[f32] = if f.n2 == 0 { &DUMMY } else { f.lookahead_kp };
    let lookahead = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.fsmn.lookahead"),
        contents: &f32_as_bytes(lookahead_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let u_fsmn = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fireredvad.u_fsmn"),
        contents: &u32_as_bytes(&[
            p as u32,
            f.n1 as u32,
            f.s1 as u32,
            f.n2 as u32,
            f.s2 as u32,
            u32::from(add_to_dst),
            0,
            0,
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    FsmnLayer {
        lookback,
        lookahead,
        u_fsmn,
        p,
    }
}

/// `FIRERED_BACKEND` -> wgpu backends (default `PRIMARY`).
fn backends_from_env() -> Result<wgpu::Backends> {
    let Ok(value) = std::env::var("FIRERED_BACKEND") else {
        return Ok(wgpu::Backends::PRIMARY);
    };
    let value = value.trim().to_ascii_lowercase();
    if value.is_empty() {
        return Ok(wgpu::Backends::PRIMARY);
    }
    Ok(match value.as_str() {
        "vulkan" => wgpu::Backends::VULKAN,
        "dx12" => wgpu::Backends::DX12,
        "metal" => wgpu::Backends::METAL,
        "gl" | "gles" => wgpu::Backends::GL,
        "primary" => wgpu::Backends::PRIMARY,
        other => bail!(
            "unknown FIRERED_BACKEND={other:?}; expected one of vulkan, dx12, metal, gl, primary"
        ),
    })
}

fn describe(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{} [{:?}, {:?}, driver {} {}]",
        info.name, info.device_type, info.backend, info.driver, info.driver_info
    )
}

fn is_hardware(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    )
}

/// `FIRERED_ADAPTER` substring match against name / device type / driver.
fn adapter_matches(info: &wgpu::AdapterInfo, needle: &str) -> bool {
    let device_type = format!("{:?}", info.device_type);
    [
        info.name.as_str(),
        info.driver.as_str(),
        info.driver_info.as_str(),
        device_type.as_str(),
    ]
    .iter()
    .any(|field| field.to_ascii_lowercase().contains(needle))
}

/// Pick the adapter according to the env overrides and the `require_hardware`
/// policy described in the module docs.
fn select_adapter(
    instance: &wgpu::Instance,
    backends: wgpu::Backends,
    require_hardware: bool,
) -> Result<wgpu::Adapter> {
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() {
        bail!("no wgpu adapter found for backends {backends:?}; check the GPU driver");
    }
    let filter = std::env::var("FIRERED_ADAPTER")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());

    if let Some(needle) = filter {
        let available: Vec<String> = adapters.iter().map(|a| describe(&a.get_info())).collect();
        let found = adapters
            .into_iter()
            .find(|a| adapter_matches(&a.get_info(), &needle));
        let Some(adapter) = found else {
            bail!("FIRERED_ADAPTER={needle:?} matched no adapter; available: {available:?}");
        };
        if require_hardware && !is_hardware(adapter.get_info().device_type) {
            bail!(
                "FIRERED_ADAPTER={needle:?} selected a non-hardware adapter ({}); \
                 Device::Auto needs DiscreteGpu/IntegratedGpu",
                describe(&adapter.get_info())
            );
        }
        return Ok(adapter);
    }

    if require_hardware {
        // Discrete preferred, then integrated; never a software adapter.
        let mut best: Option<(u8, wgpu::Adapter)> = None;
        for adapter in adapters {
            let device_type = adapter.get_info().device_type;
            let rank = match device_type {
                wgpu::DeviceType::DiscreteGpu => 0u8,
                wgpu::DeviceType::IntegratedGpu => 1,
                _ => continue,
            };
            if best.as_ref().map_or(true, |(r, _)| rank < *r) {
                best = Some((rank, adapter));
            }
        }
        return match best {
            Some((_, adapter)) => Ok(adapter),
            None => bail!("no hardware GPU adapter (DiscreteGpu/IntegratedGpu) found"),
        };
    }

    // Explicit `Device::Gpu` without a filter: let wgpu choose the
    // high-performance adapter, falling back to whatever was enumerated.
    match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    })) {
        Ok(adapter) => Ok(adapter),
        Err(_) => Ok(adapters.into_iter().next().expect("non-empty adapters")),
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::model::DetectModel;

    const VAD_META: &[u8] =
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/model/model_meta.json"));
    const VAD_WEIGHTS: &[u8] =
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/model/weights.npz"));
    const AED_META: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/aed/weights.npz.meta.json"
    ));
    const AED_WEIGHTS: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/aed/weights.npz"
    ));
    const SV_META: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/stream_vad/weights.npz.meta.json"
    ));
    const SV_WEIGHTS: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/stream_vad/weights.npz"
    ));

    const FRAMES: usize = 500;

    fn lcg(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 8) as f32 / 16_777_216.0) - 0.5
    }

    fn pseudo_feat(t_max: usize, idim: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..t_max * idim).map(|_| lcg(&mut state) * 4.0).collect()
    }

    fn max_abs_diff(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn cpu_probs(model: &DetectModel, feat: &[f32], t_max: usize) -> Array2<f32> {
        model.forward_slice_with_parallelism(feat, t_max, false)
    }

    fn run_case(meta: &[u8], weights: &[u8], seed: u32) -> (Array2<f32>, Array2<f32>) {
        let model = DetectModel::from_embedded(meta, weights).expect("load model");
        let feat = pseudo_feat(FRAMES, model.meta.idim, seed);
        let cpu = cpu_probs(&model, &feat, FRAMES);
        let gpu = GpuModel::from_detect_model(&model, false).expect("gpu model");
        let got = gpu.forward_slice(&feat, FRAMES).expect("gpu forward");
        (cpu, got)
    }

    #[test]
    fn vad_forward_slice_matches_cpu() {
        let (cpu, gpu) = run_case(VAD_META, VAD_WEIGHTS, 0x1234_5678);
        let diff = max_abs_diff(&cpu, &gpu);
        assert!(diff < 1e-4, "vad max prob diff {diff}");
    }

    #[test]
    fn aed_forward_slice_matches_cpu() {
        let (cpu, gpu) = run_case(AED_META, AED_WEIGHTS, 0x2345_6789);
        let diff = max_abs_diff(&cpu, &gpu);
        assert!(diff < 1e-4, "aed max prob diff {diff}");
    }

    #[test]
    fn stream_vad_forward_slice_matches_cpu() {
        let (cpu, gpu) = run_case(SV_META, SV_WEIGHTS, 0x3456_789a);
        let diff = max_abs_diff(&cpu, &gpu);
        assert!(diff < 1e-4, "stream-vad max prob diff {diff}");
    }

    #[test]
    fn stream_vad_causal_chunked_matches_cpu() {
        let model = DetectModel::from_embedded(SV_META, SV_WEIGHTS).expect("load sv model");
        let feat = pseudo_feat(FRAMES, model.meta.idim, 0x4567_89ab);
        let cpu = model.forward_causal_chunked(&feat, FRAMES, 64);
        let gpu_model = GpuModel::from_detect_model(&model, false).expect("gpu model");
        let gpu = gpu_model
            .forward_causal_chunked(&feat, FRAMES, 64)
            .expect("gpu causal forward");
        let diff = max_abs_diff(&cpu, &gpu);
        assert!(diff < 1e-4, "stream-vad causal chunked max prob diff {diff}");
    }
}
