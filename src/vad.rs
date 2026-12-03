//! High-level VAD facade.
//!
//! [`Vad`] bundles the embedded pretrained model, CMVN stats, and fbank
//! extractor into one reusable object, exposing a one-shot `detect_wav` /
//! `detect_pcm` API so callers never have to wire the pipeline together
//! themselves. The CLI is now just a thin wrapper around this type.

use crate::audio::read_wav_and_resample_to_16k;
use crate::cmvn::Cmvn;
use crate::device::Device;
use crate::fbank::FbankExtractor;
use crate::model::DetectModel;
use crate::postprocess::{VadConfig, VadOutput, decision_to_segment, process_probs};
use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;
use std::path::Path;

// The pretrained model is compiled into the binary via include_bytes! /
// include_str!, so a single shipped artifact is self-contained.
const EMBED_MODEL_META: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/model_meta.json"
));
const EMBED_CMVN_JSON: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/model/cmvn.json"));
const EMBED_WEIGHTS_NPZ: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/model/weights.npz"));

/// Default max frames per parallel inference chunk. Long audio is split into
/// non-overlapping chunks of this size and forwarded in parallel across cores.
pub const DEFAULT_CHUNK_MAX_FRAME: usize = 30_000;

/// One-shot voice-activity detector backed by the embedded pretrained model.
///
/// Build it once with [`Vad::new`] and reuse it across many calls to
/// [`detect_wav`](Self::detect_wav) / [`detect_pcm`](Self::detect_pcm).
pub struct Vad {
    model: DetectModel,
    cmvn: Cmvn,
    fbank: FbankExtractor,
    /// GPU copy of the weights when the `gpu` feature is on and the device
    /// policy asked for one; `None` keeps the pure CPU path.
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuModel>,
    /// Device policy, consulted to apply the `Auto` frame threshold.
    #[cfg(feature = "gpu")]
    device: Device,
}

impl Vad {
    /// Create a detector loaded with the built-in pretrained weights.
    ///
    /// All model assets (weights, CMVN, metadata) are compiled into the
    /// binary, so this needs no external files. Runs on the CPU; use
    /// [`Self::with_device`] to opt into the GPU backend.
    pub fn new() -> Result<Self> {
        Self::from_pretrained()
    }

    /// API-compatible alias for [`Self::new`]. Matches
    /// `FireRedVad.from_pretrained(model_dir, config)` in the upstream
    /// Python implementation — `model_dir` is accepted-but-ignored here
    /// because weights are compiled into the binary.
    pub fn from_pretrained() -> Result<Self> {
        Self::with_device(Device::Cpu)
    }

    /// Same as [`Self::from_pretrained`] but with an explicit compute device.
    ///
    /// `Device::Gpu` fails in builds without the `gpu` feature (and when no
    /// GPU device can be created); `Device::Auto` silently stays on the CPU
    /// when no hardware GPU is available or the input is too short.
    pub fn with_device(device: Device) -> Result<Self> {
        device.check_compiled()?;
        let model = DetectModel::from_embedded(EMBED_MODEL_META, EMBED_WEIGHTS_NPZ)?;
        let cmvn = Cmvn::from_json_str(EMBED_CMVN_JSON)?;
        // The fbank output dimension must match the model's input dimension.
        let fbank = FbankExtractor::new(model.meta.idim);
        #[cfg(feature = "gpu")]
        let gpu = crate::device::gpu_for_device(device, &model)?;
        Ok(Self {
            model,
            cmvn,
            fbank,
            #[cfg(feature = "gpu")]
            gpu,
            #[cfg(feature = "gpu")]
            device,
        })
    }

    /// Run VAD on a WAV file.
    ///
    /// The file is decoded, down-mixed to mono, and resampled to 16 kHz
    /// internally; PCM16 and float32 samples at any sample rate are accepted.
    /// `cfg` controls all post-processing thresholds and smoothing.
    pub fn detect_wav<P: AsRef<Path>>(&self, path: P, cfg: &VadConfig) -> Result<VadOutput> {
        self.detect_wav_chunked(path, cfg, DEFAULT_CHUNK_MAX_FRAME)
    }

    /// Like [`detect_wav`](Self::detect_wav) but lets the caller override the
    /// max frames per parallel inference chunk.
    pub fn detect_wav_chunked<P: AsRef<Path>>(
        &self,
        path: P,
        cfg: &VadConfig,
        chunk_max_frame: usize,
    ) -> Result<VadOutput> {
        let audio = read_wav_and_resample_to_16k(path.as_ref())?;
        let sample_rate_in = audio.sample_rate_in;
        self.detect_pcm_chunked(&audio.samples_16k_mono, cfg, chunk_max_frame)
            .map(|mut out| {
                out.wav_path = path.as_ref().to_string_lossy().into_owned();
                out.sample_rate_in = sample_rate_in;
                out
            })
    }

    /// Run VAD on raw 16 kHz mono PCM samples.
    ///
    /// Intended for advanced callers that feed their own audio front-end
    /// (e.g. streaming, in-memory buffers). `samples` must be mono at
    /// 16 kHz. `cfg` controls all post-processing thresholds and smoothing.
    pub fn detect_pcm(&self, samples_16k_mono: &[f32], cfg: &VadConfig) -> Result<VadOutput> {
        self.detect_pcm_chunked(samples_16k_mono, cfg, DEFAULT_CHUNK_MAX_FRAME)
    }

    /// Like [`detect_pcm`](Self::detect_pcm) but lets the caller override the
    /// max frames per parallel inference chunk.
    pub fn detect_pcm_chunked(
        &self,
        samples_16k_mono: &[f32],
        cfg: &VadConfig,
        chunk_max_frame: usize,
    ) -> Result<VadOutput> {
        let chunk = chunk_max_frame.max(1);
        let dur = if samples_16k_mono.is_empty() {
            0.0
        } else {
            samples_16k_mono.len() as f32 / 16_000.0
        };

        let feat = self.fbank.extract_with_cmvn(samples_16k_mono, &self.cmvn)?;

        let probs2d = self.forward_chunked(&feat, chunk)?;
        // VAD model has odim=1; we still rely on the first column.
        let probs = probs2d.column(0).to_owned();
        let decisions = process_probs(probs.as_slice().unwrap_or(&[]), cfg);
        let segments = decision_to_segment(&decisions, Some(dur));

        Ok(VadOutput {
            dur: ((dur * 1000.0).round()) / 1000.0,
            timestamps: segments,
            wav_path: String::new(),
            sample_rate_in: 16_000,
            sample_rate_model: 16_000,
        })
    }

    /// Forward features in non-overlapping chunks.
    ///
    /// Chunks are independent (each runs a full forward pass over its own
    /// rows), so the result is identical to a single serial forward pass. Which
    /// level gets the cores depends on how many chunks there are: with plenty
    /// of chunks they run in parallel and each chunk stays single-threaded
    /// (no nested Rayon); with only a couple of chunks (short audio, or a very
    /// long file that only splits a few ways) they run back to back and each
    /// chunk spreads its own tiles across all cores.
    fn forward_chunked(&self, feat: &Array2<f32>, chunk_max_frame: usize) -> Result<Array2<f32>> {
        let chunk = chunk_max_frame.max(1);
        let total = feat.nrows();
        let idim = self.model.meta.idim;
        let odim = self.model.meta.odim;
        if total == 0 {
            return Ok(Array2::zeros((0, odim)));
        }
        // Long inputs (including every multi-chunk file) may use the GPU;
        // short ones stay on the CPU to avoid dispatch latency.
        #[cfg(feature = "gpu")]
        if self.device.wants_gpu(total) {
            if let Some(gpu) = self.gpu.as_ref() {
                return gpu.forward_chunked(feat, chunk);
            }
        }
        // Zero copy when the extractor already handed us a standard-layout
        // matrix, which it does in practice.
        let feat_std = feat.as_standard_layout();
        let feat_slice = feat_std.as_slice().expect("contiguous");

        let num_chunks = total.div_ceil(chunk);
        if num_chunks <= 1 {
            return Ok(self
                .model
                .forward_slice_with_parallelism(feat_slice, total, true));
        }

        let mut out = vec![0.0f32; total * odim];
        let fill = |start: usize, dst: &mut [f32], inner_parallel: bool| {
            let end = (start + chunk).min(total);
            let n = end - start;
            let probs = self.model.forward_slice_with_parallelism(
                &feat_slice[start * idim..end * idim],
                n,
                inner_parallel,
            );
            dst[..n * odim].copy_from_slice(probs.as_slice().expect("freshly allocated"));
        };

        if num_chunks < (rayon::current_num_threads() / 2).max(2) {
            // Too few chunks to keep the cores busy from the outside.
            for (ci, dst) in out.chunks_mut(chunk * odim).enumerate() {
                fill(ci * chunk, dst, true);
            }
        } else {
            out.par_chunks_mut(chunk * odim)
                .enumerate()
                .for_each(|(ci, dst)| fill(ci * chunk, dst, false));
        }
        Ok(Array2::from_shape_vec((total, odim), out).expect("chunked output shape"))
    }
}
