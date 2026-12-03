//! High-level AED (Audio Event Detection) facade.
//!
//! For each event (speech / singing / music) the model emits a per-frame
//! probability; we run an independent [`VadPostprocessor`] per event with its
//! own threshold, so the three outputs are computed in parallel.
//!
//! The output schema matches `FireRedAed.detect` upstream:
//! ```text
//! { "dur": f32,
//!   "event2timestamps": { "speech": [(start,end), ...],
//!                         "singing": [...],
//!                         "music":   [...] },
//!   "event2ratio":      { "speech": f32, "singing": f32, "music": f32 } }
//! ```

use crate::audio::read_wav_and_resample_to_16k;
use crate::cmvn::Cmvn;
use crate::device::Device;
use crate::fbank::FbankExtractor;
use crate::model::DetectModel;
use crate::postprocess::{VadConfig, VadPostprocessor};
use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;
use serde::Serialize;
use std::path::Path;

const EMBED_AED_META: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/aed/weights.npz.meta.json"
));
const EMBED_AED_CMVN_JSON: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/model/aed/cmvn.json"));
const EMBED_AED_WEIGHTS_NPZ: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/aed/weights.npz"
));

pub const IDX2EVENT: [(&str, &str); 3] = [("0", "speech"), ("1", "singing"), ("2", "music")];

/// Per-event tuning. Mirrors `FireRedAedConfig` upstream.
#[derive(Debug, Clone)]
pub struct AedConfig {
    pub smooth_window_size: usize,
    pub speech_threshold: f32,
    pub singing_threshold: f32,
    pub music_threshold: f32,
    pub min_event_frame: usize,
    pub max_event_frame: usize,
    pub min_silence_frame: usize,
    pub merge_silence_frame: usize,
    pub extend_speech_frame: usize,
    pub chunk_max_frame: usize,
}

impl Default for AedConfig {
    fn default() -> Self {
        Self {
            smooth_window_size: 5,
            speech_threshold: 0.4,
            singing_threshold: 0.5,
            music_threshold: 0.5,
            min_event_frame: 20,
            max_event_frame: 2000,
            min_silence_frame: 20,
            merge_silence_frame: 0,
            extend_speech_frame: 0,
            chunk_max_frame: 30_000,
        }
    }
}

#[derive(Serialize)]
pub struct AedOutput {
    pub dur: f32,
    pub event2timestamps: std::collections::BTreeMap<String, Vec<(f32, f32)>>,
    pub event2ratio: std::collections::BTreeMap<String, f32>,
    pub wav_path: String,
}

pub struct Aed {
    model: DetectModel,
    cmvn: Cmvn,
    fbank: FbankExtractor,
    speech_pp: VadPostprocessor,
    singing_pp: VadPostprocessor,
    music_pp: VadPostprocessor,
    chunk_max_frame: usize,
    /// GPU copy of the weights when the `gpu` feature is on and the device
    /// policy asked for one; `None` keeps the pure CPU path.
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuModel>,
    /// Device policy, consulted to apply the `Auto` frame threshold.
    #[cfg(feature = "gpu")]
    device: Device,
}

impl Aed {
    pub fn new() -> Result<Self> {
        Self::from_pretrained()
    }

    /// API-compatible alias for [`Self::new`]. Matches
    /// `FireRedAed.from_pretrained(model_dir, config)` in upstream Python.
    pub fn from_pretrained() -> Result<Self> {
        Self::with_config(AedConfig::default())
    }

    pub fn with_config(cfg: AedConfig) -> Result<Self> {
        Self::with_config_and_device(cfg, Device::Cpu)
    }

    /// [`Self::with_config`] with an explicit compute device.
    ///
    /// `Device::Gpu` fails in builds without the `gpu` feature (and when no
    /// GPU device can be created); `Device::Auto` silently stays on the CPU
    /// when no hardware GPU is available or the input is too short.
    pub fn with_config_and_device(cfg: AedConfig, device: Device) -> Result<Self> {
        device.check_compiled()?;
        let model = DetectModel::from_embedded(EMBED_AED_META, EMBED_AED_WEIGHTS_NPZ)?;
        let cmvn = Cmvn::from_json_str(EMBED_AED_CMVN_JSON)?;
        let fbank = FbankExtractor::new(model.meta.idim);
        let mk_pp = |threshold: f32| -> VadPostprocessor {
            let pp_cfg = VadConfig {
                smooth_window_size: cfg.smooth_window_size.max(1),
                speech_threshold: threshold,
                min_speech_frame: cfg.min_event_frame.max(1),
                max_speech_frame: cfg.max_event_frame.max(1),
                min_silence_frame: cfg.min_silence_frame,
                merge_silence_frame: cfg.merge_silence_frame,
                extend_speech_frame: cfg.extend_speech_frame,
                silence_schedule: Vec::new(),
            };
            VadPostprocessor::new(pp_cfg)
        };
        #[cfg(feature = "gpu")]
        let gpu = crate::device::gpu_for_device(device, &model)?;
        Ok(Self {
            model,
            cmvn,
            fbank,
            speech_pp: mk_pp(cfg.speech_threshold),
            singing_pp: mk_pp(cfg.singing_threshold),
            music_pp: mk_pp(cfg.music_threshold),
            chunk_max_frame: cfg.chunk_max_frame,
            #[cfg(feature = "gpu")]
            gpu,
            #[cfg(feature = "gpu")]
            device,
        })
    }

    pub fn detect_wav<P: AsRef<Path>>(&self, path: P) -> Result<AedOutput> {
        let audio = read_wav_and_resample_to_16k(path.as_ref())?;
        let wav_path = path.as_ref().to_string_lossy().into_owned();
        let mut out = self.detect_pcm(&audio.samples_16k_mono)?;
        out.wav_path = wav_path;
        Ok(out)
    }

    pub fn detect_pcm(&self, samples_16k_mono: &[f32]) -> Result<AedOutput> {
        let dur = if samples_16k_mono.is_empty() {
            0.0
        } else {
            samples_16k_mono.len() as f32 / 16_000.0
        };
        let feat = self.fbank.extract_with_cmvn(samples_16k_mono, &self.cmvn)?;
        let probs = self.forward_chunked(&feat, self.chunk_max_frame)?;
        Ok(self.postprocess(&probs, dur, String::new()))
    }

    /// Run the model end-to-end and return the raw probability matrix
    /// `[T, odim]`. Debug-friendly counterpart to [`detect_pcm`](Self::detect_pcm).
    pub fn detect_probs(&self, path: &Path) -> Result<Array2<f32>> {
        let audio = read_wav_and_resample_to_16k(path)?;
        let feat = self
            .fbank
            .extract_with_cmvn(&audio.samples_16k_mono, &self.cmvn)?;
        self.forward_chunked(&feat, self.chunk_max_frame)
    }

    /// Dump pre-CMVN fbank features for the given wav path. Debug only.
    pub fn dump_fbank(&self, path: &Path) -> Result<Array2<f32>> {
        let audio = read_wav_and_resample_to_16k(path)?;
        self.fbank.extract(&audio.samples_16k_mono)
    }

    /// Dump post-CMVN features. Debug only.
    pub fn dump_features(&self, path: &Path) -> Result<Array2<f32>> {
        let audio = read_wav_and_resample_to_16k(path)?;
        let feat = self
            .fbank
            .extract_with_cmvn(&audio.samples_16k_mono, &self.cmvn)?;
        Ok(feat)
    }

    /// Test helper: expose `fbank` for examples to call.
    pub fn fbank_for_test(&self) -> FbankExtractor {
        FbankExtractor::new(self.model.meta.idim)
    }
    /// Test helper: expose `cmvn.apply` for examples to call.
    pub fn cmvn_for_test(&self, feat: &mut Array2<f32>) -> Result<()> {
        self.cmvn.apply(feat)
    }
    /// Test helper: expose forward_chunked for examples.
    pub fn forward_for_test(&self, feat: &Array2<f32>, chunk: usize) -> Result<Array2<f32>> {
        self.forward_chunked(feat, chunk)
    }
    /// Test helper: expose chunk_max_frame.
    pub fn chunk_max_for_test(&self) -> usize {
        self.chunk_max_frame
    }

    fn postprocess(&self, probs: &Array2<f32>, dur: f32, wav_path: String) -> AedOutput {
        // Per-event raw ratio: fraction of frames with raw_prob >= threshold,
        // matching `sum(int(p>=threshold))/len(event_probs)` in Python.
        let postprocessors = [
            ("speech", &self.speech_pp),
            ("singing", &self.singing_pp),
            ("music", &self.music_pp),
        ];
        // The three events are independent: `probs` is only read and each
        // postprocessor owns its own state, so they run concurrently. Results
        // are re-inserted in list order, so the BTreeMaps stay deterministic.
        let per_event: Vec<(&str, Vec<(f32, f32)>, f32)> = postprocessors
            .par_iter()
            .map(|&(event, pp)| {
                let idx: usize = IDX2EVENT
                    .iter()
                    .find(|(_, e)| *e == event)
                    .expect("event is listed in IDX2EVENT")
                    .0
                    .parse()
                    .expect("IDX2EVENT indices parse");
                let event_probs: Vec<f32> = probs.column(idx).iter().copied().collect();
                let ratio = if event_probs.is_empty() {
                    0.0
                } else {
                    let above = event_probs
                        .iter()
                        .filter(|&&p| p >= pp.cfg.speech_threshold)
                        .count();
                    (above as f32 / event_probs.len() as f32 * 1000.0).round() / 1000.0
                };
                let decisions = pp.process(&event_probs);
                let segments = pp.decision_to_segment(&decisions, Some(dur));
                (event, segments, ratio)
            })
            .collect();
        let mut event2timestamps = std::collections::BTreeMap::new();
        let mut event2ratio = std::collections::BTreeMap::new();
        for (event, segments, ratio) in per_event {
            event2timestamps.insert(event.to_string(), segments);
            event2ratio.insert(event.to_string(), ratio);
        }
        AedOutput {
            dur: (dur * 1000.0).round() / 1000.0,
            event2timestamps,
            event2ratio,
            wav_path,
        }
    }

    /// Forward features in non-overlapping chunks, preserving the exact
    /// `chunk_max_frame` boundaries. Which level gets the cores depends on how
    /// many chunks there are: with plenty of chunks they run in parallel and
    /// each chunk stays single-threaded (no nested Rayon); with only a couple
    /// of chunks they run back to back and each chunk spreads its own tiles
    /// across all cores.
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
