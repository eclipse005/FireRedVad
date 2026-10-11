//! Streaming VAD facade.
//!
//! Three APIs mirror the upstream Python class:
//! - [`StreamVad::detect_frame`] — process exactly 400 audio samples (one frame),
//!   returns one [`StreamVadFrameResult`].
//! - [`StreamVad::detect_chunk`] — process a multi-frame chunk, returns one
//!   result per frame.
//! - [`StreamVad::detect_full`] — process a whole audio file from disk and
//!   return both the per-frame results and the final aggregated timestamps.
//!
//! The model is the official Stream-VAD weights (N2=0, no lookahead). The
//! per-frame FSMN state is held in an in-memory cache so successive chunks
//! continue the same context.

use crate::audio::read_wav_and_resample_to_16k;
use crate::cmvn::Cmvn;
use crate::fbank::{FRAME_LENGTH_SAMPLES, FbankExtractor};
use crate::model::DetectModel;
use crate::postprocess::{StreamVadConfig, StreamVadFrameResult, StreamVadPostprocessor};
use anyhow::{Result, bail};
use ndarray::{Array2, s};
use serde::Serialize;
use std::path::Path;

const EMBED_SV_META: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/stream_vad/weights.npz.meta.json"
));
const EMBED_SV_CMVN_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/stream_vad/cmvn.json"
));
const EMBED_SV_WEIGHTS_NPZ: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/model/stream_vad/weights.npz"
));

/// One-shot streaming voice-activity detector.
pub struct StreamVad {
    model: DetectModel,
    cmvn: Cmvn,
    fbank: FbankExtractor,
    postprocessor: StreamVadPostprocessor,
    model_caches: Vec<Option<Array2<f32>>>,
}

impl StreamVad {
    pub fn new() -> Result<Self> {
        Self::from_pretrained()
    }

    /// API-compatible alias for [`Self::new`]. Matches
    /// `FireRedStreamVad.from_pretrained(model_dir, config)` upstream.
    pub fn from_pretrained() -> Result<Self> {
        Self::with_config(StreamVadConfig::default())
    }

    pub fn with_config(cfg: StreamVadConfig) -> Result<Self> {
        let model = DetectModel::from_embedded(EMBED_SV_META, EMBED_SV_WEIGHTS_NPZ)?;
        let n_layers = model.meta.r;
        let cmvn = Cmvn::from_json_str(EMBED_SV_CMVN_JSON)?;
        let fbank = FbankExtractor::new(model.meta.idim);
        let pp = StreamVadPostprocessor::new(cfg.clone());
        Ok(Self {
            model,
            cmvn,
            fbank,
            postprocessor: pp,
            model_caches: vec![None; n_layers],
        })
    }

    /// Reset all streaming state: model caches + postprocessor state.
    /// Mirrors `FireRedStreamVad.reset`.
    pub fn reset(&mut self) {
        for c in &mut self.model_caches {
            *c = None;
        }
        self.postprocessor.reset();
    }

    /// Process exactly 400 mono 16 kHz samples (one frame). The frame is
    /// fbank-extracted, CMVN-normalised, fed through the model with the
    /// internal cache, and the resulting single-frame probability is passed
    /// to the streaming postprocessor.
    pub fn detect_frame(&mut self, audio_frame: &[f32]) -> Result<StreamVadFrameResult> {
        if audio_frame.len() != FRAME_LENGTH_SAMPLES {
            bail!(
                "expected {} samples (one frame at 16kHz), got {}",
                FRAME_LENGTH_SAMPLES,
                audio_frame.len()
            );
        }
        let mut feat = self.fbank.extract(audio_frame)?;
        self.cmvn.apply(&mut feat)?;
        // feat has shape [1, idim] for a single frame input.
        let (probs, new_caches) = self.model.forward_streaming(&feat, &self.model_caches);
        self.model_caches = new_caches;
        // probs is [1, odim] with odim=1 for stream VAD; take [0,0].
        let raw = probs[[0, 0]];
        Ok(self.postprocessor.process_one_frame(raw))
    }

    /// Process a chunk of arbitrary length. Complete frames (each 400 samples)
    /// are extracted and processed one-by-one through `detect_frame`; any
    /// trailing partial frame is dropped (use `detect_full` for whole-file
    /// semantics that match upstream `detect_full` exactly).
    pub fn detect_chunk(&mut self, audio_chunk: &[f32]) -> Result<Vec<StreamVadFrameResult>> {
        let mut out = Vec::new();
        let n_full = audio_chunk.len() / FRAME_LENGTH_SAMPLES;
        for i in 0..n_full {
            let start = i * FRAME_LENGTH_SAMPLES;
            let frame = &audio_chunk[start..start + FRAME_LENGTH_SAMPLES];
            out.push(self.detect_frame(frame)?);
        }
        Ok(out)
    }

    /// Process a whole audio file from disk, returning both the per-frame
    /// results and the aggregated `{dur, timestamps}` JSON shape that matches
    /// `FireRedStreamVad.detect_full` upstream.
    pub fn detect_full<P: AsRef<Path>>(
        &mut self,
        path: P,
    ) -> Result<(Vec<StreamVadFrameResult>, StreamVadOutput)> {
        self.reset();
        let audio = read_wav_and_resample_to_16k(path.as_ref())?;
        let wav_path = path.as_ref().to_string_lossy().into_owned();
        let dur = audio.samples_16k_mono.len() as f32 / 16_000.0;
        // Extract features for the whole file in one shot (deterministic
        // snip_edges fbank). Then iterate frames one-by-one through the
        // streaming model+postprocessor so the per-frame result exactly tracks
        // a frame-by-frame real-time stream.
        let mut feat = self.fbank.extract(&audio.samples_16k_mono)?;
        self.cmvn.apply(&mut feat)?;
        let mut results = Vec::with_capacity(feat.nrows());
        for t in 0..feat.nrows() {
            let one = feat.slice(s![t..t + 1, ..]).to_owned();
            let (probs, new_caches) = self.model.forward_streaming(&one, &self.model_caches);
            self.model_caches = new_caches;
            let raw = probs[[0, 0]];
            results.push(self.postprocessor.process_one_frame(raw));
        }
        let timestamps = Self::results_to_timestamps(&results);
        self.reset();
        let out = StreamVadOutput {
            dur: (dur * 1000.0).round() / 1000.0,
            timestamps,
            wav_path,
        };
        Ok((results, out))
    }

    /// Switch between four sensitivity presets, matching
    /// `FireRedStreamVad.set_mode` upstream.
    /// - `0` VERY_PERMISSIVE: threshold 0.3, 80 ms min-speech, 200 ms min-silence
    /// - `1` PERMISSIVE:      threshold 0.5, 100 ms min-speech, 150 ms min-silence
    /// - `2` AGGRESSIVE:      threshold 0.7, 150 ms min-speech, 100 ms min-silence
    /// - `3` VERY_AGGRESSIVE: threshold 0.9, 200 ms min-speech, 50 ms min-silence
    pub fn set_mode(&mut self, mode: usize) {
        let (thr, min_sp, min_si) = match mode {
            0 => (0.3f32, 8usize, 20usize),
            1 => (0.5, 10, 15),
            2 => (0.7, 15, 10),
            _ => (0.9, 20, 5),
        };
        self.postprocessor.cfg.speech_threshold = thr;
        self.postprocessor.cfg.min_speech_frame = min_sp;
        self.postprocessor.cfg.min_silence_frame = min_si;
    }

    /// Convert per-frame results into `(start, end)` pairs in seconds.
    /// Mirrors the static `FireRedStreamVad.results_to_timestamps` upstream
    /// — usable without an instance because it only depends on the result
    /// objects themselves.
    pub fn results_to_timestamps(results: &[StreamVadFrameResult]) -> Vec<(f32, f32)> {
        crate::postprocess::stream_results_to_timestamps(results)
    }
}

#[derive(Serialize)]
pub struct StreamVadOutput {
    pub dur: f32,
    pub timestamps: Vec<(f32, f32)>,
    pub wav_path: String,
}
