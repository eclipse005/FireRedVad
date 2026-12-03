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
use crate::device::Device;
use crate::fbank::{FRAME_LENGTH_SAMPLES, FbankExtractor};
use crate::model::{DetectModel, StreamingState};
use crate::postprocess::{StreamVadConfig, StreamVadFrameResult, StreamVadPostprocessor};
use anyhow::{Result, bail};
use ndarray::Array2;
use serde::Serialize;
use std::path::Path;

/// Whole-file frames per batched chunk for [`StreamVad::detect_full`].
///
/// Chunks only exist so a very long file never materialises a single
/// multi-million-frame aligned block. The result is independent of this
/// number: each chunk is fed the halo of frames its outputs depend on (see
/// [`DetectModel::forward_causal_chunked`]). 16384 frames ≈ 164 s of audio.
const CAUSAL_CHUNK_FRAMES: usize = 16_384;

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
    /// Caller-owned FSMN lookback rings + scratch: no per-frame allocation.
    state: StreamingState,
    /// GPU copy of the weights when the `gpu` feature is on and the device
    /// policy asked for one; `None` keeps the pure CPU path.
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuModel>,
    /// Device policy, consulted to apply the `Auto` frame threshold.
    #[cfg(feature = "gpu")]
    device: Device,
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
        Self::with_config_and_device(cfg, Device::Cpu)
    }

    /// [`Self::with_config`] with an explicit compute device.
    ///
    /// The GPU only serves whole-file inference ([`Self::detect_full`]);
    /// per-frame `detect_frame` always runs on the CPU because a single
    /// 1-frame dispatch would be far slower than the CPU kernel.
    ///
    /// `Device::Gpu` fails in builds without the `gpu` feature (and when no
    /// GPU device can be created); `Device::Auto` silently stays on the CPU
    /// when no hardware GPU is available or the input is too short.
    pub fn with_config_and_device(cfg: StreamVadConfig, device: Device) -> Result<Self> {
        device.check_compiled()?;
        let model = DetectModel::from_embedded(EMBED_SV_META, EMBED_SV_WEIGHTS_NPZ)?;
        let state = model.new_streaming_state();
        let cmvn = Cmvn::from_json_str(EMBED_SV_CMVN_JSON)?;
        let fbank = FbankExtractor::new(model.meta.idim);
        let pp = StreamVadPostprocessor::new(cfg.clone());
        #[cfg(feature = "gpu")]
        let gpu = crate::device::gpu_for_device(device, &model)?;
        Ok(Self {
            model,
            cmvn,
            fbank,
            postprocessor: pp,
            state,
            #[cfg(feature = "gpu")]
            gpu,
            #[cfg(feature = "gpu")]
            device,
        })
    }

    /// Reset all streaming state: model caches + postprocessor state.
    /// Mirrors `FireRedStreamVad.reset`.
    pub fn reset(&mut self) {
        self.state.reset();
        self.postprocessor.reset();
    }

    /// Process exactly 400 mono 16 kHz samples (one frame). The frame is
    /// fbank-extracted and CMVN-normalised in one pass, fed through the model
    /// with the internal ring buffer, and the resulting single-frame
    /// probability is passed to the streaming postprocessor.
    pub fn detect_frame(&mut self, audio_frame: &[f32]) -> Result<StreamVadFrameResult> {
        if audio_frame.len() != FRAME_LENGTH_SAMPLES {
            bail!(
                "expected {} samples (one frame at 16kHz), got {}",
                FRAME_LENGTH_SAMPLES,
                audio_frame.len()
            );
        }
        let feat = self.fbank.extract_with_cmvn(audio_frame, &self.cmvn)?;
        // A single 400-sample frame yields exactly one [1, idim] row.
        let feat_row = feat.as_slice().expect("fbank output is standard layout");
        let raw = self.model.forward_streaming_frame(feat_row, &mut self.state);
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
    ///
    /// The features for the whole file are extracted once, then the model runs
    /// batched over causal chunks ([`DetectModel::forward_causal_chunked`]),
    /// which yields the same per-frame probabilities a frame-by-frame stream
    /// would (the model has no lookahead), just far faster. Those raw
    /// probabilities are then fed one at a time to the streaming
    /// postprocessor, exactly like [`Self::detect_frame`] does.
    pub fn detect_full<P: AsRef<Path>>(
        &mut self,
        path: P,
    ) -> Result<(Vec<StreamVadFrameResult>, StreamVadOutput)> {
        self.reset();
        let audio = read_wav_and_resample_to_16k(path.as_ref())?;
        let wav_path = path.as_ref().to_string_lossy().into_owned();
        let dur = audio.samples_16k_mono.len() as f32 / 16_000.0;
        let feat = self
            .fbank
            .extract_with_cmvn(&audio.samples_16k_mono, &self.cmvn)?;
        let total = feat.nrows();
        let probs = if total == 0 {
            Array2::zeros((0, self.model.meta.odim))
        } else {
            let slice = feat.as_slice().expect("fbank output is standard layout");
            #[cfg(feature = "gpu")]
            if self.device.wants_gpu(total) {
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.forward_causal_chunked(slice, total, CAUSAL_CHUNK_FRAMES)?
                } else {
                    self.model
                        .forward_causal_chunked(slice, total, CAUSAL_CHUNK_FRAMES)
                }
            } else {
                self.model
                    .forward_causal_chunked(slice, total, CAUSAL_CHUNK_FRAMES)
            }
            #[cfg(not(feature = "gpu"))]
            self.model
                .forward_causal_chunked(slice, total, CAUSAL_CHUNK_FRAMES)
        };
        let mut results = Vec::with_capacity(total);
        for t in 0..total {
            results.push(self.postprocessor.process_one_frame(probs[[t, 0]]));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fbank::FRAME_SHIFT_SAMPLES;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::f32::consts::PI;

    /// Deterministic pseudo-random floats in [-0.5, 0.5).
    fn lcg(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 8) as f32 / 16_777_216.0) - 0.5
    }

    /// Speech-like synthetic signal: alternating 0.5 s tone bursts and quiet
    /// gaps, so the postprocessor has real speech and silence runs to decide
    /// on (start / end events, several segments).
    fn synth_samples(n: usize) -> Vec<f32> {
        let mut seed = 0x1234_5678u32;
        (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                let loud = ((t / 0.5) as usize) % 2 == 0;
                let env = if loud { 1.0f32 } else { 0.02 };
                let tone =
                    (2.0 * PI * 220.0 * t).sin() + 0.5 * (2.0 * PI * 900.0 * t).sin();
                env * (0.5 * tone + 0.05 * lcg(&mut seed))
            })
            .collect()
    }

    fn write_wav(path: &Path, samples: &[f32]) {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(path, spec).expect("create temp wav");
        for s in samples {
            writer
                .write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .expect("write temp wav sample");
        }
        writer.finalize().expect("finalize temp wav");
    }

    #[test]
    fn detect_full_matches_frame_by_frame_stream() {
        // `detect_full` extracts fbank frames on a 160-sample hop and runs the
        // model over the whole file in causal chunks; feeding `detect_frame`
        // the same windows in order must produce identical results.
        let n_frames = 200usize;
        let n_samples = FRAME_LENGTH_SAMPLES + (n_frames - 1) * FRAME_SHIFT_SAMPLES;
        let synth = synth_samples(n_samples);
        let path = std::env::temp_dir().join(format!(
            "fireredvad_stream_vad_parity_{}.wav",
            std::process::id()
        ));
        write_wav(&path, &synth);
        // Feed the frame-by-frame stream the samples exactly as the whole-file
        // path sees them (16-bit quantisation through the wav writer).
        let samples = read_wav_and_resample_to_16k(&path)
            .expect("read temp wav")
            .samples_16k_mono;
        assert_eq!(samples.len(), n_samples, "unexpected sample count");

        let mut sv = StreamVad::from_pretrained().expect("StreamVad::from_pretrained");
        let (full, out) = sv.detect_full(&path).expect("detect_full");

        sv.reset();
        let mut streamed = Vec::with_capacity(n_frames);
        for t in 0..n_frames {
            let start = t * FRAME_SHIFT_SAMPLES;
            streamed.push(
                sv.detect_frame(&samples[start..start + FRAME_LENGTH_SAMPLES])
                    .expect("detect_frame"),
            );
        }
        let _ = std::fs::remove_file(&path);

        assert_eq!(full.len(), n_frames, "unexpected frame count from detect_full");
        assert_eq!(streamed.len(), n_frames);
        assert!(
            full.iter().any(|f| f.is_speech) && full.iter().any(|f| !f.is_speech),
            "the synthetic signal must exercise both speech and silence"
        );
        assert_eq!(
            out.timestamps,
            StreamVad::results_to_timestamps(&streamed),
            "causal chunked timestamps differ from the frame-by-frame stream"
        );
        for (t, (a, b)) in full.iter().zip(streamed.iter()).enumerate() {
            assert_eq!(a.frame_idx, b.frame_idx, "frame {t}");
            assert!(
                (a.raw_prob - b.raw_prob).abs() < 1e-5,
                "frame {t}: raw_prob {} vs {}",
                a.raw_prob,
                b.raw_prob
            );
            assert!(
                (a.smoothed_prob - b.smoothed_prob).abs() < 1e-5,
                "frame {t}: smoothed_prob {} vs {}",
                a.smoothed_prob,
                b.smoothed_prob
            );
            assert_eq!(a.is_speech, b.is_speech, "frame {t}: is_speech");
            assert_eq!(
                a.is_speech_start, b.is_speech_start,
                "frame {t}: is_speech_start"
            );
            assert_eq!(a.is_speech_end, b.is_speech_end, "frame {t}: is_speech_end");
            assert_eq!(
                a.speech_start_frame, b.speech_start_frame,
                "frame {t}: speech_start_frame"
            );
            assert_eq!(
                a.speech_end_frame, b.speech_end_frame,
                "frame {t}: speech_end_frame"
            );
        }
    }
}
