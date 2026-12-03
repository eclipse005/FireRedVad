//! Stage-by-stage timing benchmark for the FireRedVAD inference pipeline.
//!
//! ```text
//! cargo build --release --locked --example bench
//! .\target\release\examples\bench.exe
//! ```
//!
//! Multi-core vs single-thread is selected the usual Rayon way:
//!
//! ```text
//! $env:RAYON_NUM_THREADS=1; .\target\release\examples\bench.exe
//! ```
//!
//! Per (model, wav) pair it prints one breakdown of the individual pipeline
//! stages (a single timed run each, which is what makes the shares comparable)
//! plus the end-to-end wall time (1 warm-up + median of 3) and the resulting
//! RTFx. The breakdown runs *after* the warm-up, so `wav_read` reflects
//! decode+resample against a warm page cache rather than disk state.
//!
//! Only the public crate API is used, and the model assets are embedded from
//! the same files the library embeds, so the numbers match the CLI.

use fireredvad::Aed;
use fireredvad::AedConfig;
use fireredvad::Vad;
use fireredvad::audio::read_wav_and_resample_to_16k;
use fireredvad::cmvn::Cmvn;
use fireredvad::fbank::{FRAME_LENGTH_SAMPLES, FRAME_SHIFT_SAMPLES, FbankExtractor};
use fireredvad::model::DetectModel;
use fireredvad::postprocess::{VadConfig, VadPostprocessor, decision_to_segment, process_probs};
use fireredvad::stream_vad::StreamVad;
use fireredvad::vad::DEFAULT_CHUNK_MAX_FRAME;
#[cfg(feature = "gpu")]
use fireredvad::Device;
#[cfg(feature = "gpu")]
use fireredvad::gpu::GpuModel;
#[cfg(feature = "gpu")]
use fireredvad::postprocess::StreamVadConfig;
use ndarray::Array2;
use rayon::prelude::*;
use std::hint::black_box;
use std::path::Path;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// One model's embedded assets (same bytes the library compiles in).
struct Assets {
    label: &'static str,
    meta: &'static [u8],
    weights: &'static [u8],
    cmvn: &'static str,
}

const VAD: Assets = Assets {
    label: "Vad",
    meta: include_bytes!("../model/model_meta.json"),
    weights: include_bytes!("../model/weights.npz"),
    cmvn: include_str!("../model/cmvn.json"),
};

const AED: Assets = Assets {
    label: "Aed",
    meta: include_bytes!("../model/aed/weights.npz.meta.json"),
    weights: include_bytes!("../model/aed/weights.npz"),
    cmvn: include_str!("../model/aed/cmvn.json"),
};

/// Stream-VAD assets, only needed to build the CPU reference the GPU output
/// is compared against.
#[cfg(feature = "gpu")]
const STREAM_VAD: Assets = Assets {
    label: "StreamVad",
    meta: include_bytes!("../model/stream_vad/weights.npz.meta.json"),
    weights: include_bytes!("../model/stream_vad/weights.npz"),
    cmvn: include_str!("../model/stream_vad/cmvn.json"),
};

/// Whole-file frames per causal chunk, mirroring `stream_vad::CAUSAL_CHUNK_FRAMES`.
#[cfg(feature = "gpu")]
const CAUSAL_CHUNK_FRAMES: usize = 16_384;

/// Wall time of one run of each pipeline stage.
struct Stages {
    model_load: Duration,
    wav_read: Duration,
    fbank_cmvn: Duration,
    model_forward: Duration,
    postprocess: Duration,
}

/// Everything the per-model benchmark needs, with the load/read/extract stages
/// already timed.
struct Prepared {
    label: &'static str,
    model: DetectModel,
    /// `[T, idim]` post-CMVN features, row-major.
    feat: Vec<f32>,
    /// Decoded 16 kHz mono PCM.
    samples: Vec<f32>,
    dur: f64,
    stages: Stages,
}

fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn median(mut runs: Vec<Duration>) -> Duration {
    runs.sort();
    runs[runs.len() / 2]
}

/// Mirrors the split used by `Vad::forward_chunked` / `Aed::forward_chunked`
/// (same `chunk_max_frame` boundaries, same outer-vs-inner parallelism choice),
/// so the measured `model_forward` stage is the work `detect_pcm` really does
/// rather than one giant unchunked forward.
fn model_forward_chunked(model: &DetectModel, feat: &[f32], chunk: usize) -> Array2<f32> {
    let idim = model.meta.idim;
    let odim = model.meta.odim;
    let total = feat.len() / idim;
    let num_chunks = total.div_ceil(chunk);
    if num_chunks <= 1 {
        return model.forward_slice_with_parallelism(feat, total, true);
    }
    let mut out = vec![0.0f32; total * odim];
    let fill = |start: usize, dst: &mut [f32], inner_parallel: bool| {
        let end = (start + chunk).min(total);
        let n = end - start;
        let probs = model.forward_slice_with_parallelism(
            &feat[start * idim..end * idim],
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
    Array2::from_shape_vec((total, odim), out).expect("chunked output shape")
}

fn prepare(assets: &Assets, wav: &Path) -> Prepared {
    let t = Instant::now();
    let model =
        DetectModel::from_embedded(assets.meta, assets.weights).expect("load embedded weights");
    let model_load = t.elapsed();

    let t = Instant::now();
    let audio = read_wav_and_resample_to_16k(wav).expect("read wav");
    let wav_read = t.elapsed();
    let dur = audio.samples_16k_mono.len() as f64 / 16_000.0;

    let cmvn = Cmvn::from_json_str(assets.cmvn).expect("parse cmvn");
    let fbank = FbankExtractor::new(model.meta.idim);
    let t = Instant::now();
    let feat = fbank
        .extract_with_cmvn(&audio.samples_16k_mono, &cmvn)
        .expect("fbank + cmvn");
    let fbank_cmvn = t.elapsed();

    Prepared {
        label: assets.label,
        feat: feat
            .as_slice()
            .expect("fbank output is standard layout")
            .to_vec(),
        model,
        samples: audio.samples_16k_mono,
        dur,
        stages: Stages {
            model_load,
            wav_read,
            fbank_cmvn,
            model_forward: Duration::ZERO,
            postprocess: Duration::ZERO,
        },
    }
}

fn print_report(prepared: &Prepared, wav: &Path, total_pcm: Duration, total_wav: Duration) {
    let frames = prepared.feat.len() / prepared.model.meta.idim;
    let stages = &prepared.stages;
    println!(
        "== {} | {} | threads={} | dur={:.3}s | frames={} ==",
        prepared.label,
        wav.display(),
        rayon::current_num_threads(),
        prepared.dur,
        frames
    );
    let row = |name: &str, d: Duration| println!("  {:<14}{:>10.2} ms", name, millis(d));
    row("model_load", stages.model_load);
    row("wav_read", stages.wav_read);
    row("fbank_cmvn", stages.fbank_cmvn);
    row("model_forward", stages.model_forward);
    row("postprocess", stages.postprocess);
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_pcm",
        millis(total_pcm)
    );
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_wav",
        millis(total_wav)
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_pcm",
        prepared.dur / total_pcm.as_secs_f64()
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_wav",
        prepared.dur / total_wav.as_secs_f64()
    );
    println!();
}

fn bench_vad(wav: &Path) {
    let cfg = VadConfig::default();
    let vad = Vad::new().expect("Vad::new");
    // Warm-up: page cache, CPU clocks, and the end-to-end path.
    let warm = read_wav_and_resample_to_16k(wav).expect("warm-up read");
    black_box(vad.detect_pcm(&warm.samples_16k_mono, &cfg).expect("warm-up"));

    let mut prepared = prepare(&VAD, wav);

    let t = Instant::now();
    let probs = model_forward_chunked(
        &prepared.model,
        &prepared.feat,
        DEFAULT_CHUNK_MAX_FRAME,
    );
    prepared.stages.model_forward = t.elapsed();

    let t = Instant::now();
    let column: Vec<f32> = probs.column(0).iter().copied().collect();
    let decisions = process_probs(&column, &cfg);
    black_box(decision_to_segment(&decisions, Some(prepared.dur as f32)));
    prepared.stages.postprocess = t.elapsed();
    black_box(&probs);

    let pcm_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(vad.detect_pcm(&prepared.samples, &cfg).expect("detect_pcm"));
            t.elapsed()
        })
        .collect();
    let wav_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(vad.detect_wav(wav, &cfg).expect("detect_wav"));
            t.elapsed()
        })
        .collect();

    print_report(
        &prepared,
        wav,
        median(pcm_runs),
        median(wav_runs),
    );
}

/// Same per-event postprocessors `Aed::with_config` builds, so the stage time
/// is measured on identical work.
fn aed_postprocessors(cfg: &AedConfig) -> [(&'static str, VadPostprocessor); 3] {
    let mk = |threshold: f32| {
        VadPostprocessor::new(VadConfig {
            smooth_window_size: cfg.smooth_window_size.max(1),
            speech_threshold: threshold,
            min_speech_frame: cfg.min_event_frame.max(1),
            max_speech_frame: cfg.max_event_frame.max(1),
            min_silence_frame: cfg.min_silence_frame,
            merge_silence_frame: cfg.merge_silence_frame,
            extend_speech_frame: cfg.extend_speech_frame,
            silence_schedule: Vec::new(),
        })
    };
    [
        ("speech", mk(cfg.speech_threshold)),
        ("singing", mk(cfg.singing_threshold)),
        ("music", mk(cfg.music_threshold)),
    ]
}

fn bench_aed(wav: &Path) {
    let cfg = AedConfig::default();
    let aed = Aed::new().expect("Aed::new");
    let warm = read_wav_and_resample_to_16k(wav).expect("warm-up read");
    black_box(aed.detect_pcm(&warm.samples_16k_mono).expect("warm-up"));

    let mut prepared = prepare(&AED, wav);

    let t = Instant::now();
    let probs = model_forward_chunked(&prepared.model, &prepared.feat, cfg.chunk_max_frame);
    prepared.stages.model_forward = t.elapsed();

    let t = Instant::now();
    let postprocessors = aed_postprocessors(&cfg);
    let ratios: Vec<f32> = postprocessors
        .par_iter()
        .enumerate()
        .map(|(idx, (_event, pp))| {
            let column: Vec<f32> = probs.column(idx).iter().copied().collect();
            let ratio = if column.is_empty() {
                0.0
            } else {
                let above = column
                    .iter()
                    .filter(|&&p| p >= pp.cfg.speech_threshold)
                    .count();
                (above as f32 / column.len() as f32 * 1000.0).round() / 1000.0
            };
            let decisions = pp.process(&column);
            black_box(pp.decision_to_segment(&decisions, Some(prepared.dur as f32)));
            ratio
        })
        .collect();
    prepared.stages.postprocess = t.elapsed();
    black_box(&ratios);
    black_box(&probs);

    let pcm_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(aed.detect_pcm(&prepared.samples).expect("detect_pcm"));
            t.elapsed()
        })
        .collect();
    let wav_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(aed.detect_wav(wav).expect("detect_wav"));
            t.elapsed()
        })
        .collect();

    print_report(
        &prepared,
        wav,
        median(pcm_runs),
        median(wav_runs),
    );
}

/// Frames fed through the real-time `detect_frame` path: 6000 x 10 ms = 60 s
/// of audio, the length a live stream accumulates in a minute.
const STREAM_FRAMES: usize = 6_000;

/// StreamVAD: whole-file inference (batched over causal chunks) and real-time
/// frame-by-frame throughput. Both numbers are for the same public API the CLI
/// and a live microphone feed use.
fn bench_stream_vad(wav: &Path) {
    let audio = read_wav_and_resample_to_16k(wav).expect("read wav");
    let samples = audio.samples_16k_mono;
    let dur = samples.len() as f64 / 16_000.0;
    // The windows `detect_frame` expects: 400 samples on a 160-sample hop, i.e.
    // exactly the framing the whole-file path gets from fbank.
    let hop_frames = if samples.len() >= FRAME_LENGTH_SAMPLES {
        1 + (samples.len() - FRAME_LENGTH_SAMPLES) / FRAME_SHIFT_SAMPLES
    } else {
        0
    };

    let mut sv = StreamVad::from_pretrained().expect("StreamVad::from_pretrained");
    let (warm, _) = sv.detect_full(wav).expect("warm-up detect_full");
    let frames = warm.len();
    black_box(&warm);

    // One timed pass for the stage row, then median of 3 for the wall time.
    let t = Instant::now();
    let (results, _out) = sv.detect_full(wav).expect("detect_full");
    let detect_full = t.elapsed();
    black_box(&results);

    let full_runs: Vec<Duration> = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(sv.detect_full(wav).expect("detect_full"));
            t.elapsed()
        })
        .collect();
    let total_full = median(full_runs);

    println!(
        "== StreamVad | {} | threads={} | dur={:.3}s | frames={} ==",
        wav.display(),
        rayon::current_num_threads(),
        dur,
        frames
    );
    println!("  {:<14}{:>10.2} ms", "detect_full", millis(detect_full));
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_full",
        millis(total_full)
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_full",
        dur / total_full.as_secs_f64()
    );

    // Real-time path: same instance, rewound, one 400-sample window per call
    // for a minute of audio.
    if hop_frames == 0 {
        println!("  {:<14}{:>10}", "detect_frame", "skipped (wav too short)");
        println!();
        return;
    }
    sv.reset();
    let t = Instant::now();
    for i in 0..STREAM_FRAMES {
        let start = (i % hop_frames) * FRAME_SHIFT_SAMPLES;
        black_box(
            sv.detect_frame(&samples[start..start + FRAME_LENGTH_SAMPLES])
                .expect("detect_frame"),
        );
    }
    let per_frame = t.elapsed();
    let stream_secs = STREAM_FRAMES as f64 * (FRAME_SHIFT_SAMPLES as f64 / 16_000.0);
    println!(
        "  {:<14}{:>10.1} us/frame  ({} frames = {:.1}s of audio)",
        "detect_frame",
        per_frame.as_secs_f64() * 1e6 / STREAM_FRAMES as f64,
        STREAM_FRAMES,
        stream_secs
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_frame",
        stream_secs / per_frame.as_secs_f64()
    );
    println!();
}

/// Largest `|gpu - cpu|` probability difference over the compared frames.
#[cfg(feature = "gpu")]
fn max_prob_diff(cpu: &Array2<f32>, gpu: &Array2<f32>) -> f32 {
    cpu.iter()
        .zip(gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "gpu")]
fn gpu_header(label: &str, wav: &Path, adapter: &str, dur: f64, frames: usize) {
    println!(
        "== GPU {} | {} | dur={:.3}s | frames={} ==",
        label,
        wav.display(),
        dur,
        frames
    );
    println!("  {:<14}{}", "adapter", adapter);
}

/// GPU stage/end-to-end numbers for one `Vad`/`Aed` model. The probability
/// diff is measured on the first chunk only: every chunk is an independent
/// forward pass, so that arithmetic is exactly what the full file goes
/// through.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn print_gpu_report(
    label: &str,
    wav: &Path,
    adapter: &str,
    dur: f64,
    frames: usize,
    model_load: Duration,
    gpu_upload: Duration,
    model_forward: Duration,
    total_pcm: Duration,
    total_wav: Duration,
    max_diff: f32,
) {
    gpu_header(label, wav, adapter, dur, frames);
    let row = |name: &str, d: Duration| println!("  {:<14}{:>10.2} ms", name, millis(d));
    row("model_load", model_load);
    row("gpu_upload", gpu_upload);
    row("model_forward", model_forward);
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_pcm",
        millis(total_pcm)
    );
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_wav",
        millis(total_wav)
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_pcm",
        dur / total_pcm.as_secs_f64()
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_wav",
        dur / total_wav.as_secs_f64()
    );
    println!("  {:<14}{:>10.3e}", "max_prob_diff", max_diff);
    println!();
}

/// Shared GPU measurement for `Vad`/`Aed`: build the GPU model, diff the first
/// chunk against the CPU, time the chunked GPU forward, then the end-to-end
/// public API (1 warm-up + median of 3).
#[cfg(feature = "gpu")]
type GpuRow = (
    String,
    f64,
    usize,
    Duration,
    Duration,
    Duration,
    Duration,
    Duration,
    f32,
);

#[cfg(feature = "gpu")]
fn bench_gpu_vad_aed(
    assets: &Assets,
    wav: &Path,
    chunk: usize,
    detect_pcm: &dyn Fn(&[f32]),
    detect_wav: &dyn Fn(),
) -> GpuRow {
    let prepared = prepare(assets, wav);
    let idim = prepared.model.meta.idim;
    let frames = prepared.feat.len() / idim;

    let t = Instant::now();
    let gpu_model = GpuModel::from_detect_model(&prepared.model, false).expect("gpu model");
    let gpu_upload = t.elapsed();
    let adapter = gpu_model.adapter_info();

    let n = frames.min(chunk.max(1));
    let head = &prepared.feat[..n * idim];
    let cpu_head = prepared.model.forward_slice_with_parallelism(head, n, true);
    let gpu_head = gpu_model.forward_slice(head, n).expect("gpu forward");
    let max_diff = max_prob_diff(&cpu_head, &gpu_head);

    let feat = Array2::from_shape_vec((frames, idim), prepared.feat.clone()).expect("feat shape");
    let t = Instant::now();
    black_box(
        gpu_model
            .forward_chunked(&feat, chunk)
            .expect("gpu chunked forward"),
    );
    let model_forward = t.elapsed();
    drop(feat);

    let warm = read_wav_and_resample_to_16k(wav).expect("warm-up read");
    detect_pcm(&warm.samples_16k_mono);
    let pcm_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(detect_pcm(&prepared.samples));
            t.elapsed()
        })
        .collect();
    let wav_runs = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(detect_wav());
            t.elapsed()
        })
        .collect();
    (
        adapter,
        prepared.dur,
        frames,
        prepared.stages.model_load,
        gpu_upload,
        model_forward,
        median(pcm_runs),
        median(wav_runs),
        max_diff,
    )
}

#[cfg(feature = "gpu")]
fn bench_gpu_vad(wav: &Path) {
    let cfg = VadConfig::default();
    let vad = Vad::with_device(Device::Gpu).expect("Vad::with_device(Gpu)");
    let (adapter, dur, frames, model_load, gpu_upload, model_forward, pcm, wav_t, diff) =
        bench_gpu_vad_aed(
            &VAD,
            wav,
            DEFAULT_CHUNK_MAX_FRAME,
            &|samples| {
                black_box(vad.detect_pcm(samples, &cfg).expect("gpu detect_pcm"));
            },
            &|| {
                black_box(vad.detect_wav(wav, &cfg).expect("gpu detect_wav"));
            },
        );
    print_gpu_report(
        "Vad",
        wav,
        &adapter,
        dur,
        frames,
        model_load,
        gpu_upload,
        model_forward,
        pcm,
        wav_t,
        diff,
    );
}

#[cfg(feature = "gpu")]
fn bench_gpu_aed(wav: &Path) {
    let cfg = AedConfig::default();
    let chunk = cfg.chunk_max_frame;
    let aed = Aed::with_config_and_device(cfg, Device::Gpu).expect("Aed::with_config_and_device");
    let (adapter, dur, frames, model_load, gpu_upload, model_forward, pcm, wav_t, diff) =
        bench_gpu_vad_aed(
            &AED,
            wav,
            chunk,
            &|samples| {
                black_box(aed.detect_pcm(samples).expect("gpu detect_pcm"));
            },
            &|| {
                black_box(aed.detect_wav(wav).expect("gpu detect_wav"));
            },
        );
    print_gpu_report(
        "Aed",
        wav,
        &adapter,
        dur,
        frames,
        model_load,
        gpu_upload,
        model_forward,
        pcm,
        wav_t,
        diff,
    );
}

/// Stream-VAD on the GPU: whole-file `detect_full` wall time, the bare causal
/// GPU forward over the same features, and the first-chunk probability diff
/// against the CPU causal path.
#[cfg(feature = "gpu")]
fn bench_gpu_stream_vad(wav: &Path) {
    let mut sv = StreamVad::with_config_and_device(StreamVadConfig::default(), Device::Gpu)
        .expect("StreamVad::with_config_and_device");
    let (warm, _) = sv.detect_full(wav).expect("warm-up detect_full");
    black_box(&warm);

    let t = Instant::now();
    let (results, _out) = sv.detect_full(wav).expect("gpu detect_full");
    let detect_full = t.elapsed();
    black_box(&results);
    let full_runs: Vec<Duration> = (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(sv.detect_full(wav).expect("gpu detect_full"));
            t.elapsed()
        })
        .collect();
    let total_full = median(full_runs);

    let audio = read_wav_and_resample_to_16k(wav).expect("read wav");
    let dur = audio.samples_16k_mono.len() as f64 / 16_000.0;
    let model =
        DetectModel::from_embedded(STREAM_VAD.meta, STREAM_VAD.weights).expect("load sv weights");
    let idim = model.meta.idim;
    let cmvn = Cmvn::from_json_str(STREAM_VAD.cmvn).expect("sv cmvn");
    let fbank = FbankExtractor::new(idim);
    let feat = fbank
        .extract_with_cmvn(&audio.samples_16k_mono, &cmvn)
        .expect("sv fbank");
    let feat_slice = feat.as_slice().expect("fbank output is standard layout");
    let total = feat.nrows();

    let t = Instant::now();
    let gpu_model = GpuModel::from_detect_model(&model, false).expect("gpu model");
    let gpu_upload = t.elapsed();
    let adapter = gpu_model.adapter_info();

    let n = total.min(CAUSAL_CHUNK_FRAMES);
    let head = &feat_slice[..n * idim];
    let cpu_head = model.forward_causal_chunked(head, n, CAUSAL_CHUNK_FRAMES);
    let gpu_head = gpu_model
        .forward_causal_chunked(head, n, CAUSAL_CHUNK_FRAMES)
        .expect("gpu causal forward");
    let max_diff = max_prob_diff(&cpu_head, &gpu_head);

    let t = Instant::now();
    black_box(
        gpu_model
            .forward_causal_chunked(feat_slice, total, CAUSAL_CHUNK_FRAMES)
            .expect("gpu causal forward"),
    );
    let model_forward = t.elapsed();
    black_box(&feat);

    println!(
        "== GPU StreamVad | {} | dur={:.3}s | frames={} ==",
        wav.display(),
        dur,
        total
    );
    println!("  {:<14}{}", "adapter", adapter);
    println!("  {:<14}{:>10.2} ms", "gpu_upload", millis(gpu_upload));
    println!("  {:<14}{:>10.2} ms", "model_forward", millis(model_forward));
    println!(
        "  {:<14}{:>10.2} ms   (single timed run)",
        "detect_full",
        millis(detect_full)
    );
    println!(
        "  {:<14}{:>10.2} ms   (median of 3, 1 warm-up)",
        "total_full",
        millis(total_full)
    );
    println!(
        "  {:<14}{:>10.1} x",
        "RTFx_full",
        dur / total_full.as_secs_f64()
    );
    println!("  {:<14}{:>10.3e}", "max_prob_diff", max_diff);
    println!();
}

/// GPU section: the same models/wavs as the CPU pass, run through
/// `Device::Gpu`, each with a probability diff against the CPU output.
#[cfg(feature = "gpu")]
fn gpu_benches() {
    println!("--- GPU (wgpu) ---");
    println!();
    for name in ["en", "ja", "zh"] {
        let wav = Path::new("tmp").join(format!("{name}.wav"));
        if wav.is_file() {
            bench_gpu_vad(&wav);
        } else {
            eprintln!("skip gpu Vad {} (not found)", wav.display());
        }
    }
    let wav = Path::new("tmp").join("en.wav");
    if wav.is_file() {
        bench_gpu_aed(&wav);
        bench_gpu_stream_vad(&wav);
    } else {
        eprintln!("skip gpu Aed/StreamVad {} (not found)", wav.display());
    }
}

fn main() {
    println!(
        "fireredvad stage benchmark | rayon threads={}",
        rayon::current_num_threads()
    );
    println!();
    for name in ["en", "ja", "zh"] {
        let wav = Path::new("tmp").join(format!("{name}.wav"));
        if wav.is_file() {
            bench_vad(&wav);
        } else {
            eprintln!("skip {} (not found)", wav.display());
        }
    }
    let wav = Path::new("tmp").join("en.wav");
    if wav.is_file() {
        bench_aed(&wav);
    } else {
        eprintln!("skip {} (not found)", wav.display());
    }
    // StreamVad: whole-file (causal batched) plus real-time frame-by-frame.
    // Extra wavs (e.g. a 60 s clip) can be appended on the command line.
    let mut sv_wavs: Vec<PathBuf> = ["en", "ja", "zh"]
        .iter()
        .map(|name| Path::new("tmp").join(format!("{name}.wav")))
        .collect();
    sv_wavs.push(Path::new("tmp").join("en_60s.wav"));
    sv_wavs.extend(std::env::args().skip(1).map(PathBuf::from));
    sv_wavs.retain(|p| p.is_file());
    for wav in &sv_wavs {
        bench_stream_vad(wav);
    }
    if sv_wavs.is_empty() {
        eprintln!("skip StreamVad (no wav files found)");
    }
    #[cfg(feature = "gpu")]
    gpu_benches();
}
