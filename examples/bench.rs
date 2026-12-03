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
use fireredvad::fbank::FbankExtractor;
use fireredvad::model::DetectModel;
use fireredvad::postprocess::{VadConfig, VadPostprocessor, decision_to_segment, process_probs};
use fireredvad::vad::DEFAULT_CHUNK_MAX_FRAME;
use ndarray::Array2;
use rayon::prelude::*;
use std::hint::black_box;
use std::path::Path;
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
}
