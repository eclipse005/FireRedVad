//! CLI: three subcommands — `vad`, `aed`, `stream-vad` — with per-subcommand
//! flags that match the official Python scripts 1:1.
//!
//! Output schema per subcommand matches `FireRedVad.detect`,
//! `FireRedAed.detect`, and `FireRedStreamVad.detect_full` respectively.

use crate::aed::{Aed, AedConfig, AedOutput};
use crate::device::Device;
use crate::postprocess::{FUNASR_OFFLINE_SCHEDULE, StreamVadConfig, VadConfig, VadOutput};
use crate::stream_vad::{StreamVad, StreamVadOutput};
use crate::vad::Vad;
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    author,
    version,
    about = "FireRedVAD: VAD + AED + Stream-VAD, native-Rust port"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Non-streaming VAD (speech / silence).
    Vad {
        #[arg(value_name = "WAV")]
        wav: PathBuf,
        #[arg(long, default_value_t = 0.4)]
        speech_threshold: f32,
        #[arg(long, default_value_t = 5)]
        smooth_window_size: usize,
        #[arg(long, default_value_t = 20)]
        min_speech_frame: usize,
        #[arg(long, default_value_t = 2000)]
        max_speech_frame: usize,
        #[arg(long, default_value_t = 20)]
        min_silence_frame: usize,
        #[arg(long, default_value_t = 0)]
        merge_silence_frame: usize,
        #[arg(long, default_value_t = 0)]
        extend_speech_frame: usize,
        #[arg(long, default_value_t = 30_000)]
        chunk_max_frame: usize,
        /// FunASR offline dynamic silence schedule.
        #[arg(long, default_value_t = false)]
        dynamic_vad: bool,
        /// Compute device: auto, cpu, or gpu (gpu needs --features gpu).
        #[arg(long, value_enum, default_value_t = Device::Cpu)]
        device: Device,
    },
    /// Audio Event Detection (speech / singing / music).
    Aed {
        #[arg(value_name = "WAV")]
        wav: PathBuf,
        #[arg(long, default_value_t = 5)]
        smooth_window_size: usize,
        #[arg(long, default_value_t = 0.4)]
        speech_threshold: f32,
        #[arg(long, default_value_t = 0.5)]
        singing_threshold: f32,
        #[arg(long, default_value_t = 0.5)]
        music_threshold: f32,
        #[arg(long, default_value_t = 20)]
        min_event_frame: usize,
        #[arg(long, default_value_t = 2000)]
        max_event_frame: usize,
        #[arg(long, default_value_t = 20)]
        min_silence_frame: usize,
        #[arg(long, default_value_t = 0)]
        merge_silence_frame: usize,
        #[arg(long, default_value_t = 0)]
        extend_speech_frame: usize,
        #[arg(long, default_value_t = 30_000)]
        chunk_max_frame: usize,
        /// Compute device: auto, cpu, or gpu (gpu needs --features gpu).
        #[arg(long, value_enum, default_value_t = Device::Cpu)]
        device: Device,
    },
    /// Streaming VAD.
    StreamVad {
        /// Audio file path. Ignored when `--stdin` is set.
        #[arg(value_name = "WAV")]
        wav: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        smooth_window_size: usize,
        #[arg(long, default_value_t = 0.3)]
        speech_threshold: f32,
        #[arg(long, default_value_t = 5)]
        pad_start_frame: usize,
        #[arg(long, default_value_t = 8)]
        min_speech_frame: usize,
        #[arg(long, default_value_t = 2000)]
        max_speech_frame: usize,
        #[arg(long, default_value_t = 20)]
        min_silence_frame: usize,
        /// Read PCM from stdin instead of a file. Format: 16 kHz mono
        /// int16 little-endian, 400 samples (800 bytes) per 10 ms frame.
        /// One JSON line per frame is written to stdout; a final summary
        /// line is emitted on EOF. Suitable for piping from a microphone
        /// or another streaming source.
        #[arg(long = "stdin", default_value_t = false, conflicts_with = "wav")]
        stdin_mode: bool,
        /// Pad stdin input with silence up to a full final frame if it
        /// ends mid-frame. Default: drop the trailing partial frame.
        #[arg(long, default_value_t = false)]
        pad_trailing: bool,
        /// Compute device for file input: auto, cpu, or gpu. `--stdin` always
        /// streams frame by frame on the CPU.
        #[arg(long, value_enum, default_value_t = Device::Cpu)]
        device: Device,
    },
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Vad {
            wav,
            speech_threshold,
            smooth_window_size,
            min_speech_frame,
            max_speech_frame,
            min_silence_frame,
            merge_silence_frame,
            extend_speech_frame,
            chunk_max_frame,
            dynamic_vad,
            device,
        } => run_vad(
            wav,
            speech_threshold,
            smooth_window_size,
            min_speech_frame,
            max_speech_frame,
            min_silence_frame,
            merge_silence_frame,
            extend_speech_frame,
            chunk_max_frame,
            dynamic_vad,
            device,
        ),
        Cmd::Aed {
            wav,
            smooth_window_size,
            speech_threshold,
            singing_threshold,
            music_threshold,
            min_event_frame,
            max_event_frame,
            min_silence_frame,
            merge_silence_frame,
            extend_speech_frame,
            chunk_max_frame,
            device,
        } => run_aed(
            wav,
            smooth_window_size,
            speech_threshold,
            singing_threshold,
            music_threshold,
            min_event_frame,
            max_event_frame,
            min_silence_frame,
            merge_silence_frame,
            extend_speech_frame,
            chunk_max_frame,
            device,
        ),
        Cmd::StreamVad {
            wav,
            smooth_window_size,
            speech_threshold,
            pad_start_frame,
            min_speech_frame,
            max_speech_frame,
            min_silence_frame,
            stdin_mode,
            pad_trailing,
            device,
        } => {
            let cfg = crate::postprocess::StreamVadConfig {
                smooth_window_size,
                speech_threshold,
                pad_start_frame,
                min_speech_frame,
                max_speech_frame,
                min_silence_frame,
            };
            if stdin_mode {
                if device != Device::Cpu {
                    eprintln!(
                        "note: --device {device:?} ignored for --stdin; \
                         per-frame streaming runs on the CPU"
                    );
                }
                run_stream_vad_stdin(cfg, pad_trailing)
            } else {
                let wav = wav.expect("wav path required when --stdin not set");
                run_stream_vad_wav(wav, cfg, device)
            }
        }
    }
}

fn run_vad(
    wav: PathBuf,
    speech_threshold: f32,
    smooth_window_size: usize,
    min_speech_frame: usize,
    max_speech_frame: usize,
    min_silence_frame: usize,
    merge_silence_frame: usize,
    extend_speech_frame: usize,
    chunk_max_frame: usize,
    dynamic_vad: bool,
    device: Device,
) -> Result<()> {
    let cfg = VadConfig {
        smooth_window_size: smooth_window_size.max(1),
        speech_threshold,
        min_speech_frame: min_speech_frame.max(1),
        max_speech_frame: max_speech_frame.max(1),
        min_silence_frame,
        merge_silence_frame,
        extend_speech_frame,
        silence_schedule: if dynamic_vad {
            FUNASR_OFFLINE_SCHEDULE.to_vec()
        } else {
            Vec::new()
        },
    };
    let vad = Vad::with_device(device)?;
    let VadOutput {
        dur,
        timestamps,
        wav_path,
        sample_rate_in,
        sample_rate_model,
    } = vad.detect_wav_chunked(&wav, &cfg, chunk_max_frame)?;
    print_json(&serde_json::json!({
        "dur": dur,
        "timestamps": timestamps,
        "wav_path": wav_path,
        "sample_rate_in": sample_rate_in,
        "sample_rate_model": sample_rate_model,
    }));
    Ok(())
}

fn run_aed(
    wav: PathBuf,
    smooth_window_size: usize,
    speech_threshold: f32,
    singing_threshold: f32,
    music_threshold: f32,
    min_event_frame: usize,
    max_event_frame: usize,
    min_silence_frame: usize,
    merge_silence_frame: usize,
    extend_speech_frame: usize,
    chunk_max_frame: usize,
    device: Device,
) -> Result<()> {
    let cfg = AedConfig {
        smooth_window_size,
        speech_threshold,
        singing_threshold,
        music_threshold,
        min_event_frame,
        max_event_frame,
        min_silence_frame,
        merge_silence_frame,
        extend_speech_frame,
        chunk_max_frame,
    };
    let aed = Aed::with_config_and_device(cfg, device)?;
    let AedOutput {
        dur,
        event2timestamps,
        event2ratio,
        wav_path,
    } = aed.detect_wav(&wav)?;
    print_json(&serde_json::json!({
        "dur": dur,
        "event2timestamps": event2timestamps,
        "event2ratio": event2ratio,
        "wav_path": wav_path,
    }));
    Ok(())
}

fn run_stream_vad_wav(wav: PathBuf, cfg: StreamVadConfig, device: Device) -> Result<()> {
    let mut sv = StreamVad::with_config_and_device(cfg, device)?;
    let (
        _frames,
        StreamVadOutput {
            dur,
            timestamps,
            wav_path,
        },
    ) = sv.detect_full(&wav)?;
    print_json(&serde_json::json!({
        "dur": dur,
        "timestamps": timestamps,
        "wav_path": wav_path,
    }));
    Ok(())
}

fn run_stream_vad_stdin(cfg: StreamVadConfig, pad_trailing: bool) -> Result<()> {
    use std::io::{Read, Write};

    let mut sv = StreamVad::with_config(cfg)?;
    let shift_samples = crate::fbank::FRAME_SHIFT_SAMPLES;
    let frame_samples = crate::fbank::FRAME_LENGTH_SAMPLES;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut frames = Vec::<crate::postprocess::StreamVadFrameResult>::new();

    // 400-sample sliding window. We emit one detection every time we
    // shift by FRAME_SHIFT_SAMPLES (10 ms at 16 kHz), giving 100 Hz output
    // — same rate as `stream-vad <wav>` (detect_full) and Python's
    // `detect_chunk`. The window is zero-padded until we have at least
    // FRAME_LENGTH_SAMPLES of real audio.
    let mut window: Vec<f32> = Vec::with_capacity(frame_samples);
    let mut consumed: usize = 0; // samples already processed (>= 400 = ready)
    let mut chunk = vec![0u8; shift_samples * std::mem::size_of::<i16>() * 4];

    loop {
        let n = stdin.read(&mut chunk)?;
        if n == 0 {
            break; // EOF
        }
        let n_samples = n / std::mem::size_of::<i16>();
        for i in 0..n_samples {
            let lo = chunk[2 * i];
            let hi = chunk[2 * i + 1];
            window.push(i16::from_le_bytes([lo, hi]) as f32);
        }

        // Emit one detection per FRAME_SHIFT_SAMPLES of newly-received audio.
        // After each emit we drop `shift_samples` from the front, so
        // `window[..frame]` always holds the next 25 ms frame and we can
        // fire as long as it has ≥ 400 samples. With snip_edges=True fbank
        // the K-th frame covers samples (K * 160 .. K * 160 + 400) —
        // identical to the wav-mode (`detect_full`) timing.
        while window.len() >= frame_samples {
            let frame: Vec<f32> = window[..frame_samples].to_vec();
            let r = sv.detect_frame(&frame)?;
            frames.push(r.clone());
            let line = serde_json::json!({
                "frame_idx": r.frame_idx,
                "is_speech": r.is_speech,
                "raw_prob": r.raw_prob,
                "smoothed_prob": r.smoothed_prob,
                "is_speech_start": r.is_speech_start,
                "is_speech_end": r.is_speech_end,
                "speech_start_frame": r.speech_start_frame,
                "speech_end_frame": r.speech_end_frame,
            });
            writeln!(stdout, "{line}")?;
            stdout.flush()?;
            window.drain(..shift_samples);
        }
        consumed += n_samples;
    }
    // Pad trailing audio if user asked. Covers at most one extra detection
    // (the very last partial 10 ms shift).
    let leftover_samples = window.len();
    if pad_trailing && leftover_samples > 0 && window.len() >= frame_samples {
        let frame: Vec<f32> = window[..frame_samples].to_vec();
        let r = sv.detect_frame(&frame)?;
        frames.push(r.clone());
        writeln!(
            stdout,
            "{}",
            serde_json::json!({
                "frame_idx": r.frame_idx,
                "is_speech": r.is_speech,
                "raw_prob": r.raw_prob,
                "smoothed_prob": r.smoothed_prob,
                "is_speech_start": r.is_speech_start,
                "is_speech_end": r.is_speech_end,
                "speech_start_frame": r.speech_start_frame,
                "speech_end_frame": r.speech_end_frame,
            })
        )?;
        stdout.flush()?;
    } else if !pad_trailing && leftover_samples > 0 {
        eprintln!(
            "note: {} trailing samples (need 160 for one more detection, {} for wav-mode). \
             Re-run with --pad-trailing to pad to silence.",
            leftover_samples, shift_samples
        );
    }

    // Summary line — frame_idx is at 100 Hz, so convert with FRAME_PER_SECONDS.
    let timestamps = StreamVad::results_to_timestamps(&frames);
    let dur = (consumed as f32) / 16_000.0;
    let summary = serde_json::json!({
        "_summary": true,
        "dur": (dur * 1000.0).round() / 1000.0,
        "timestamps": timestamps,
        "n_frames": frames.len(),
    });
    writeln!(stdout, "{summary}")?;
    Ok(())
}

fn print_json(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).expect("json encode"));
}
