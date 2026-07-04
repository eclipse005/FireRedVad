English | [简体中文](README.md)

# FireRedVAD

A native-Rust port of the industrial-grade **VAD / AED / Stream-VAD** suite from [FireRedTeam/FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD). All three model weights are compiled into the binary — single-file executable, zero runtime dependencies. Also usable as a Rust crate. The low-level API is **1:1 aligned with the upstream Python** (`FireRedVad` / `FireRedAed` / `FireRedStreamVad`): method names, parameters and JSON schema match exactly, and outputs are bit-for-bit identical to the official Python on `event.wav` (modulo a single-frame edge case documented below).

## Three modes

| Mode | Input | Output | Use case |
|---|---|---|---|
| **VAD** | any wav | `[{start,end}]` speech segments | slice long audio for ASR |
| **AED** | any wav | `{speech:[..], singing:[..], music:[..]}` | content classification / filter non-speech |
| **Stream-VAD** | wav **or stdin realtime** | `{dur, timestamps, [frames]}` | live captioning, streaming |

## Performance

On Intel Core Ultra 7 265K (20 cores), 7835 s of audio runs in **3.96 s**, **RTFx ≈ 1978×**. 10–100× faster than upstream Python (PyTorch), no GPU needed.

> Median of 5 back-to-back runs; script at `tmp/bench_rtfx.ps1`.

## Accuracy

Same origin as upstream (FireRedTeam/FireRedVAD), test set FLEURS-VAD-102:

| Metric | FireRedVAD | Silero | TEN | FunASR | WebRTC |
|:--|--:|--:|--:|--:|--:|
| AUC-ROC ↑ | **99.60** | 97.99 | 97.81 | - | - |
| F1 ↑ | **97.57** | 95.95 | 95.19 | 90.91 | 52.30 |
| False Alarm ↓ | **2.69** | 9.41 | 15.47 | 44.03 | 2.83 |

## Features

- **Single-file executable** — VAD + AED + Stream-VAD weights all compiled into one 9 MB binary; copy to any Windows x64 machine and run
- **CPU acceleration** — `gemm` runtime probes AVX-512/AVX2/AVX/SSE/NEON and picks the fastest micro-kernel
- **Parallel inference** — `rayon` chunked parallelism, scales linearly with cores
- **Format tolerant** — auto down-mix, auto resample to 16 kHz, PCM16 / float32 both accepted
- **Dynamic VAD** — optional dynamic silence threshold, keeps utterances whole
- **Python-aligned API** — `from_pretrained` / `detect` / `set_mode` / `results_to_timestamps` all present

## Quick Start

**Download the binary** (from [Releases](../../releases)):
```powershell
.\fireredvad.exe vad D:\path\to\audio.wav
.\fireredvad.exe aed D:\path\to\audio.wav
.\fireredvad.exe stream-vad D:\path\to\audio.wav
```

**Build from source**:
```powershell
cargo build --release
# → target/release/fireredvad.exe
```

## CLI Usage

Three subcommands — pick the one you need:

### `fireredvad vad <wav>` — binary VAD

Outputs `[start, end]` speech segments.

```powershell
.\fireredvad.exe vad audio.wav
```
```json
{
  "dur": 22.016,
  "timestamps": [[0.09, 18.48], [18.49, 22.016]],
  "wav_path": "audio.wav",
  "sample_rate_in": 16000,
  "sample_rate_model": 16000
}
```

### `fireredvad aed <wav>` — three-class AED

Outputs speech / singing / music segments.

```powershell
.\fireredvad.exe aed audio.wav
```
```json
{
  "dur": 22.016,
  "event2timestamps": {
    "speech":  [[0.40, 3.56], [3.66, 9.08], [9.27, 9.77], [10.78, 21.76]],
    "singing": [[1.79, 19.96], [19.97, 22.016]],
    "music":   [[0.09, 12.32], [12.33, 22.016]]
  },
  "event2ratio": {"speech": 0.848, "singing": 0.905, "music": 0.991},
  "wav_path": "audio.wav"
}
```

### `fireredvad stream-vad <wav>` — streaming VAD (whole-file simulation)

Output schema is identical to `vad`, but the model walks frame-by-frame internally, simulating a real-time stream.

```powershell
.\fireredvad.exe stream-vad audio.wav
```

### `fireredvad stream-vad --stdin` — real-time streaming

Read 16 kHz mono int16 LE PCM from stdin (any chunk size). Write one JSON line per frame to stdout (NDJSON). Final summary line on EOF:

```powershell
# Pipe from a microphone
mic --format=s16le --rate=16000 --channels=1 | fireredvad.exe stream-vad --stdin
```

NDJSON (one frame per line + a final `_summary: true` line):
```json
{"frame_idx":1,"is_speech":true,"raw_prob":0.86,"smoothed_prob":0.81,"is_speech_start":true,...}
{"frame_idx":2,"is_speech":true,"raw_prob":0.91,"smoothed_prob":0.86,...}
...
{"_summary":true,"dur":22.016,"timestamps":[[0.09,20.13],[20.14,21.99]],"n_frames":2200}
```

100 Hz frame rate (10 ms per frame) — identical to `stream-vad <wav>` offline simulation.

## Use as a Rust Library

```toml
[dependencies]
fireredvad = "1"
```

The low-level API is **1:1 aligned with the upstream Python**:

```rust
use fireredvad::{Vad, VadConfig, Aed, AedConfig, StreamVad, StreamVadConfig};

// ---- VAD: binary speech/silence ----
let vad = Vad::from_pretrained()?;       // Python: FireRedVad.from_pretrained(model_dir, config)
let out = vad.detect_wav("audio.wav", &VadConfig::default())?;
println!("{} segments", out.timestamps.len());

// ---- AED: speech / singing / music ----
let aed = Aed::from_pretrained()?;       // Python: FireRedAed.from_pretrained(model_dir, config)
let out = aed.detect_wav("audio.wav")?;
for (ev, segs) in &out.event2timestamps {
    println!("{ev}: {} segs", segs.len());
}

// ---- Stream-VAD: real-time streaming ----
let mut sv = StreamVad::from_pretrained()?;
sv.set_mode(0);                           // Python: FireRedStreamVad.set_mode(0..3)
// Per-frame (one frame = 400 samples at 16 kHz = 25 ms):
let r = sv.detect_frame(&[0.0f32; 400])?; // Python: detect_frame(audio_frame)
if r.is_speech_start { /* speech begins at r.speech_start_frame */ }
// Per-chunk (variable length; processed at 100 Hz = 10 ms shift):
let r = sv.detect_chunk(&pcm_chunk)?;     // Python: detect_chunk(audio_chunk)
// Whole file (offline streaming simulation):
let (frames, out) = sv.detect_full("audio.wav")?;  // Python: detect_full(audio)
// Convert per-frame results to (start, end) in seconds:
let timestamps = StreamVad::results_to_timestamps(&frames);
```

### API Quick Reference (vs Python)

| Python (`fireredvad` upstream) | Rust crate |
|---|---|
| `FireRedVad.from_pretrained(model_dir, config)` | `Vad::from_pretrained()` / `Vad::new()` |
| `vad.detect(audio)` | `vad.detect_wav(path)` / `vad.detect_pcm(samples)` |
| `FireRedAed.from_pretrained(model_dir, config)` | `Aed::from_pretrained()` / `Aed::new()` / `Aed::with_config(cfg)` |
| `aed.detect(audio)` | `aed.detect_wav(path)` / `aed.detect_pcm(samples)` |
| `FireRedStreamVad.from_pretrained(model_dir, config)` | `StreamVad::from_pretrained()` / `StreamVad::new()` / `StreamVad::with_config(cfg)` |
| `sv.reset()` | `sv.reset()` |
| `sv.set_mode(0..3)` | `sv.set_mode(mode: usize)` |
| `sv.detect_frame(audio_frame)` | `sv.detect_frame(samples: &[f32])` |
| `sv.detect_chunk(audio_chunk)` | `sv.detect_chunk(samples: &[f32])` |
| `sv.detect_full(audio)` | `sv.detect_full(path)` (returns `(Vec<FrameResult>, Output)`) |
| `FireRedStreamVad.results_to_timestamps(results)` | `StreamVad::results_to_timestamps(results)` |

> `from_pretrained` currently **takes no path argument** — weights are compiled into the binary, no external model files needed. If external loading is added later, an additional `from_path(model_dir)` will be provided without breaking this API.

## CLI Parameters

### `vad`

| Parameter | Default | Description |
|:--|:--|:--|
| `<wav>` | *(required)* | Input WAV path |
| `--speech-threshold` | `0.4` | Speech probability threshold |
| `--smooth-window-size` | `5` | Smoothing window (frames) |
| `--min-speech-frame` | `20` | Min consecutive speech frames to confirm |
| `--max-speech-frame` | `2000` | Max segment length, force-split if exceeded |
| `--min-silence-frame` | `20` | Min consecutive silence frames to confirm |
| `--merge-silence-frame` | `0` | Merge silence gaps shorter than this |
| `--extend-speech-frame` | `0` | Bidirectional extension (frames) |
| `--chunk-max-frame` | `30000` | Max frames per parallel inference chunk |
| `--dynamic-vad` | `off` | Enable dynamic silence threshold |

### `aed`

| Parameter | Default | Description |
|:--|:--|:--|
| `<wav>` | *(required)* | Input WAV path |
| `--speech-threshold` | `0.4` | Speech threshold |
| `--singing-threshold` | `0.5` | Singing threshold |
| `--music-threshold` | `0.5` | Music threshold |
| `--smooth-window-size` | `5` | Same as above |
| `--min-event-frame` | `20` | Min consecutive frames for any event |
| `--max-event-frame` | `2000` | Same as above |
| `--min-silence-frame` | `20` | Same as above |
| `--merge-silence-frame` | `0` | Same as above |
| `--extend-speech-frame` | `0` | Same as above |
| `--chunk-max-frame` | `30000` | Same as above |

### `stream-vad`

| Parameter | Default | Description |
|:--|:--|:--|
| `<wav>` | *(optional)* | Whole-file simulation (default) |
| `--stdin` | `off` | Real-time streaming mode (overrides `<wav>`) |
| `--pad-trailing` | `off` | In `--stdin` mode, pad trailing partial frame with silence |
| `--speech-threshold` | `0.3` | Speech probability threshold |
| `--smooth-window-size` | `5` | Smoothing window |
| `--pad-start-frame` | `5` | Frames to look back when speech begins |
| `--min-speech-frame` | `8` | Min consecutive speech frames |
| `--max-speech-frame` | `2000` | Max segment length |
| `--min-silence-frame` | `20` | Min consecutive silence frames |

## Stream-VAD Sensitivity Presets (`set_mode`)

| mode | Name | threshold | min_speech | min_silence |
|:--:|:--|--:|--:|--:|
| 0 | VERY_PERMISSIVE | 0.3 | 8 | 20 |
| 1 | PERMISSIVE | 0.5 | 10 | 15 |
| 2 | AGGRESSIVE | 0.7 | 15 | 10 |
| 3 | VERY_AGGRESSIVE | 0.9 | 20 | 5 |

## Dynamic VAD

The `vad` subcommand's `--dynamic-vad` tightens the silence-cut threshold as the current segment accumulates. Longer segments thus get shorter silence cuts (avoids fragmenting long sentences):

| Segment so far | Silence must exceed | to cut |
|:--|--:|--:|
| ≤ 5 s | 2000 ms | 2 s |
| ≤ 10 s | 1500 ms | 1.5 s |
| ≤ 15 s | 1000 ms | 1 s |
| ≤ 30 s | 800 ms | |
| ≤ 45 s | 400 ms | |
| > 45 s | 100 ms | cut on any pause |

```powershell
.\fireredvad.exe vad audio.wav --dynamic-vad
```

> - Mutually exclusive with `--min-silence-frame`; the fixed threshold is ignored when on
> - `--max-speech-frame` still applies as a hard ceiling
> - Schedule sourced from [FunASR](https://github.com/modelscope/FunASR) `fsmn_vad_streaming/dynamic_vad.py`

## VAD vs AED

VAD is the **looser** speech detector (it eats singing). AED's `speech` class is **stricter**. If you want clean "human speech only" for ASR, prefer:

```rust
// Option A: AED speech alone (drop in for VAD)
let aed_out = aed.detect_wav("audio.wav")?;
let speech_segments = aed_out.event2timestamps["speech"];

// Option B: VAD coarse cut + AED filter singing overlaps (see examples/pipeline_vad_aed.rs)
```

## How It Works

```
WAV → down-mix mono → resample 16 kHz → 80-dim fbank → CMVN → DFSMN encoder → sigmoid → state-machine postprocess → segments
```

| Module | Role |
|:--|:--|
| `audio.rs` | Decode PCM16/float32 WAV, down-mix, resample |
| `fbank.rs` | 80-dim log-Mel filterbank + Povey window |
| `cmvn.rs` | CMVN mean/variance normalization |
| `model.rs` | Deep FSMN encoder (`gemm` matrix multiplies), with optional streaming cache |
| `postprocess.rs` | Smoothing, thresholding, state machine, splitting — includes stream variant |
| `aed.rs` | AED high-level facade (3 parallel postprocessors) |
| `stream_vad.rs` | Stream-VAD high-level facade (streaming cache) |
| `cli.rs` | Three subcommands + stdin mode |

## Alignment with Official Python

Verified on `event.wav` (22 s) and a 58-min Japanese variety show audio (HOSTCALL #001):

| Mode | Result |
|---|---|
| **VAD** | 100% identical (676/676 segments on 58-min audio) |
| **AED music** | 100% identical (323/323) |
| **AED singing** | 100% identical (163/163) |
| **AED speech** | 646/647 — first speech segment start time differs by **1 frame (10 ms)** because `gemm` and PyTorch matmul produce ~0.0001 difference on a probability value sitting exactly at the 0.4 threshold. Documented as the known acceptable precision floor. |
| **Stream-VAD** | 671/673 ≈ 99.7% — same 1–2-frame numerical-precision cause on a handful of boundary frames in the mid-show region. |

## Weights

The three model directories under `model/` originate from [FireRedTeam/FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S) `pretrained_models/FireRedVAD/{VAD,AED,Stream-VAD}/`, redistributed under Apache-2.0. They are converted to `.npz` and embedded into the binary via `include_bytes!` at compile time. No external files required.

## License

[Apache-2.0](LICENSE)