//! Dump raw StreamVAD per-frame results for diffing against Python baseline.
use fireredvad::stream_vad::StreamVad;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let wav: PathBuf = std::env::args()
        .nth(1)
        .expect("usage: dump_stream_vad_frames <wav>")
        .into();
    let out_path: PathBuf = std::env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| "rust_stream_frames.bin".into());
    let mut sv = StreamVad::from_pretrained()?;
    let (frames, _out) = sv.detect_full(&wav)?;
    // Pack each frame as: u32 frame_idx, u8 is_speech, u8 is_start, u8 is_end,
    // f32 raw_prob, f32 smoothed_prob, i64 speech_start_frame, i64 speech_end_frame
    let mut bytes = Vec::with_capacity(frames.len() * 28);
    for f in &frames {
        bytes.extend_from_slice(&f.frame_idx.to_le_bytes());
        bytes.push(if f.is_speech { 1 } else { 0 });
        bytes.push(if f.is_speech_start { 1 } else { 0 });
        bytes.push(if f.is_speech_end { 1 } else { 0 });
        bytes.extend_from_slice(&f.raw_prob.to_le_bytes());
        bytes.extend_from_slice(&f.smoothed_prob.to_le_bytes());
        bytes.extend_from_slice(&f.speech_start_frame.to_le_bytes());
        bytes.extend_from_slice(&f.speech_end_frame.to_le_bytes());
    }
    std::fs::write(&out_path, &bytes)?;
    println!(
        "wrote {} frames ({} bytes) to {}",
        frames.len(),
        bytes.len(),
        out_path.display()
    );
    Ok(())
}
