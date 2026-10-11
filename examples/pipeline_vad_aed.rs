//! Pipeline example: VAD first to slice the long audio into speech
//! candidates, then AED to filter out non-speech (singing / music) and
//! keep only the segments AED labels as `speech`.
//!
//! Run with:
//!     cargo run --release --example pipeline_vad_aed -- <wav>
use fireredvad::{Aed, AedConfig, Vad, VadConfig};
use std::collections::HashMap;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let wav: PathBuf = std::env::args()
        .nth(1)
        .expect("usage: cargo run --release --example pipeline_vad_aed -- <wav>")
        .into();

    // ---------- Stage 1: VAD: cheap first cut into candidate segments.
    let vad = Vad::new()?;
    let cfg = VadConfig::default();
    let vad_out = vad.detect_wav(&wav, &cfg)?;
    println!(
        "VAD: {} segments, total {:.1}s speech in {:.1}s audio",
        vad_out.timestamps.len(),
        vad_out.timestamps.iter().map(|(s, e)| e - s).sum::<f32>(),
        vad_out.dur
    );

    // ---------- Stage 2: AED: re-label each VAD chunk. We invoke AED once
    // over the whole file (much cheaper than running per-chunk) and check
    // each VAD segment for AED-speech overlap.
    let aed = Aed::with_config(AedConfig::default())?;
    let aed_out = aed.detect_wav(&wav)?;

    // AED speech timeline → flat set of AED-confirmed speech frame intervals.
    let speech_aed = aed_out
        .event2timestamps
        .get("speech")
        .cloned()
        .unwrap_or_default();
    let singing_aed = aed_out
        .event2timestamps
        .get("singing")
        .cloned()
        .unwrap_or_default();
    let music_aed = aed_out
        .event2timestamps
        .get("music")
        .cloned()
        .unwrap_or_default();

    // Score each VAD segment by how much of it lies in AED-speech vs
    // AED-singing vs AED-music. A VAD segment is "real speech" iff AED
    // calls most of its duration `speech`.
    let mut kept = Vec::<(f32, f32, f32)>::new(); // (start, end, speech_ratio)
    let mut dropped = Vec::<(f32, f32, String, f32)>::new(); // (start, end, reason, top_label_ratio)
    for (s, e) in &vad_out.timestamps {
        let speech_overlap = overlap_with(*s, *e, &speech_aed);
        let singing_overlap = overlap_with(*s, *e, &singing_aed);
        let music_overlap = overlap_with(*s, *e, &music_aed);
        let dur = e - s;
        let ratios = [
            ("speech", speech_overlap / dur),
            ("singing", singing_overlap / dur),
            ("music", music_overlap / dur),
        ];
        let (top_label, top_ratio) = ratios
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(l, r)| (*l, *r))
            .unwrap();
        if top_label == "speech" {
            kept.push((*s, *e, top_ratio));
        } else {
            dropped.push((*s, *e, top_label.to_string(), top_ratio));
        }
    }

    println!(
        "AED pipeline: kept {} real-speech segments, dropped {} ({} singing, {} music)",
        kept.len(),
        dropped.len(),
        dropped.iter().filter(|d| d.2 == "singing").count(),
        dropped.iter().filter(|d| d.2 == "music").count(),
    );

    // Top dropped for inspection.
    dropped.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
    println!("\nTop 5 dropped (label, ratio):");
    for (s, e, label, r) in dropped.iter().take(5) {
        println!("  [{s:7.2}, {e:7.2}]  {label}  ratio={r:.2}");
    }

    // Print first/last few kept segments.
    println!("\nFirst 5 kept:");
    for (s, e, r) in kept.iter().take(5) {
        println!("  [{s:7.2}, {e:7.2}]  speech_ratio={r:.2}");
    }
    println!("\nLast 5 kept:");
    let last_n: Vec<_> = kept.iter().rev().take(5).collect();
    for (s, e, r) in last_n.into_iter().rev() {
        println!("  [{s:7.2}, {e:7.2}]  speech_ratio={r:.2}");
    }

    Ok(())
}

fn overlap_with(s: f32, e: f32, spans: &[(f32, f32)]) -> f32 {
    spans
        .iter()
        .map(|(a, b)| (e.min(*b) - s.max(*a)).max(0.0))
        .sum()
}
