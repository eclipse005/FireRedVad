use fireredvad::aed::Aed;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let wav: PathBuf = std::env::args()
        .nth(1)
        .expect("usage: dump_probs <wav>")
        .into();
    let aed = Aed::new()?;
    // Reach into Aed via a helper that exposes the raw probability matrix.
    // We add a `detect_probs` method for this purpose below.
    let probs = aed.detect_probs(&wav)?;
    let n = probs.nrows();
    let k = probs.ncols();
    println!("shape=({n}, {k})");
    // Dump as raw text file (row-major, one frame per line, space-separated).
    let mut owned = Vec::with_capacity(n * k);
    for r in 0..n {
        for c in 0..k {
            owned.push(probs[[r, c]]);
        }
    }
    // Use a binary writer for compactness.
    let bytes: Vec<u8> = owned.iter().flat_map(|f| f.to_le_bytes()).collect();
    std::fs::write(r"D:\tmp_vad_test\rust_aed_probs.f32", &bytes)?;
    println!("wrote {} bytes ({} frames × {} classes)", bytes.len(), n, k);
    Ok(())
}
