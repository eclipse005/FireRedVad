use fireredvad::aed::Aed;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let wav: PathBuf = std::env::args()
        .nth(1)
        .expect("usage: dump_feats <wav>")
        .into();
    let which = std::env::args().nth(2).unwrap_or_else(|| "post".into());
    let aed = Aed::new()?;
    let feats = match which.as_str() {
        "pre" | "raw" => aed.dump_fbank(&wav)?,
        _ => aed.dump_features(&wav)?,
    };
    let n = feats.nrows();
    let k = feats.ncols();
    println!("shape=({n}, {k}) mode={which}");
    let bytes: Vec<u8> = feats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let out_path = format!(r"D:\tmp_vad_test\rust_aed_feats_{which}.f32");
    std::fs::write(&out_path, &bytes)?;
    println!("wrote {} bytes to {out_path}", bytes.len());
    Ok(())
}
