use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;
use realfft::num_complex::Complex32;
use realfft::{RealFftPlanner, RealToComplex};
use std::f32::consts::PI;
use std::sync::Arc;

pub const SAMPLE_RATE: usize = 16_000;
pub const FRAME_LENGTH_MS: usize = 25;
pub const FRAME_SHIFT_MS: usize = 10;
pub const FRAME_LENGTH_SAMPLES: usize = SAMPLE_RATE * FRAME_LENGTH_MS / 1000;
pub const FRAME_SHIFT_SAMPLES: usize = SAMPLE_RATE * FRAME_SHIFT_MS / 1000;

/// Frames handed to one Rayon task. Each task owns its FFT scratch buffers, so
/// a worker allocates them once and then burns through 64 frames.
const CHUNK_FRAMES: usize = 64;
/// Below this frame count the serial path wins: a single-frame `StreamVad`
/// step should not pay for waking the Rayon pool.
const PARALLEL_MIN_FRAMES: usize = 256;
/// Kaldi fbank `use-log` floor (see upstream `MelBanks`). ln(1.166e-7) ≈ -15.94,
/// which Kaldi picks as the log energy floor and which matches
/// `kaldi_native_fbank` for silence frames.
const LOG_ENERGY_FLOOR: f32 = 1.166e-7;

pub struct FbankExtractor {
    num_mel_bins: usize,
    frame_length: usize,
    frame_shift: usize,
    window: Vec<f32>,
    mel_bands: Vec<MelBand>,
    /// Real FFT plan for our fixed frame size, built once and shared.
    r2c: Arc<dyn RealToComplex<f32>>,
}

/// One mel filter as a contiguous run of weights starting at `start_bin`.
struct MelBand {
    start_bin: usize,
    weights: Vec<f32>,
}

/// Per-thread FFT working buffers, allocated once per Rayon task.
struct FrameScratch {
    inbuf: Vec<f32>,
    spectrum: Vec<Complex32>,
    power: Vec<f32>,
    fft_scratch: Vec<Complex32>,
}

impl FbankExtractor {
    pub fn new(num_mel_bins: usize) -> Self {
        let frame_length = FRAME_LENGTH_SAMPLES;
        let frame_shift = FRAME_SHIFT_SAMPLES;
        let nfft = frame_length.next_power_of_two();
        let window = povey_window(frame_length);
        let mel_filter = build_mel_filterbank(num_mel_bins, nfft, SAMPLE_RATE);
        let mel_bands = dense_to_sparse_bands(&mel_filter);
        let r2c = RealFftPlanner::<f32>::new().plan_fft_forward(nfft);
        Self {
            num_mel_bins,
            frame_length,
            frame_shift,
            window,
            mel_bands,
            r2c,
        }
    }

    pub fn extract(&self, wav: &[f32]) -> Result<Array2<f32>> {
        self.extract_impl(wav, None)
    }

    /// Fbank features with CMVN folded into the mel accumulation, so the
    /// `[T, D]` matrix is written exactly once.
    pub fn extract_with_cmvn(&self, wav: &[f32], cmvn: &crate::cmvn::Cmvn) -> Result<Array2<f32>> {
        if cmvn.means().len() != self.num_mel_bins || cmvn.inv_std().len() != self.num_mel_bins {
            anyhow::bail!(
                "cmvn dim mismatch: cmvn_dim={} num_mel_bins={}",
                cmvn.means().len(),
                self.num_mel_bins
            );
        }
        self.extract_impl(wav, Some((cmvn.means(), cmvn.inv_std())))
    }

    fn extract_impl(&self, wav: &[f32], cmvn: Option<(&[f32], &[f32])>) -> Result<Array2<f32>> {
        let num_frames = if wav.len() < self.frame_length {
            0
        } else {
            1 + (wav.len() - self.frame_length) / self.frame_shift
        };
        let num_mel = self.num_mel_bins;
        let mut out = vec![0.0f32; num_frames * num_mel];
        if num_frames == 0 {
            return shape_out(num_frames, num_mel, out);
        }

        if num_frames < PARALLEL_MIN_FRAMES {
            let mut scratch = self.make_scratch();
            for t in 0..num_frames {
                let dst = &mut out[t * num_mel..(t + 1) * num_mel];
                self.compute_frame(wav, t, cmvn, &mut scratch, dst)?;
            }
            return shape_out(num_frames, num_mel, out);
        }

        // Each chunk owns a disjoint slice of `out`, so the result does not
        // depend on the order Rayon schedules the tasks in.
        out.par_chunks_mut(CHUNK_FRAMES * num_mel)
            .enumerate()
            .try_for_each_init(
                || self.make_scratch(),
                |scratch, (chunk_idx, chunk)| -> Result<()> {
                    let first_frame = chunk_idx * CHUNK_FRAMES;
                    for (i, dst) in chunk.chunks_mut(num_mel).enumerate() {
                        self.compute_frame(wav, first_frame + i, cmvn, scratch, dst)?;
                    }
                    Ok(())
                },
            )?;
        shape_out(num_frames, num_mel, out)
    }

    fn make_scratch(&self) -> FrameScratch {
        let spectrum = self.r2c.make_output_vec();
        let power = vec![0.0f32; spectrum.len()];
        FrameScratch {
            inbuf: self.r2c.make_input_vec(),
            spectrum,
            power,
            fft_scratch: self.r2c.make_scratch_vec(),
        }
    }

    fn compute_frame(
        &self,
        wav: &[f32],
        t: usize,
        cmvn: Option<(&[f32], &[f32])>,
        scratch: &mut FrameScratch,
        dst: &mut [f32],
    ) -> Result<()> {
        let start = t * self.frame_shift;
        let frame = &wav[start..start + self.frame_length];
        apply_preemphasis_and_window(frame, &self.window, &mut scratch.inbuf[..self.frame_length]);
        scratch.inbuf[self.frame_length..].fill(0.0);
        self.r2c
            .process_with_scratch(
                &mut scratch.inbuf,
                &mut scratch.spectrum,
                &mut scratch.fft_scratch,
            )
            .map_err(|e| anyhow::anyhow!("fft failed: {e}"))?;

        for (p, c) in scratch.power.iter_mut().zip(scratch.spectrum.iter()) {
            *p = c.re * c.re + c.im * c.im;
        }

        for (m, band) in self.mel_bands.iter().enumerate() {
            let mut e = 0.0f32;
            for (i, &w) in band.weights.iter().enumerate() {
                e += w * scratch.power[band.start_bin + i];
            }
            let mut v = e.max(LOG_ENERGY_FLOOR).ln();
            if let Some((means, inv_std)) = cmvn {
                v = (v - means[m]) * inv_std[m];
            }
            dst[m] = v;
        }
        Ok(())
    }
}

fn shape_out(num_frames: usize, num_mel_bins: usize, out: Vec<f32>) -> Result<Array2<f32>> {
    Array2::from_shape_vec((num_frames, num_mel_bins), out)
        .map_err(|e| anyhow::anyhow!("bad feature shape: {e}"))
}

fn apply_preemphasis_and_window(frame: &[f32], win: &[f32], out: &mut [f32]) {
    let pre = 0.97f32;
    if frame.is_empty() {
        return;
    }
    let mean = frame.iter().sum::<f32>() / frame.len() as f32;
    out[0] = (frame[0] - mean) * win[0];
    for i in 1..frame.len() {
        let cur = frame[i] - mean;
        let prev = frame[i - 1] - mean;
        out[i] = (cur - pre * prev) * win[i];
    }
}

fn povey_window(n: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; n];
    for (i, wi) in w.iter_mut().enumerate() {
        let hamming = 0.5 - 0.5 * (2.0 * PI * i as f32 / (n as f32 - 1.0)).cos();
        *wi = hamming.powf(0.85);
    }
    w
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn build_mel_filterbank(num_mel_bins: usize, nfft: usize, sr: usize) -> Array2<f32> {
    let n_freq = nfft / 2 + 1;
    let nyquist = sr as f32 / 2.0;
    let mel_low = hz_to_mel(20.0);
    let mel_high = hz_to_mel(nyquist);

    let mut mel_points = vec![0.0f32; num_mel_bins + 2];
    for (i, p) in mel_points.iter_mut().enumerate() {
        *p = mel_low + (mel_high - mel_low) * i as f32 / (num_mel_bins + 1) as f32;
    }

    let mut fb = Array2::<f32>::zeros((num_mel_bins, n_freq));
    for m in 0..num_mel_bins {
        let left_mel = mel_points[m];
        let center_mel = mel_points[m + 1];
        let right_mel = mel_points[m + 2];
        for k in 0..n_freq {
            let hz = k as f32 * sr as f32 / nfft as f32;
            let mel = hz_to_mel(hz);
            let w = if mel > left_mel && mel <= center_mel {
                (mel - left_mel) / (center_mel - left_mel)
            } else if mel > center_mel && mel < right_mel {
                (right_mel - mel) / (right_mel - center_mel)
            } else {
                0.0
            };
            if w > 0.0 {
                fb[[m, k]] = w;
            }
        }
    }
    fb
}

fn dense_to_sparse_bands(fb: &Array2<f32>) -> Vec<MelBand> {
    let mut bands = Vec::with_capacity(fb.nrows());
    for m in 0..fb.nrows() {
        let mut start_bin = 0usize;
        let mut weights: Vec<f32> = Vec::new();
        for k in 0..fb.ncols() {
            let w = fb[[m, k]];
            if w != 0.0 {
                if weights.is_empty() {
                    start_bin = k;
                } else {
                    // Bands are triangular ramps in mel space, which is
                    // monotonic in the bin index, so the non-zero support is
                    // always one contiguous run.
                    assert_eq!(
                        start_bin + weights.len(),
                        k,
                        "mel band {m} weights are not contiguous"
                    );
                }
                weights.push(w);
            }
        }
        bands.push(MelBand { start_bin, weights });
    }
    bands
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmvn::Cmvn;

    fn synth_samples(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let tone =
                    (2.0 * PI * 440.0 * t).sin() * 0.5 + (2.0 * PI * 1_000.0 * t).sin() * 0.2;
                let noise = (i as f32 * 0.37).sin() * 0.01;
                tone + noise
            })
            .collect()
    }

    fn samples_for_frames(num_frames: usize) -> usize {
        FRAME_LENGTH_SAMPLES + (num_frames - 1) * FRAME_SHIFT_SAMPLES
    }

    /// Straightforward one-frame-at-a-time reference: one freshly planned FFT,
    /// no chunking, no shared scratch.
    fn reference_features(ext: &FbankExtractor, wav: &[f32], num_frames: usize) -> Array2<f32> {
        let r2c =
            RealFftPlanner::<f32>::new().plan_fft_forward(FRAME_LENGTH_SAMPLES.next_power_of_two());
        let mut inbuf = r2c.make_input_vec();
        let mut spectrum = r2c.make_output_vec();
        let mut out = Array2::<f32>::zeros((num_frames, ext.num_mel_bins));
        for t in 0..num_frames {
            let start = t * FRAME_SHIFT_SAMPLES;
            let frame = &wav[start..start + FRAME_LENGTH_SAMPLES];
            apply_preemphasis_and_window(frame, &ext.window, &mut inbuf[..FRAME_LENGTH_SAMPLES]);
            inbuf[FRAME_LENGTH_SAMPLES..].fill(0.0);
            r2c.process(&mut inbuf, &mut spectrum)
                .expect("reference fft must succeed");
            for m in 0..ext.num_mel_bins {
                let band = &ext.mel_bands[m];
                let mut e = 0.0f32;
                for (i, &w) in band.weights.iter().enumerate() {
                    let c = spectrum[band.start_bin + i];
                    e += w * (c.re * c.re + c.im * c.im);
                }
                out[[t, m]] = e.max(1.166e-7_f32).ln();
            }
        }
        out
    }

    #[test]
    fn extract_matches_naive_reference_both_paths() {
        let ext = FbankExtractor::new(80);
        // 200 frames exercises the serial path, 500 the parallel one
        // (>= 256 frames), and 512 lands exactly on a chunk boundary.
        for num_frames in [1usize, 200, 256, 500, 512] {
            let wav = synth_samples(samples_for_frames(num_frames));
            let got = ext.extract(&wav).unwrap();
            assert_eq!(got.shape(), &[num_frames, ext.num_mel_bins]);
            let want = reference_features(&ext, &wav, num_frames);
            for t in 0..num_frames {
                for m in 0..ext.num_mel_bins {
                    let diff = (got[[t, m]] - want[[t, m]]).abs();
                    assert!(
                        diff <= 1e-5,
                        "frames={num_frames} frame {t} mel {m}: {} vs {} (diff {diff})",
                        got[[t, m]],
                        want[[t, m]]
                    );
                }
            }
        }
    }

    #[test]
    fn extract_with_cmvn_matches_extract_then_apply() {
        let num_mel_bins = 80usize;
        let ext = FbankExtractor::new(num_mel_bins);
        let means: Vec<String> = (0..num_mel_bins)
            .map(|m| format!("{:.4}", -1.0 + 0.05 * m as f32))
            .collect();
        let inv_std: Vec<String> = (0..num_mel_bins)
            .map(|m| format!("{:.4}", 0.5 + 0.01 * m as f32))
            .collect();
        let cmvn_json = format!(
            "{{\"dim\":{num_mel_bins},\"means\":[{}],\"inverse_std_variances\":[{}]}}",
            means.join(","),
            inv_std.join(",")
        );
        let cmvn = Cmvn::from_json_str(&cmvn_json).unwrap();

        for num_frames in [200usize, 500] {
            let wav = synth_samples(samples_for_frames(num_frames));
            let fused = ext.extract_with_cmvn(&wav, &cmvn).unwrap();
            let mut two_step = ext.extract(&wav).unwrap();
            cmvn.apply(&mut two_step).unwrap();
            assert_eq!(fused.shape(), two_step.shape());
            for (a, b) in fused.iter().zip(two_step.iter()) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "frames={num_frames}: fused {a} vs two-step {b}"
                );
            }
        }
    }

    #[test]
    fn extract_with_cmvn_rejects_dim_mismatch() {
        let ext = FbankExtractor::new(80);
        let cmvn = Cmvn::from_json_str(
            "{\"dim\":2,\"means\":[0.0,0.0],\"inverse_std_variances\":[1.0,1.0]}",
        )
        .unwrap();
        let wav = synth_samples(samples_for_frames(4));
        assert!(ext.extract_with_cmvn(&wav, &cmvn).is_err());
    }
}
