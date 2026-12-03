use anyhow::{Context, Result, bail};
use hound::WavReader;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::io::Read;
use std::path::Path;

/// Byte buffer used for bulk WAV data reads. Rounded down to a whole number of
/// sample frames so no frame ever straddles two reads.
const READ_BUF_BYTES: usize = 64 * 1024;

pub struct AudioData {
    pub samples_16k_mono: Vec<f32>,
    pub sample_rate_in: u32,
}

pub fn read_wav_and_resample_to_16k(path: &Path) -> Result<AudioData> {
    let reader =
        WavReader::open(path).with_context(|| format!("failed to open wav: {}", path.display()))?;
    let spec = reader.spec();
    let sr_in = spec.sample_rate;
    let channels = usize::from(spec.channels);
    if channels == 0 {
        bail!("invalid wav with zero channels");
    }

    let bytes_per_sample = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => 2usize,
        (hound::SampleFormat::Float, 32) => 4usize,
        _ => bail!(
            "unsupported wav format: {:?} {} bits",
            spec.sample_format,
            spec.bits_per_sample
        ),
    };
    // `len()` is the interleaved sample count across all channels.
    let total_samples = reader.len() as usize;
    let bytes_per_frame = bytes_per_sample * channels;

    let mut mono: Vec<f32> = Vec::with_capacity(total_samples / channels);
    // `into_inner` yields the reader positioned at the first byte of the `data`
    // chunk, so the payload can be read in bulk instead of sample by sample.
    let mut inner = reader.into_inner();
    let mut bytes = vec![0u8; (READ_BUF_BYTES / bytes_per_frame).max(1) * bytes_per_frame];
    let mut remaining = total_samples * bytes_per_sample;
    while remaining > 0 {
        let want = remaining.min(bytes.len());
        inner.read_exact(&mut bytes[..want]).with_context(|| {
            format!(
                "truncated wav data: {remaining} of {} payload bytes unreadable in {}",
                total_samples * bytes_per_sample,
                path.display()
            )
        })?;
        remaining -= want;

        let chunk = &bytes[..want];
        if bytes_per_sample == 2 {
            for frame in chunk.chunks_exact(bytes_per_frame) {
                let mut acc = 0.0f32;
                for s in frame.as_chunks::<2>().0 {
                    acc += i16::from_le_bytes([s[0], s[1]]) as f32;
                }
                mono.push(acc / channels as f32);
            }
        } else {
            for frame in chunk.chunks_exact(bytes_per_frame) {
                let mut acc = 0.0f32;
                for s in frame.as_chunks::<4>().0 {
                    acc += f32::from_le_bytes([s[0], s[1], s[2], s[3]]) * 32768.0;
                }
                mono.push(acc / channels as f32);
            }
        }
    }

    let samples_16k_mono = if sr_in == 16_000 {
        mono
    } else {
        resample_to_16k(&mono, sr_in)?
    };

    Ok(AudioData {
        samples_16k_mono,
        sample_rate_in: sr_in,
    })
}

fn resample_to_16k(input: &[f32], sr_in: u32) -> Result<Vec<f32>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let ratio = 16_000.0f64 / sr_in as f64;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 160,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, 1024, 1)
        .context("failed to create resampler")?;

    let chunk = resampler.input_frames_max();
    let mut output = Vec::<f32>::with_capacity(((input.len() as f64 * ratio) as usize) + chunk);
    // One reusable input block and one pre-allocated output buffer: no heap
    // traffic inside the resample loop.
    let mut inbuf = vec![vec![0.0f32; chunk]];
    let mut outbuf = resampler.output_buffer_allocate(true);
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + chunk).min(input.len());
        let len = end - pos;
        inbuf[0][..len].copy_from_slice(&input[pos..end]);
        if len < chunk {
            inbuf[0][len..].fill(0.0);
        }
        let (_, written) = resampler
            .process_into_buffer(&inbuf, &mut outbuf, None)
            .context("resample process failed")?;
        output.extend_from_slice(&outbuf[0][..written]);
        pos = end;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::path::PathBuf;

    struct TempWav {
        path: PathBuf,
    }

    impl TempWav {
        fn new(name: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!(
                "fireredvad_audio_test_{}_{}.wav",
                name,
                std::process::id()
            ));
            Self { path }
        }
    }

    impl Drop for TempWav {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn spec(channels: u16, sample_format: SampleFormat, bits_per_sample: u16) -> WavSpec {
        WavSpec {
            channels,
            sample_rate: 16_000,
            bits_per_sample,
            sample_format,
        }
    }

    fn i16_signal(n: usize) -> Vec<i16> {
        (0..n)
            .map(|i| ((i as f32 * 0.05).sin() * 20_000.0) as i16)
            .collect()
    }

    #[test]
    fn decodes_pcm16_mono() {
        let tmp = TempWav::new("pcm16_mono");
        let samples = i16_signal(1_000);
        let mut writer = WavWriter::create(&tmp.path, spec(1, SampleFormat::Int, 16)).unwrap();
        for s in &samples {
            writer.write_sample(*s).unwrap();
        }
        writer.finalize().unwrap();

        let out = read_wav_and_resample_to_16k(&tmp.path).unwrap();
        assert_eq!(out.sample_rate_in, 16_000);
        let want: Vec<f32> = samples.iter().map(|&v| v as f32).collect();
        assert_eq!(out.samples_16k_mono, want);
    }

    #[test]
    fn decodes_pcm16_stereo_by_averaging_channels() {
        let tmp = TempWav::new("pcm16_stereo");
        let left = i16_signal(1_000);
        let right: Vec<i16> = left
            .iter()
            .map(|v| v.wrapping_neg().wrapping_add(3))
            .collect();
        let mut writer = WavWriter::create(&tmp.path, spec(2, SampleFormat::Int, 16)).unwrap();
        for (l, r) in left.iter().zip(right.iter()) {
            writer.write_sample(*l).unwrap();
            writer.write_sample(*r).unwrap();
        }
        writer.finalize().unwrap();

        let out = read_wav_and_resample_to_16k(&tmp.path).unwrap();
        assert_eq!(out.samples_16k_mono.len(), 1_000);
        let want: Vec<f32> = left
            .iter()
            .zip(right.iter())
            .map(|(&l, &r)| (l as f32 + r as f32) / 2.0)
            .collect();
        assert_eq!(out.samples_16k_mono, want);
    }

    #[test]
    fn decodes_float32_mono_scaled_to_int16_range() {
        let tmp = TempWav::new("f32_mono");
        let samples: Vec<f32> = (0..1_000)
            .map(|i| ((i as f32 * 0.05).sin() * 0.5) + (i as f32 * 0.001 % 0.25) - 0.125)
            .collect();
        let mut writer = WavWriter::create(&tmp.path, spec(1, SampleFormat::Float, 32)).unwrap();
        for s in &samples {
            writer.write_sample(*s).unwrap();
        }
        writer.finalize().unwrap();

        let out = read_wav_and_resample_to_16k(&tmp.path).unwrap();
        let want: Vec<f32> = samples.iter().map(|v| v * 32768.0).collect();
        assert_eq!(out.samples_16k_mono, want);
    }

    #[test]
    fn decodes_pcm16_stereo_across_read_buffer_boundaries() {
        // More samples than one 64 KiB read, so the bulk-read loop iterates.
        let tmp = TempWav::new("pcm16_stereo_long");
        let frames = 40_000usize;
        let left = i16_signal(frames);
        let right: Vec<i16> = left.iter().map(|v| (v / 3).wrapping_add(7)).collect();
        let mut writer = WavWriter::create(&tmp.path, spec(2, SampleFormat::Int, 16)).unwrap();
        for (l, r) in left.iter().zip(right.iter()) {
            writer.write_sample(*l).unwrap();
            writer.write_sample(*r).unwrap();
        }
        writer.finalize().unwrap();

        let out = read_wav_and_resample_to_16k(&tmp.path).unwrap();
        assert_eq!(out.samples_16k_mono.len(), frames);
        let want: Vec<f32> = left
            .iter()
            .zip(right.iter())
            .map(|(&l, &r)| (l as f32 + r as f32) / 2.0)
            .collect();
        assert_eq!(out.samples_16k_mono, want);
    }
}
