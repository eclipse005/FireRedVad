//! Runtime compute-device selection (`--device auto|cpu|gpu`).
//!
//! [`Device::Cpu`] is always available and is the default, so the library and
//! the shipped binary stay pure CPU unless the `gpu` cargo feature was
//! compiled in. With the feature off, [`Device::Gpu`] fails with a clear
//! rebuild hint and [`Device::Auto`] stays on the CPU without an error.

use anyhow::Result;
#[cfg(not(feature = "gpu"))]
use anyhow::bail;

/// Lowest frame count [`Device::Auto`] sends to the GPU.
///
/// One GPU submission (upload + compute pass + read-back) costs a few hundred
/// microseconds of latency, so short utterances are faster on the CPU. Only
/// features longer than this threshold are offloaded.
#[cfg(feature = "gpu")]
pub(crate) const AUTO_GPU_MIN_FRAMES: usize = 512;

/// Compute backend requested by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Device {
    /// Use the GPU when one initializes cleanly and the input is long enough,
    /// otherwise use the CPU.
    Auto,
    /// Always use the CPU.
    #[default]
    Cpu,
    /// Require the `wgpu` GPU backend.
    Gpu,
}

impl Device {
    /// Reject `Device::Gpu` in builds without the `gpu` feature.
    pub(crate) fn check_compiled(self) -> Result<()> {
        #[cfg(not(feature = "gpu"))]
        {
            if self == Device::Gpu {
                bail!("GPU backend not compiled in; rebuild with --features gpu");
            }
        }
        #[cfg(feature = "gpu")]
        let _ = self;
        Ok(())
    }

    /// Whether the GPU should serve an input of `total_frames` frames.
    #[cfg(feature = "gpu")]
    pub(crate) fn wants_gpu(self, total_frames: usize) -> bool {
        match self {
            Device::Gpu => true,
            Device::Auto => total_frames >= AUTO_GPU_MIN_FRAMES,
            Device::Cpu => false,
        }
    }
}

/// Build the optional GPU copy of `model` for `device`.
///
/// `Device::Gpu` fails when no adapter/device can be created; `Device::Auto`
/// silently falls back to `None` (CPU) so callers never have to care.
#[cfg(feature = "gpu")]
pub(crate) fn gpu_for_device(
    device: Device,
    model: &crate::model::DetectModel,
) -> Result<Option<crate::gpu::GpuModel>> {
    Ok(match device {
        Device::Cpu => None,
        Device::Gpu => Some(crate::gpu::GpuModel::from_detect_model(model, false)?),
        Device::Auto => crate::gpu::GpuModel::from_detect_model(model, true).ok(),
    })
}
