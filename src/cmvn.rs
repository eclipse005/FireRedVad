use anyhow::{Context, Result, bail};
use ndarray::Array2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Row count at which `apply` switches from a serial loop to a parallel one.
const PARALLEL_MIN_ROWS: usize = 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmvnFile {
    pub dim: usize,
    pub means: Vec<f32>,
    pub inverse_std_variances: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Cmvn {
    means: Vec<f32>,
    inv_std: Vec<f32>,
}

impl Cmvn {
    pub fn from_json_str(text: &str) -> Result<Self> {
        let file: CmvnFile = serde_json::from_str(text).context("bad cmvn json content")?;
        if file.means.len() != file.dim || file.inverse_std_variances.len() != file.dim {
            bail!("cmvn dimension mismatch");
        }
        Ok(Self {
            means: file.means,
            inv_std: file.inverse_std_variances,
        })
    }

    /// Per-dimension CMVN means (length == feature dim).
    pub fn means(&self) -> &[f32] {
        &self.means
    }

    /// Per-dimension inverse standard deviations (length == feature dim).
    pub fn inv_std(&self) -> &[f32] {
        &self.inv_std
    }

    pub fn apply(&self, feat: &mut Array2<f32>) -> Result<()> {
        if feat.ncols() != self.means.len() {
            bail!(
                "cmvn dim mismatch: feat_dim={} cmvn_dim={}",
                feat.ncols(),
                self.means.len()
            );
        }
        let dim = self.means.len();
        if dim == 0 {
            return Ok(());
        }
        // Long utterances dominate runtime here; rows are independent, so split
        // the row-major buffer across threads. Views without a contiguous
        // backing slice keep the serial path.
        if feat.nrows() >= PARALLEL_MIN_ROWS
            && let Some(slice) = feat.as_slice_mut()
        {
            slice.par_chunks_mut(dim).for_each(|row| {
                for d in 0..dim {
                    row[d] = (row[d] - self.means[d]) * self.inv_std[d];
                }
            });
            return Ok(());
        }
        for mut row in feat.rows_mut() {
            for d in 0..dim {
                row[d] = (row[d] - self.means[d]) * self.inv_std[d];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn cmvn_applies_expected_formula() {
        let cmvn = Cmvn {
            means: vec![1.0, 2.0],
            inv_std: vec![0.5, 2.0],
        };
        let mut feat = array![[3.0f32, 4.0f32]];
        cmvn.apply(&mut feat).unwrap();
        assert!((feat[[0, 0]] - 1.0).abs() < 1e-6);
        assert!((feat[[0, 1]] - 4.0).abs() < 1e-6);
    }
}
