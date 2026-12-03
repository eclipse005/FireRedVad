use anyhow::{Context, Result, bail};
use ndarray::{Array1, Array2, Array3, azip, s};
use ndarray_npy::NpzReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{Cursor, Read, Seek};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    pub idim: usize,
    pub r: usize,
    pub m: usize,
    pub h: usize,
    pub p: usize,
    pub n1: usize,
    pub s1: usize,
    pub n2: usize,
    pub s2: usize,
    pub odim: usize,
    pub dropout: f32,
}

#[derive(Debug, Clone)]
struct Linear {
    weight_t: Array2<f32>, // [in, out]
    bias: Option<Array1<f32>>,
}

impl Linear {
    fn out_dim(&self) -> usize {
        self.weight_t.ncols()
    }

    /// `dst[n, out] = relu?(x[n, k] * weight_t[k, out] + bias?)`.
    ///
    /// `x` and `dst` are contiguous row-major slices and `weight_t` is stored
    /// standard-layout `[in, out]`, so all three operands go straight into the
    /// `gemm` micro-kernel without a per-call copy. gemm does runtime CPU
    /// feature detection (AVX-512 / AVX2 / NEON / scalar), so nothing here
    /// pins an ISA. Bias + ReLU are fused into one pass over `dst`, and are
    /// skipped entirely when there is neither.
    fn apply_into(
        &self,
        x: &[f32],
        n: usize,
        k: usize,
        dst: &mut [f32],
        relu: bool,
        parallel: bool,
    ) {
        let out_dim = self.out_dim();
        assert_eq!(x.len(), n * k, "apply_into: x is not n*k");
        assert_eq!(dst.len(), n * out_dim, "apply_into: dst is not n*out_dim");
        assert_eq!(self.weight_t.nrows(), k, "apply_into: k mismatch");
        if n == 0 {
            return;
        }
        let weight = self
            .weight_t
            .as_slice()
            .expect("weight_t is stored standard-layout at load time");
        let parallelism = if parallel && n >= 256 {
            gemm::Parallelism::Rayon(0)
        } else {
            gemm::Parallelism::None
        };

        unsafe {
            gemm::gemm(
                n,
                out_dim,
                k,
                dst.as_mut_ptr(),
                1isize,
                out_dim as isize,
                false,
                x.as_ptr(),
                1isize,
                k as isize,
                weight.as_ptr(),
                1isize,
                out_dim as isize,
                0.0f32,
                1.0f32,
                false,
                false,
                false,
                parallelism,
            );
        }

        if self.bias.is_none() && !relu {
            return;
        }
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.as_slice().expect("bias is contiguous"));
        let fuse = |row: &mut [f32]| match bias {
            Some(bias) => {
                for (v, b) in row.iter_mut().zip(bias.iter()) {
                    let mut t = *v + *b;
                    if relu && t < 0.0 {
                        t = 0.0;
                    }
                    *v = t;
                }
            }
            None => {
                for v in row.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        };
        if parallel && n >= 1024 {
            dst.par_chunks_mut(out_dim).for_each(fuse);
        } else {
            dst.chunks_exact_mut(out_dim).for_each(fuse);
        }
    }

    /// `Array2` wrapper around [`Self::apply_into`], kept for the streaming
    /// path which works on owned matrices.
    fn apply(&self, x: &Array2<f32>) -> Array2<f32> {
        let (n, k) = (x.nrows(), x.ncols());
        let out_dim = self.out_dim();
        let mut y = vec![0.0f32; n * out_dim];
        match x.as_slice() {
            Some(xs) => self.apply_into(xs, n, k, &mut y, false, true),
            None => {
                let std_x = x.as_standard_layout().into_owned();
                let xs = std_x.as_slice().expect("standard layout is contiguous");
                self.apply_into(xs, n, k, &mut y, false, true);
            }
        }
        Array2::from_shape_vec((n, out_dim), y).expect("linear output shape")
    }
}

/// FSMN block with optional streaming cache (the last (N1-1)*S1 frames of the
/// input — the lookback context needed by the next chunk when lookahead is off).
///
/// Cache layout: shape [P, cache_len]; cache_len == (N1-1)*S1 when full, grows
/// when the chunk is shorter than that on its first call.
#[derive(Debug, Clone)]
struct FsmnLayer {
    lookback_weight: Array2<f32>,
    lookahead_weight: Array2<f32>,
    /// `lookback_weight` transposed to contiguous `[n1, p]` rows:
    /// `lookback_kp[k * p + c] == lookback_weight[[c, k]]`.
    lookback_kp: Vec<f32>,
    /// `lookahead_weight` transposed to contiguous `[n2, p]` rows.
    lookahead_kp: Vec<f32>,
    n1: usize,
    s1: usize,
    n2: usize,
    s2: usize,
    lookback_padding: usize,
}

impl FsmnLayer {
    fn new(
        lookback_weight: Array2<f32>,
        lookahead_weight: Array2<f32>,
        n1: usize,
        s1: usize,
        n2: usize,
        s2: usize,
    ) -> Self {
        // Depthwise filters arrive as [P, N]; store them tap-major so one tap
        // is a single contiguous [P] row that the inner loop can stream.
        let p = lookback_weight.nrows();
        let mut lookback_kp = vec![0.0f32; n1 * p];
        for k in 0..n1 {
            for c in 0..p {
                lookback_kp[k * p + c] = lookback_weight[[c, k]];
            }
        }
        let mut lookahead_kp = vec![0.0f32; n2 * p];
        for k in 0..n2 {
            for c in 0..p {
                lookahead_kp[k * p + c] = lookahead_weight[[c, k]];
            }
        }
        Self {
            lookback_weight,
            lookahead_weight,
            lookback_kp,
            lookahead_kp,
            n1,
            s1,
            n2,
            s2,
            lookback_padding: (n1 - 1) * s1,
        }
    }

    /// Frames whose lookback and lookahead taps are all in bounds, so the tap
    /// loops need no per-tap bounds check.
    #[inline]
    fn interior_range(&self, t_max: usize) -> (usize, usize) {
        let lb_pad = self.n1.saturating_sub(1) * self.s1;
        let la_pad = self.n2 * self.s2;
        let start = lb_pad.min(t_max);
        let end = t_max.saturating_sub(la_pad).max(start);
        (start, end)
    }

    /// `dst[t, c] (+)= x[t, c] + lookback + lookahead` for every frame, over
    /// contiguous row-major `[t_max, p]` slices.
    fn apply_into(
        &self,
        x: &[f32],
        t_max: usize,
        p: usize,
        dst: &mut [f32],
        add_to_dst: bool,
        parallel: bool,
    ) {
        assert_eq!(x.len(), t_max * p, "fsmn apply_into: x is not t_max*p");
        assert_eq!(dst.len(), t_max * p, "fsmn apply_into: dst is not t_max*p");
        if t_max == 0 {
            return;
        }
        let (interior_start, interior_end) = self.interior_range(t_max);
        if parallel && t_max >= 512 {
            // Split by destination rows. Each row still resolves boundary vs
            // interior from its absolute frame index, so the split cannot
            // change the arithmetic.
            dst.par_chunks_mut(256 * p)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    self.apply_rows(
                        x,
                        t_max,
                        p,
                        ci * 256,
                        chunk,
                        add_to_dst,
                        interior_start,
                        interior_end,
                    );
                });
        } else {
            self.apply_rows(
                x,
                t_max,
                p,
                0,
                dst,
                add_to_dst,
                interior_start,
                interior_end,
            );
        }
    }

    /// Writes frames `base_t ..` into `out` (one `[p]` row per frame).
    #[allow(clippy::too_many_arguments)]
    fn apply_rows(
        &self,
        x: &[f32],
        t_max: usize,
        p: usize,
        base_t: usize,
        out: &mut [f32],
        add_to_dst: bool,
        interior_start: usize,
        interior_end: usize,
    ) {
        let frames = out.len() / p;
        if p == 128 {
            let mut lb = [0.0f32; 128];
            let mut la = [0.0f32; 128];
            for (i, row) in out.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                let t = base_t + i;
                if t >= interior_start && t < interior_end {
                    self.interior_row_128(x, t, row, add_to_dst);
                } else {
                    self.boundary_row(x, t_max, 128, t, row, add_to_dst, &mut lb, &mut la);
                }
            }
        } else {
            let mut lb = vec![0.0f32; p];
            let mut la = vec![0.0f32; p];
            for (i, row) in out.chunks_exact_mut(p).enumerate() {
                let t = base_t + i;
                if t >= interior_start && t < interior_end {
                    self.interior_row(x, p, t, row, add_to_dst, &mut lb, &mut la);
                } else {
                    self.boundary_row(x, t_max, p, t, row, add_to_dst, &mut lb, &mut la);
                }
            }
        }
        debug_assert_eq!(frames, out.len() / p);
    }

    /// Interior row for the model's actual `p == 128`: tap weights and source
    /// rows are re-typed as `&[f32; 128]`, which lets LLVM drop every bounds
    /// check and turn the `k`-outer / `c`-inner loop into contiguous SIMD
    /// multiply-adds.
    #[inline]
    fn interior_row_128(&self, x: &[f32], t: usize, dst: &mut [f32], add_to_dst: bool) {
        let mut lb = [0.0f32; 128];
        for k in 0..self.n1 {
            let off = (self.n1 - 1 - k) * self.s1;
            let base = (t - off) * 128;
            let w: &[f32; 128] = self.lookback_kp[k * 128..k * 128 + 128]
                .try_into()
                .expect("tap row is 128 wide");
            let src: &[f32; 128] = x[base..base + 128]
                .try_into()
                .expect("frame row is 128 wide");
            for c in 0..128 {
                lb[c] += w[c] * src[c];
            }
        }
        let mut la = [0.0f32; 128];
        for k in 0..self.n2 {
            let base = (t + (k + 1) * self.s2) * 128;
            let w: &[f32; 128] = self.lookahead_kp[k * 128..k * 128 + 128]
                .try_into()
                .expect("tap row is 128 wide");
            let src: &[f32; 128] = x[base..base + 128]
                .try_into()
                .expect("frame row is 128 wide");
            for c in 0..128 {
                la[c] += w[c] * src[c];
            }
        }
        let base = t * 128;
        // Same association as the reference: (x + lookback) + lookahead.
        if add_to_dst {
            for c in 0..128 {
                dst[c] += (x[base + c] + lb[c]) + la[c];
            }
        } else {
            for c in 0..128 {
                dst[c] = (x[base + c] + lb[c]) + la[c];
            }
        }
    }

    /// Interior row for any `p`, using caller-owned accumulators.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn interior_row(
        &self,
        x: &[f32],
        p: usize,
        t: usize,
        dst: &mut [f32],
        add_to_dst: bool,
        lb: &mut [f32],
        la: &mut [f32],
    ) {
        lb.fill(0.0);
        for k in 0..self.n1 {
            let off = (self.n1 - 1 - k) * self.s1;
            let base = (t - off) * p;
            let w = &self.lookback_kp[k * p..k * p + p];
            let src = &x[base..base + p];
            for c in 0..p {
                lb[c] += w[c] * src[c];
            }
        }
        la.fill(0.0);
        for k in 0..self.n2 {
            let base = (t + (k + 1) * self.s2) * p;
            let w = &self.lookahead_kp[k * p..k * p + p];
            let src = &x[base..base + p];
            for c in 0..p {
                la[c] += w[c] * src[c];
            }
        }
        let base = t * p;
        if add_to_dst {
            for c in 0..p {
                dst[c] += (x[base + c] + lb[c]) + la[c];
            }
        } else {
            for c in 0..p {
                dst[c] = (x[base + c] + lb[c]) + la[c];
            }
        }
    }

    /// Boundary row: the tap bound is checked once per tap, outside the `c`
    /// loop. Used for the first `(n1-1)*s1` and last `n2*s2` frames only.
    #[allow(clippy::too_many_arguments)]
    fn boundary_row(
        &self,
        x: &[f32],
        t_max: usize,
        p: usize,
        t: usize,
        dst: &mut [f32],
        add_to_dst: bool,
        lb: &mut [f32],
        la: &mut [f32],
    ) {
        lb.fill(0.0);
        for k in 0..self.n1 {
            let off = (self.n1 - 1 - k) * self.s1;
            if t >= off {
                let base = (t - off) * p;
                let w = &self.lookback_kp[k * p..k * p + p];
                let src = &x[base..base + p];
                for c in 0..p {
                    lb[c] += w[c] * src[c];
                }
            }
        }
        la.fill(0.0);
        for k in 0..self.n2 {
            let idx = t + (k + 1) * self.s2;
            if idx < t_max {
                let base = idx * p;
                let w = &self.lookahead_kp[k * p..k * p + p];
                let src = &x[base..base + p];
                for c in 0..p {
                    la[c] += w[c] * src[c];
                }
            }
        }
        let base = t * p;
        if add_to_dst {
            for c in 0..p {
                dst[c] += (x[base + c] + lb[c]) + la[c];
            }
        } else {
            for c in 0..p {
                dst[c] = (x[base + c] + lb[c]) + la[c];
            }
        }
    }

    /// `Array2` wrapper around [`Self::apply_into`]; only the unit tests need
    /// it now that the offline forward pass is slice-based.
    #[cfg(test)]
    fn apply(&self, x: &Array2<f32>) -> Array2<f32> {
        let (t_max, p) = (x.nrows(), x.ncols());
        let std_x = x.as_standard_layout().into_owned();
        let mut out = vec![0.0f32; t_max * p];
        self.apply_into(
            std_x.as_slice().expect("standard layout is contiguous"),
            t_max,
            p,
            &mut out,
            false,
            true,
        );
        Array2::from_shape_vec((t_max, p), out).expect("fsmn output shape")
    }

    /// Streaming variant: feed `cache` (previous lookback context, shape
    /// [P, cache_len]) plus current input [T, P]. Returns the FSMN output for
    /// the *input* portion (length T) and the new cache (lookback slices of
    /// the joined input that the next chunk will need).
    fn apply_streaming(
        &self,
        x: &Array2<f32>,
        cache: Option<&Array2<f32>>,
    ) -> (Array2<f32>, Array2<f32>) {
        // Match upstream PyTorch: concatenate cache along the time axis, then
        // take the last lookback_padding rows as the new cache.
        let p = x.ncols();
        let cache_cols = cache.map(|c| c.ncols()).unwrap_or(0);
        let total_cols = cache_cols + x.nrows();
        let mut joined = Array2::<f32>::zeros((p, total_cols));
        if let Some(c) = cache {
            for j in 0..cache_cols {
                for i in 0..p {
                    joined[[i, j]] = c[[i, j]];
                }
            }
        }
        for j in 0..x.nrows() {
            for i in 0..p {
                joined[[i, cache_cols + j]] = x[[j, i]];
            }
        }

        let t_max = x.nrows();
        let mut out = Array2::<f32>::zeros((t_max, p));
        for t in 0..t_max {
            // Global index in `joined` for the current output step is cache_cols + t.
            let g = cache_cols + t;
            for c in 0..p {
                let mut lb = 0.0f32;
                for k in 0..self.n1 {
                    let idx = g as isize - ((self.n1 - 1 - k) * self.s1) as isize;
                    if idx >= 0 {
                        let iu = idx as usize;
                        lb += self.lookback_weight[[c, k]] * joined[[c, iu]];
                    }
                }
                let mut la = 0.0f32;
                for k in 0..self.n2 {
                    let idx = g as isize + ((k + 1) * self.s2) as isize;
                    if idx >= 0 {
                        let iu = idx as usize;
                        if iu < total_cols {
                            la += self.lookahead_weight[[c, k]] * joined[[c, iu]];
                        }
                    }
                }
                out[[t, c]] = joined[[c, g]] + lb + la;
            }
        }

        // New cache = last lookback_padding columns of `joined`.
        let new_cache_cols = if self.lookback_padding <= total_cols {
            self.lookback_padding
        } else {
            total_cols
        };
        let start = total_cols - new_cache_cols;
        let mut new_cache = Array2::<f32>::zeros((p, new_cache_cols));
        for j in 0..new_cache_cols {
            for i in 0..p {
                new_cache[[i, j]] = joined[[i, start + j]];
            }
        }
        (out, new_cache)
    }
}

#[derive(Debug, Clone)]
struct DfsmnBlock {
    fc1: Linear,
    fc2: Linear,
    fsmn: FsmnLayer,
}

#[derive(Debug, Clone)]
pub struct DetectModel {
    pub meta: ModelMeta,
    fc1: Linear,
    fc2: Linear,
    fsmn1: FsmnLayer,
    blocks: Vec<DfsmnBlock>,
    dnn_layers: Vec<Linear>,
    out: Linear,
}

impl DetectModel {
    pub fn from_embedded(meta_json: &[u8], weights_npz: &[u8]) -> Result<Self> {
        let meta_text =
            std::str::from_utf8(meta_json).context("embedded model_meta is not utf8")?;
        let meta: ModelMeta =
            serde_json::from_str(meta_text).context("bad embedded model_meta.json format")?;
        let cursor = Cursor::new(weights_npz);
        let mut npz = NpzReader::new(cursor).context("failed to parse embedded weights.npz")?;
        Self::from_meta_and_npz(meta, &mut npz)
    }

    fn from_meta_and_npz<R: Read + Seek>(meta: ModelMeta, npz: &mut NpzReader<R>) -> Result<Self> {
        let fc1 = Linear {
            weight_t: read_arr2(npz, "dfsmn.fc1.0.weight")?
                .reversed_axes()
                .as_standard_layout()
                .into_owned(),
            bias: Some(read_arr1(npz, "dfsmn.fc1.0.bias")?),
        };
        let fc2 = Linear {
            weight_t: read_arr2(npz, "dfsmn.fc2.0.weight")?
                .reversed_axes()
                .as_standard_layout()
                .into_owned(),
            bias: Some(read_arr1(npz, "dfsmn.fc2.0.bias")?),
        };

        let fsmn1 = FsmnLayer::new(
            read_depthwise(npz, "dfsmn.fsmn1.lookback_filter.weight")?,
            // Stream-VAD ships without a lookahead filter (N2=0). In that case
            // we leave the lookahead weights zero-sized; the inner loop then
            // contributes nothing, matching the Identity() branch in PyTorch.
            if meta.n2 > 0 {
                read_depthwise(npz, "dfsmn.fsmn1.lookahead_filter.weight")?
            } else {
                Array2::<f32>::zeros((meta.p, 0))
            },
            meta.n1,
            meta.s1,
            meta.n2,
            meta.s2,
        );

        let mut blocks = Vec::new();
        for i in 0..(meta.r.saturating_sub(1)) {
            let block = DfsmnBlock {
                fc1: Linear {
                    weight_t: read_arr2(npz, &format!("dfsmn.fsmns.{i}.fc1.0.weight"))?
                        .reversed_axes()
                        .as_standard_layout()
                        .into_owned(),
                    bias: Some(read_arr1(npz, &format!("dfsmn.fsmns.{i}.fc1.0.bias"))?),
                },
                fc2: Linear {
                    weight_t: read_arr2(npz, &format!("dfsmn.fsmns.{i}.fc2.weight"))?
                        .reversed_axes()
                        .as_standard_layout()
                        .into_owned(),
                    bias: None,
                },
                fsmn: FsmnLayer::new(
                    read_depthwise(
                        npz,
                        &format!("dfsmn.fsmns.{i}.fsmn.lookback_filter.weight"),
                    )?,
                    if meta.n2 > 0 {
                        read_depthwise(
                            npz,
                            &format!("dfsmn.fsmns.{i}.fsmn.lookahead_filter.weight"),
                        )?
                    } else {
                        Array2::<f32>::zeros((meta.p, 0))
                    },
                    meta.n1,
                    meta.s1,
                    meta.n2,
                    meta.s2,
                ),
            };
            blocks.push(block);
        }

        let mut dnn_layers = Vec::new();
        let mut dnn_idx = 0usize;
        loop {
            let w_key = format!("dfsmn.dnns.{dnn_idx}.weight");
            let b_key = format!("dfsmn.dnns.{dnn_idx}.bias");
            let Ok(weight) =
                npz.by_name::<ndarray::OwnedRepr<f32>, ndarray::Ix2>(&format!("{w_key}.npy"))
            else {
                break;
            };
            let bias = npz
                .by_name::<ndarray::OwnedRepr<f32>, ndarray::Ix1>(&format!("{b_key}.npy"))
                .with_context(|| format!("missing {b_key}"))?;
            dnn_layers.push(Linear {
                weight_t: weight.reversed_axes().as_standard_layout().into_owned(),
                bias: Some(bias),
            });
            dnn_idx += 3;
        }
        if dnn_layers.is_empty() {
            bail!("no DNN layers found in weights.npz");
        }

        let out = Linear {
            weight_t: read_arr2(npz, "out.weight")?
                .reversed_axes()
                .as_standard_layout()
                .into_owned(),
            bias: Some(read_arr1(npz, "out.bias")?),
        };

        Ok(Self {
            meta,
            fc1,
            fc2,
            fsmn1,
            blocks,
            dnn_layers,
            out,
        })
    }

    /// Forward pass over a [T, idim] feature matrix. Returns the post-sigmoid
    /// probability matrix [T, odim].
    ///
    /// This is the entry point used by VAD (column 0) and AED (all 3 columns).
    pub fn forward(&self, feat: &Array2<f32>) -> Array2<f32> {
        self.forward_with_parallelism(feat, true)
    }

    /// [`Self::forward`] with an explicit parallelism switch for the inner
    /// tile loops. `Array2` inputs that are not standard-layout are copied
    /// once; contiguous ones go straight through.
    pub fn forward_with_parallelism(
        &self,
        feat: &Array2<f32>,
        inner_parallel: bool,
    ) -> Array2<f32> {
        match feat.as_slice() {
            Some(slice) => {
                self.forward_slice_with_parallelism(slice, feat.nrows(), inner_parallel)
            }
            None => {
                let std_feat = feat.as_standard_layout().into_owned();
                let slice = std_feat.as_slice().expect("standard layout is contiguous");
                self.forward_slice_with_parallelism(slice, feat.nrows(), inner_parallel)
            }
        }
    }

    /// Forward pass over a contiguous row-major `[t_max, idim]` feature slice.
    ///
    /// Only two full-length `[t_max, P]` buffers are ever live (the per-frame
    /// `P` activations and the FSMN residual `memory`); every `H`-wide
    /// intermediate lives in a `T_TILE`-frame tile that stays in per-core L2
    /// instead of streaming a whole-utterance matrix through memory.
    ///
    /// `inner_parallel` splits each tiled stage across Rayon workers. Callers
    /// that already parallelise over chunks pass `false` so the two levels
    /// never nest.
    pub fn forward_slice_with_parallelism(
        &self,
        feat: &[f32],
        t_max: usize,
        inner_parallel: bool,
    ) -> Array2<f32> {
        let (idim, h, p, odim) = (self.meta.idim, self.meta.h, self.meta.p, self.meta.odim);
        if t_max == 0 {
            return Array2::zeros((0, odim));
        }
        assert_eq!(
            feat.len(),
            t_max * idim,
            "forward_slice: feature slice is not t_max*idim"
        );

        // 512 frames x 256 hidden x 4 B = 512 KB of scratch per worker: hot in
        // L2, and still large enough that the gemm micro-kernels stay busy.
        const T_TILE: usize = 512;
        let tile_parallel = inner_parallel && t_max >= 1024;

        let mut p_buf = vec![0.0f32; t_max * p];
        let mut memory = vec![0.0f32; t_max * p];

        // Stem: feat -> fc1 (bias + ReLU) -> h -> fc2 (bias + ReLU) -> p_buf.
        let stem = |h_tile: &mut [f32], start: usize, dst: &mut [f32]| {
            let n = dst.len() / p;
            let hs = &mut h_tile[..n * h];
            self.fc1
                .apply_into(&feat[start * idim..(start + n) * idim], n, idim, hs, true, false);
            self.fc2.apply_into(hs, n, h, dst, true, false);
        };
        if tile_parallel {
            p_buf
                .par_chunks_mut(T_TILE * p)
                .enumerate()
                .for_each_init(
                    || vec![0.0f32; T_TILE * h],
                    |h_tile, (idx, dst)| stem(h_tile, idx * T_TILE, dst),
                );
        } else {
            let mut h_tile = vec![0.0f32; T_TILE * h];
            for (idx, dst) in p_buf.chunks_mut(T_TILE * p).enumerate() {
                stem(&mut h_tile, idx * T_TILE, dst);
            }
        }

        self.fsmn1
            .apply_into(&p_buf, t_max, p, &mut memory, false, inner_parallel);

        // Blocks: memory -> fc1 (bias + ReLU) -> h -> fc2 -> p_buf, then the
        // FSMN output is accumulated straight back into `memory`.
        for block in &self.blocks {
            if tile_parallel {
                p_buf
                    .par_chunks_mut(T_TILE * p)
                    .enumerate()
                    .for_each_init(
                        || vec![0.0f32; T_TILE * h],
                        |h_tile, (idx, dst)| {
                            let n = dst.len() / p;
                            let start = idx * T_TILE;
                            let hs = &mut h_tile[..n * h];
                            block.fc1.apply_into(
                                &memory[start * p..(start + n) * p],
                                n,
                                p,
                                hs,
                                true,
                                false,
                            );
                            block.fc2.apply_into(hs, n, h, dst, false, false);
                        },
                    );
            } else {
                let mut h_tile = vec![0.0f32; T_TILE * h];
                for (idx, dst) in p_buf.chunks_mut(T_TILE * p).enumerate() {
                    let n = dst.len() / p;
                    let start = idx * T_TILE;
                    let hs = &mut h_tile[..n * h];
                    block.fc1.apply_into(
                        &memory[start * p..(start + n) * p],
                        n,
                        p,
                        hs,
                        true,
                        false,
                    );
                    block.fc2.apply_into(hs, n, h, dst, false, false);
                }
            }
            block
                .fsmn
                .apply_into(&p_buf, t_max, p, &mut memory, true, inner_parallel);
        }

        // Head: memory -> dnns (bias + ReLU) -> out (bias) -> sigmoid -> probs.
        let head_dim = self
            .dnn_layers
            .iter()
            .map(|l| l.out_dim())
            .fold(p.max(h), usize::max);
        let mut probs = vec![0.0f32; t_max * odim];
        let head = |a: &mut [f32],
                    b: &mut [f32],
                    logits: &mut [f32],
                    start: usize,
                    dst: &mut [f32]| {
            let n = dst.len() / odim;
            a[..n * p].copy_from_slice(&memory[start * p..(start + n) * p]);
            let mut cur_dim = p;
            let mut in_a = true;
            for d in &self.dnn_layers {
                let d_out = d.out_dim();
                if in_a {
                    d.apply_into(&a[..n * cur_dim], n, cur_dim, &mut b[..n * d_out], true, false);
                } else {
                    d.apply_into(&b[..n * cur_dim], n, cur_dim, &mut a[..n * d_out], true, false);
                }
                cur_dim = d_out;
                in_a = !in_a;
            }
            let src: &[f32] = if in_a {
                &a[..n * cur_dim]
            } else {
                &b[..n * cur_dim]
            };
            self.out
                .apply_into(src, n, cur_dim, &mut logits[..n * odim], false, false);
            for (d, l) in dst.iter_mut().zip(logits[..n * odim].iter()) {
                *d = sigmoid(*l);
            }
        };
        if tile_parallel {
            probs
                .par_chunks_mut(T_TILE * odim)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![0.0f32; T_TILE * head_dim],
                            vec![0.0f32; T_TILE * head_dim],
                            vec![0.0f32; T_TILE * odim],
                        )
                    },
                    |(a, b, logits), (idx, dst)| head(a, b, logits, idx * T_TILE, dst),
                );
        } else {
            let mut a = vec![0.0f32; T_TILE * head_dim];
            let mut b = vec![0.0f32; T_TILE * head_dim];
            let mut logits = vec![0.0f32; T_TILE * odim];
            for (idx, dst) in probs.chunks_mut(T_TILE * odim).enumerate() {
                head(&mut a, &mut b, &mut logits, idx * T_TILE, dst);
            }
        }
        Array2::from_shape_vec((t_max, odim), probs).expect("forward output shape")
    }

    /// Streaming forward. `caches` is R elements (one per FSMN layer);
    /// pass `None` for each layer when no prior context exists. Returns the
    /// probability matrix [T, odim] and an updated cache vector.
    pub fn forward_streaming(
        &self,
        feat: &Array2<f32>,
        caches: &[Option<Array2<f32>>],
    ) -> (Array2<f32>, Vec<Option<Array2<f32>>>) {
        let h = relu_inplace(self.fc1.apply(feat));
        let p = relu_inplace(self.fc2.apply(&h));

        let (mut memory, c1) = self.fsmn1.apply_streaming(&p, caches[0].as_ref());
        let mut new_caches: Vec<Option<Array2<f32>>> = vec![Some(c1)];

        for (i, block) in self.blocks.iter().enumerate() {
            let h = relu_inplace(block.fc1.apply(&memory));
            let p = block.fc2.apply(&h);
            // Streaming preserves parallel-pipeline behaviour: same cache handoff
            // as the offline FSMN, no concurrent execution.
            let (f, c) = block.fsmn.apply_streaming(&p, caches[i + 1].as_ref());
            new_caches.push(Some(c));
            azip!((m in &mut memory, fv in &f) *m += *fv);
        }
        let mut out = memory;
        for d in &self.dnn_layers {
            out = relu_inplace(d.apply(&out));
        }
        let logits = self.out.apply(&out);
        let probs = logits.mapv(sigmoid);
        (probs, new_caches)
    }
}

fn read_arr1<R: Read + Seek>(npz: &mut NpzReader<R>, key: &str) -> Result<Array1<f32>> {
    npz.by_name(&format!("{key}.npy"))
        .with_context(|| format!("missing key {key}"))
}

fn read_arr2<R: Read + Seek>(npz: &mut NpzReader<R>, key: &str) -> Result<Array2<f32>> {
    npz.by_name(&format!("{key}.npy"))
        .with_context(|| format!("missing key {key}"))
}

fn read_depthwise<R: Read + Seek>(npz: &mut NpzReader<R>, key: &str) -> Result<Array2<f32>> {
    let arr: Array3<f32> = npz
        .by_name(&format!("{key}.npy"))
        .with_context(|| format!("missing key {key}"))?;
    let p = arr.shape()[0];
    let k = arr.shape()[2];
    let mut out = Array2::<f32>::zeros((p, k));
    for c in 0..p {
        out.slice_mut(s![c, ..]).assign(&arr.slice(s![c, 0, ..]));
    }
    Ok(out)
}

fn relu_inplace(mut x: Array2<f32>) -> Array2<f32> {
    x.mapv_inplace(|v| if v > 0.0 { v } else { 0.0 });
    x
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn lookahead_uses_future_frames_only() {
        let layer = FsmnLayer::new(
            array![[0.0f32]],
            array![[1.0f32, 1.0f32]],
            1,
            1,
            2,
            1,
        );
        let x = array![[1.0f32], [2.0], [3.0], [4.0]];
        let y = layer.apply(&x);
        assert!((y[[0, 0]] - 6.0).abs() < 1e-6);
        assert!((y[[1, 0]] - 9.0).abs() < 1e-6);
        assert!((y[[2, 0]] - 7.0).abs() < 1e-6);
        assert!((y[[3, 0]] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn linear_apply_matches_ndarray_dot() {
        let weight_t = array![
            [0.1f32, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [1.0, 1.1, 1.2],
            [1.3, 1.4, 1.5],
        ];
        let bias = array![0.01f32, 0.02, 0.03];
        let lin = Linear {
            weight_t,
            bias: Some(bias),
        };
        let x = array![
            [1.0f32, 2.0, 3.0, 4.0, 5.0],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [2.0, 2.0, 2.0, 2.0, 2.0],
        ];
        let y_gemm = lin.apply(&x);
        let mut y_ref = x.dot(&lin.weight_t);
        if let Some(b) = &lin.bias {
            for mut row in y_ref.rows_mut() {
                for i in 0..b.len() {
                    row[i] += b[i];
                }
            }
        }
        let max_diff = y_gemm
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "gemm path diverges from ndarray dot: max_diff = {max_diff}"
        );
    }

    #[test]
    fn streaming_fsmn_matches_offline_on_full_input() {
        // Streaming with cache == entire lookback context should match the
        // non-streaming call exactly when feeding a single chunk that covers
        // the full input (since cache acts as the warm-up history).
        let layer = FsmnLayer::new(
            array![[1.0f32, 0.5, 0.25]],
            array![[0.0f32; 0]],
            3,
            1,
            0,
            1,
        );
        let x = array![[1.0f32], [2.0], [3.0], [4.0], [5.0]];
        let y_offline = layer.apply(&x);
        let cache = Array2::<f32>::zeros((1, 0));
        let (y_stream, _new_cache) = layer.apply_streaming(&x, Some(&cache));
        for t in 0..x.nrows() {
            for c in 0..x.ncols() {
                let a = y_offline[[t, c]];
                let b = y_stream[[t, c]];
                assert!((a - b).abs() < 1e-5, "t={t} c={c} off={a} stream={b}");
            }
        }
    }

    /// Deterministic pseudo-random floats in [-0.5, 0.5).
    fn lcg(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 8) as f32 / 16_777_216.0) - 0.5
    }

    /// Straight transcription of the FSMN definition, one `c` at a time and
    /// with the tap bound checked per tap. This is the semantics
    /// [`FsmnLayer::apply_into`] must reproduce.
    #[allow(clippy::too_many_arguments)]
    fn naive_fsmn(
        lookback: &Array2<f32>,
        lookahead: &Array2<f32>,
        n1: usize,
        s1: usize,
        n2: usize,
        s2: usize,
        x: &[f32],
        t_max: usize,
        p: usize,
        add_to_dst: bool,
        init: &[f32],
    ) -> Vec<f32> {
        let mut out = init.to_vec();
        for t in 0..t_max {
            for c in 0..p {
                let mut lb = 0.0f32;
                for k in 0..n1 {
                    let off = (n1 - 1 - k) * s1;
                    if t >= off {
                        lb += lookback[[c, k]] * x[(t - off) * p + c];
                    }
                }
                let mut la = 0.0f32;
                for k in 0..n2 {
                    let idx = t + (k + 1) * s2;
                    if idx < t_max {
                        la += lookahead[[c, k]] * x[idx * p + c];
                    }
                }
                let f = x[t * p + c] + lb + la;
                if add_to_dst {
                    out[t * p + c] += f;
                } else {
                    out[t * p + c] = f;
                }
            }
        }
        out
    }

    #[test]
    fn fsmn_apply_into_matches_naive_reference() {
        let t_maxes = [0usize, 1, 5, 19, 20, 39, 40, 100, 600];
        // (n1, s1, n2, s2): the model geometry, no lookahead, and a strided
        // variant so the interior-range padding math is exercised.
        let shapes = [
            (20usize, 1usize, 0usize, 1usize),
            (20, 1, 20, 1),
            (5, 2, 3, 2),
        ];
        for &(n1, s1, n2, s2) in &shapes {
            for &p in &[1usize, 16, 128] {
                let mut seed = 0x1234_5678u32 ^ (p as u32) ^ ((n2 as u32) << 8) ^ s1 as u32;
                let mut lb = Array2::<f32>::zeros((p, n1));
                for v in lb.iter_mut() {
                    *v = lcg(&mut seed);
                }
                let mut la = Array2::<f32>::zeros((p, n2));
                for v in la.iter_mut() {
                    *v = lcg(&mut seed);
                }
                let layer = FsmnLayer::new(lb.clone(), la.clone(), n1, s1, n2, s2);
                for &t_max in &t_maxes {
                    let mut x = vec![0.0f32; t_max * p];
                    for v in x.iter_mut() {
                        *v = lcg(&mut seed);
                    }
                    for &add_to_dst in &[false, true] {
                        for &parallel in &[false, true] {
                            let mut init = vec![0.0f32; t_max * p];
                            for v in init.iter_mut() {
                                *v = lcg(&mut seed);
                            }
                            let mut got = init.clone();
                            layer.apply_into(&x, t_max, p, &mut got, add_to_dst, parallel);
                            let want = naive_fsmn(
                                &lb, &la, n1, s1, n2, s2, &x, t_max, p, add_to_dst, &init,
                            );
                            let max_diff = got
                                .iter()
                                .zip(want.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                max_diff < 1e-5,
                                "p={p} n1={n1} s1={s1} n2={n2} s2={s2} t_max={t_max} \
                                 add_to_dst={add_to_dst} parallel={parallel}: \
                                 max_diff={max_diff}"
                            );
                        }
                    }
                }
            }
        }
    }

    const EMBED_META: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/model_meta.json"
    ));
    const EMBED_WEIGHTS: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/weights.npz"
    ));

    /// The pre-tiling composition, written out stage by stage: which layers get
    /// a ReLU is easy to get wrong when it moves into an `apply_into` flag, so
    /// pin the tiled path to this.
    fn reference_forward(model: &DetectModel, feat: &Array2<f32>) -> Array2<f32> {
        let h = relu_inplace(model.fc1.apply(feat));
        let p = relu_inplace(model.fc2.apply(&h));
        let mut memory = model.fsmn1.apply(&p);
        for block in &model.blocks {
            let h = relu_inplace(block.fc1.apply(&memory));
            let p = block.fc2.apply(&h);
            let f = block.fsmn.apply(&p);
            azip!((m in &mut memory, fv in &f) *m += *fv);
        }
        let mut out = memory;
        for d in &model.dnn_layers {
            out = relu_inplace(d.apply(&out));
        }
        model.out.apply(&out).mapv(sigmoid)
    }

    #[test]
    fn forward_parallel_matches_serial() {
        let model =
            DetectModel::from_embedded(EMBED_META, EMBED_WEIGHTS).expect("embedded VAD weights");
        // 1200 frames clears both gates (1024 for tile parallelism, 512 for
        // FSMN parallelism) and is deliberately not a multiple of T_TILE, so
        // the ragged last tile is covered too.
        let t_max = 1200;
        let idim = model.meta.idim;
        let mut seed = 0x9e37_79b9u32;
        let feat = Array2::from_shape_fn((t_max, idim), |_| lcg(&mut seed));

        let reference = reference_forward(&model, &feat);
        let serial = model.forward_with_parallelism(&feat, false);
        let parallel = model.forward_with_parallelism(&feat, true);
        assert_eq!(serial.shape(), reference.shape());
        assert_eq!(serial.shape(), parallel.shape());
        for (label, got) in [("serial", &serial), ("parallel", &parallel)] {
            let max_diff = reference
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "tiled {label} forward diverges from the stage-by-stage reference: \
                 max_diff={max_diff}"
            );
        }
    }
}
