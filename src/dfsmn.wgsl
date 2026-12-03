// GEMM + output kernels for the optional wgpu backend.
//
// Two generic, vendor-neutral entry points:
//   1. gemm_tiled   : C[t, n] = relu?(A[t, k] * B[k, n] + bias?[n])
//   2. out_sigmoid  : logits[t, o] -> sigmoid probabilities
//
// The FSMN convolution lives in its own module (`fsmn.wgsl`) so that no driver
// ever has to add this module's `gemm_tiled` workgroup storage (8,448 B) to the
// FSMN tile (14,336 B): each module stays under `Limits::default()`'s 16 KB.
//
// Every operand is plain f32 storage; the only uniform data is a handful of
// u32 dimensions, so all layers of one chunk are recorded into a single
// ComputePass without per-layer queue writes.

// Per-chunk uniform, written once before the pass: x = t_max (frames).
@group(0) @binding(0) var<uniform> u_batch: vec4<u32>;

// ---- gemm_tiled ---------------------------------------------------------
// u_layer: x = k_dim, y = n_dim, z = flags (bit 0: has bias, bit 1: relu).
@group(0) @binding(1) var<uniform> u_layer: vec4<u32>;
@group(0) @binding(2) var<storage, read> g_a: array<f32>;
@group(0) @binding(3) var<storage, read> g_b: array<f32>;
@group(0) @binding(4) var<storage, read> g_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> g_c: array<f32>;

// ---- out_sigmoid --------------------------------------------------------
// u_out: x = k_dim, y = odim.
@group(0) @binding(11) var<uniform> u_out: vec4<u32>;
@group(0) @binding(12) var<storage, read> o_w: array<f32>;
@group(0) @binding(13) var<storage, read> o_bias: array<f32>;
@group(0) @binding(14) var<storage, read> o_logits: array<f32>;
@group(0) @binding(15) var<storage, read_write> o_probs: array<f32>;

// 64x64 output tile per workgroup, 16-deep k panels, 256 threads
// (16 x 16). Shared storage: 16*68 f32 (4,352 B) + 16*16 vec4 (4,096 B)
// = 8,448 B, well under the 16 KB default limit.
//
// The accumulators are four explicit `vec4` registers, never an indexed
// `array<f32, N>`: Naga lowers dynamic indexing of a function-scope array to
// an indirect access, i.e. a spill to local (VRAM-backed) memory on the
// SPIR-V path, which costs ~100x. With plain `vec4` variables every
// accumulator stays in an SSA register on every vendor.
const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
// A tile is [BK][BM + 4]: the +4 padding keeps the four rows a thread reads
// for one kk in distinct banks (`asub[kk*68 + ly*4 .. +3]`).
const A_STRIDE: u32 = BM + 4u; // 68
const AS_LEN: u32 = BK * A_STRIDE; // 1088
const B_STRIDE: u32 = BN / 4u; // 16 vec4 columns
const BS_LEN: u32 = BK * B_STRIDE; // 256

var<workgroup> asub: array<f32, AS_LEN>;
var<workgroup> bsub: array<vec4<f32>, BS_LEN>;

/// Write the four columns of `v` at `row`/`col`, skipping rows past `t_max`.
fn store4(row: u32, col: u32, v: vec4<f32>, n_dim: u32, t_max: u32) {
    if (row >= t_max) {
        return;
    }
    let o = row * n_dim + col;
    g_c[o] = v.x;
    g_c[o + 1u] = v.y;
    g_c[o + 2u] = v.z;
    g_c[o + 3u] = v.w;
}

/// Single-value store for the non-multiple-of-four column tail.
fn store1(row: u32, col: u32, v: f32, n_dim: u32, t_max: u32) {
    if (row < t_max && col < n_dim) {
        g_c[row * n_dim + col] = v;
    }
}

/// Bias vector for columns `gn0 .. gn0+3`, zero outside the matrix.
fn load_bias(gn0: u32, n_dim: u32) -> vec4<f32> {
    var b = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (gn0 + 3u < n_dim) {
        b = vec4<f32>(g_bias[gn0], g_bias[gn0 + 1u], g_bias[gn0 + 2u], g_bias[gn0 + 3u]);
    } else {
        if (gn0 < n_dim) {
            b.x = g_bias[gn0];
        }
        if (gn0 + 1u < n_dim) {
            b.y = g_bias[gn0 + 1u];
        }
        if (gn0 + 2u < n_dim) {
            b.z = g_bias[gn0 + 2u];
        }
    }
    return b;
}

@compute @workgroup_size(16, 16, 1)
fn gemm_tiled(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t_max = u_batch.x;
    let k_dim = u_layer.x;
    let n_dim = u_layer.y;
    let flags = u_layer.z;
    let has_bias = (flags & 1u) != 0u;
    let relu = (flags & 2u) != 0u;

    // `wid.x` selects the column block (fastest varying) so the four column
    // blocks of one row block run back to back and share the same A rows in
    // L2 instead of streaming A once per column block.
    let row0 = wid.y * BM;
    let col0 = wid.x * BN;
    let lx = lid.x; // 0..15 -> columns lx*4 .. lx*4+3
    let ly = lid.y; // 0..15 -> rows ly*4 .. ly*4+3
    let tid = ly * 16u + lx;

    // Four vec4 accumulators = 4 rows x 4 columns per thread.
    var c0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    // Staging roles, resolved once: this thread stages A column `a_k` for four
    // rows 16 apart, and B row `b_k` for the four columns at `gn_b`.
    let a_k = tid % BK;
    let a_r0 = tid / BK;
    let b_k = tid / B_STRIDE;
    let b_col4 = tid % B_STRIDE;
    let gn_b = col0 + b_col4 * 4u;

    let k_panels = (k_dim + BK - 1u) / BK;
    for (var panel = 0u; panel < k_panels; panel = panel + 1u) {
        let k0 = panel * BK;

        // Stage A as [BK][BM]: 16 lanes per row read one contiguous 64 B span,
        // so a half-warp covers a whole 128 B line.
        let gk_a = k0 + a_k;
        let a_in = gk_a < k_dim;
        for (var q = 0u; q < 4u; q = q + 1u) {
            let r = a_r0 + q * 16u;
            let gr = row0 + r;
            var v = 0.0;
            if (a_in && gr < t_max) {
                v = g_a[gr * k_dim + gk_a];
            }
            asub[a_k * A_STRIDE + r] = v;
        }

        // Stage B as [BK][BN/4] vec4: one 16 B vector per thread, contiguous
        // across the sixteen threads of a row.
        var bv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        let gk_b = k0 + b_k;
        if (gk_b < k_dim) {
            let base = gk_b * n_dim;
            if (gn_b + 3u < n_dim) {
                let b = base + gn_b;
                bv = vec4<f32>(g_b[b], g_b[b + 1u], g_b[b + 2u], g_b[b + 3u]);
            } else if (gn_b < n_dim) {
                let b = base + gn_b;
                var t = vec4<f32>(g_b[b], 0.0, 0.0, 0.0);
                if (gn_b + 1u < n_dim) {
                    t.y = g_b[b + 1u];
                }
                if (gn_b + 2u < n_dim) {
                    t.z = g_b[b + 2u];
                }
                bv = t;
            }
        }
        bsub[b_k * B_STRIDE + b_col4] = bv;

        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            // One shared vec4 for the 4 columns, four broadcast scalars for
            // the 4 rows: the same wrap-around on every lane of a row.
            let b = bsub[kk * B_STRIDE + lx];
            let ai = kk * A_STRIDE + ly * 4u;
            let a0 = asub[ai];
            let a1 = asub[ai + 1u];
            let a2 = asub[ai + 2u];
            let a3 = asub[ai + 3u];
            c0 = fma(vec4<f32>(a0), b, c0);
            c1 = fma(vec4<f32>(a1), b, c1);
            c2 = fma(vec4<f32>(a2), b, c2);
            c3 = fma(vec4<f32>(a3), b, c3);
        }
        workgroupBarrier();
    }

    let gn0 = col0 + lx * 4u;
    let r0 = row0 + ly * 4u;
    var v0 = c0;
    var v1 = c1;
    var v2 = c2;
    var v3 = c3;
    if (has_bias) {
        let bias = load_bias(gn0, n_dim);
        v0 = v0 + bias;
        v1 = v1 + bias;
        v2 = v2 + bias;
        v3 = v3 + bias;
    }
    if (relu) {
        let zero = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        v0 = max(v0, zero);
        v1 = max(v1, zero);
        v2 = max(v2, zero);
        v3 = max(v3, zero);
    }
    if (gn0 + 3u < n_dim) {
        store4(r0, gn0, v0, n_dim, t_max);
        store4(r0 + 1u, gn0, v1, n_dim, t_max);
        store4(r0 + 2u, gn0, v2, n_dim, t_max);
        store4(r0 + 3u, gn0, v3, n_dim, t_max);
    } else {
        // Column tail: `n_dim` not a multiple of four (never the case for the
        // shipped models, kept so the kernel is exact for any shape).
        store1(r0, gn0, v0.x, n_dim, t_max);
        store1(r0, gn0 + 1u, v0.y, n_dim, t_max);
        store1(r0, gn0 + 2u, v0.z, n_dim, t_max);
        store1(r0, gn0 + 3u, v0.w, n_dim, t_max);
        store1(r0 + 1u, gn0, v1.x, n_dim, t_max);
        store1(r0 + 1u, gn0 + 1u, v1.y, n_dim, t_max);
        store1(r0 + 1u, gn0 + 2u, v1.z, n_dim, t_max);
        store1(r0 + 1u, gn0 + 3u, v1.w, n_dim, t_max);
        store1(r0 + 2u, gn0, v2.x, n_dim, t_max);
        store1(r0 + 2u, gn0 + 1u, v2.y, n_dim, t_max);
        store1(r0 + 2u, gn0 + 2u, v2.z, n_dim, t_max);
        store1(r0 + 2u, gn0 + 3u, v2.w, n_dim, t_max);
        store1(r0 + 3u, gn0, v3.x, n_dim, t_max);
        store1(r0 + 3u, gn0 + 1u, v3.y, n_dim, t_max);
        store1(r0 + 3u, gn0 + 2u, v3.z, n_dim, t_max);
        store1(r0 + 3u, gn0 + 3u, v3.w, n_dim, t_max);
    }
}

@compute @workgroup_size(64, 1, 1)
fn out_sigmoid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t_max = u_batch.x;
    let t = gid.x;
    if (t >= t_max) {
        return;
    }
    let k_dim = u_out.x;
    let odim = u_out.y;

    for (var o = 0u; o < odim; o = o + 1u) {
        var acc = o_bias[o];
        for (var k = 0u; k < k_dim; k = k + 1u) {
            acc = fma(o_logits[t * k_dim + k], o_w[k * odim + o], acc);
        }
        // Branchless logistic, exact for both signs of `acc`.
        let ax = abs(acc);
        let e = exp(-ax);
        o_probs[t * odim + o] = select(1.0 / (1.0 + e), e / (1.0 + e), acc < 0.0);
    }
}
