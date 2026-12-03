// Depthwise-FSMN convolution for the optional wgpu backend.
//
// `dst[t, c] = x[t, c] + sum_k lb_w[k, c] * x[t - (n1-1-k)*s1, c]
//                        + sum_k la_w[k, c] * x[t + (k+1)*s2, c]`
// (`dst += ...` when `add_to_dst`), with the exact association
// `(x + lookback) + lookahead` of the CPU reference.
//
// This kernel lives in its own module: its 14,336 B workgroup tile must never
// be added to `gemm_tiled`'s 8,448 B by a driver that sums a module's whole
// workgroup storage, because `Limits::default()` caps it at 16 KB.
//
// One workgroup = 16 output frames x 64 channels, 256 threads
// (`@workgroup_size(64, 4, 1)`: 64 channels x 4 groups of 4 frames). Every
// global read for the window goes through a shared tile exactly once, instead
// of the ~40 redundant global reads per output the untiled kernel needed.

// Per-chunk uniform, written once before the pass: x = t_max (frames).
@group(0) @binding(0) var<uniform> u_batch: vec4<u32>;

// u_fsmn: (p_dim, n1, s1, n2) and (s2, add_to_dst, 0, 0).
struct FsmnParams {
    a: vec4<u32>,
    b: vec4<u32>,
};
@group(0) @binding(1) var<uniform> u_fsmn: FsmnParams;
@group(0) @binding(2) var<storage, read> g_wlb: array<f32>;
@group(0) @binding(3) var<storage, read> g_wla: array<f32>;
@group(0) @binding(4) var<storage, read> g_x: array<f32>;
@group(0) @binding(5) var<storage, read_write> g_dst: array<f32>;

const TILE_T: u32 = 16u; // output frames per workgroup
const TILE_C: u32 = 64u; // channels per workgroup
const ROWS: u32 = 4u; // frames per thread
const THREADS: u32 = TILE_C * ROWS; // 256
// Widest window the 16 KB workgroup budget can hold: 56 * 64 * 4 B = 14,336 B.
// The shipped models need 16 + 19 + 20 = 55 (VAD/AED) or 16 + 19 = 35 frames
// (Stream-VAD); anything wider falls back to direct global reads.
const MAX_WIN: u32 = 56u;

var<workgroup> x_tile: array<f32, MAX_WIN * TILE_C>;

/// `dst = (x + lb) + la` (or `+=`), skipping frames past the chunk edge.
fn store_frame(xv: f32, lb: f32, la: f32, t: u32, c: u32, p: u32, t_max: u32, add: u32) {
    if (t < t_max) {
        let v = (xv + lb) + la;
        if (add != 0u) {
            g_dst[t * p + c] = g_dst[t * p + c] + v;
        } else {
            g_dst[t * p + c] = v;
        }
    }
}

@compute @workgroup_size(64, 4, 1)
fn fsmn_conv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t_max = u_batch.x;
    let p = u_fsmn.a.x;
    let n1 = u_fsmn.a.y;
    let s1 = u_fsmn.a.z;
    let n2 = u_fsmn.a.w;
    let s2 = u_fsmn.b.x;
    let add_to_dst = u_fsmn.b.y;

    let c = wid.x * TILE_C + lid.x;
    let group_t0 = wid.y * TILE_T;
    let t0 = group_t0 + lid.y * ROWS;

    let lb_pad = select(0u, (n1 - 1u) * s1, n1 > 0u);
    let la_pad = n2 * s2;
    let win = TILE_T + lb_pad + la_pad;

    if (win > MAX_WIN) {
        if (c >= p || t0 >= t_max) {
            return;
        }
        // Arbitrary strides/taps wider than the tile: same arithmetic, direct
        // global reads (this is what the untiled kernel always did).
        for (var j = 0u; j < ROWS; j = j + 1u) {
            let t = t0 + j;
            if (t >= t_max) {
                continue;
            }
            var lb = 0.0;
            for (var k = 0u; k < n1; k = k + 1u) {
                // Tap k reads frame t - (n1-1-k)*s1; skip taps before the
                // chunk edge.
                let off = (n1 - 1u - k) * s1;
                if (t >= off) {
                    lb = fma(g_wlb[k * p + c], g_x[(t - off) * p + c], lb);
                }
            }
            var la = 0.0;
            for (var k = 0u; k < n2; k = k + 1u) {
                // Tap k reads frame t + (k+1)*s2; skip taps past the edge.
                let idx = t + (k + 1u) * s2;
                if (idx < t_max) {
                    la = fma(g_wla[k * p + c], g_x[idx * p + c], la);
                }
            }
            store_frame(g_x[t * p + c], lb, la, t, c, p, t_max, add_to_dst);
        }
        return;
    }

    // ---- shared-memory path -------------------------------------------
    // Every thread in the workgroup must participate in staging and reach
    // `workgroupBarrier()` (including tail rows where `t0 >= t_max` or
    // `c >= p`), otherwise Vulkan deadlocks or leaves `x_tile` unpopulated.
    let tid = lid.y * TILE_C + lid.x;
    let first = i32(group_t0) - i32(lb_pad);
    let c_base = wid.x * TILE_C;
    for (var idx = tid; idx < win * TILE_C; idx = idx + THREADS) {
        let r = idx / TILE_C;
        let cc = idx % TILE_C;
        let gf = first + i32(r);
        let gc = c_base + cc;
        var v = 0.0;
        if (gf >= 0 && u32(gf) < t_max && gc < p) {
            v = g_x[u32(gf) * p + gc];
        }
        x_tile[idx] = v;
    }
    workgroupBarrier();

    if (c >= p || t0 >= t_max) {
        return;
    }

    // Row of the tile that holds output frame `t0 + j` (= `t0 + j - first`).
    let row0 = lb_pad + lid.y * ROWS;
    let cc = lid.x;

    var lb0 = 0.0;
    var lb1 = 0.0;
    var lb2 = 0.0;
    var lb3 = 0.0;
    for (var k = 0u; k < n1; k = k + 1u) {
        let off = (n1 - 1u - k) * s1;
        let w = g_wlb[k * p + c];
        let tr = row0 - off;
        lb0 = fma(w, x_tile[tr * TILE_C + cc], lb0);
        lb1 = fma(w, x_tile[(tr + 1u) * TILE_C + cc], lb1);
        lb2 = fma(w, x_tile[(tr + 2u) * TILE_C + cc], lb2);
        lb3 = fma(w, x_tile[(tr + 3u) * TILE_C + cc], lb3);
    }
    var la0 = 0.0;
    var la1 = 0.0;
    var la2 = 0.0;
    var la3 = 0.0;
    for (var k = 0u; k < n2; k = k + 1u) {
        let w = g_wla[k * p + c];
        let tr = row0 + (k + 1u) * s2;
        la0 = fma(w, x_tile[tr * TILE_C + cc], la0);
        la1 = fma(w, x_tile[(tr + 1u) * TILE_C + cc], la1);
        la2 = fma(w, x_tile[(tr + 2u) * TILE_C + cc], la2);
        la3 = fma(w, x_tile[(tr + 3u) * TILE_C + cc], la3);
    }

    // Tile rows `row0 .. row0+3` are the output frames themselves, so this
    // also supplies the `x` term of `(x + lookback) + lookahead`.
    store_frame(x_tile[row0 * TILE_C + cc], lb0, la0, t0, c, p, t_max, add_to_dst);
    store_frame(
        x_tile[(row0 + 1u) * TILE_C + cc], lb1, la1, t0 + 1u, c, p, t_max, add_to_dst,
    );
    store_frame(
        x_tile[(row0 + 2u) * TILE_C + cc], lb2, la2, t0 + 2u, c, p, t_max, add_to_dst,
    );
    store_frame(
        x_tile[(row0 + 3u) * TILE_C + cc], lb3, la3, t0 + 3u, c, p, t_max, add_to_dst,
    );
}
