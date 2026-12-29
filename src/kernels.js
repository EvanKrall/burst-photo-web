// WGSL compute kernels — hand-ported from Burst Photo's Metal sources
// (burstphoto/{align/align.metal, merge/spatial.metal, texture/texture.metal,
// merge/frequency.metal}; GPL-3.0, https://github.com/martin-marek/hdr-plus-swift)
// and from LK-Reloaded Super-Resolution's Vulkan GLSL shaders
// (src/main/cpp/shaders/*.comp; Apache-2.0, © 2026 The RawLens Authors,
// https://github.com/matthew777777/LK-Reloaded-Super-Resolution). The lk_*
// kernels are that project's work ported to WGSL; changes: storage-buffer
// accumulator layout, solve-tile scheduling and Bayer CFA handling adapted to
// this codebase, strip-tiled output accumulation, and the coarse-seed path
// (grid→affine/field seeding). See THIRD-PARTY-NOTICES.md.
//
// Design notes:
//  - Image planes are storage buffers of array<f32> (row-major, index = y*width + x)
//    instead of textures. The Metal code accesses textures exclusively via explicit
//    .read()/.write() (no sampling hardware), so buffers map 1:1 and avoid WebGPU
//    storage-texture format restrictions and maxTextureDimension limits.
//  - Raw sensor data arrives as a packed array<u32> holding two 16-bit pixels per u32.
//  - Alignment grids are array<vec2<i32>> (Metal used rg16sint textures).
//  - Uniform params are scalar-only structs, packed 1:1 by the JS side.
//  - Where the Metal code relies on out-of-bounds texture reads returning 0, we clamp
//    coordinates instead (only affects border pixels of the warp/upsample stages).
//
// Each kernel below cites the Metal kernel it was ported from.

export const WGSL = /* wgsl */ `

// ---------------------------------------------------------------- constants
const FLOAT16_MIN_VAL: f32 = -65504.0;   // misc/constants.h
const UINT16_MAX_VAL: f32 = 65535.0;

// ---------------------------------------------------------------- utilities
fn clampi(v: i32, lo: i32, hi: i32) -> i32 { return max(lo, min(hi, v)); }
fn clampu(v: i32, n: u32) -> u32 { return u32(clampi(v, 0, i32(n) - 1)); }

// Load a 16-bit sample from the packed raw buffer (2 pixels per u32).
fn load_raw(raw: ptr<storage, array<u32>, read>, idx: u32) -> u32 {
    return ((*raw)[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xffffu;
}

// ============================================================ prepare_bayer
// Port of texture.metal:prepare_texture_bayer for uniform exposure (exposure_diff = 0):
// the Metal expression (v - black)*2^(exposure_diff/100) + black simplifies to v, so
// preparation is black-level-neutral (black is subtracted once at convert_to_u16).
// Hot-pixel correction and exposure bracketing are omitted in the PoC.
// Params: in_w, in_h, pad_left, pad_top
struct PrepareParams { in_w: i32, in_h: i32, pad_left: i32, pad_top: i32, };
@group(0) @binding(0) var<storage, read>       raw_in:    array<u32>;
@group(0) @binding(1) var<storage, read_write> plane_out: array<f32>;
@group(0) @binding(2) var<uniform>             prepare_p: PrepareParams;

@compute @workgroup_size(8, 8)
fn prepare_bayer(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= prepare_p.in_w || y >= prepare_p.in_h) { return; }  // exact-dispatch guard
    let idx = y * prepare_p.in_w + x;
    let pixel_value = f32(load_raw(&raw_in, u32(idx)));

    let w_out = prepare_p.in_w + 2 * prepare_p.pad_left;   // padded width
    let o = (y + prepare_p.pad_top) * w_out + (x + prepare_p.pad_left);
    plane_out[o] = max(pixel_value, 0.0);
}

// Block-window convention (spatial pipeline kernels below): params carry
// blk_x0/blk_y0/blk_x1/blk_y1 in the kernel's own texel/output coords; the
// host dispatches only the covering workgroups and the kernel offsets its
// global id by (blk_x0, blk_y0). Buffers stay full-size, so reads outside
// the window hit the same values as a full dispatch — results inside the
// window are bit-identical to a full-frame run. Full-frame callers pass
// blk = (0, 0, plane_w, plane_h).

// ==================================================================== blur
// Port of texture.metal:blur_mosaic_texture (separable binomial filter, verbatim).
// Params: w (plane width), h (plane height), size (dim along blur direction), kernel_size, mosaic, direction
struct BlurParams { w: i32, h: i32, size: i32, kernel_size: i32, mosaic: i32, direction: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       blur_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> blur_out: array<f32>;
@group(0) @binding(2) var<uniform>             blur_p:   BlurParams;

@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gx0 = i32(gid3.x) + blur_p.blk_x0;
    let gy0 = i32(gid3.y) + blur_p.blk_y0;
    if (gx0 >= blur_p.blk_x1 || gy0 >= blur_p.blk_y1) { return; }  // block-window guard
    // binomial kernel weights (truncated so removed weights contribute < 0.25%)
    var bw = array<f32, 9>(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var kernel_size_trunc = blur_p.kernel_size;
    let ks = blur_p.kernel_size;
    if      (ks == 1)  { bw = array<f32, 9>(2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
    else if (ks == 2)  { bw = array<f32, 9>(6.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
    else if (ks == 3)  { bw = array<f32, 9>(20.0, 15.0, 6.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
    else if (ks == 4)  { bw = array<f32, 9>(70.0, 56.0, 28.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0); }
    else if (ks == 5)  { bw = array<f32, 9>(252.0, 210.0, 120.0, 45.0, 10.0, 0.0, 0.0, 0.0, 0.0); kernel_size_trunc = 4; }
    else if (ks == 6)  { bw = array<f32, 9>(924.0, 792.0, 495.0, 220.0, 66.0, 12.0, 0.0, 0.0, 0.0); kernel_size_trunc = 5; }
    else if (ks == 7)  { bw = array<f32, 9>(3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 0.0, 0.0, 0.0); kernel_size_trunc = 5; }
    else if (ks == 8)  { bw = array<f32, 9>(12870.0, 11440.0, 8008.0, 4368.0, 1820.0, 560.0, 120.0, 0.0, 0.0); kernel_size_trunc = 6; }
    else if (ks == 16) { bw = array<f32, 9>(601080390.0, 565722720.0, 471435600.0, 347373600.0, 225792840.0, 129024480.0, 64512240.0, 28048800.0, 10518300.0); kernel_size_trunc = 8; }

    var total_intensity = 0.0;
    var total_weight = 0.0;

    let gx = gx0;
    let gy = gy0;
    // direction == 0: blur along x, direction == 1: blur along y
    let i0 = select(gx, gy, blur_p.direction == 1);
    let step = blur_p.mosaic;   // taps are spaced one mosaic cell apart

    for (var di = -kernel_size_trunc; di <= kernel_size_trunc; di++) {
        let i = i0 + step * di;
        if (i >= 0 && i < blur_p.size) {
            var weight = bw[abs(di)];
            var sx = gx;
            var sy = gy;
            if (blur_p.direction == 0) { sx = i; } else { sy = i; }
            total_intensity += weight * blur_in[sy * blur_p.w + sx];
            total_weight += weight;
        }
    }
    blur_out[gy * blur_p.w + gx] = total_intensity / total_weight;
}

// ================================================================ avg_pool
// Port of align.metal:avg_pool (verbatim; normalization variant not needed for
// the spatial pipeline with uniform exposure).
// Params: in_w, out_w, out_h, scale, black_level
struct PoolParams { in_w: i32, out_w: i32, out_h: i32, scale: i32, black_level: f32, };
@group(0) @binding(0) var<storage, read>       pool_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> pool_out: array<f32>;
@group(0) @binding(2) var<uniform>             pool_p:   PoolParams;

@compute @workgroup_size(8, 8)
fn avg_pool(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= pool_p.out_w || i32(gid3.y) >= pool_p.out_h) { return; }  // exact-dispatch guard
    var out_pixel = 0.0;
    let x0 = i32(gid3.x) * pool_p.scale;
    let y0 = i32(gid3.y) * pool_p.scale;
    for (var dx = 0; dx < pool_p.scale; dx++) {
        for (var dy = 0; dy < pool_p.scale; dy++) {
            out_pixel += pool_in[(y0 + dy) * pool_p.in_w + (x0 + dx)] - pool_p.black_level;
        }
    }
    pool_out[i32(gid3.y) * pool_p.out_w + i32(gid3.x)] = out_pixel / f32(pool_p.scale * pool_p.scale);
}

// ======================================================= upsample_nearest_i32
// Port of texture.metal:upsample_nearest_int for the alignment grid (i32 vec2).
// Params: in_w, in_h, out_w, out_h, scale_x, scale_y
struct UpsNNParams { in_w: i32, in_h: i32, out_w: i32, out_h: i32, scale_x: f32, scale_y: f32, };
@group(0) @binding(0) var<storage, read>       upsnn_in:  array<vec2<i32>>;
@group(0) @binding(1) var<storage, read_write> upsnn_out: array<vec2<i32>>;
@group(0) @binding(2) var<uniform>             upsnn_p:   UpsNNParams;

@compute @workgroup_size(8, 8)
fn upsample_nearest_i32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= upsnn_p.out_w || y >= upsnn_p.out_h) { return; }  // exact-dispatch guard
    let sx = clampi(i32(round(f32(x) / upsnn_p.scale_x)), 0, upsnn_p.in_w - 1);
    let sy = clampi(i32(round(f32(y) / upsnn_p.scale_y)), 0, upsnn_p.in_h - 1);
    upsnn_out[y * upsnn_p.out_w + x] = upsnn_in[sy * upsnn_p.in_w + sx];
}

// ============================================ correct_upsampling_error
// Port of align.metal:correct_upsampling_error (verbatim, minus the bracketed-exposure
// gain branch — uniform-exposure bursts only in this port).
//
// Nearest-neighbor upsampling copies one coarse alignment vector onto every tile of its
// 2× fine-grid block. At transitions between moving objects and background, the upsampled
// vector is often wrong for boundary tiles — and typically by more than the ±2 search
// radius of compute_tile_differences, so the search can never recover. This pass lets
// each tile re-test, besides its own upsampled vector, the vectors of the neighboring
// tiles in ±x and ±y (each tile checks the neighbor TOWARD its coarse parent's center:
// even columns/rows look left/up, odd look right/down) and keeps the cheapest. See the
// "Hierarchical alignment" section of https://graphics.stanford.edu/papers/hdrp/hasinoff-hdrplus-sigasia16.pdf
// and "Multi-scale Pyramid Alignment" in https://www.ipol.im/pub/art/2021/336/.
//
// Tile cost is identical to compute_tile_differences (L1, or SSD when weight_ssd = 1;
// out-of-frame pixels compare against 2·FLOAT16_MIN_VAL). Ties resolve exactly like the
// Metal original: candidate 0 wins only if strictly cheaper than both others, candidate 1
// wins ties against 0, candidate 2 wins all remaining ties.
// Params: level_w, level_h, n_tiles_x, n_tiles_y, tile_size, downscale, weight_ssd
struct CueParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, downscale: i32, weight_ssd: i32, use_ncc: i32,
};
@group(0) @binding(0) var<storage, read>       cue_ref:    array<f32>;
@group(0) @binding(1) var<storage, read>       cue_comp:   array<f32>;
@group(0) @binding(2) var<storage, read>       cue_prev:   array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> cue_out:    array<vec2<i32>>;
@group(0) @binding(4) var<uniform>             cue_p:      CueParams;

@compute @workgroup_size(8, 8, 1)
fn correct_upsampling_error(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= cue_p.n_tiles_x || i32(gid3.y) >= cue_p.n_tiles_y) { return; }  // exact-dispatch guard
    let x0 = i32(gid3.x) * cue_p.tile_size / 2;
    let y0 = i32(gid3.y) * cue_p.tile_size / 2;

    // the three candidate grid positions: own tile, ±x neighbor, ±y neighbor (toward
    // the coarse parent's center), clamped at the grid borders
    let sx = select(1, -1, gid3.x % 2u == 0u);
    let sy = select(1, -1, gid3.y % 2u == 0u);
    let tx = clampi(i32(gid3.x) + sx, 0, cue_p.n_tiles_x - 1);
    let ty = clampi(i32(gid3.y) + sy, 0, cue_p.n_tiles_y - 1);

    // candidate alignments, converted to level pixels by the previous layer's downscale
    let p0 = cue_prev[i32(gid3.y) * cue_p.n_tiles_x + i32(gid3.x)];
    let p1 = cue_prev[i32(gid3.y) * cue_p.n_tiles_x + tx];
    let p2 = cue_prev[ty * cue_p.n_tiles_x + i32(gid3.x)];
    let dx0 = cue_p.downscale * vec3<i32>(p0.x, p1.x, p2.x);
    let dy0 = cue_p.downscale * vec3<i32>(p0.y, p1.y, p2.y);

    var diff = vec3<f32>(0.0, 0.0, 0.0);
    // NCC sums per candidate (use_ncc; see compute_tile_differences)
    var sr = vec3<f32>(0.0); var sc = vec3<f32>(0.0);
    var srr = vec3<f32>(0.0); var scc = vec3<f32>(0.0); var src = vec3<f32>(0.0);
    var n_in = vec3<f32>(0.0);
    for (var dx1 = 0; dx1 < cue_p.tile_size; dx1++) {
        for (var dy1 = 0; dy1 < cue_p.tile_size; dy1++) {
            let ref_tile_x = x0 + dx1;
            let ref_tile_y = y0 + dy1;
            let ref_v = cue_ref[ref_tile_y * cue_p.level_w + ref_tile_x];
            for (var c = 0; c < 3; c++) {
                let comp_tile_x = ref_tile_x + dx0[c];
                let comp_tile_y = ref_tile_y + dy0[c];
                let in_frame = comp_tile_x >= 0 && comp_tile_y >= 0 &&
                    comp_tile_x < cue_p.level_w && comp_tile_y < cue_p.level_h;
                if (cue_p.use_ncc != 0) {
                    if (in_frame) {
                        let cv = cue_comp[comp_tile_y * cue_p.level_w + comp_tile_x];
                        sr[c] += ref_v; sc[c] += cv; srr[c] += ref_v * ref_v;
                        scc[c] += cv * cv; src[c] += ref_v * cv; n_in[c] += 1.0;
                    }
                    continue;
                }
                var diff_abs: f32;
                if (!in_frame) {
                    // out of frame: same large penalty as compute_tile_differences
                    diff_abs = abs(ref_v - 2.0 * FLOAT16_MIN_VAL);
                } else {
                    diff_abs = abs(ref_v - cue_comp[comp_tile_y * cue_p.level_w + comp_tile_x]);
                }
                diff[c] += (1.0 - f32(cue_p.weight_ssd)) * diff_abs
                          + f32(cue_p.weight_ssd) * diff_abs * diff_abs;
            }
        }
    }
    if (cue_p.use_ncc != 0) {
        let n = f32(cue_p.tile_size * cue_p.tile_size);
        for (var c = 0; c < 3; c++) {
            if (n_in[c] > 0.0) {
                let crr = max(srr[c] - sr[c] * sr[c] / n_in[c], 0.0);
                let ccc = max(scc[c] - sc[c] * sc[c] / n_in[c], 0.0);
                let crc = src[c] - sr[c] * sc[c] / n_in[c];
                diff[c] = max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0)
                        + (n - n_in[c]) / n * crr;
            } else {
                diff[c] = 1e30;
            }
        }
    }

    // store the corrected (best) alignment — Metal tie-breaking kept verbatim
    let tile = i32(gid3.y) * cue_p.n_tiles_x + i32(gid3.x);
    if (diff[0] < diff[1] && diff[0] < diff[2]) {
        cue_out[tile] = p0;
    } else if (diff[1] < diff[2]) {
        cue_out[tile] = p1;
    } else {
        cue_out[tile] = p2;
    }
}

// ============================================ correct_upsampling_error_prior
// Edge-prior variant of correct_upsampling_error: identical data costs and
// tie-breaking, plus a one-pass prior penalty for BORROWING a neighbor's
// parent vector across a strong semantic/depth edge: candidate 1/2 (the
// ±x/±y neighbors' vectors) pay scale·(1−w)·ρ(|f_cand − f_own|) where w is
// the same-side weight between this tile and the source tile, ρ the usual
// saturating exp term (flows in level px), and scale = pair_k × (cheapest
// candidate cost). Borrowing within one object (w≈1) is free; borrowing
// across a boundary (w≈0) must be justified by the data term. With
// pair_k = 0 it degenerates to the plain kernel bit-exactly.
// Params: level_w, level_h, n_tiles_x, n_tiles_y, tile_size, downscale,
//         weight_ssd, pair_k, sigma2 (= 2σ²)
struct CuePrParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, downscale: i32, weight_ssd: i32,
    pair_k: f32, sigma2: f32,
};
@group(0) @binding(0) var<storage, read>       cuepr_ref:    array<f32>;
@group(0) @binding(1) var<storage, read>       cuepr_comp:   array<f32>;
@group(0) @binding(2) var<storage, read>       cuepr_prev:   array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> cuepr_out:    array<vec2<i32>>;
@group(0) @binding(4) var<storage, read>       cuepr_hw:     array<f32>;
@group(0) @binding(5) var<storage, read>       cuepr_vw:     array<f32>;
@group(0) @binding(6) var<uniform>             cuepr_p:      CuePrParams;

fn cuepr_rho(ddx: f32, ddy: f32) -> f32 {
    return 1.0 - exp(-(ddx * ddx + ddy * ddy) / cuepr_p.sigma2);
}

@compute @workgroup_size(8, 8, 1)
fn correct_upsampling_error_prior(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= cuepr_p.n_tiles_x || i32(gid3.y) >= cuepr_p.n_tiles_y) { return; }
    let gx = i32(gid3.x);
    let gy = i32(gid3.y);
    let x0 = gx * cuepr_p.tile_size / 2;
    let y0 = gy * cuepr_p.tile_size / 2;

    let sx = select(1, -1, gid3.x % 2u == 0u);
    let sy = select(1, -1, gid3.y % 2u == 0u);
    let tx = clampi(gx + sx, 0, cuepr_p.n_tiles_x - 1);
    let ty = clampi(gy + sy, 0, cuepr_p.n_tiles_y - 1);

    let tile = gy * cuepr_p.n_tiles_x + gx;
    let p0 = cuepr_prev[tile];
    let p1 = cuepr_prev[gy * cuepr_p.n_tiles_x + tx];
    let p2 = cuepr_prev[ty * cuepr_p.n_tiles_x + gx];
    let dx0 = cuepr_p.downscale * vec3<i32>(p0.x, p1.x, p2.x);
    let dy0 = cuepr_p.downscale * vec3<i32>(p0.y, p1.y, p2.y);

    var diff = vec3<f32>(0.0, 0.0, 0.0);
    for (var dx1 = 0; dx1 < cuepr_p.tile_size; dx1++) {
        for (var dy1 = 0; dy1 < cuepr_p.tile_size; dy1++) {
            let ref_tile_x = x0 + dx1;
            let ref_tile_y = y0 + dy1;
            let ref_v = cuepr_ref[ref_tile_y * cuepr_p.level_w + ref_tile_x];
            for (var c = 0; c < 3; c++) {
                let comp_tile_x = ref_tile_x + dx0[c];
                let comp_tile_y = ref_tile_y + dy0[c];
                var diff_abs: f32;
                if (comp_tile_x < 0 || comp_tile_y < 0 ||
                    comp_tile_x >= cuepr_p.level_w || comp_tile_y >= cuepr_p.level_h) {
                    diff_abs = abs(ref_v - 2.0 * FLOAT16_MIN_VAL);
                } else {
                    diff_abs = abs(ref_v - cuepr_comp[comp_tile_y * cuepr_p.level_w + comp_tile_x]);
                }
                diff[c] += (1.0 - f32(cuepr_p.weight_ssd)) * diff_abs
                          + f32(cuepr_p.weight_ssd) * diff_abs * diff_abs;
            }
        }
    }

    // prior: borrowing a neighbor vector across a strong edge costs extra
    let dmin = min(diff[0], min(diff[1], diff[2]));
    let scale = cuepr_p.pair_k * max(dmin, 0.0);
    if (scale > 0.0) {
        if (tx != gx) {
            var wx = 1.0;
            if (tx > gx) { wx = cuepr_hw[gy * (cuepr_p.n_tiles_x - 1) + gx]; }
            else { wx = cuepr_hw[gy * (cuepr_p.n_tiles_x - 1) + (gx - 1)]; }
            diff[1] += scale * (1.0 - wx) * cuepr_rho(f32(dx0[1] - dx0[0]), f32(dy0[1] - dy0[0]));
        }
        if (ty != gy) {
            var wy = 1.0;
            if (ty > gy) { wy = cuepr_vw[gy * cuepr_p.n_tiles_x + gx]; }
            else { wy = cuepr_vw[(gy - 1) * cuepr_p.n_tiles_x + gx]; }
            diff[2] += scale * (1.0 - wy) * cuepr_rho(f32(dx0[2] - dx0[0]), f32(dy0[2] - dy0[0]));
        }
    }

    if (diff[0] < diff[1] && diff[0] < diff[2]) {
        cuepr_out[tile] = p0;
    } else if (diff[1] < diff[2]) {
        cuepr_out[tile] = p1;
    } else {
        cuepr_out[tile] = p2;
    }
}

// ============================================ correct_upsampling_error_emb
// SlimSAM-embedding variant of correct_upsampling_error: identical candidate
// geometry and tie-breaking, but the data cost is the mean cosine distance
// (1 - dot of the unit-normalized embedding vectors, in [0, 2]) over the
// tile window instead of an intensity difference. The two embedding planes
// are token-major f32 (pixel * channels + channel), already resampled to this
// pyramid level's dims by the host. Out-of-frame comp taps take the maximum
// distance 2 (the cosine analogue of the intensity kernels' OOB penalty).
// Params: level_w, level_h, n_tiles_x, n_tiles_y, tile_size, downscale, channels
struct CueEmbParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, downscale: i32, channels: i32,
};
@group(0) @binding(0) var<storage, read>       cuee_ref:   array<f32>;
@group(0) @binding(1) var<storage, read>       cuee_comp:  array<f32>;
@group(0) @binding(2) var<storage, read>       cuee_prev:  array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> cuee_out:   array<vec2<i32>>;
@group(0) @binding(4) var<uniform>             cuee_p:     CueEmbParams;

fn cuee_cos_dist(ref_x: i32, ref_y: i32, comp_x: i32, comp_y: i32) -> f32 {
    if (comp_x < 0 || comp_y < 0 || comp_x >= cuee_p.level_w || comp_y >= cuee_p.level_h) {
        return 2.0;
    }
    let rb = u32(ref_y * cuee_p.level_w + ref_x) * u32(cuee_p.channels);
    let cb = u32(comp_y * cuee_p.level_w + comp_x) * u32(cuee_p.channels);
    var dot = 0.0;
    for (var ch: i32 = 0; ch < cuee_p.channels; ch++) {
        dot += cuee_ref[rb + u32(ch)] * cuee_comp[cb + u32(ch)];
    }
    return clamp(1.0 - dot, 0.0, 2.0);
}

@compute @workgroup_size(8, 8, 1)
fn correct_upsampling_error_emb(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= cuee_p.n_tiles_x || i32(gid3.y) >= cuee_p.n_tiles_y) { return; }
    let x0 = i32(gid3.x) * cuee_p.tile_size / 2;
    let y0 = i32(gid3.y) * cuee_p.tile_size / 2;

    let sx = select(1, -1, gid3.x % 2u == 0u);
    let sy = select(1, -1, gid3.y % 2u == 0u);
    let tx = clampi(i32(gid3.x) + sx, 0, cuee_p.n_tiles_x - 1);
    let ty = clampi(i32(gid3.y) + sy, 0, cuee_p.n_tiles_y - 1);

    let p0 = cuee_prev[i32(gid3.y) * cuee_p.n_tiles_x + i32(gid3.x)];
    let p1 = cuee_prev[i32(gid3.y) * cuee_p.n_tiles_x + tx];
    let p2 = cuee_prev[ty * cuee_p.n_tiles_x + i32(gid3.x)];
    let dx0 = cuee_p.downscale * vec3<i32>(p0.x, p1.x, p2.x);
    let dy0 = cuee_p.downscale * vec3<i32>(p0.y, p1.y, p2.y);

    var diff = vec3<f32>(0.0, 0.0, 0.0);
    for (var dy1: i32 = 0; dy1 < cuee_p.tile_size; dy1++) {
        for (var dx1: i32 = 0; dx1 < cuee_p.tile_size; dx1++) {
            let ref_x = x0 + dx1;
            let ref_y = y0 + dy1;
            for (var c = 0; c < 3; c++) {
                diff[c] += cuee_cos_dist(ref_x, ref_y, ref_x + dx0[c], ref_y + dy0[c]);
            }
        }
    }
    diff = diff / f32(cuee_p.tile_size * cuee_p.tile_size);

    let tile = i32(gid3.y) * cuee_p.n_tiles_x + i32(gid3.x);
    if (diff[0] < diff[1] && diff[0] < diff[2]) {
        cuee_out[tile] = p0;
    } else if (diff[1] < diff[2]) {
        cuee_out[tile] = p1;
    } else {
        cuee_out[tile] = p2;
    }
}

// ================================================ compute_tile_differences
// Port of align.metal:compute_tile_differences (generic search-distance
// variant; the N=25 optimized kernel is an optimization we skip in the PoC).
// tile_diff is a flat array: index = (tile_y * n_tiles_x + tile_x) * n_pos_2d + pos
// Params: level_w, level_h, n_tiles_x, tile_size, search_dist, downscale, weight_ssd
struct CtdParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, search_dist: i32, downscale: i32, weight_ssd: i32,
    use_ncc: i32,
};
@group(0) @binding(0) var<storage, read>       ctd_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       ctd_comp: array<f32>;
@group(0) @binding(2) var<storage, read>       ctd_prev: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> ctd_diff: array<f32>;
@group(0) @binding(4) var<uniform>             ctd_p:    CtdParams;

@compute @workgroup_size(8, 8, 1)
fn compute_tile_differences(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= ctd_p.n_tiles_x || i32(gid3.y) >= ctd_p.n_tiles_y || i32(gid3.z) >= (2 * ctd_p.search_dist + 1) * (2 * ctd_p.search_dist + 1)) { return; }  // exact-dispatch guard
    let n_pos_1d = 2 * ctd_p.search_dist + 1;

    // tile position if previous alignment were 0
    let x0 = i32(gid3.x) * ctd_p.tile_size / 2;
    let y0 = i32(gid3.y) * ctd_p.tile_size / 2;

    // candidate displacement for this invocation
    var dx0 = i32(gid3.z) % n_pos_1d - ctd_p.search_dist;
    var dy0 = i32(gid3.z) / n_pos_1d - ctd_p.search_dist;

    // factor in previous (upsampled) alignment
    let prev = ctd_prev[i32(gid3.y) * ctd_p.n_tiles_x + i32(gid3.x)];
    dx0 += ctd_p.downscale * prev.x;
    dy0 += ctd_p.downscale * prev.y;

    var diff = 0.0;
    // NCC (use_ncc): zero-mean normalized cross-correlation scoring — the
    // residual sum of squares after the optimal per-tile gain+bias fit,
    // Srr - Src^2/(Scc + 0.02*Srr). Invariant to per-tile exposure gain/
    // offset, so a brighter bokeh ball cannot reduce the score by being
    // compressed to a spot/line the way SSD/L1 allow. The 0.02*Srr term
    // regularizes the gain (flat comp tiles score ~Srr, the max) and
    // keeps the cost scale-free. Out-of-frame pixels are excluded from
    // the sums and charged their share of Srr instead of the sentinel.
    var sr = 0.0; var sc = 0.0; var srr = 0.0; var scc = 0.0; var src = 0.0;
    var n_in = 0.0;
    for (var dx1 = 0; dx1 < ctd_p.tile_size; dx1++) {
        for (var dy1 = 0; dy1 < ctd_p.tile_size; dy1++) {
            let ref_tile_x = x0 + dx1;
            let ref_tile_y = y0 + dy1;
            let comp_tile_x = ref_tile_x + dx0;
            let comp_tile_y = ref_tile_y + dy0;
            let rv = ctd_ref[ref_tile_y * ctd_p.level_w + ref_tile_x];

            if (ctd_p.use_ncc != 0) {
                if (comp_tile_x >= 0 && comp_tile_y >= 0 &&
                    comp_tile_x < ctd_p.level_w && comp_tile_y < ctd_p.level_h) {
                    let cv = ctd_comp[comp_tile_y * ctd_p.level_w + comp_tile_x];
                    sr += rv; sc += cv; srr += rv * rv; scc += cv * cv; src += rv * cv;
                    n_in += 1.0;
                }
                continue;
            }
            var diff_abs: f32;
            if (comp_tile_x < 0 || comp_tile_y < 0 ||
                comp_tile_x >= ctd_p.level_w || comp_tile_y >= ctd_p.level_h) {
                // out of frame: compare against a large negative value (Metal: 2*FLOAT16_MIN_VAL)
                diff_abs = abs(rv - 2.0 * FLOAT16_MIN_VAL);
            } else {
                diff_abs = abs(rv - ctd_comp[comp_tile_y * ctd_p.level_w + comp_tile_x]);
            }
            diff += (1.0 - f32(ctd_p.weight_ssd)) * diff_abs
                  + f32(ctd_p.weight_ssd) * diff_abs * diff_abs;
        }
    }
    if (ctd_p.use_ncc != 0) {
        let n = f32(ctd_p.tile_size * ctd_p.tile_size);
        if (n_in > 0.0) {
            let crr = max(srr - sr * sr / n_in, 0.0);
            let ccc = max(scc - sc * sc / n_in, 0.0);
            let crc = src - sr * sc / n_in;
            diff = max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0)
                 + (n - n_in) / n * crr;
        } else {
            diff = 1e30;
        }
    }
    let n_pos_2d = n_pos_1d * n_pos_1d;
    ctd_diff[(i32(gid3.y) * ctd_p.n_tiles_x + i32(gid3.x)) * n_pos_2d + i32(gid3.z)] = diff;
}

// ------------------------------------------------- compute_tile_differences25
// The 25-candidate fast path (align.metal:compute_tile_differences25). Every
// level of this pipeline searches 5×5 candidates around the upsampled parent
// estimate, and the generic kernel above re-evaluates the full tile window
// per candidate — 25× the pixel reads, with adjacent candidates sharing
// 15/16 of their columns. This variant runs ONE workgroup per tile: the
// (tile+4)² union of the 25 candidate windows is loaded into workgroup
// storage once (out-of-frame slots get the generic kernel's 2·FLOAT16_MIN_VAL
// sentinel, so the per-pixel score is IDENTICAL — including the OOB penalty),
// and the 25 candidate scores are accumulated with an in-workgroup reduction.
// The 16×16 threads each own up to a 2×2 block of tile pixels, so tile sizes
// 8/16/32 all take this path. Same diff layout and scoring formula as the
// generic kernel; only the summation order differs, so scores agree to float
// rounding.
// Params (32 bytes): level_w, level_h, n_tiles_x, n_tiles_y, tile_size,
//                    search_dist (unused, kept for layout parity), downscale, weight_ssd
struct Ctd25Params {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile: i32, search_dist: i32, downscale: i32, weight_ssd: i32,
    use_ncc: i32,
};
@group(0) @binding(0) var<storage, read>       ctd25_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       ctd25_comp: array<f32>;
@group(0) @binding(2) var<storage, read>       ctd25_prev: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> ctd25_diff: array<f32>;
@group(0) @binding(4) var<uniform>             ctd25_p:    Ctd25Params;

var<workgroup> ctd25_B:   array<f32, 1296>;   // (tile+4)² union, max tile 32
var<workgroup> ctd25_red: array<f32, 256>;
var<workgroup> ctd25_red4: array<vec4<f32>, 256>;
var<workgroup> ctd25_red2: array<vec2<f32>, 256>;

@compute @workgroup_size(16, 16)
fn compute_tile_differences25(@builtin(local_invocation_id) lid: vec3<u32>,
                              @builtin(workgroup_id) wid: vec3<u32>) {
    let P = ctd25_p;
    let tx = i32(wid.x);
    let ty = i32(wid.y);
    if (tx >= P.n_tiles_x || ty >= P.n_tiles_y) { return; }
    let tile = P.tile;
    let U = tile + 4;                 // union region edge (12/20/36 for tile 8/16/32)
    let lix = lid.y * 16u + lid.x;    // 0..255, row-major
    let li = i32(lid.y);
    let lj = i32(lid.x);
    let wide = tile > 16;             // tile 32: each thread owns a 2×2 pixel block

    let x0 = tx * tile / 2;
    let y0 = ty * tile / 2;
    let prev = ctd25_prev[ty * P.n_tiles_x + tx];
    let D = P.downscale * prev.x;     // candidate base shift from the parent level
    let E = P.downscale * prev.y;

    // each thread's ref pixels (identical pairing to the generic kernel)
    var r0 = 0.0; var r1 = 0.0; var r2 = 0.0; var r3 = 0.0;
    if (li < tile && lj < tile) { r0 = ctd25_ref[(y0 + li) * P.level_w + x0 + lj]; }
    if (wide) {
        if (li + 16 < tile && lj < tile) { r1 = ctd25_ref[(y0 + li + 16) * P.level_w + x0 + lj]; }
        if (li < tile && lj + 16 < tile) { r2 = ctd25_ref[(y0 + li) * P.level_w + x0 + lj + 16]; }
        if (li + 16 < tile && lj + 16 < tile) { r3 = ctd25_ref[(y0 + li + 16) * P.level_w + x0 + lj + 16]; }
    }

    // cooperative load of the union comp region; out-of-frame slots take the
    // sentinel so score(ref, sentinel) == the generic kernel's OOB penalty
    let U2 = U * U;
    for (var t = i32(lix); t < U2; t += 256) {
        let uy = t / U;
        let ux = t - uy * U;
        let cx = x0 + D - 2 + ux;
        let cy = y0 + E - 2 + uy;
        var v = 2.0 * FLOAT16_MIN_VAL;
        if (cx >= 0 && cy >= 0 && cx < P.level_w && cy < P.level_h) {
            v = ctd25_comp[cy * P.level_w + cx];
        }
        ctd25_B[t] = v;
    }
    workgroupBarrier();

    let w_ssd = f32(P.weight_ssd);
    for (var c = 0; c < 25; c++) {
        let dx = c % 5 - 2;
        let dy = c / 5 - 2;
        if (P.use_ncc != 0) {
            // NCC scoring (see compute_tile_differences): per-candidate
            // sums sr/sc/srr/scc/src over in-frame pixels. The union load
            // marked out-of-frame slots with the sentinel; detect and
            // exclude them here.
            var sums = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (var k = 0; k < 4; k++) {
                var rv = 0.0; var cv = 0.0; var valid = false;
                if (k == 0 && li < tile && lj < tile) {
                    rv = r0; cv = ctd25_B[(li + dy + 2) * U + (lj + dx + 2)]; valid = true;
                } else if (wide && k == 1 && li + 16 < tile && lj < tile) {
                    rv = r1; cv = ctd25_B[(li + 16 + dy + 2) * U + (lj + dx + 2)]; valid = true;
                } else if (wide && k == 2 && li < tile && lj + 16 < tile) {
                    rv = r2; cv = ctd25_B[(li + dy + 2) * U + (lj + 16 + dx + 2)]; valid = true;
                } else if (wide && k == 3 && li + 16 < tile && lj + 16 < tile) {
                    rv = r3; cv = ctd25_B[(li + 16 + dy + 2) * U + (lj + 16 + dx + 2)]; valid = true;
                }
                if (valid && cv != 2.0 * FLOAT16_MIN_VAL) {
                    sums[0] += rv; sums[1] += cv; sums[2] += rv * rv;
                    sums[3] += cv * cv; sums[4] += rv * cv; sums[5] += 1.0;
                }
            }
            ctd25_red4[lix] = vec4<f32>(sums[0], sums[1], sums[2], sums[3]);
            ctd25_red2[lix] = vec2<f32>(sums[4], sums[5]);
            workgroupBarrier();
            for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
                if (lix < stride) {
                    ctd25_red4[lix] = ctd25_red4[lix] + ctd25_red4[lix + stride];
                    ctd25_red2[lix] = ctd25_red2[lix] + ctd25_red2[lix + stride];
                }
                workgroupBarrier();
            }
            if (lix == 0u) {
                let t4 = ctd25_red4[0];
                let t2 = ctd25_red2[0];
                let n = f32(tile * tile);
                var cost = 1e30;
                if (t2.y > 0.0) {
                    let crr = max(t4.z - t4.x * t4.x / t2.y, 0.0);
                    let ccc = max(t4.w - t4.y * t4.y / t2.y, 0.0);
                    let crc = t2.x - t4.x * t4.y / t2.y;
                    cost = max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0)
                         + (n - t2.y) / n * crr;
                }
                ctd25_diff[(ty * P.n_tiles_x + tx) * 25 + c] = cost;
            }
            workgroupBarrier();
            continue;
        }
        var contrib = 0.0;
        if (li < tile && lj < tile) {
            let d = abs(r0 - ctd25_B[(li + dy + 2) * U + (lj + dx + 2)]);
            contrib = contrib + (1.0 - w_ssd) * d + w_ssd * d * d;
        }
        if (wide) {
            if (li + 16 < tile && lj < tile) {
                let d = abs(r1 - ctd25_B[(li + 16 + dy + 2) * U + (lj + dx + 2)]);
                contrib = contrib + (1.0 - w_ssd) * d + w_ssd * d * d;
            }
            if (li < tile && lj + 16 < tile) {
                let d = abs(r2 - ctd25_B[(li + dy + 2) * U + (lj + 16 + dx + 2)]);
                contrib = contrib + (1.0 - w_ssd) * d + w_ssd * d * d;
            }
            if (li + 16 < tile && lj + 16 < tile) {
                let d = abs(r3 - ctd25_B[(li + 16 + dy + 2) * U + (lj + 16 + dx + 2)]);
                contrib = contrib + (1.0 - w_ssd) * d + w_ssd * d * d;
            }
        }
        ctd25_red[lix] = contrib;
        workgroupBarrier();
        if (lix == 0u) {
            var s = 0.0;
            for (var t = 0u; t < 256u; t = t + 1u) { s = s + ctd25_red[t]; }
            ctd25_diff[(ty * P.n_tiles_x + tx) * 25 + c] = s;
        }
        workgroupBarrier();
    }
}

// --------------------------------------------- compute_tile_differences_emb
// SlimSAM-embedding variant of compute_tile_differences: per candidate shift,
// the mean cosine distance (1 - dot of unit-normalized embedding vectors) over
// the tile window. Same output layout and candidate geometry as the generic
// kernel (one invocation per tile × candidate; the coarse levels this runs on
// have few tiles, so the simple form is enough). Out-of-frame comp taps take
// the maximum distance 2.
// Params: level_w, level_h, n_tiles_x, n_tiles_y, tile_size, search_dist,
//         downscale, channels
struct CtdEmbParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, search_dist: i32, downscale: i32, channels: i32,
};
@group(0) @binding(0) var<storage, read>       ctde_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       ctde_comp: array<f32>;
@group(0) @binding(2) var<storage, read>       ctde_prev: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> ctde_diff: array<f32>;
@group(0) @binding(4) var<uniform>             ctde_p:    CtdEmbParams;

fn ctde_cos_dist(ref_x: i32, ref_y: i32, comp_x: i32, comp_y: i32) -> f32 {
    if (comp_x < 0 || comp_y < 0 || comp_x >= ctde_p.level_w || comp_y >= ctde_p.level_h) {
        return 2.0;
    }
    let rb = u32(ref_y * ctde_p.level_w + ref_x) * u32(ctde_p.channels);
    let cb = u32(comp_y * ctde_p.level_w + comp_x) * u32(ctde_p.channels);
    var dot = 0.0;
    for (var ch: i32 = 0; ch < ctde_p.channels; ch++) {
        dot += ctde_ref[rb + u32(ch)] * ctde_comp[cb + u32(ch)];
    }
    return clamp(1.0 - dot, 0.0, 2.0);
}

@compute @workgroup_size(8, 8, 1)
fn compute_tile_differences_emb(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= ctde_p.n_tiles_x || i32(gid3.y) >= ctde_p.n_tiles_y || i32(gid3.z) >= (2 * ctde_p.search_dist + 1) * (2 * ctde_p.search_dist + 1)) { return; }
    let n_pos_1d = 2 * ctde_p.search_dist + 1;

    let x0 = i32(gid3.x) * ctde_p.tile_size / 2;
    let y0 = i32(gid3.y) * ctde_p.tile_size / 2;

    var dx0 = i32(gid3.z) % n_pos_1d - ctde_p.search_dist;
    var dy0 = i32(gid3.z) / n_pos_1d - ctde_p.search_dist;

    let prev = ctde_prev[i32(gid3.y) * ctde_p.n_tiles_x + i32(gid3.x)];
    dx0 += ctde_p.downscale * prev.x;
    dy0 += ctde_p.downscale * prev.y;

    var diff = 0.0;
    for (var dy1: i32 = 0; dy1 < ctde_p.tile_size; dy1++) {
        for (var dx1: i32 = 0; dx1 < ctde_p.tile_size; dx1++) {
            let ref_x = x0 + dx1;
            let ref_y = y0 + dy1;
            diff += ctde_cos_dist(ref_x, ref_y, ref_x + dx0, ref_y + dy0);
        }
    }
    let n_pos_2d = n_pos_1d * n_pos_1d;
    ctde_diff[(i32(gid3.y) * ctde_p.n_tiles_x + i32(gid3.x)) * n_pos_2d + i32(gid3.z)] =
        diff / f32(ctde_p.tile_size * ctde_p.tile_size);
}

// ================================================== find_best_tile_alignment
// Port of align.metal:find_best_tile_alignment (verbatim).
// Params: n_tiles_x, n_pos_1d, search_dist, downscale
struct FbtaParams { n_tiles_x: i32, n_tiles_y: i32, n_pos_1d: i32, search_dist: i32, downscale: i32, };
@group(0) @binding(0) var<storage, read>       fbta_diff: array<f32>;
@group(0) @binding(1) var<storage, read>       fbta_prev: array<vec2<i32>>;
@group(0) @binding(2) var<storage, read_write> fbta_out:   array<vec2<i32>>;
@group(0) @binding(3) var<uniform>             fbta_p:    FbtaParams;

@compute @workgroup_size(8, 8)
fn find_best_tile_alignment(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= fbta_p.n_tiles_x || i32(gid3.y) >= fbta_p.n_tiles_y) { return; }  // exact-dispatch guard
    let n_pos_2d = fbta_p.n_pos_1d * fbta_p.n_pos_1d;
    let tile = i32(gid3.y) * fbta_p.n_tiles_x + i32(gid3.x);

    var min_diff_val = 1e20;
    var min_diff_idx = 0;
    for (var i = 0; i < n_pos_2d; i++) {
        let d = fbta_diff[tile * n_pos_2d + i];
        if (d < min_diff_val) { min_diff_val = d; min_diff_idx = i; }
    }

    let prev = fbta_prev[tile] * vec2<i32>(fbta_p.downscale, fbta_p.downscale);
    fbta_out[tile] = vec2<i32>(
        prev.x + (min_diff_idx % fbta_p.n_pos_1d) - fbta_p.search_dist,
        prev.y + (min_diff_idx / fbta_p.n_pos_1d) - fbta_p.search_dist);
}

// ============================================ find_best_tile_alignment_prior
// Edge-aware variant of find_best_tile_alignment: a ONE-PASS combination of
// the compute_tile_differences data costs with the edge prior. Each tile
// picks among its 25 pyramid candidates minimizing data cost +
// pair_k * (tile's best data cost) * Σ_neighbors w_ij * (1 - exp(-|f_i-f_j|²/σ²))
// where w_ij are same-side weights (1 - edge probability between the tiles,
// host-uploaded per pyramid level) and f_j are the NEIGHBOR flows of the
// corrected PARENT field (fbp_neigh, parent-level px — scaled by downscale
// here), i.e. smoothness is measured against the already-regularized
// coarser level rather than iterated at this level. No ICM loop: the prior
// enters the level's cost function directly and propagates coarse→fine
// through the parent chain. With all weights 0 (or pair_k 0) it degenerates
// to the plain argmin bit-exactly.
// Params: n_tiles_x, n_tiles_y, n_pos_1d, search_dist, downscale, pair_k, sigma2 (= 2σ²)
struct FbtaPrParams {
    n_tiles_x: i32, n_tiles_y: i32, n_pos_1d: i32, search_dist: i32, downscale: i32,
    pair_k: f32, sigma2: f32,
};
@group(0) @binding(0) var<storage, read>       fbp_diff:  array<f32>;
@group(0) @binding(1) var<storage, read>       fbp_prev:  array<vec2<i32>>;
@group(0) @binding(2) var<storage, read>       fbp_neigh: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> fbp_out:   array<vec2<i32>>;
@group(0) @binding(4) var<storage, read>       fbp_hw:    array<f32>;
@group(0) @binding(5) var<storage, read>       fbp_vw:    array<f32>;
@group(0) @binding(6) var<uniform>             fbp_p:     FbtaPrParams;

fn fbp_pair(cx: i32, cy: i32, nf: vec2<i32>, wgt: f32, scale: f32) -> f32 {
    if (wgt <= 0.0 || scale <= 0.0) { return 0.0; }
    let dx = f32(cx - nf.x);
    let dy = f32(cy - nf.y);
    return scale * wgt * (1.0 - exp(-(dx * dx + dy * dy) / fbp_p.sigma2));
}

@compute @workgroup_size(8, 8)
fn find_best_tile_alignment_prior(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= fbp_p.n_tiles_x || ty >= fbp_p.n_tiles_y) { return; }
    let nx = fbp_p.n_tiles_x;
    let n_pos_2d = fbp_p.n_pos_1d * fbp_p.n_pos_1d;
    let tile = ty * nx + tx;

    var min_diff_val = 1e20;
    for (var i = 0; i < n_pos_2d; i++) {
        let d = fbp_diff[tile * n_pos_2d + i];
        if (d < min_diff_val) { min_diff_val = d; }
    }
    let scale = fbp_p.pair_k * max(min_diff_val, 0.0);
    let prev = fbp_prev[tile] * vec2<i32>(fbp_p.downscale, fbp_p.downscale);

    var best_e = 1e30;
    var best_f = vec2<i32>(prev.x - fbp_p.search_dist, prev.y - fbp_p.search_dist);
    for (var i = 0; i < n_pos_2d; i++) {
        let cx = prev.x + (i % fbp_p.n_pos_1d) - fbp_p.search_dist;
        let cy = prev.y + (i / fbp_p.n_pos_1d) - fbp_p.search_dist;
        var e = fbp_diff[tile * n_pos_2d + i];
        if (scale > 0.0) {
            // neighbor flows come from the parent field (parent-level px):
            // scale into this level's px like the candidate center above
            let nscale = vec2<i32>(fbp_p.downscale, fbp_p.downscale);
            if (tx > 0) { e += fbp_pair(cx, cy, fbp_neigh[tile - 1] * nscale, fbp_hw[ty * (nx - 1) + (tx - 1)], scale); }
            if (tx + 1 < nx) { e += fbp_pair(cx, cy, fbp_neigh[tile + 1] * nscale, fbp_hw[ty * (nx - 1) + tx], scale); }
            if (ty > 0) { e += fbp_pair(cx, cy, fbp_neigh[tile - nx] * nscale, fbp_vw[(ty - 1) * nx + tx], scale); }
            if (ty + 1 < fbp_p.n_tiles_y) { e += fbp_pair(cx, cy, fbp_neigh[tile + nx] * nscale, fbp_vw[ty * nx + tx], scale); }
        }
        if (e < best_e) { best_e = e; best_f = vec2<i32>(cx, cy); }
    }
    fbp_out[tile] = best_f;
}

// ============================================ find_best_tile_alignment_temporal
// Temporal-prior variant of find_best_tile_alignment ('pyramid+temporalPrior'):
// each candidate pays a SATURATING penalty against this tile's temporal-prior
// flow (the neighbor frame's posterior, velocity-predicted — host-resampled
// to this level, in level px): e = data + pair_k·(best data cost)·(1−exp(−|f−prior|²/σ²)).
// The penalty is capped (rho ≤ 1), so strong data always overrides the prior;
// pair_k here is this level's SHARE of the total prior budget (the host splits
// it geometrically across active levels — see temporalPrior.js), never the
// full weight per level. With pair_k 0 (or sigma2 huge) it degenerates to the
// plain argmin bit-exactly. Candidates are centered on the corrected parent
// field (fbta prev), exactly like the plain kernel.
// Spatial prior during search (has_spatial, smoothness>0 only): each
// candidate ALSO pays a saturating penalty for its innovation
// (candidate - prior_i) deviating from the median neighbor innovation
// of the corrected parent field, median over eligible neighbors only —
// valid neighbors, and same-side neighbors only when an edge map gates
// (has_edge, home-side weight > 0.5). No eligible neighbor -> no penalty
// for that tile. Budget: spatial_k is this level's in-search share of
// the smoothness budget (host-split with the ICM post-pick share, see
// TEMPORAL_SPATIAL_PRIOR_SHARE in temporalPrior.js); sigma2_spatial is
// 2·TEMPORAL_SMOOTH_SIGMA². With has_spatial=0 the kernel is bit-exact
// the pre-spatial pick.
// Params: n_tiles_x, n_tiles_y, n_pos_1d, search_dist, downscale,
// has_spatial, has_edge, pair_k, sigma2 (= 2σ²), spatial_k, sigma2_spatial
struct FbtaTpParams {
    n_tiles_x: i32, n_tiles_y: i32, n_pos_1d: i32, search_dist: i32, downscale: i32,
    has_spatial: i32, has_edge: i32,
    pair_k: f32, sigma2: f32, spatial_k: f32, sigma2_spatial: f32, fold_k: f32, half_pitch: f32,
};
@group(0) @binding(0) var<storage, read>       ftp_diff:  array<f32>;
@group(0) @binding(1) var<storage, read>       ftp_prev:  array<vec2<i32>>;
@group(0) @binding(2) var<storage, read>       ftp_prior: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> ftp_out:   array<vec2<i32>>;
@group(0) @binding(4) var<uniform>             ftp_p:     FbtaTpParams;
@group(0) @binding(5) var<storage, read>       ftp_valid: array<u32>;
@group(0) @binding(6) var<storage, read>       ftp_hw:    array<f32>;
@group(0) @binding(7) var<storage, read>       ftp_vw:    array<f32>;

@compute @workgroup_size(8, 8)
fn find_best_tile_alignment_temporal(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= ftp_p.n_tiles_x || ty >= ftp_p.n_tiles_y) { return; }
    let nx = ftp_p.n_tiles_x;
    let n_pos_2d = ftp_p.n_pos_1d * ftp_p.n_pos_1d;
    let tile = ty * nx + tx;

    var min_diff_val = 1e20;
    for (var i = 0; i < n_pos_2d; i++) {
        let d = ftp_diff[tile * n_pos_2d + i];
        if (d < min_diff_val) { min_diff_val = d; }
    }
    let scale = ftp_p.pair_k * max(min_diff_val, 0.0);
    let prev = ftp_prev[tile] * vec2<i32>(ftp_p.downscale, ftp_p.downscale);
    let prior = ftp_prior[tile];

    // Spatial prior reference: median neighbor innovation of the
    // corrected parent field (prevUp, in this level's px) over eligible
    // neighbors (valid, and same-side when edge-gated). Invalid tiles
    // never contribute.
    var sp_mx = 0.0;
    var sp_my = 0.0;
    var sp_on = false;
    // Eligible neighbors' parent flows (current-level px) + directions,
    // for the in-search fold barrier (same collection as the median).
    var pfx = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var pfy = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var pdir = array<i32, 4>(0, 0, 0, 0);
    var pnn = 0;
    if (ftp_p.has_spatial != 0 && ftp_p.spatial_k > 0.0) {
        var xs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        var ys = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        var nn = 0;
        if (tx > 0 && ftp_valid[tile - 1] != 0u && (ftp_p.has_edge == 0 || ftp_hw[ty * (nx - 1) + (tx - 1)] > 0.5)) {
            xs[nn] = f32(ftp_prev[tile - 1].x * ftp_p.downscale - ftp_prior[tile - 1].x); ys[nn] = f32(ftp_prev[tile - 1].y * ftp_p.downscale - ftp_prior[tile - 1].y);
            pfx[nn] = f32(ftp_prev[tile - 1].x * ftp_p.downscale); pfy[nn] = f32(ftp_prev[tile - 1].y * ftp_p.downscale); pdir[nn] = 0; nn++; pnn++;
        }
        if (tx + 1 < nx && ftp_valid[tile + 1] != 0u && (ftp_p.has_edge == 0 || ftp_hw[ty * (nx - 1) + tx] > 0.5)) {
            xs[nn] = f32(ftp_prev[tile + 1].x * ftp_p.downscale - ftp_prior[tile + 1].x); ys[nn] = f32(ftp_prev[tile + 1].y * ftp_p.downscale - ftp_prior[tile + 1].y);
            pfx[nn] = f32(ftp_prev[tile + 1].x * ftp_p.downscale); pfy[nn] = f32(ftp_prev[tile + 1].y * ftp_p.downscale); pdir[nn] = 1; nn++; pnn++;
        }
        if (ty > 0 && ftp_valid[tile - nx] != 0u && (ftp_p.has_edge == 0 || ftp_vw[(ty - 1) * nx + tx] > 0.5)) {
            xs[nn] = f32(ftp_prev[tile - nx].x * ftp_p.downscale - ftp_prior[tile - nx].x); ys[nn] = f32(ftp_prev[tile - nx].y * ftp_p.downscale - ftp_prior[tile - nx].y);
            pfx[nn] = f32(ftp_prev[tile - nx].x * ftp_p.downscale); pfy[nn] = f32(ftp_prev[tile - nx].y * ftp_p.downscale); pdir[nn] = 2; nn++; pnn++;
        }
        if (ty + 1 < i32(ftp_p.n_tiles_y) && ftp_valid[tile + nx] != 0u && (ftp_p.has_edge == 0 || ftp_vw[ty * nx + tx] > 0.5)) {
            xs[nn] = f32(ftp_prev[tile + nx].x * ftp_p.downscale - ftp_prior[tile + nx].x); ys[nn] = f32(ftp_prev[tile + nx].y * ftp_p.downscale - ftp_prior[tile + nx].y);
            pfx[nn] = f32(ftp_prev[tile + nx].x * ftp_p.downscale); pfy[nn] = f32(ftp_prev[tile + nx].y * ftp_p.downscale); pdir[nn] = 3; nn++; pnn++;
        }
        if (nn > 0) {
            for (var a = 0; a < nn; a++) {
                for (var b = a + 1; b < nn; b++) {
                    if (xs[b] < xs[a]) { let t = xs[a]; xs[a] = xs[b]; xs[b] = t; }
                    if (ys[b] < ys[a]) { let t = ys[a]; ys[a] = ys[b]; ys[b] = t; }
                }
            }
            if (nn % 2 == 1) { sp_mx = xs[nn / 2]; sp_my = ys[nn / 2]; }
            else { sp_mx = 0.5 * (xs[nn / 2 - 1] + xs[nn / 2]); sp_my = 0.5 * (ys[nn / 2 - 1] + ys[nn / 2]); }
            sp_on = true;
        }
    }
    let sp_scale = select(0.0, ftp_p.spatial_k * max(min_diff_val, 0.0), sp_on);

    var best_e = 1e30;
    var best_f = vec2<i32>(prev.x - ftp_p.search_dist, prev.y - ftp_p.search_dist);
    for (var i = 0; i < n_pos_2d; i++) {
        let cx = prev.x + (i % ftp_p.n_pos_1d) - ftp_p.search_dist;
        let cy = prev.y + (i / ftp_p.n_pos_1d) - ftp_p.search_dist;
        var e = ftp_diff[tile * n_pos_2d + i];
        if (scale > 0.0 && ftp_p.sigma2 > 0.0) {
            let dx = f32(cx - prior.x);
            let dy = f32(cy - prior.y);
            e += scale * (1.0 - exp(-(dx * dx + dy * dy) / ftp_p.sigma2));
        }
        if (sp_on && sp_scale > 0.0 && ftp_p.sigma2_spatial > 0.0) {
            let dx = f32(cx - prior.x) - sp_mx;
            let dy = f32(cy - prior.y) - sp_my;
            e += sp_scale * (1.0 - exp(-(dx * dx + dy * dy) / ftp_p.sigma2_spatial));
        }
        // In-search fold barrier vs eligible neighbors' parent flows
        // (directional ordering violations, saturating; neighbors were
        // already validity + same-side gated during collection).
        if (sp_on && ftp_p.fold_k > 0.0 && sp_scale > 0.0 && ftp_p.sigma2_spatial > 0.0) {
            for (var fj = 0; fj < pnn; fj++) {
                var fviol = 0.0;
                if (pdir[fj] == 0) { fviol = max(0.0, pfx[fj] - f32(cx) - ftp_p.half_pitch); }
                else if (pdir[fj] == 1) { fviol = max(0.0, f32(cx) - pfx[fj] - ftp_p.half_pitch); }
                else if (pdir[fj] == 2) { fviol = max(0.0, pfy[fj] - f32(cy) - ftp_p.half_pitch); }
                else { fviol = max(0.0, f32(cy) - pfy[fj] - ftp_p.half_pitch); }
                if (fviol > 0.0) {
                    e += sp_scale * ftp_p.fold_k * (1.0 - exp(-(fviol * fviol) / ftp_p.sigma2_spatial));
                }
            }
        }
        if (e < best_e) { best_e = e; best_f = vec2<i32>(cx, cy); }
    }
    ftp_out[tile] = best_f;
}

// ============================================ icm_refine_tile
// Spatial-smoothness ICM refinement for 'pyramid+temporalPrior' (and any
// caller passing spatialSmooth into alignTextureEx): checkerboard sweeps
// over the level's tile grid; each tile on the current parity re-picks
// its flow from {own, 4-neighbors' current flows, temporal prior,
// component-wise neighbor median} minimizing
//   dataCost(f) + pair_k·(best data cost)·Σ_j w_ij·(1−exp(−|d_ij|²/σ²))
// where d_ij is the INNOVATION difference (f−tp_i)−(f_j−tp_j) when a
// temporal prior grid is present (has_prior), else the plain difference
// f−f_j. pair_k is this level's share of the total smoothness budget
// (host-split geometrically across active levels); w_ij are SlimSAM
// same-side weights (host-uploaded per level, all-1 when no edge map).
// Data cost replicates compute_tile_differences exactly for an arbitrary
// integer shift (SSD/L1 with the OOB sentinel, or the NCC residual form),
// so candidate costs are comparable with the pick stage's. Ties keep the
// own flow (candidate 0, strict <). Neighbors have opposite parity and
// are not written this pass, so in-place updates are race-free.
// Validity exclusion (has_validity): icm_valid holds the level's
// per-tile validity (host-computed from the temporal prior grid's
// windows, see computeTileValidity). Invalid neighbors never enter the
// neighbor list, so they contribute no candidate, no median member and
// no pairwise term pulling a valid tile toward garbage border flow —
// while an invalid CENTER tile still lists its valid neighbors (and the
// prior candidate) and may adopt them.
struct IcmParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32,
    weight_ssd: i32, use_ncc: i32, parity: i32, has_prior: i32, use_innovation: i32,
    dev_cap: i32, has_validity: i32,
    pair_k: f32, sigma2: f32, fold_k: f32,
};
@group(0) @binding(0) var<storage, read>       icm_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       icm_comp: array<f32>;
@group(0) @binding(2) var<storage, read_write> icm_grid: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read>       icm_tp:   array<vec2<i32>>;
@group(0) @binding(4) var<storage, read>       icm_hw:   array<f32>;
@group(0) @binding(5) var<storage, read>       icm_vw:   array<f32>;
@group(0) @binding(6) var<uniform>             icm_p:    IcmParams;
@group(0) @binding(7) var<storage, read>       icm_valid: array<u32>;

fn icmDataCost(tx: i32, ty: i32, fx: i32, fy: i32) -> f32 {
    let x0 = tx * icm_p.tile / 2;
    let y0 = ty * icm_p.tile / 2;
    if (icm_p.use_ncc != 0) {
        var sr = 0.0; var sc = 0.0; var srr = 0.0; var scc = 0.0; var src = 0.0;
        var n_in = 0.0;
        for (var dx1 = 0; dx1 < icm_p.tile; dx1++) {
            for (var dy1 = 0; dy1 < icm_p.tile; dy1++) {
                let rx = x0 + dx1;
                let ry = y0 + dy1;
                let cx = rx + fx;
                let cy = ry + fy;
                if (cx >= 0 && cy >= 0 && cx < icm_p.level_w && cy < icm_p.level_h) {
                    let rv = icm_ref[ry * icm_p.level_w + rx];
                    let cv = icm_comp[cy * icm_p.level_w + cx];
                    sr += rv; sc += cv; srr += rv * rv; scc += cv * cv; src += rv * cv;
                    n_in += 1.0;
                }
            }
        }
        if (n_in <= 0.0) { return 1e30; }
        let n = f32(icm_p.tile * icm_p.tile);
        let crr = max(srr - sr * sr / n_in, 0.0);
        let ccc = max(scc - sc * sc / n_in, 0.0);
        let crc = src - sr * sc / n_in;
        return max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0) + (n - n_in) / n * crr;
    }
    var diff = 0.0;
    let wssd = f32(icm_p.weight_ssd);
    for (var dx1 = 0; dx1 < icm_p.tile; dx1++) {
        for (var dy1 = 0; dy1 < icm_p.tile; dy1++) {
            let rx = x0 + dx1;
            let ry = y0 + dy1;
            let cx = rx + fx;
            let cy = ry + fy;
            var d: f32;
            if (cx < 0 || cy < 0 || cx >= icm_p.level_w || cy >= icm_p.level_h) {
                d = abs(icm_ref[ry * icm_p.level_w + rx] - 2.0 * FLOAT16_MIN_VAL);
            } else {
                d = abs(icm_ref[ry * icm_p.level_w + rx] - icm_comp[cy * icm_p.level_w + cx]);
            }
            diff += (1.0 - wssd) * d + wssd * d * d;
        }
    }
    return diff;
}

@compute @workgroup_size(8, 8)
fn icm_refine_tile(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= icm_p.n_tiles_x || ty >= icm_p.n_tiles_y) { return; }
    if ((tx + ty) % 2 != icm_p.parity) { return; }
    let nx = icm_p.n_tiles_x;
    let tile = ty * nx + tx;
    let own = icm_grid[tile];
    let tpI = select(own, icm_tp[tile], icm_p.has_prior != 0);

    // neighbor flows/weights in fixed order L,R,U,D (absent = skip slots;
    // invalid neighbors are absent too when validity is supplied;
    // nd records the direction of each collected neighbor for the fold
    // barrier: 0=L, 1=R, 2=U, 3=D)
    var nf = array<vec2<i32>, 4>();
    var nt = array<i32, 4>(0, 0, 0, 0);
    var nw = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var nd = array<i32, 4>(0, 0, 0, 0);
    var nn = 0;
    if (tx > 0 && (icm_p.has_validity == 0 || icm_valid[tile - 1] != 0u)) { nf[nn] = icm_grid[tile - 1]; nt[nn] = tile - 1; nw[nn] = icm_hw[ty * (nx - 1) + (tx - 1)]; nd[nn] = 0; nn++; }
    if (tx + 1 < nx && (icm_p.has_validity == 0 || icm_valid[tile + 1] != 0u)) { nf[nn] = icm_grid[tile + 1]; nt[nn] = tile + 1; nw[nn] = icm_hw[ty * (nx - 1) + tx]; nd[nn] = 1; nn++; }
    if (ty > 0 && (icm_p.has_validity == 0 || icm_valid[tile - nx] != 0u)) { nf[nn] = icm_grid[tile - nx]; nt[nn] = tile - nx; nw[nn] = icm_vw[(ty - 1) * nx + tx]; nd[nn] = 2; nn++; }
    if (ty + 1 < icm_p.n_tiles_y && (icm_p.has_validity == 0 || icm_valid[tile + nx] != 0u)) { nf[nn] = icm_grid[tile + nx]; nt[nn] = tile + nx; nw[nn] = icm_vw[ty * nx + tx]; nd[nn] = 3; nn++; }

    // candidates: own, neighbors, temporal prior, neighbor median
    var cand = array<vec2<i32>, 8>();
    var costs = array<f32, 8>();
    cand[0] = own;
    var nc = 1;
    for (var k = 0; k < nn; k++) { cand[nc] = nf[k]; nc++; }
    if (icm_p.has_prior != 0) { cand[nc] = tpI; nc++; }
    if (nn > 0) {
        var xs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        var ys = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var k2 = 0; k2 < nn; k2++) { xs[k2] = f32(nf[k2].x); ys[k2] = f32(nf[k2].y); }
        for (var a = 0; a < nn; a++) {
            for (var b = a + 1; b < nn; b++) {
                if (xs[b] < xs[a]) { let t = xs[a]; xs[a] = xs[b]; xs[b] = t; }
                if (ys[b] < ys[a]) { let t = ys[a]; ys[a] = ys[b]; ys[b] = t; }
            }
        }
        var mx = 0.0; var my = 0.0;
        if (nn % 2 == 1) { mx = xs[nn / 2]; my = ys[nn / 2]; }
        else { mx = 0.5 * (xs[nn / 2 - 1] + xs[nn / 2]); my = 0.5 * (ys[nn / 2 - 1] + ys[nn / 2]); }
        cand[nc] = vec2<i32>(i32(floor(mx + 0.5)), i32(floor(my + 0.5)));
        nc++;
    }

    var bestData = 1e30;
    let dev2 = f32(icm_p.dev_cap * icm_p.dev_cap);
    for (var c = 0; c < nc; c++) {
        // Reject far-outlier candidates (garbage neighbor/prior flows at
        // frame edges adopt wholesale otherwise): ICM refines locally.
        let ddx = f32(cand[c].x - own.x);
        let ddy = f32(cand[c].y - own.y);
        if (ddx * ddx + ddy * ddy > dev2) { costs[c] = 1e30; continue; }
        costs[c] = icmDataCost(tx, ty, cand[c].x, cand[c].y);
        if (costs[c] < bestData) { bestData = costs[c]; }
    }
    let scale = icm_p.pair_k * max(bestData, 0.0);

    var bestE = 1e30;
    var bestF = own;
    for (var c2 = 0; c2 < nc; c2++) {
        var e = costs[c2];
        if (scale > 0.0) {
            for (var j = 0; j < nn; j++) {
                if (nw[j] <= 0.0) { continue; }
                var dx = f32(cand[c2].x - nf[j].x);
                var dy = f32(cand[c2].y - nf[j].y);
                if (icm_p.use_innovation != 0 && icm_p.has_prior != 0) {
                    dx -= f32(tpI.x - icm_tp[nt[j]].x);
                    dy -= f32(tpI.y - icm_tp[nt[j]].y);
                }
                e += scale * nw[j] * (1.0 - exp(-(dx * dx + dy * dy) / icm_p.sigma2));
            }
            // Fold barrier: warped positions must stay monotonic vs
            // valid neighbors (directional ordering violations only,
            // edge-weighted so folds across semantic edges are cheaper).
            if (icm_p.fold_k > 0.0) {
                let halfPitch = f32(icm_p.tile) * 0.5;
                for (var j2 = 0; j2 < nn; j2++) {
                    if (nw[j2] <= 0.0) { continue; }
                    var viol = 0.0;
                    if (nd[j2] == 0) { viol = max(0.0, f32(nf[j2].x - cand[c2].x) - halfPitch); }
                    else if (nd[j2] == 1) { viol = max(0.0, f32(cand[c2].x - nf[j2].x) - halfPitch); }
                    else if (nd[j2] == 2) { viol = max(0.0, f32(nf[j2].y - cand[c2].y) - halfPitch); }
                    else { viol = max(0.0, f32(cand[c2].y - nf[j2].y) - halfPitch); }
                    if (viol > 0.0) {
                        e += scale * icm_p.fold_k * nw[j2] * (1.0 - exp(-(viol * viol) / icm_p.sigma2));
                    }
                }
            }
        }
        if (e < bestE) { bestE = e; bestF = cand[c2]; }
    }
    icm_grid[tile] = bestF;
}

// ============================================ dist_costs / dist_bp_sweep / dist_output
// Distribution ICM (mean-field / BP) for 'pyramid+temporalPrior': per
// tile a distribution over 5x5 candidate residual positions around the
// find-best pick (own flow + offsets -2..2 level px), initialized by
// softmax(-dataCost/T) with T noise-anchored host-side (expected SSD
// under noise ~2*sigma^2 per sample; see temporalPrior.js). Sweeps:
//   P_i <- normalize( (1-damp) P_i + damp * softmax_x(
///     -cost_i(x)/T + sum_j log m_j->i(x) ) )
//   m_j->i(x) = sum_y P_j(y) * exp(-s_i * w_ij * (rho_innov(x,y)
//     + fold_k * rho_fold(x,y))),  s_i = pair_k(level share) * bestData_i / T
// rho_innov is the saturating innovation-difference kernel of the
// candidate-adoption ICM (same sigma), rho_fold the directional
// neighbor-ordering violation kernel of the ICM fold barrier (same
// sigma, half-pitch from the tile size). Messages only from valid,
// same-side-gated neighbors (w_ij from the edge-weight buffers; all-1
// when no edge map). Product-of-messages = sum in log domain.
// dist_output writes MAP (mode 0) or rounded posterior-mean (mode 1)
// offsets back into the integer pick grid (subpixel refinement, when
// on, then proceeds via the usual slope-LK from that grid).
struct DistCostParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32,
    weight_ssd: i32, use_ncc: i32,
    temp: f32,
};
@group(0) @binding(0) var<storage, read>       dstc_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       dstc_comp: array<f32>;
@group(0) @binding(2) var<storage, read>       dstc_grid: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> dstc_costs: array<f32>;
@group(0) @binding(4) var<storage, read_write> dstc_prob:    array<f32>;
@group(0) @binding(5) var<uniform>             dstc_par:   DistCostParams;

fn distDataCost(tx: i32, ty: i32, fx: i32, fy: i32) -> f32 {
    let x0 = tx * dstc_par.tile / 2;
    let y0 = ty * dstc_par.tile / 2;
    if (dstc_par.use_ncc != 0) {
        var sr = 0.0; var sc = 0.0; var srr = 0.0; var scc = 0.0; var src = 0.0;
        var n_in = 0.0;
        for (var dx1 = 0; dx1 < dstc_par.tile; dx1++) {
            for (var dy1 = 0; dy1 < dstc_par.tile; dy1++) {
                let rx = x0 + dx1;
                let ry = y0 + dy1;
                let cx = rx + fx;
                let cy = ry + fy;
                if (cx >= 0 && cy >= 0 && cx < dstc_par.level_w && cy < dstc_par.level_h) {
                    let rv = dstc_ref[ry * dstc_par.level_w + rx];
                    let cv = dstc_comp[cy * dstc_par.level_w + cx];
                    sr += rv; sc += cv; srr += rv * rv; scc += cv * cv; src += rv * cv;
                    n_in += 1.0;
                }
            }
        }
        if (n_in <= 0.0) { return 1e30; }
        let n = f32(dstc_par.tile * dstc_par.tile);
        let crr = max(srr - sr * sr / n_in, 0.0);
        let ccc = max(scc - sc * sc / n_in, 0.0);
        let crc = src - sr * sc / n_in;
        return max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0) + (n - n_in) / n * crr;
    }
    var diff = 0.0;
    let wssd = f32(dstc_par.weight_ssd);
    for (var dx1 = 0; dx1 < dstc_par.tile; dx1++) {
        for (var dy1 = 0; dy1 < dstc_par.tile; dy1++) {
            let rx = x0 + dx1;
            let ry = y0 + dy1;
            let cx = rx + fx;
            let cy = ry + fy;
            var d: f32;
            if (cx < 0 || cy < 0 || cx >= dstc_par.level_w || cy >= dstc_par.level_h) {
                d = abs(dstc_ref[ry * dstc_par.level_w + rx] - 2.0 * FLOAT16_MIN_VAL);
            } else {
                d = abs(dstc_ref[ry * dstc_par.level_w + rx] - dstc_comp[cy * dstc_par.level_w + cx]);
            }
            diff += (1.0 - wssd) * d + wssd * d * d;
        }
    }
    return diff;
}

@compute @workgroup_size(8, 8)
fn dist_costs(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= dstc_par.n_tiles_x || ty >= dstc_par.n_tiles_y) { return; }
    let tile = ty * dstc_par.n_tiles_x + tx;
    let own = dstc_grid[tile];
    let temp = max(dstc_par.temp, 1e-12);
    var mn = 1e30;
    for (var k = 0; k < 25; k++) {
        let off = vec2<i32>(k % 5 - 2, k / 5 - 2);
        let c = distDataCost(tx, ty, own.x + off.x, own.y + off.y);
        dstc_costs[tile * 25 + k] = c;
        if (c < mn) { mn = c; }
    }
    var sum = 0.0;
    for (var k = 0; k < 25; k++) {
        let w = exp(-(dstc_costs[tile * 25 + k] - mn) / temp);
        dstc_prob[tile * 25 + k] = w;
        sum += w;
    }
    let inv = select(1.0 / 25.0, 1.0 / sum, sum > 0.0);
    for (var k = 0; k < 25; k++) { dstc_prob[tile * 25 + k] *= inv; }
}

struct DistBpParams {
    n_tiles_x: i32, n_tiles_y: i32, has_validity: i32,
    pair_k: f32, sigma2: f32, fold_k: f32, half_pitch: f32, temp: f32, damping: f32,
};
@group(0) @binding(0) var<storage, read>       db_costs: array<f32>;
@group(0) @binding(1) var<storage, read>       db_own:   array<vec2<i32>>;
@group(0) @binding(2) var<storage, read>       db_tp:    array<vec2<i32>>;
@group(0) @binding(3) var<storage, read>       db_hw:    array<f32>;
@group(0) @binding(4) var<storage, read>       db_vw:    array<f32>;
@group(0) @binding(5) var<storage, read>       db_valid: array<u32>;
@group(0) @binding(6) var<storage, read>       db_pcur:  array<f32>;
@group(0) @binding(7) var<storage, read_write> db_pnext: array<f32>;
@group(0) @binding(8) var<uniform>             db_p:     DistBpParams;

@compute @workgroup_size(8, 8)
fn dist_bp_sweep(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= db_p.n_tiles_x || ty >= db_p.n_tiles_y) { return; }
    let nx = db_p.n_tiles_x;
    let tile = ty * nx + tx;
    let own = db_own[tile];
    let tpi = db_tp[tile];
    let temp = max(db_p.temp, 1e-12);
    var bestData = 1e30;
    for (var k = 0; k < 25; k++) { bestData = min(bestData, db_costs[tile * 25 + k]); }
    let scale_i = db_p.pair_k * max(bestData, 0.0) / temp;

    // eligible neighbors: tile index, same-side weight, direction (0=L,1=R,2=U,3=D)
    var nt2 = array<i32, 4>(0, 0, 0, 0);
    var nw2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var nd2 = array<i32, 4>(0, 0, 0, 0);
    var nn2 = 0;
    if (tx > 0 && (db_p.has_validity == 0 || db_valid[tile - 1] != 0u)) { nt2[nn2] = tile - 1; nw2[nn2] = db_hw[ty * (nx - 1) + (tx - 1)]; nd2[nn2] = 0; nn2++; }
    if (tx + 1 < nx && (db_p.has_validity == 0 || db_valid[tile + 1] != 0u)) { nt2[nn2] = tile + 1; nw2[nn2] = db_hw[ty * (nx - 1) + tx]; nd2[nn2] = 1; nn2++; }
    if (ty > 0 && (db_p.has_validity == 0 || db_valid[tile - nx] != 0u)) { nt2[nn2] = tile - nx; nw2[nn2] = db_vw[(ty - 1) * nx + tx]; nd2[nn2] = 2; nn2++; }
    if (ty + 1 < db_p.n_tiles_y && (db_p.has_validity == 0 || db_valid[tile + nx] != 0u)) { nt2[nn2] = tile + nx; nw2[nn2] = db_vw[ty * nx + tx]; nd2[nn2] = 3; nn2++; }

    var logPost = array<f32, 25>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var kx = 0; kx < 25; kx++) {
        let offx = vec2<i32>(kx % 5 - 2, kx / 5 - 2);
        let candx = own + offx;
        let innovx = candx - tpi;
        var lp = -db_costs[tile * 25 + kx] / temp;
        for (var j = 0; j < nn2; j++) {
            let jt = nt2[j];
            let ownj = db_own[jt];
            let tpj = db_tp[jt];
            var msum = 0.0;
            for (var ky = 0; ky < 25; ky++) {
                let offy = vec2<i32>(ky % 5 - 2, ky / 5 - 2);
                let candy = ownj + offy;
                let innovy = candy - tpj;
                let ddx = f32(innovx.x - innovy.x);
                let ddy = f32(innovx.y - innovy.y);
                var term = 1.0 - exp(-(ddx * ddx + ddy * ddy) / db_p.sigma2);
                if (db_p.fold_k > 0.0) {
                    var viol = 0.0;
                    if (nd2[j] == 0) { viol = max(0.0, f32(candy.x - candx.x) - db_p.half_pitch); }
                    else if (nd2[j] == 1) { viol = max(0.0, f32(candx.x - candy.x) - db_p.half_pitch); }
                    else if (nd2[j] == 2) { viol = max(0.0, f32(candy.y - candx.y) - db_p.half_pitch); }
                    else { viol = max(0.0, f32(candy.y - candx.y) - db_p.half_pitch); }
                    term += db_p.fold_k * (1.0 - exp(-(viol * viol) / db_p.sigma2));
                }
                msum += db_pcur[jt * 25 + ky] * exp(-scale_i * nw2[j] * term);
            }
            lp += log(max(msum, 1e-30));
        }
        logPost[kx] = lp;
    }
    var mx = -1e30;
    for (var k = 0; k < 25; k++) { mx = max(mx, logPost[k]); }
    let damp = clamp(db_p.damping, 0.0, 1.0);
    var sum = 0.0;
    for (var k = 0; k < 25; k++) {
        let w = exp(logPost[k] - mx);
        let mixed = (1.0 - damp) * db_pcur[tile * 25 + k] + damp * w;
        db_pnext[tile * 25 + k] = mixed;
        sum += mixed;
    }
    let inv = select(1.0 / 25.0, 1.0 / sum, sum > 0.0);
    for (var k = 0; k < 25; k++) { db_pnext[tile * 25 + k] *= inv; }
}

struct DistOutParams {
    n_tiles_x: i32, n_tiles_y: i32, mode: i32,
};
@group(0) @binding(0) var<storage, read>       do_own: array<vec2<i32>>;
@group(0) @binding(1) var<storage, read>       do_p:   array<f32>;
@group(0) @binding(2) var<storage, read_write> do_out: array<vec2<i32>>;
@group(0) @binding(3) var<uniform>             do_p2:  DistOutParams;

@compute @workgroup_size(8, 8)
fn dist_output(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= do_p2.n_tiles_x || ty >= do_p2.n_tiles_y) { return; }
    let tile = ty * do_p2.n_tiles_x + tx;
    let own = do_own[tile];
    if (do_p2.mode == 0) {
        var bestK = 0;
        var bestP = -1.0;
        for (var k = 0; k < 25; k++) {
            if (do_p[tile * 25 + k] > bestP) { bestP = do_p[tile * 25 + k]; bestK = k; }
        }
        do_out[tile] = own + vec2<i32>(bestK % 5 - 2, bestK / 5 - 2);
    } else {
        var mx = 0.0;
        var my = 0.0;
        for (var k = 0; k < 25; k++) {
            let p = do_p[tile * 25 + k];
            mx += p * f32(k % 5 - 2);
            my += p * f32(k / 5 - 2);
        }
        do_out[tile] = own + vec2<i32>(i32(floor(mx + 0.5)), i32(floor(my + 0.5)));
    }
}

// ============================================ dist_support / dist_costs35 / dist_bp_sweep35 / dist_output35
// Union-support distribution ICM: per-tile support (fixed 35 slots,
// built once from the initial data-only distributions) = own 5x5 grid
// (slots 0-24) + per-direction neighbor MAP-implied flows (25-28) and
// neighbor MEAN-implied flows (29-32) — absolute flows of valid
// neighbors, so a tile can adopt a neighbor's mode far beyond its own
// +/-2 window, as candidate ICM can — + temporal prior (33) + median
// of neighbor MAP flows (34). Absent/invalid neighbors fill with the
// own pick (harmless duplicates). BP sweeps then run over the fixed
// 35-slot support; messages sum over the neighbor's full 35 slots.
struct DistSupParams {
    n_tiles_x: i32, n_tiles_y: i32, has_validity: i32,
};
@group(0) @binding(0) var<storage, read>       ds_grid:  array<vec2<i32>>;
@group(0) @binding(1) var<storage, read>       ds_p0:    array<f32>;
@group(0) @binding(2) var<storage, read>       ds_tp:    array<vec2<i32>>;
@group(0) @binding(3) var<storage, read>       ds_valid: array<u32>;
@group(0) @binding(4) var<storage, read_write> ds_sup:   array<vec2<i32>>;
@group(0) @binding(5) var<uniform>             ds_p:     DistSupParams;

@compute @workgroup_size(8, 8)
fn dist_support(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= ds_p.n_tiles_x || ty >= ds_p.n_tiles_y) { return; }
    let nx = ds_p.n_tiles_x;
    let tile = ty * nx + tx;
    let own = ds_grid[tile];
    for (var k = 0; k < 25; k++) {
        ds_sup[tile * 35 + k] = own + vec2<i32>(k % 5 - 2, k / 5 - 2);
    }
    var mapX = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var mapY = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var nMap = 0;
    for (var dir = 0; dir < 4; dir++) {
        var jt = tile;
        var present = false;
        if (dir == 0 && tx > 0) { jt = tile - 1; present = true; }
        if (dir == 1 && tx + 1 < nx) { jt = tile + 1; present = true; }
        if (dir == 2 && ty > 0) { jt = tile - nx; present = true; }
        if (dir == 3 && ty + 1 < ds_p.n_tiles_y) { jt = tile + nx; present = true; }
        if (present && ds_p.has_validity != 0 && ds_valid[jt] == 0u) { present = false; }
        if (!present) {
            ds_sup[tile * 35 + 25 + dir] = own;
            ds_sup[tile * 35 + 29 + dir] = own;
            continue;
        }
        let ownJ = ds_grid[jt];
        var bestK = 0;
        var bestP = -1.0;
        var mx = 0.0;
        var my = 0.0;
        for (var k = 0; k < 25; k++) {
            let p = ds_p0[jt * 25 + k];
            if (p > bestP) { bestP = p; bestK = k; }
            mx += p * f32(k % 5 - 2);
            my += p * f32(k / 5 - 2);
        }
        let mapFlow = ownJ + vec2<i32>(bestK % 5 - 2, bestK / 5 - 2);
        let meanFlow = ownJ + vec2<i32>(i32(floor(mx + 0.5)), i32(floor(my + 0.5)));
        ds_sup[tile * 35 + 25 + dir] = mapFlow;
        ds_sup[tile * 35 + 29 + dir] = meanFlow;
        mapX[nMap] = f32(mapFlow.x);
        mapY[nMap] = f32(mapFlow.y);
        nMap++;
    }
    ds_sup[tile * 35 + 33] = ds_tp[tile];
    if (nMap > 0) {
        for (var a = 0; a < nMap; a++) {
            for (var b = a + 1; b < nMap; b++) {
                if (mapX[b] < mapX[a]) { let t = mapX[a]; mapX[a] = mapX[b]; mapX[b] = t; }
                if (mapY[b] < mapY[a]) { let t = mapY[a]; mapY[a] = mapY[b]; mapY[b] = t; }
            }
        }
        var mx2 = 0.0;
        var my2 = 0.0;
        if (nMap % 2 == 1) { mx2 = mapX[nMap / 2]; my2 = mapY[nMap / 2]; }
        else { mx2 = 0.5 * (mapX[nMap / 2 - 1] + mapX[nMap / 2]); my2 = 0.5 * (mapY[nMap / 2 - 1] + mapY[nMap / 2]); }
        ds_sup[tile * 35 + 34] = vec2<i32>(i32(floor(mx2 + 0.5)), i32(floor(my2 + 0.5)));
    } else {
        ds_sup[tile * 35 + 34] = own;
    }
}

struct Dist35Params {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32,
    weight_ssd: i32, use_ncc: i32,
    temp: f32,
};
@group(0) @binding(0) var<storage, read>       d35_ref:   array<f32>;
@group(0) @binding(1) var<storage, read>       d35_comp:  array<f32>;
@group(0) @binding(2) var<storage, read>       d35_sup:   array<vec2<i32>>;
@group(0) @binding(3) var<storage, read>       d35_c25:   array<f32>;
@group(0) @binding(4) var<storage, read_write> d35_costs: array<f32>;
@group(0) @binding(5) var<storage, read_write> d35_p:     array<f32>;
@group(0) @binding(6) var<uniform>             d35_p2:    Dist35Params;

fn dist35DataCost(tx: i32, ty: i32, fx: i32, fy: i32) -> f32 {
    let x0 = tx * d35_p2.tile / 2;
    let y0 = ty * d35_p2.tile / 2;
    if (d35_p2.use_ncc != 0) {
        var sr = 0.0; var sc = 0.0; var srr = 0.0; var scc = 0.0; var src = 0.0;
        var n_in = 0.0;
        for (var dx1 = 0; dx1 < d35_p2.tile; dx1++) {
            for (var dy1 = 0; dy1 < d35_p2.tile; dy1++) {
                let rx = x0 + dx1;
                let ry = y0 + dy1;
                let cx = rx + fx;
                let cy = ry + fy;
                if (cx >= 0 && cy >= 0 && cx < d35_p2.level_w && cy < d35_p2.level_h) {
                    let rv = d35_ref[ry * d35_p2.level_w + rx];
                    let cv = d35_comp[cy * d35_p2.level_w + cx];
                    sr += rv; sc += cv; srr += rv * rv; scc += cv * cv; src += rv * cv;
                    n_in += 1.0;
                }
            }
        }
        if (n_in <= 0.0) { return 1e30; }
        let n = f32(d35_p2.tile * d35_p2.tile);
        let crr = max(srr - sr * sr / n_in, 0.0);
        let ccc = max(scc - sc * sc / n_in, 0.0);
        let crc = src - sr * sc / n_in;
        return max(crr - crc * crc / (ccc + 0.02 * crr + 1e-12), 0.0) + (n - n_in) / n * crr;
    }
    var diff = 0.0;
    let wssd = f32(d35_p2.weight_ssd);
    for (var dx1 = 0; dx1 < d35_p2.tile; dx1++) {
        for (var dy1 = 0; dy1 < d35_p2.tile; dy1++) {
            let rx = x0 + dx1;
            let ry = y0 + dy1;
            let cx = rx + fx;
            let cy = ry + fy;
            var d: f32;
            if (cx < 0 || cy < 0 || cx >= d35_p2.level_w || cy >= d35_p2.level_h) {
                d = abs(d35_ref[ry * d35_p2.level_w + rx] - 2.0 * FLOAT16_MIN_VAL);
            } else {
                d = abs(d35_ref[ry * d35_p2.level_w + rx] - d35_comp[cy * d35_p2.level_w + cx]);
            }
            diff += (1.0 - wssd) * d + wssd * d * d;
        }
    }
    return diff;
}

@compute @workgroup_size(8, 8)
fn dist_costs35(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= d35_p2.n_tiles_x || ty >= d35_p2.n_tiles_y) { return; }
    let tile = ty * d35_p2.n_tiles_x + tx;
    for (var k = 0; k < 25; k++) { d35_costs[tile * 35 + k] = d35_c25[tile * 25 + k]; }
    for (var k = 25; k < 35; k++) {
        let sf = d35_sup[tile * 35 + k];
        d35_costs[tile * 35 + k] = dist35DataCost(tx, ty, sf.x, sf.y);
    }
    let temp = max(d35_p2.temp, 1e-12);
    var mn = 1e30;
    for (var k = 0; k < 35; k++) { mn = min(mn, d35_costs[tile * 35 + k]); }
    var sum = 0.0;
    for (var k = 0; k < 35; k++) {
        let w = exp(-(d35_costs[tile * 35 + k] - mn) / temp);
        d35_p[tile * 35 + k] = w;
        sum += w;
    }
    let inv = select(1.0 / 35.0, 1.0 / sum, sum > 0.0);
    for (var k = 0; k < 35; k++) { d35_p[tile * 35 + k] *= inv; }
}

struct DistBp35Params {
    n_tiles_x: i32, n_tiles_y: i32, has_validity: i32,
    pair_k: f32, sigma2: f32, fold_k: f32, half_pitch: f32, temp: f32, damping: f32,
};
@group(0) @binding(0) var<storage, read>       db35_costs: array<f32>;
@group(0) @binding(1) var<storage, read>       db35_sup:   array<vec2<i32>>;
@group(0) @binding(2) var<storage, read>       db35_tp:    array<vec2<i32>>;
@group(0) @binding(3) var<storage, read>       db35_hw:    array<f32>;
@group(0) @binding(4) var<storage, read>       db35_vw:    array<f32>;
@group(0) @binding(5) var<storage, read>       db35_valid: array<u32>;
@group(0) @binding(6) var<storage, read>       db35_pcur:  array<f32>;
@group(0) @binding(7) var<storage, read_write> db35_pnext: array<f32>;
@group(0) @binding(8) var<uniform>             db35_p:     DistBp35Params;

@compute @workgroup_size(8, 8)
fn dist_bp_sweep35(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= db35_p.n_tiles_x || ty >= db35_p.n_tiles_y) { return; }
    let nx = db35_p.n_tiles_x;
    let tile = ty * nx + tx;
    let tpi = db35_tp[tile];
    let temp = max(db35_p.temp, 1e-12);
    var bestData = 1e30;
    for (var k = 0; k < 35; k++) { bestData = min(bestData, db35_costs[tile * 35 + k]); }
    let scale_i = db35_p.pair_k * max(bestData, 0.0) / temp;
    var nt2 = array<i32, 4>(0, 0, 0, 0);
    var nw2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var nd2 = array<i32, 4>(0, 0, 0, 0);
    var nn2 = 0;
    if (tx > 0 && (db35_p.has_validity == 0 || db35_valid[tile - 1] != 0u)) { nt2[nn2] = tile - 1; nw2[nn2] = db35_hw[ty * (nx - 1) + (tx - 1)]; nd2[nn2] = 0; nn2++; }
    if (tx + 1 < nx && (db35_p.has_validity == 0 || db35_valid[tile + 1] != 0u)) { nt2[nn2] = tile + 1; nw2[nn2] = db35_hw[ty * (nx - 1) + tx]; nd2[nn2] = 1; nn2++; }
    if (ty > 0 && (db35_p.has_validity == 0 || db35_valid[tile - nx] != 0u)) { nt2[nn2] = tile - nx; nw2[nn2] = db35_vw[(ty - 1) * nx + tx]; nd2[nn2] = 2; nn2++; }
    if (ty + 1 < db35_p.n_tiles_y && (db35_p.has_validity == 0 || db35_valid[tile + nx] != 0u)) { nt2[nn2] = tile + nx; nw2[nn2] = db35_vw[ty * nx + tx]; nd2[nn2] = 3; nn2++; }
    var logPost = array<f32, 35>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var kx = 0; kx < 35; kx++) {
        let candx = db35_sup[tile * 35 + kx];
        let innovx = candx - tpi;
        var lp = -db35_costs[tile * 35 + kx] / temp;
        for (var j = 0; j < nn2; j++) {
            let jt = nt2[j];
            let tpj = db35_tp[jt];
            var msum = 0.0;
            for (var ky = 0; ky < 35; ky++) {
                let candy = db35_sup[jt * 35 + ky];
                let innovy = candy - tpj;
                let ddx = f32(innovx.x - innovy.x);
                let ddy = f32(innovx.y - innovy.y);
                var term = 1.0 - exp(-(ddx * ddx + ddy * ddy) / db35_p.sigma2);
                if (db35_p.fold_k > 0.0) {
                    var viol = 0.0;
                    if (nd2[j] == 0) { viol = max(0.0, f32(candy.x - candx.x) - db35_p.half_pitch); }
                    else if (nd2[j] == 1) { viol = max(0.0, f32(candx.x - candy.x) - db35_p.half_pitch); }
                    else if (nd2[j] == 2) { viol = max(0.0, f32(candy.y - candx.y) - db35_p.half_pitch); }
                    else { viol = max(0.0, f32(candx.y - candy.y) - db35_p.half_pitch); }
                    term += db35_p.fold_k * (1.0 - exp(-(viol * viol) / db35_p.sigma2));
                }
                msum += db35_pcur[jt * 35 + ky] * exp(-scale_i * nw2[j] * term);
            }
            lp += log(max(msum, 1e-30));
        }
        logPost[kx] = lp;
    }
    var mx = -1e30;
    for (var k = 0; k < 35; k++) { mx = max(mx, logPost[k]); }
    let damp = clamp(db35_p.damping, 0.0, 1.0);
    var sum = 0.0;
    for (var k = 0; k < 35; k++) {
        let w = exp(logPost[k] - mx);
        let mixed = (1.0 - damp) * db35_pcur[tile * 35 + k] + damp * w;
        db35_pnext[tile * 35 + k] = mixed;
        sum += mixed;
    }
    let inv = select(1.0 / 35.0, 1.0 / sum, sum > 0.0);
    for (var k = 0; k < 35; k++) { db35_pnext[tile * 35 + k] *= inv; }
}

struct DistOut35Params {
    n_tiles_x: i32, n_tiles_y: i32, mode: i32,
};
@group(0) @binding(0) var<storage, read>       do35_sup: array<vec2<i32>>;
@group(0) @binding(1) var<storage, read>       do35_p:   array<f32>;
@group(0) @binding(2) var<storage, read_write> do35_out: array<vec2<i32>>;
@group(0) @binding(3) var<uniform>             do35_p2:  DistOut35Params;

@compute @workgroup_size(8, 8)
fn dist_output35(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= do35_p2.n_tiles_x || ty >= do35_p2.n_tiles_y) { return; }
    let tile = ty * do35_p2.n_tiles_x + tx;
    if (do35_p2.mode == 0) {
        var bestK = 0;
        var bestP = -1.0;
        for (var k = 0; k < 35; k++) {
            if (do35_p[tile * 35 + k] > bestP) { bestP = do35_p[tile * 35 + k]; bestK = k; }
        }
        do35_out[tile] = do35_sup[tile * 35 + bestK];
    } else {
        var mx = 0.0;
        var my = 0.0;
        for (var k = 0; k < 35; k++) {
            let p = do35_p[tile * 35 + k];
            mx += p * f32(do35_sup[tile * 35 + k].x);
            my += p * f32(do35_sup[tile * 35 + k].y);
        }
        do35_out[tile] = vec2<i32>(i32(floor(mx + 0.5)), i32(floor(my + 0.5)));
    }
}

// ============================================ refine_tile_alignment
// Manual alignment refinement (alignment inspector): one invocation per batch entry
// searches the level-0 L1 differences within ±search_dist of a per-entry search
// center and returns the FULL cost surface (row-major over the (2r+1)² candidates)
// plus the best alignment and the difference at the tile's prior alignment. The
// caller scores candidates host-side (data cost + segmentation prior), so the
// surface — not just the argmin — crosses the bus. Per-entry output layout
// (stride = 4 + (2·search_dist+1)² floats):
//   [best_x, best_y, best_diff, prior_diff, surface...]
// Tile geometry matches compute_tile_differences: tile (ix, iy) at level-0 origin
// (ix·tile/2, iy·tile/2), L1 on level 0 (the pyramid uses SSD only on coarser
// levels). Unlike compute_tile_differences, out-of-frame pixels are excluded and
// the sum is normalized by the valid overlap (see rf_tile_l1).
// Params: level_w, level_h, tile_size, search_dist, count, out_stride
struct RefineParams {
    level_w: i32, level_h: i32, tile_size: i32,
    search_dist: i32, count: i32, out_stride: i32,
    // unpadded frame rect in level-0 px (pixel centers inside it are "in frame")
    frame_x0: f32, frame_y0: f32, frame_x1: f32, frame_y1: f32,
};
@group(0) @binding(0) var<storage, read>       rf_ref:    array<f32>;
@group(0) @binding(1) var<storage, read>       rf_comp:   array<f32>;
@group(0) @binding(2) var<storage, read>       rf_tile:   array<vec2<i32>>;  // grid position (ix, iy) per entry
@group(0) @binding(3) var<storage, read>       rf_center: array<vec2<i32>>;  // search center per entry (level-0 px)
@group(0) @binding(4) var<storage, read>       rf_prior:  array<vec2<i32>>;  // current alignment per entry (level-0 px)
@group(0) @binding(5) var<storage, read_write> rf_out:    array<f32>;  // per entry: [best_x, best_y, best_diff, prior_diff, surface...]
@group(0) @binding(6) var<uniform>             rf_p:      RefineParams;

fn rf_tile_l1(x0: i32, y0: i32, dx: i32, dy: i32) -> f32 {
    // Overlap-normalized L1 over the UNPADDED frame: only pixels whose centers lie
    // inside the frame rect in BOTH planes contribute, scaled to the full tile
    // window. (compute_tile_differences penalizes out-of-frame comp pixels by
    // ~the pixel brightness, and the padded planes otherwise let border tiles
    // match replicated padding at wild shifts — both make the correct flow at
    // frame edges look many times worse than an inward-shifted one, which no
    // capped prior can overcome. The pyramid search keeps its convention; the
    // refinement data term must not inherit it.) Zero valid overlap (padding
    // tiles) returns a constant huge cost so the prior alone decides there.
    var diff = 0.0;
    var count = 0.0;
    for (var dy1: i32 = 0; dy1 < rf_p.tile_size; dy1++) {
        for (var dx1: i32 = 0; dx1 < rf_p.tile_size; dx1++) {
            let ref_cx = f32(x0 + dx1) + 0.5;
            let ref_cy = f32(y0 + dy1) + 0.5;
            if (ref_cx < rf_p.frame_x0 || ref_cy < rf_p.frame_y0 ||
                ref_cx >= rf_p.frame_x1 || ref_cy >= rf_p.frame_y1) { continue; }
            let comp_cx = ref_cx + f32(dx);
            let comp_cy = ref_cy + f32(dy);
            if (comp_cx < rf_p.frame_x0 || comp_cy < rf_p.frame_y0 ||
                comp_cx >= rf_p.frame_x1 || comp_cy >= rf_p.frame_y1) { continue; }
            let ref_x = x0 + dx1;
            let ref_y = y0 + dy1;
            diff += abs(rf_ref[ref_y * rf_p.level_w + ref_x]
                      - rf_comp[(ref_y + dy) * rf_p.level_w + (ref_x + dx)]);
            count += 1.0;
        }
    }
    if (count <= 0.0) { return 1e30; }
    let full = f32(rf_p.tile_size * rf_p.tile_size);
    return diff * full / count;
}

@compute @workgroup_size(64, 1, 1)
fn refine_tile_alignment(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let k = i32(gid3.x);
    if (k >= rf_p.count) { return; }  // exact-dispatch guard
    let tile = rf_tile[k];
    let x0 = tile.x * rf_p.tile_size / 2;
    let y0 = tile.y * rf_p.tile_size / 2;
    let center = rf_center[k];
    let prior = rf_prior[k];

    // baseline: the difference at the tile's current alignment — the caller
    // rejects moves whose total (data + prior) energy does not improve on it
    let prior_diff = rf_tile_l1(x0, y0, prior.x, prior.y);

    let base = k * rf_p.out_stride;
    rf_out[base + 3] = prior_diff;
    var best_diff = 1e30;
    var best = prior;
    let n1 = 2 * rf_p.search_dist + 1;
    for (var oy: i32 = -rf_p.search_dist; oy <= rf_p.search_dist; oy++) {
        for (var ox: i32 = -rf_p.search_dist; ox <= rf_p.search_dist; ox++) {
            let cx = center.x + ox;
            let cy = center.y + oy;
            let d = rf_tile_l1(x0, y0, cx, cy);
            rf_out[base + 4 + (oy + rf_p.search_dist) * n1 + (ox + rf_p.search_dist)] = d;
            if (d < best_diff) {  // strict: ties keep the earlier candidate (row-major), and
                best_diff = d;    // a window containing the prior keeps the prior exactly
                best = vec2<i32>(cx, cy);
            }
        }
    }
    rf_out[base] = f32(best.x);
    rf_out[base + 1] = f32(best.y);
    rf_out[base + 2] = best_diff;
}

// ================================================== lk_grid_refine
// Sub-pixel refinement of a level-0 alignment grid (LK-Reloaded coarse-seed
// stage): per grid node, N Gauss-Newton translation steps of the
// node's tile window against the comparison's level-0 pyramid plane, seeded
// at the integer pyramid flow. Tile geometry matches compute_tile_differences
// (window origin tx·tile/2, edge = tile_size level-0 px). This removes the
// pyramid's ±downscale sensor-px quantization before the flows feed the
// robust affine fit and the local-field seed — with only integer flows the
// seeds carry ~1 px of error, which a strict robustness stage turns into
// rejected frames. Comparison taps clamp to the plane; the refined flow is
// clamped to ±3 texels from the integer seed (a GN divergence must not
// invent motion the pyramid never saw).
// Params: level_w, level_h, n_tiles_x, n_tiles_y, tile_size, iters, huber,
// stage_iters (0 = don't record per-iteration flows into lgr_stages, which
// then holds iters × n_tiles vec2<f32> — inspector Alignment stage slider)
struct LgrParams {
    level_w: i32, level_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_size: i32, iters: i32, huber: f32, stage_iters: i32,
};
@group(0) @binding(0) var<storage, read>       lgr_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       lgr_comp: array<f32>;
@group(0) @binding(2) var<storage, read>       lgr_grid: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> lgr_out:  array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> lgr_stages:  array<f32>;
@group(0) @binding(4) var<uniform>             lgr_p:    LgrParams;

// Bilinear tap of a pyramid plane at continuous level-0 coords: (value, gx, gy)
fn lgr_tap(pl: ptr<storage, array<f32>, read>, x: f32, y: f32) -> vec3<f32> {
    let fx = clamp(x, 0.0, f32(lgr_p.level_w - 1));
    let fy = clamp(y, 0.0, f32(lgr_p.level_h - 1));
    let x0 = i32(floor(fx)); let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, lgr_p.level_w - 1);
    let y1 = min(y0 + 1, lgr_p.level_h - 1);
    let ax = fx - f32(x0); let ay = fy - f32(y0);
    let v00 = (*pl)[y0 * lgr_p.level_w + x0]; let v01 = (*pl)[y0 * lgr_p.level_w + x1];
    let v10 = (*pl)[y1 * lgr_p.level_w + x0]; let v11 = (*pl)[y1 * lgr_p.level_w + x1];
    let v = v00 * (1.0 - ax) * (1.0 - ay) + v01 * ax * (1.0 - ay)
          + v10 * (1.0 - ax) * ay + v11 * ax * ay;
    let gx = (v01 - v00) * (1.0 - ay) + (v11 - v10) * ay;
    let gy = (v10 - v00) * (1.0 - ax) + (v11 - v01) * ax;
    return vec3<f32>(v, gx, gy);
}

@compute @workgroup_size(8, 8, 1)
fn lk_grid_refine(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= lgr_p.n_tiles_x || ty >= lgr_p.n_tiles_y) { return; }  // exact-dispatch guard
    let x0 = tx * lgr_p.tile_size / 2;
    let y0 = ty * lgr_p.tile_size / 2;
    let seed = lgr_grid[ty * lgr_p.n_tiles_x + tx];
    var f = vec2<f32>(seed);
    // final flows (and recorded per-iteration stages) never stray >3 texels
    // from the pyramid's integer answer
    let lo3 = vec2<f32>(seed) - vec2<f32>(3.0);
    let hi3 = vec2<f32>(seed) + vec2<f32>(3.0);

    for (var it = 0; it < lgr_p.iters; it++) {
        var a00 = 0.0; var a01 = 0.0; var a11 = 0.0;
        var b0 = 0.0; var b1 = 0.0;
        for (var dy1 = 0; dy1 < lgr_p.tile_size; dy1++) {
            for (var dx1 = 0; dx1 < lgr_p.tile_size; dx1++) {
                let rx = f32(x0 + dx1);
                let ry = f32(y0 + dy1);
                let refv = lgr_ref[i32(ry) * lgr_p.level_w + i32(rx)];
                let t = lgr_tap(&lgr_comp, rx + f.x, ry + f.y);
                var r = t.x - refv;
                // Huber IRLS: occlusions and moving objects must not drag the node
                let ar = abs(r);
                let hw = select(1.0, lgr_p.huber / max(ar, 1e-12), ar > lgr_p.huber);
                r = r * hw;
                let gx = t.y * hw; let gy = t.z * hw;
                a00 = a00 + gx * gx; a01 = a01 + gx * gy; a11 = a11 + gy * gy;
                b0 = b0 + gx * r; b1 = b1 + gy * r;
            }
        }
        let det = a00 * a11 - a01 * a01;
        if (abs(det) < 1e-20) { break; }   // flat window: keep the integer seed
        var delta = vec2<f32>(-(a11 * b0 - a01 * b1) / det, -(a00 * b1 - a01 * b0) / det);
        delta = clamp(delta, vec2<f32>(-1.0), vec2<f32>(1.0));
        f = f + delta;
        if (lgr_p.stage_iters > 0) {
            let sf = clamp(f, lo3, hi3);
            let si = (u32(it) * u32(lgr_p.n_tiles_x * lgr_p.n_tiles_y)
                + u32(ty * lgr_p.n_tiles_x + tx)) * 2u;
            lgr_stages[si] = sf.x;
            lgr_stages[si + 1u] = sf.y;
        }
    }
    // never stray more than 3 texels from the pyramid's integer answer
    lgr_out[ty * lgr_p.n_tiles_x + tx] = clamp(f, lo3, hi3);
}

// ============================================================== warp_bayer
// Port of align.metal:warp_texture_bayer (verbatim; reads clamped to bounds).
// Params: in_w, in_h, half_tile, n_tiles_x, n_tiles_y, downscale
struct WarpParams {
    in_w: i32, in_h: i32, half_tile: i32,
    n_tiles_x: i32, n_tiles_y: i32, downscale: i32,
    blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32,
};
@group(0) @binding(0) var<storage, read>       warp_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> warp_out: array<f32>;
@group(0) @binding(2) var<storage, read>       warp_align: array<vec2<i32>>;
@group(0) @binding(3) var<uniform>             warp_p:   WarpParams;

@compute @workgroup_size(8, 8)
fn warp_bayer(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + warp_p.blk_x0;
    let y = i32(gid3.y) + warp_p.blk_y0;
    if (x >= warp_p.blk_x1 || y >= warp_p.blk_y1) { return; }  // block-window guard
    let hts = f32(warp_p.half_tile);

    let x_grid = (f32(x) + 0.5) / hts - 1.0;
    let y_grid = (f32(y) + 0.5) / hts - 1.0;

    let x_grid_floor = i32(max(0.0, floor(x_grid)) + 0.1);
    let y_grid_floor = i32(max(0.0, floor(y_grid)) + 0.1);
    let x_grid_ceil  = i32(min(ceil(x_grid), f32(warp_p.n_tiles_x - 1)) + 0.1);
    let y_grid_ceil  = i32(min(ceil(y_grid), f32(warp_p.n_tiles_y - 1)) + 0.1);

    let weight_x = (f32(x % warp_p.half_tile) + 0.5) / (2.0 * hts);
    let weight_y = (f32(y % warp_p.half_tile) + 0.5) / (2.0 * hts);

    let a0 = warp_align[y_grid_floor * warp_p.n_tiles_x + x_grid_floor] * vec2<i32>(warp_p.downscale, warp_p.downscale);
    let a1 = warp_align[y_grid_floor * warp_p.n_tiles_x + x_grid_ceil ] * vec2<i32>(warp_p.downscale, warp_p.downscale);
    let a2 = warp_align[y_grid_ceil  * warp_p.n_tiles_x + x_grid_floor] * vec2<i32>(warp_p.downscale, warp_p.downscale);
    let a3 = warp_align[y_grid_ceil  * warp_p.n_tiles_x + x_grid_ceil ] * vec2<i32>(warp_p.downscale, warp_p.downscale);

    var pixel_value  = (1.0 - weight_x) * (1.0 - weight_y) * warp_in[clampu(y + a0.y, u32(warp_p.in_h)) * u32(warp_p.in_w) + clampu(x + a0.x, u32(warp_p.in_w))];
    var total_weight = (1.0 - weight_x) * (1.0 - weight_y);
    pixel_value  += weight_x * (1.0 - weight_y) * warp_in[clampu(y + a1.y, u32(warp_p.in_h)) * u32(warp_p.in_w) + clampu(x + a1.x, u32(warp_p.in_w))];
    total_weight += weight_x * (1.0 - weight_y);
    pixel_value  += (1.0 - weight_x) * weight_y * warp_in[clampu(y + a2.y, u32(warp_p.in_h)) * u32(warp_p.in_w) + clampu(x + a2.x, u32(warp_p.in_w))];
    total_weight += (1.0 - weight_x) * weight_y;
    pixel_value  += weight_x * weight_y * warp_in[clampu(y + a3.y, u32(warp_p.in_h)) * u32(warp_p.in_w) + clampu(x + a3.x, u32(warp_p.in_w))];
    total_weight += weight_x * weight_y;

    warp_out[y * warp_p.in_w + x] = pixel_value / total_weight;
}

// ============================================================ warp_xtrans
// Port of align.metal:warp_texture_xtrans — the warp for non-Bayer mosaic widths
// (X-Trans 6×6; the Swift dispatcher picks it whenever downscale != 2). Everything
// works in PADDED SENSOR pixels; the Swift caller passes half_tile_size =
// downscale·tile_size (the tile WIDTH in sensor px — tile_size level-0 px, 50% overlap
// between neighbouring tiles) as the kernel's "tile_size", and this port keeps that
// geometry. Differences to warp_bayer:
//  - tile centers sit on a normalized span: x0 = floor(ths + g/(n−1)·(W − tw − 1)),
//    where ths = tw/2 and tw = the tile width in sensor px (Bayer: an exact pitch of
//    tw sensor px starting at ths).
//  - a tile contributes only where the output pixel lies INSIDE it (|x−x0| ≤ ths,
//    |y−y0| ≤ ths) with the diamond weight (tw − |dx| − |dy|)² (Bayer: bilinear over
//    the 4 surrounding grid nodes).
//  - the Metal original probes the candidates {⌊g⌋,⌊g⌋,⌈g⌉,⌈g⌉} × {⌊g⌋,⌈g⌉,⌊g⌋,⌈g⌉}
//    (diagonals count TWICE) — replicated verbatim, in the same order, so sums and
//    ties match.
//  - Metal texture reads past the bounds return zero: grid texels outside the grid
//    contribute alignment (0,0), and samples outside the frame contribute 0 while
//    their weight still counts (unlike warp_bayer, which clamps and renormalizes).
// Params: in_w, in_h (padded sensor dims), tile_width (downscale·tile_size sensor px),
//         n_tiles_x, n_tiles_y, downscale
struct WarpXParams {
    in_w: i32, in_h: i32, tile_width: i32,
    n_tiles_x: i32, n_tiles_y: i32, downscale: i32,
    blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32,
};
@group(0) @binding(0) var<storage, read>       xw_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> xw_out:  array<f32>;
@group(0) @binding(2) var<storage, read>       xw_align: array<vec2<i32>>;
@group(0) @binding(3) var<uniform>             xw_p:    WarpXParams;

// Grid lookup in tile units. Metal: a texture read at an out-of-range coordinate
// returns zero — i.e. alignment (0,0). (Downscale multiplication distributes as in
// warp_bayer: the grid stores level-0-pixel shifts.)
fn xw_grid_shift(xg: i32, yg: i32) -> vec2<i32> {
    if (xg < 0 || yg < 0 || xg >= xw_p.n_tiles_x || yg >= xw_p.n_tiles_y) {
        return vec2<i32>(0, 0);
    }
    return xw_align[yg * xw_p.n_tiles_x + xg] * vec2<i32>(xw_p.downscale, xw_p.downscale);
}

@compute @workgroup_size(8, 8)
fn warp_xtrans(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + xw_p.blk_x0;
    let y = i32(gid3.y) + xw_p.blk_y0;
    if (x >= xw_p.blk_x1 || y >= xw_p.blk_y1) { return; }  // block-window guard
    let ths = xw_p.tile_width / 2;                     // tile half width, sensor px
    let span_x = f32(xw_p.in_w - xw_p.tile_width - 1);
    let span_y = f32(xw_p.in_h - xw_p.tile_width - 1);

    // coordinates of the output pixel in tile-grid units
    let x1_grid = f32(x - ths) / span_x * f32(xw_p.n_tiles_x - 1);
    let y1_grid = f32(y - ths) / span_y * f32(xw_p.n_tiles_y - 1);
    let x_floor = i32(floor(x1_grid));
    let y_floor = i32(floor(y1_grid));
    let x_ceil  = i32(ceil(x1_grid));
    let y_ceil  = i32(ceil(y1_grid));

    // the two possible grid indices per axis — the Metal original's candidate lists
    // {⌊⌋,⌊⌋,⌈⌉,⌈⌉} × {⌊⌋,⌈⌉,⌊⌋,⌈⌉}, iterated in the same order
    var xs = array<i32, 4>(x_floor, x_floor, x_ceil,  x_ceil);
    var ys = array<i32, 4>(y_floor, y_ceil,  y_floor, y_ceil);

    var total_intensity = 0.0;
    var total_weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let x_grid = xs[i];
        let y_grid = ys[i];

        // pixel coordinates of the reference tile's center
        let x0 = i32(floor(f32(ths) + f32(x_grid) / f32(xw_p.n_tiles_x - 1) * span_x));
        let y0 = i32(floor(f32(ths) + f32(y_grid) / f32(xw_p.n_tiles_y - 1) * span_y));

        // only tiles that contain the output pixel contribute
        let dx = abs(x - x0);
        let dy = abs(y - y0);
        if (dx <= ths && dy <= ths) {
            let shift = xw_grid_shift(x_grid, y_grid);
            let x2 = x + shift.x;
            let y2 = y + shift.y;
            let w = f32(xw_p.tile_width - dx - dy);
            let curr_weight = w * w;
            total_weight += curr_weight;
            if (x2 >= 0 && y2 >= 0 && x2 < xw_p.in_w && y2 < xw_p.in_h) {
                total_intensity += curr_weight * xw_in[y2 * xw_p.in_w + x2];
            }
            // else: Metal's out-of-range read contributes 0 (weight already counted)
        }
    }

    // Swift writes total_intensity/total_weight verbatim — a pixel covered by no tile
    // (only possible for degenerate geometries) would be NaN there too
    xw_out[y * xw_p.in_w + x] = total_intensity / total_weight;
}

// ======================================================== align_field_rgba8
// Visualization counterpart of warp_bayer / warp_xtrans: render the alignment
// grid the way the warp actually applies it. Each sampled sensor pixel's shift
// is interpolated from the surrounding grid nodes with the warp's exact
// coordinates and weights — warp_bayer's bilinear (x_grid = (x + 0.5)/half_tile
// − 1, weight = (x % half_tile + 0.5)/(2·half_tile)) for Bayer, and warp_xtrans's
// normalized-span centers + diamond weights for X-Trans (xtrans=1, half_tile =
// tile WIDTH in sensor px). The two geometries differ by a factor ~2 in node
// pitch: applying the Bayer formula with the X-Trans tile width samples only
// the left/top half of the grid across the whole frame. Shifts are
// area-averaged down to out_w × out_h and packed as RGBA8 u32
// (r | g<<8 | b<<16 | a<<24) for a cheap readback (same conventions as
// diff_rgba8/gray_rgba8). Color mapping is the optical-flow wheel (hue = shift
// direction, brightness = magnitude); 'offset' is subtracted from the
// interpolated shift BEFORE the mapping, so the reference offset (the subject
// medoid) renders as zero (the reference's zero grid is uniform black).
// Interpolation runs in level-0 px: the warps' per-node ×downscale distributes
// over the blend. The grid is FLOAT texels, so smooth mesh/refined gradients
// render continuously (integer grids upload as exact float values).
// Params: in_w, in_h (padded sensor dims), out_w, out_h, n_tiles_x, n_tiles_y,
//         half_tile (sensor px; Bayer pitch / X-Trans tile width), xtrans,
//         scale, offset_x, offset_y (level-0 px)
struct Af8Params {
    in_w: i32, in_h: i32, out_w: i32, out_h: i32,
    n_tiles_x: i32, n_tiles_y: i32, half_tile: i32, xtrans: i32,
    scale: f32, offset_x: f32, offset_y: f32,
};
@group(0) @binding(0) var<storage, read>       af8_grid: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> af8_out:  array<u32>;
@group(0) @binding(2) var<uniform>             af8_p:    Af8Params;

// warp_xtrans's exact math, returning the level-0 shift: tile centers on the
// normalized span, a tile contributes only where the pixel lies inside it
// (|dx| ≤ ths, |dy| ≤ ths) with diamond weight (tw − |dx| − |dy|)², diagonals
// counted twice via the {⌊⌋,⌊⌋,⌈⌉,⌈⌉}×{⌊⌋,⌈⌉,⌊⌋,⌈⌉} candidate lists, and
// out-of-grid candidates contribute shift (0,0) WITH their weight (the warp's
// zero texture reads) — the weighted average below mirrors its intensity ratio.
fn af8_grid_shift_xtrans(sx: i32, sy: i32) -> vec2<f32> {
    if (af8_p.n_tiles_x <= 1 || af8_p.n_tiles_y <= 1) {
        return vec2<f32>(af8_grid[0]);
    }
    let ths = af8_p.half_tile / 2;
    let span_x = f32(af8_p.in_w - af8_p.half_tile - 1);
    let span_y = f32(af8_p.in_h - af8_p.half_tile - 1);
    let x1_grid = f32(sx - ths) / span_x * f32(af8_p.n_tiles_x - 1);
    let y1_grid = f32(sy - ths) / span_y * f32(af8_p.n_tiles_y - 1);
    var xs = array<i32, 4>(i32(floor(x1_grid)), i32(floor(x1_grid)), i32(ceil(x1_grid)), i32(ceil(x1_grid)));
    var ys = array<i32, 4>(i32(floor(y1_grid)), i32(ceil(y1_grid)), i32(floor(y1_grid)), i32(ceil(y1_grid)));
    var sum = vec2<f32>(0.0, 0.0);
    var total_w = 0.0;
    for (var i = 0; i < 4; i++) {
        let xg = xs[i];
        let yg = ys[i];
        let x0 = i32(floor(f32(ths) + f32(xg) / f32(af8_p.n_tiles_x - 1) * span_x));
        let y0 = i32(floor(f32(ths) + f32(yg) / f32(af8_p.n_tiles_y - 1) * span_y));
        let dx = abs(sx - x0);
        let dy = abs(sy - y0);
        if (dx <= ths && dy <= ths) {
            let w = f32(af8_p.half_tile - dx - dy);
            let cw = w * w;
            total_w += cw;
            if (xg >= 0 && yg >= 0 && xg < af8_p.n_tiles_x && yg < af8_p.n_tiles_y) {
                sum += cw * vec2<f32>(af8_grid[yg * af8_p.n_tiles_x + xg]);
            }
        }
    }
    if (total_w <= 0.0) { return vec2<f32>(0.0, 0.0); }
    return sum / total_w;
}

// Bilinear grid lookup at a padded sensor position — warp_bayer's exact math. The outer
// border clamps stand in for the out-of-bounds zero reads WebGPU hands the warp kernel
// past the last node (see the header note on clamped coordinates).
fn af8_grid_shift(sx: i32, sy: i32) -> vec2<f32> {
    if (af8_p.xtrans == 1) { return af8_grid_shift_xtrans(sx, sy); }
    let hts = f32(af8_p.half_tile);
    let x_grid = (f32(sx) + 0.5) / hts - 1.0;
    let y_grid = (f32(sy) + 0.5) / hts - 1.0;
    let x0 = min(i32(max(0.0, floor(x_grid)) + 0.1), af8_p.n_tiles_x - 1);
    let y0 = min(i32(max(0.0, floor(y_grid)) + 0.1), af8_p.n_tiles_y - 1);
    let x1 = max(min(i32(min(ceil(x_grid), f32(af8_p.n_tiles_x - 1)) + 0.1), af8_p.n_tiles_x - 1), 0);
    let y1 = max(min(i32(min(ceil(y_grid), f32(af8_p.n_tiles_y - 1)) + 0.1), af8_p.n_tiles_y - 1), 0);
    let wx = (f32(sx % af8_p.half_tile) + 0.5) / (2.0 * hts);
    let wy = (f32(sy % af8_p.half_tile) + 0.5) / (2.0 * hts);
    let a0 = vec2<f32>(af8_grid[y0 * af8_p.n_tiles_x + x0]);
    let a1 = vec2<f32>(af8_grid[y0 * af8_p.n_tiles_x + x1]);
    let a2 = vec2<f32>(af8_grid[y1 * af8_p.n_tiles_x + x0]);
    let a3 = vec2<f32>(af8_grid[y1 * af8_p.n_tiles_x + x1]);
    return (1.0 - wx) * (1.0 - wy) * a0 + wx * (1.0 - wy) * a1
         + (1.0 - wx) * wy       * a2 + wx * wy       * a3;
}

// Optical-flow wheel (viz.js renderAlignmentField's exact mapping): hue = shift direction,
// brightness = magnitude with 'scale' level-0 px at full saturation.
fn af8_flow_rgb(dx: f32, dy: f32) -> vec3<f32> {
    let hue = (atan2(dy, dx) + 3.14159265) / 6.28318531;
    let mag = clamp(length(vec2<f32>(dx, dy)) / max(af8_p.scale, 1e-6), 0.0, 1.0);
    let h6 = hue * 6.0;
    let k = floor(h6);
    let f = h6 - k;
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    if (k < 0.5)      { rgb = vec3<f32>(1.0, f, 0.0); }
    else if (k < 1.5) { rgb = vec3<f32>(1.0 - f, 1.0, 0.0); }
    else if (k < 2.5) { rgb = vec3<f32>(0.0, 1.0, f); }
    else if (k < 3.5) { rgb = vec3<f32>(0.0, 1.0 - f, 1.0); }
    else if (k < 4.5) { rgb = vec3<f32>(f, 0.0, 1.0); }
    else              { rgb = vec3<f32>(1.0, 0.0, 1.0 - f); }
    return rgb * mag;
}

@compute @workgroup_size(8, 8)
fn align_field_rgba8(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= af8_p.out_w || i32(gid3.y) >= af8_p.out_h) { return; }  // exact-dispatch guard
    let ox = i32(gid3.x);
    let oy = i32(gid3.y);
    let x0 = i32(floor(f32(ox) * f32(af8_p.in_w) / f32(af8_p.out_w)));
    let x1 = max(i32(floor(f32(ox + 1) * f32(af8_p.in_w) / f32(af8_p.out_w))), x0 + 1);
    let y0 = i32(floor(f32(oy) * f32(af8_p.in_h) / f32(af8_p.out_h)));
    let y1 = max(i32(floor(f32(oy + 1) * f32(af8_p.in_h) / f32(af8_p.out_h))), y0 + 1);

    // average the interpolated shift VECTORS over the source box, then color-map the mean
    // (linear ops commute, so this equals averaging the color-mapped pixels — and avoids
    // hue spiraling between antipodal cells)
    var sum = vec2<f32>(0.0, 0.0);
    let n = f32((y1 - y0) * (x1 - x0));
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            sum += af8_grid_shift(x, y);
        }
    }
    let shift = sum / n - vec2<f32>(af8_p.offset_x, af8_p.offset_y);
    let rgb = af8_flow_rgb(shift.x, shift.y);
    let r = u32(rgb.r * 255.0 + 0.5);
    let g = u32(rgb.g * 255.0 + 0.5);
    let b = u32(rgb.b * 255.0 + 0.5);
    af8_out[oy * af8_p.out_w + ox] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

// ========================================================= warp_rgba_window
// GPU twin of viz.js warpRgbaWindow (the inspector's subpixel Warped view):
// warp a developed RGBA8 image by a float alignment grid, rendered directly
// at output resolution. Per output pixel: bilinear grid shift at the pixel
// center (one mapped position, like the SR gather — no intra-pixel
// supersampling at folds/tears), then area-box sampling when minifying
// (footprint ≥ 1 source px) or nearest sampling when magnifying. Source
// RGBA8 is packed RGBA in u32 words. Params: src dims, grid dims, tile_size,
// downscale, pad_x/y (sensor px), out dims, source window
// [win_x0..win_x1] × [win_y0..win_y1].
struct WrParams {
    src_w: i32, src_h: i32, grid_w: i32, grid_h: i32,
    tile_size: i32, downscale: i32, pad_x: i32, pad_y: i32,
    out_w: i32, out_h: i32, win_x0: i32, win_y0: i32, win_x1: i32, win_y1: i32,
    mask_w: i32, mask_h: i32, has_mask: i32,
    mrx0: f32, mry0: f32, mrw: f32, mrh: f32,
};
@group(0) @binding(0) var<storage, read>       wr_src:  array<u32>;
@group(0) @binding(1) var<storage, read>       wr_grid: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> wr_out:  array<u32>;
@group(0) @binding(3) var<uniform>             wr_p:    WrParams;
// Optional robustness-opacity mask (packed gray RGBA words, r = weight):
// sampled bilinearly (in byte units) at the output pixel's reference
// position within the mask rect [mrx0, mrx0+mrw) x [mry0, mry0+mrh) mask px
// — the GPU twin of inspector _opacityRgbaWithMask's JS loop.
@group(0) @binding(4) var<storage, read>       wr_mask: array<u32>;

// Bilinear grid shift (sensor px) at pixel-center coords
// (cx, cy) = (index coord − 0.5), mirroring viz.js shiftAt.
fn wr_shift(cx: f32, cy: f32) -> vec2<f32> {
    if (wr_p.grid_w <= 0 || wr_p.grid_h <= 0) { return vec2<f32>(0.0); }
    let half = f32(wr_p.tile_size) * 0.5;
    let gx = clamp(((cx + f32(wr_p.pad_x)) / f32(wr_p.downscale)) / half - 1.0, 0.0, f32(wr_p.grid_w - 1));
    let gy = clamp(((cy + f32(wr_p.pad_y)) / f32(wr_p.downscale)) / half - 1.0, 0.0, f32(wr_p.grid_h - 1));
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let jx = min(wr_p.grid_w - 1, ix + 1);
    let jy = min(wr_p.grid_h - 1, iy + 1);
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);
    let a = wr_grid[iy * wr_p.grid_w + ix];
    let b = wr_grid[iy * wr_p.grid_w + jx];
    let c = wr_grid[jy * wr_p.grid_w + ix];
    let d = wr_grid[jy * wr_p.grid_w + jx];
    return mix(mix(a, b, fx), mix(c, d, fx), fy) * f32(wr_p.downscale);
}

// Area-box (footprint ≥ 1) or nearest (footprint < 1) sample of the source
// at index-coord center (qx, qy) with footprint (sfx, sfy) source px.
// Returns (r, g, b, valid) with rgb in 0..255 float space.
fn wr_sample(qx: f32, qy: f32, sfx: f32, sfy: f32) -> vec4<f32> {
    var xStart = 0; var xEnd = -1; var xLo = 0.0; var xHi = 0.0;
    if (sfx < 1.0) {
        xStart = clamp(i32(floor(qx)), 0, wr_p.src_w - 1);
        xEnd = xStart;
    } else {
        xLo = max(0.0, qx - sfx * 0.5);
        xHi = min(f32(wr_p.src_w), qx + sfx * 0.5);
        xStart = max(0, i32(floor(xLo)));
        xEnd = min(wr_p.src_w - 1, i32(ceil(xHi)) - 1);
    }
    var yStart = 0; var yEnd = -1; var yLo = 0.0; var yHi = 0.0;
    if (sfy < 1.0) {
        yStart = clamp(i32(floor(qy)), 0, wr_p.src_h - 1);
        yEnd = yStart;
    } else {
        yLo = max(0.0, qy - sfy * 0.5);
        yHi = min(f32(wr_p.src_h), qy + sfy * 0.5);
        yStart = max(0, i32(floor(yLo)));
        yEnd = min(wr_p.src_h - 1, i32(ceil(yHi)) - 1);
    }
    var rgb = vec3<f32>(0.0);
    var tot = 0.0;
    for (var y = yStart; y <= yEnd; y++) {
        let wy = select(1.0, max(0.0, min(yHi, f32(y + 1)) - max(yLo, f32(y))), sfy >= 1.0);
        if (wy == 0.0) { continue; }
        for (var x = xStart; x <= xEnd; x++) {
            let wx = select(1.0, max(0.0, min(xHi, f32(x + 1)) - max(xLo, f32(x))), sfx >= 1.0);
            let wgt = wy * wx;
            if (wgt == 0.0) { continue; }
            let px = wr_src[y * wr_p.src_w + x];
            rgb += wgt * vec3<f32>(f32(px & 255u), f32((px >> 8u) & 255u), f32((px >> 16u) & 255u));
            tot += wgt;
        }
    }
    if (tot > 0.0) { return vec4<f32>(rgb / tot, 1.0); }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(8, 8)
fn warp_rgba_window(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= wr_p.out_w || i32(gid3.y) >= wr_p.out_h) { return; }  // exact-dispatch guard
    let ox = i32(gid3.x);
    let oy = i32(gid3.y);
    let fw = f32(wr_p.win_x1 - wr_p.win_x0) / f32(wr_p.out_w);
    let fh = f32(wr_p.win_y1 - wr_p.win_y0) / f32(wr_p.out_h);
    let cxIdx = f32(wr_p.win_x0) + (f32(ox) + 0.5) * fw;
    let cyIdx = f32(wr_p.win_y0) + (f32(oy) + 0.5) * fh;
    let sh = wr_shift(cxIdx - 0.5, cyIdx - 0.5);
    var samp = wr_sample(cxIdx + sh.x, cyIdx + sh.y, fw, fh);
    var packed = 255u << 24;
    if (samp.w > 0.5) {
        let r = u32(clamp(samp.x + 0.5, 0.0, 255.0));
        let g = u32(clamp(samp.y + 0.5, 0.0, 255.0));
        let b = u32(clamp(samp.z + 0.5, 0.0, 255.0));
        packed |= r | (g << 8u) | (b << 16u);
    }
    if (wr_p.has_mask > 0) {
        // Bilinear mask sample at this output pixel's position (center-to-
        // center mapping into the mask rect, clamped — mirrors the JS
        // sampleFloatPlane + alpha-write loop in byte units).
        let mx = clamp(wr_p.mrx0 + ((f32(ox) + 0.5) / f32(wr_p.out_w)) * wr_p.mrw - 0.5, 0.0, f32(wr_p.mask_w - 1));
        let my = clamp(wr_p.mry0 + ((f32(oy) + 0.5) / f32(wr_p.out_h)) * wr_p.mrh - 0.5, 0.0, f32(wr_p.mask_h - 1));
        let ix = i32(floor(mx)); let iy = i32(floor(my));
        let jx = min(wr_p.mask_w - 1, ix + 1); let jy = min(wr_p.mask_h - 1, iy + 1);
        let fx = mx - f32(ix); let fy = my - f32(iy);
        let m00 = f32(wr_mask[iy * wr_p.mask_w + ix] & 255u);
        let m10 = f32(wr_mask[iy * wr_p.mask_w + jx] & 255u);
        let m01 = f32(wr_mask[jy * wr_p.mask_w + ix] & 255u);
        let m11 = f32(wr_mask[jy * wr_p.mask_w + jx] & 255u);
        let mv = mix(mix(m00, m10, fx), mix(m01, m11, fx), fy);
        let a = u32(clamp(mv + 0.5, 0.0, 255.0));
        packed = (packed & 0x00ffffffu) | (a << 24u);
    }
    wr_out[oy * wr_p.out_w + ox] = packed;
}

// ========================================================= extract_r
// Copy channel 0 of a vec4-f32 buffer into a dense f32 buffer (the SR trust
// broadcasts one weight into .xyz; the inspector's mask readback only needs
// r — 16 B/px -> 4 B/px host transfer). Params: w, h.
struct ExtractRParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       exr_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> exr_out: array<f32>;
@group(0) @binding(2) var<uniform>             exr_p: ExtractRParams;
@compute @workgroup_size(8, 8)
fn extract_r(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= exr_p.w || i32(gid3.y) >= exr_p.h) { return; }
    exr_out[gid3.y * u32(exr_p.w) + gid3.x] = exr_in[gid3.y * u32(exr_p.w) + gid3.x].x;
}

// ========================================================= mask_quantize
// SR trust vec4 plane (monochrome weight broadcast into .xyz) -> packed gray
// RGBA u32 words for the inspector's mask bitmap: v = floor(clamp(w)*255+0.5)
// (JS Math.round semantics for w in [0,1]), packed v | v<<8 | v<<16 | 255<<24.
// Replaces the host extract+convert loops over the whole guide plane.
struct MaskQuantParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       mq_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> mq_out: array<u32>;
@group(0) @binding(2) var<uniform>             mq_p: MaskQuantParams;
@compute @workgroup_size(8, 8)
fn mask_quantize(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= mq_p.w || i32(gid3.y) >= mq_p.h) { return; }
    let i = gid3.y * u32(mq_p.w) + gid3.x;
    let wgt = clamp(mq_in[i].x, 0.0, 1.0);
    let v = u32(floor(wgt * 255.0 + 0.5));
    mq_out[i] = v | (v << 8u) | (v << 16u) | (255u << 24u);
}

// ========================================================= quantize_f32_gray
// f32 weight plane -> packed gray RGBA u32 words (spatial-mask readback:
// replaces grayMaskBitmap's per-sample JS loop over full-res weights).
struct QfgParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       qfg_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> qfg_out: array<u32>;
@group(0) @binding(2) var<uniform>             qfg_p: QfgParams;
@compute @workgroup_size(8, 8)
fn quantize_f32_gray(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= qfg_p.w || i32(gid3.y) >= qfg_p.h) { return; }
    let i = gid3.y * u32(qfg_p.w) + gid3.x;
    let v = u32(floor(clamp(qfg_in[i], 0.0, 1.0) * 255.0 + 0.5));
    qfg_out[i] = v | (v << 8u) | (v << 16u) | (255u << 24u);
}

// ========================================================= color_difference
// Port of merge/spatial.metal:color_difference (verbatim).
// Params: w (plane width), out_h, mosaic
struct CdParams { w: i32, out_h: i32, mosaic: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       cd_t1:  array<f32>;
@group(0) @binding(1) var<storage, read>       cd_t2:  array<f32>;
@group(0) @binding(2) var<storage, read_write> cd_out: array<f32>;
@group(0) @binding(3) var<uniform>             cd_p:   CdParams;

@compute @workgroup_size(8, 8)
fn color_difference(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let cx = i32(gid3.x) + cd_p.blk_x0;
    let cy = i32(gid3.y) + cd_p.blk_y0;
    if (cx >= cd_p.blk_x1 || cy >= cd_p.blk_y1) { return; }  // block-window guard (cell coords)
    var total_diff = 0.0;
    let x0 = cx * cd_p.mosaic;
    let y0 = cy * cd_p.mosaic;
    for (var dx = 0; dx < cd_p.mosaic; dx++) {
        for (var dy = 0; dy < cd_p.mosaic; dy++) {
            let x = x0 + dx;
            let y = y0 + dy;
            total_diff += abs(cd_t1[y * cd_p.w + x] - cd_t2[y * cd_p.w + x]);
        }
    }
    cd_out[cy * (cd_p.w / cd_p.mosaic) + cx] = total_diff;
}

// ===================================================== compute_merge_weight
// Port of merge/spatial.metal:compute_merge_weight (verbatim; noise_sd passed
// as a uniform scalar instead of a buffer).
// Params: w (diff-plane width), h, noise_sd, robustness
struct MwParams { w: i32, h: i32, noise_sd: f32, robustness: f32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       mw_diff:   array<f32>;
@group(0) @binding(1) var<storage, read_write> mw_weight: array<f32>;
@group(0) @binding(2) var<uniform>             mw_p:      MwParams;

@compute @workgroup_size(8, 8)
fn compute_merge_weight(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + mw_p.blk_x0;
    let y = i32(gid3.y) + mw_p.blk_y0;
    if (x >= mw_p.blk_x1 || y >= mw_p.blk_y1) { return; }  // block-window guard
    let i = y * mw_p.w + x;
    let diff = mw_diff[i];
    var weight: f32;
    if (mw_p.robustness == 0.0) {
        weight = 1.0;
    } else {
        let max_diff = mw_p.noise_sd / mw_p.robustness;
        weight = clamp(1.0 - diff / max_diff, 0.0, 1.0);
    }
    mw_weight[i] = weight;
}

// ========================================================= upsample_bilinear
// Port of texture.metal:upsample_bilinear_float (verbatim; reads clamped).
// Params: in_w, in_h, out_w, out_h, scale_x, scale_y
struct UpsBLParams { in_w: i32, in_h: i32, out_w: i32, out_h: i32, scale_x: f32, scale_y: f32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       upsbl_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> upsbl_out: array<f32>;
@group(0) @binding(2) var<uniform>             upsbl_p:   UpsBLParams;

@compute @workgroup_size(8, 8)
fn upsample_bilinear(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let ox = i32(gid3.x) + upsbl_p.blk_x0;
    let oy = i32(gid3.y) + upsbl_p.blk_y0;
    if (ox >= upsbl_p.blk_x1 || oy >= upsbl_p.blk_y1) { return; }  // block-window guard (output coords)
    let x = f32(ox) / upsbl_p.scale_x;
    let y = f32(oy) / upsbl_p.scale_y;
    let epsilon = 1e-5;
    let in_w = upsbl_p.in_w;

    var i1: f32;
    var i2: f32;
    if (abs(x - round(x)) < epsilon) {
        let xr = clampu(i32(round(x)), u32(in_w));
        i1 = upsbl_in[clampu(i32(floor(y)), u32(upsbl_p.in_h)) * u32(in_w) + xr];
        i2 = upsbl_in[clampu(i32(ceil(y)),  u32(upsbl_p.in_h)) * u32(in_w) + xr];
    } else {
        let x0 = clampu(i32(floor(x)), u32(in_w));
        let x1 = clampu(i32(ceil(x)),  u32(in_w));
        let y0 = clampu(i32(floor(y)), u32(upsbl_p.in_h));
        let y1 = clampu(i32(ceil(y)),  u32(upsbl_p.in_h));
        let i11 = upsbl_in[y0 * u32(in_w) + x0];
        let i12 = upsbl_in[y1 * u32(in_w) + x0];
        let i21 = upsbl_in[y0 * u32(in_w) + x1];
        let i22 = upsbl_in[y1 * u32(in_w) + x1];
        i1 = (ceil(x) - x) * i11 + (x - floor(x)) * i21;
        i2 = (ceil(x) - x) * i12 + (x - floor(x)) * i22;
    }

    var i: f32;
    if (abs(y - round(y)) < epsilon) {
        i = i1;
    } else {
        i = (ceil(y) - y) * i1 + (y - floor(y)) * i2;
    }
    upsbl_out[oy * upsbl_p.out_w + ox] = i;
}

// ======================================================= add_texture_weighted
// Port of texture.metal:add_texture_weighted (verbatim).
// Params: w, h
struct AtwParams { w: i32, h: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       atw_t1: array<f32>;
@group(0) @binding(1) var<storage, read>       atw_t2: array<f32>;
@group(0) @binding(2) var<storage, read>       atw_wt: array<f32>;
@group(0) @binding(3) var<storage, read_write> atw_out: array<f32>;
@group(0) @binding(4) var<uniform>             atw_p:  AtwParams;

@compute @workgroup_size(8, 8)
fn add_texture_weighted(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + atw_p.blk_x0;
    let y = i32(gid3.y) + atw_p.blk_y0;
    if (x >= atw_p.blk_x1 || y >= atw_p.blk_y1) { return; }  // block-window guard
    let i = y * atw_p.w + x;
    let intensity1 = atw_t1[i];
    let intensity2 = atw_t2[i];
    let weight = atw_wt[i];
    atw_out[i] = weight * intensity2 + (1.0 - weight) * intensity1;
}

// ================================================================ accumulate
// Port of texture.metal:add_texture: out += in / n_textures.
// Params: w, h, n
struct AccParams { w: i32, h: i32, n: f32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       acc_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> acc_out: array<f32>;
@group(0) @binding(2) var<uniform>             acc_p:   AccParams;

@compute @workgroup_size(8, 8)
fn accumulate(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + acc_p.blk_x0;
    let y = i32(gid3.y) + acc_p.blk_y0;
    if (x >= acc_p.blk_x1 || y >= acc_p.blk_y1) { return; }  // block-window guard
    let i = y * acc_p.w + x;
    acc_out[i] = acc_out[i] + acc_in[i] / acc_p.n;
}

// ============================================================ convert_to_u16
// Port of texture.metal:convert_float_to_uint16 (verbatim, with factor_16bit).
// Params: w, h, white_level, factor_16bit, mosaic
struct ConvParams { w: i32, h: i32, white_level: i32, factor_16bit: i32, mosaic: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       conv_in:    array<f32>;
@group(0) @binding(1) var<storage, read>       conv_black: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_out:   array<u32>;
@group(0) @binding(3) var<uniform>             conv_p:     ConvParams;

@compute @workgroup_size(8, 8)
fn convert_to_u16(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + conv_p.blk_x0;
    let y = i32(gid3.y) + conv_p.blk_y0;
    if (x >= conv_p.blk_x1 || y >= conv_p.blk_y1) { return; }  // block-window guard
    let black_level = conv_black[u32((y % conv_p.mosaic) + conv_p.mosaic * (x % conv_p.mosaic))];
    var out_value = i32(round(f32(conv_p.factor_16bit) * (conv_in[y * conv_p.w + x] - black_level) + black_level));
    out_value = clampi(out_value, 0, min(conv_p.white_level, i32(UINT16_MAX_VAL)));
    conv_out[y * conv_p.w + x] = u32(out_value);
}

// Packed twin of convert_to_u16 for the inspector's planeToBayerU16: factor=1,
// black=0 semantics (round + clamp), but two samples packed per u32 word so
// the host readback is directly a Uint16Array — no per-sample narrowing loop.
// Params: w, h, white_level.
struct ConvPackedParams { w: i32, h: i32, white_level: i32, };
@group(0) @binding(0) var<storage, read>       packed_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> packed_out: array<u32>;
@group(0) @binding(2) var<uniform>             packed_p: ConvPackedParams;
@compute @workgroup_size(8, 8)
fn convert_to_u16_packed(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) * 2;
    let y = i32(gid3.y);
    if (x >= packed_p.w || y >= packed_p.h) { return; }
    let lim = min(packed_p.white_level, i32(UINT16_MAX_VAL));
    let v0 = u32(clampi(i32(round(packed_in[y * packed_p.w + x])), 0, lim));
    var v1 = 0u;
    if (x + 1 < packed_p.w) {
        v1 = u32(clampi(i32(round(packed_in[y * packed_p.w + x + 1])), 0, lim));
    }
    packed_out[(y * packed_p.w + x) / 2] = v0 | (v1 << 16u);
}

// ================================================================ crop
// Port of texture.metal:crop_texture (verbatim).
// Params: in_w, out_w, out_h, pad_left, pad_top
struct CropParams { in_w: i32, out_w: i32, out_h: i32, pad_left: i32, pad_top: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read>       crop_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> crop_out: array<f32>;
@group(0) @binding(2) var<uniform>             crop_p:   CropParams;

@compute @workgroup_size(8, 8)
fn crop(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let ox = i32(gid3.x) + crop_p.blk_x0;
    let oy = i32(gid3.y) + crop_p.blk_y0;
    if (ox >= crop_p.blk_x1 || oy >= crop_p.blk_y1) { return; }  // block-window guard (output coords)
    let x = ox + crop_p.pad_left;
    let y = oy + crop_p.pad_top;
    crop_out[oy * crop_p.out_w + ox] = crop_in[y * crop_p.in_w + x];
}

// ============================================================ area_pool_f32
// Area-average (fractional box) resampling of a plane to an arbitrary out_w × out_h.
// JS counterpart: viz.downsampleValues (used for small CPU-side thumbnail math).
// Params: in_w, in_h, out_w, out_h
struct PoolAParams { in_w: i32, in_h: i32, out_w: i32, out_h: i32, };
@group(0) @binding(0) var<storage, read>       pa_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> pa_out: array<f32>;
@group(0) @binding(2) var<uniform>             pa_p:   PoolAParams;

@compute @workgroup_size(8, 8)
fn area_pool_f32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= pa_p.out_w || i32(gid3.y) >= pa_p.out_h) { return; }  // exact-dispatch guard
    let ox = i32(gid3.x);
    let oy = i32(gid3.y);
    let x0 = i32(floor(f32(ox) * f32(pa_p.in_w) / f32(pa_p.out_w)));
    let x1 = max(i32(floor(f32(ox + 1) * f32(pa_p.in_w) / f32(pa_p.out_w))), x0 + 1);
    let y0 = i32(floor(f32(oy) * f32(pa_p.in_h) / f32(pa_p.out_h)));
    let y1 = max(i32(floor(f32(oy + 1) * f32(pa_p.in_h) / f32(pa_p.out_h))), y0 + 1);
    var sum = 0.0;
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            sum += pa_in[y * pa_p.in_w + x];
        }
    }
    pa_out[oy * pa_p.out_w + ox] = sum / f32((y1 - y0) * (x1 - x0));
}

// ================================================================= diff_rgba8
// Port of viz.metal:signed_difference_rgba8 + a pooled readback path: tonemap the SIGNED
// difference (gain*comp + offset - ref) to red/blue (equality = black), area-average down to
// out_w × out_h, and pack as RGBA8 u32 (r | g<<8 | b<<16 | a<<24) for a cheap readback.
// Params: in_w, in_h, out_w, out_h, gain, offset, white_point
struct Diff8Params {
    in_w: i32, in_h: i32, out_w: i32, out_h: i32,
    gain: f32, offset: f32, white_point: f32,
};
@group(0) @binding(0) var<storage, read>       d8_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       d8_comp: array<f32>;
@group(0) @binding(2) var<storage, read_write> d8_out:  array<u32>;
@group(0) @binding(3) var<uniform>             d8_p:    Diff8Params;

@compute @workgroup_size(8, 8)
fn diff_rgba8(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= d8_p.out_w || i32(gid3.y) >= d8_p.out_h) { return; }  // exact-dispatch guard
    let ox = i32(gid3.x);
    let oy = i32(gid3.y);
    let x0 = i32(floor(f32(ox) * f32(d8_p.in_w) / f32(d8_p.out_w)));
    let x1 = max(i32(floor(f32(ox + 1) * f32(d8_p.in_w) / f32(d8_p.out_w))), x0 + 1);
    let y0 = i32(floor(f32(oy) * f32(d8_p.in_h) / f32(d8_p.out_h)));
    let y1 = max(i32(floor(f32(oy + 1) * f32(d8_p.in_h) / f32(d8_p.out_h))), y0 + 1);

    // average the signed difference over the source box (averaging the tonemapped
    // channels instead would let opposite-sign residuals cancel imperfectly)
    var sum = 0.0;
    let n = f32((y1 - y0) * (x1 - x0));
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            let i = y * d8_p.in_w + x;
            sum += (d8_p.gain * d8_comp[i] + d8_p.offset) - d8_ref[i];
        }
    }
    let difference = sum / n;
    let white = max(d8_p.white_point, 1e-9);
    let red = clamp(difference / white, 0.0, 1.0);
    let blue = clamp(-difference / white, 0.0, 1.0);
    let r = u32(red * 255.0 + 0.5);
    let g = 0u;
    let b = u32(blue * 255.0 + 0.5);
    d8_out[oy * d8_p.out_w + ox] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

// ================================================================ gray_rgba8
// Port of viz.metal:gray_to_rgba8 + a pooled readback path: tonemap a single-channel plane to
// gray (value / white_point), area-average down to out_w × out_h, pack as RGBA8 u32.
// Averaging happens on the tonemapped values, exactly like gray_to_rgba8 + CPU box downsample
// of the resulting bitmap would (display-space averaging — matches the Swift pipeline).
// Params: in_w, in_h, out_w, out_h, white_point
struct Gray8Params { in_w: i32, in_h: i32, out_w: i32, out_h: i32, white_point: f32, };
@group(0) @binding(0) var<storage, read>       g8_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> g8_out: array<u32>;
@group(0) @binding(2) var<uniform>             g8_p:   Gray8Params;

@compute @workgroup_size(8, 8)
fn gray_rgba8(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= g8_p.out_w || i32(gid3.y) >= g8_p.out_h) { return; }  // exact-dispatch guard
    let ox = i32(gid3.x);
    let oy = i32(gid3.y);
    let x0 = i32(floor(f32(ox) * f32(g8_p.in_w) / f32(g8_p.out_w)));
    let x1 = max(i32(floor(f32(ox + 1) * f32(g8_p.in_w) / f32(g8_p.out_w))), x0 + 1);
    let y0 = i32(floor(f32(oy) * f32(g8_p.in_h) / f32(g8_p.out_h)));
    let y1 = max(i32(floor(f32(oy + 1) * f32(g8_p.in_h) / f32(g8_p.out_h))), y0 + 1);

    var sum = 0.0;
    let n = f32((y1 - y0) * (x1 - x0));
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            sum += clamp(g8_in[y * g8_p.in_w + x] / max(g8_p.white_point, 1e-9), 0.0, 1.0);
        }
    }
    let u = u32(clamp(sum / n, 0.0, 1.0) * 255.0 + 0.5);
    g8_out[oy * g8_p.out_w + ox] = u | (u << 8u) | (u << 16u) | (255u << 24u);
}

// =================================================================== diff_f32
// Port of viz.metal:abs_difference (incl. brightness-match gain/offset): full-resolution
// per-pixel absolute difference |ref - (gain*comp + offset)| as an f32 plane, for render-time
// statistics (mean |diff| via the sum kernels) and re-use in other render paths.
// Params: w, h, gain, offset
struct DiffFParams { w: i32, h: i32, gain: f32, offset: f32, };
@group(0) @binding(0) var<storage, read>       df_ref:  array<f32>;
@group(0) @binding(1) var<storage, read>       df_comp: array<f32>;
@group(0) @binding(2) var<storage, read_write> df_out:  array<f32>;
@group(0) @binding(3) var<uniform>             df_p:    DiffFParams;

@compute @workgroup_size(8, 8)
fn diff_f32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= df_p.w || i32(gid3.y) >= df_p.h) { return; }  // exact-dispatch guard
    let i = i32(gid3.y) * df_p.w + i32(gid3.x);
    df_out[i] = abs(df_ref[i] - (df_p.gain * df_comp[i] + df_p.offset));
}

// ============================================== sum_partials / sum_final
// Two-stage reduction replacing texture_mean()'s sum_rect_columns + sum_row +
// divide_buffer chain. Sums an array<f32> down to a single scalar.
struct SumParams { n: u32, };
@group(0) @binding(0) var<storage, read>       sum_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> sum_out: array<f32>;
@group(0) @binding(2) var<uniform>             sum_p:   SumParams;

var<workgroup> reduce_aux: array<f32, 256>;

@compute @workgroup_size(256)
fn sum_partials(@builtin(global_invocation_id) gid3: vec3<u32>,
                @builtin(local_invocation_id)  lid:  vec3<u32>,
                @builtin(workgroup_id)         wid:  vec3<u32>,
                @builtin(num_workgroups)       nw:   vec3<u32>) {
    let n = sum_p.n;
    let chunk = (n + nw.x - 1u) / nw.x;
    let start = wid.x * chunk;
    let end = min(start + chunk, n);
    var s = 0.0;
    for (var i = start + lid.x; i < end; i += 256u) { s += sum_in[i]; }
    reduce_aux[lid.x] = s;
    workgroupBarrier();
    for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
        if (lid.x < stride) { reduce_aux[lid.x] += reduce_aux[lid.x + stride]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { sum_out[wid.x] = reduce_aux[0]; }
}

@compute @workgroup_size(256)
fn sum_final(@builtin(local_invocation_id) lid: vec3<u32>,
             @builtin(global_invocation_id) gid3: vec3<u32>) {
    let n = sum_p.n;
    reduce_aux[lid.x] = 0.0;
    var s = 0.0;
    for (var i = lid.x; i < n; i += 256u) { s += sum_in[i]; }
    reduce_aux[lid.x] = s;
    workgroupBarrier();
    for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
        if (lid.x < stride) { reduce_aux[lid.x] += reduce_aux[lid.x + stride]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { sum_out[0] = reduce_aux[0]; }
}

// ===========================================================================
// ==        FREQUENCY-DOMAIN MERGE (port of burstphoto/merge/frequency)    ==
// ===========================================================================
// Buffer layouts (all planes row-major, index = y * width + x):
//  - bayer canvas (f32):     the padded frame embedded at the per-iteration offset;
//                            exactly n_tiles_merge*16 bayer px wide/high
//  - rgba plane (vec4<f32>): 2×2 bayer cells packed into one vec4 (convert_to_rgba);
//                            dims = canvas dims / 2 = n_tiles_merge * 8
//  - FT plane (vec4<f32>):   per 8×8-rgba merge tile a 16-column strip of interleaved
//                            complex vec4s — Re at even x, Im at odd x — rows = tile
//                            rows; dims (canvas_w, canvas_h/2), i.e. 2× rgba width
// This port handles uniform-exposure bursts only, so the bracketed-exposure pieces of
// the original are omitted: exposure_corr1/corr2 are 1, calculate_highlights_norm
// writes 1.0 (→ dropped), and calculate_mismatch's exposure_factor is 1.

const PI: f32 = 3.14159265358979;

// ================================================================== place_f32
// Embed (or crop) a padded frame into a larger/smaller zero-filled canvas at the given
// offset — the per-iteration placement that the Swift implementation achieves by
// preparing each frame with asymmetric padding (prepare_texture pad_left/right/top/
// bottom). Keeping the alignment warp on the shared alignment padding instead means
// inspection alignment grids stay bit-identical and are reused as-is.
// Params: src_w, src_h, out_w, out_h, ox, oy
struct PlaceParams { src_w: i32, src_h: i32, out_w: i32, out_h: i32, ox: i32, oy: i32, };
@group(0) @binding(0) var<storage, read>       place_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> place_out: array<f32>;
@group(0) @binding(2) var<uniform>             place_p:   PlaceParams;

@compute @workgroup_size(8, 8)
fn place_f32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= place_p.out_w || y >= place_p.out_h) { return; }  // exact-dispatch guard
    let sx = x - place_p.ox;
    let sy = y - place_p.oy;
    if (sx >= 0 && sx < place_p.src_w && sy >= 0 && sy < place_p.src_h) {
        place_out[y * place_p.out_w + x] = place_in[sy * place_p.src_w + sx];
    } else {
        place_out[y * place_p.out_w + x] = 0.0;
    }
}

// ================================================================== crop_rect
// Asymmetric crop of an f32 plane (out_w × out_h at offset (x0, y0)) — used for the
// final per-iteration canvas crop (pad_merge + shift margins) and the mismatch-mean
// tile rectangle (Swift: crop_texture + texture_mean).
// Params: in_w, out_w, out_h, x0, y0
struct CropRParams { in_w: i32, out_w: i32, out_h: i32, x0: i32, y0: i32, };
@group(0) @binding(0) var<storage, read>       cropr_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> cropr_out: array<f32>;
@group(0) @binding(2) var<uniform>             cropr_p:   CropRParams;

@compute @workgroup_size(8, 8)
fn crop_rect(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= cropr_p.out_w || i32(gid3.y) >= cropr_p.out_h) { return; }  // exact-dispatch guard
    let x = i32(gid3.x) + cropr_p.x0;
    let y = i32(gid3.y) + cropr_p.y0;
    cropr_out[i32(gid3.y) * cropr_p.out_w + i32(gid3.x)] = cropr_in[y * cropr_p.in_w + x];
}

// ======================================================== convert_to_rgba (freq)
// Port of texture.metal:convert_to_rgba for the merge canvas: pack each 2×2 bayer cell
// into one vec4. The Swift version's crop_merge trim is already applied by the canvas
// placement, so this is a pure repack.
// Params: in_w (canvas width), out_w, out_h
struct C4Params { in_w: i32, out_w: i32, out_h: i32, };
@group(0) @binding(0) var<storage, read>       c4_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> c4_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             c4_p:   C4Params;

@compute @workgroup_size(8, 8)
fn convert_to_rgba(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= c4_p.out_w || i32(gid3.y) >= c4_p.out_h) { return; }  // exact-dispatch guard
    let x = i32(gid3.x) * 2;
    let y = i32(gid3.y) * 2;
    let i0 = y * c4_p.in_w + x;
    c4_out[i32(gid3.y) * c4_p.out_w + i32(gid3.x)] =
        vec4<f32>(c4_in[i0], c4_in[i0 + 1], c4_in[i0 + c4_p.in_w], c4_in[i0 + c4_p.in_w + 1]);
}

// ======================================================== convert_to_bayer (freq)
// Inverse of convert_to_rgba: spread each vec4 back over its 2×2 bayer cell.
// Params: out_w (bayer canvas width)
struct CbParams { out_w: i32, };
@group(0) @binding(0) var<storage, read>       cb_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> cb_out: array<f32>;
@group(0) @binding(2) var<uniform>             cb_p:   CbParams;

@compute @workgroup_size(8, 8)
fn convert_to_bayer(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) * 2;
    let y = i32(gid3.y) * 2;
    let color = cb_in[i32(gid3.y) * (cb_p.out_w / 2) + i32(gid3.x)];
    cb_out[y * cb_p.out_w + x] = color[0];
    cb_out[y * cb_p.out_w + x + 1] = color[1];
    cb_out[(y + 1) * cb_p.out_w + x] = color[2];
    cb_out[(y + 1) * cb_p.out_w + x + 1] = color[3];
}

// ========================================================= calculate_rms_rgba
// Port of frequency.metal:calculate_rms_rgba — per-merge-tile noise estimate of the
// reference (shot-noise proxy; verbatim including the unusual normalization).
// Params: rgba_w, n_tiles_x, n_tiles_y
struct RmsParams { rgba_w: i32, n_tiles_x: i32, n_tiles_y: i32, };
@group(0) @binding(0) var<storage, read>       rms_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> rms_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             rms_p:   RmsParams;

@compute @workgroup_size(8, 8)
fn calculate_rms_rgba(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= rms_p.n_tiles_x || i32(gid3.y) >= rms_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let x0 = i32(gid3.x) * tile_size;
    let y0 = i32(gid3.y) * tile_size;
    var noise_est = vec4<f32>(0.0);
    for (var dy = 0; dy < tile_size; dy++) {
        for (var dx = 0; dx < tile_size; dx++) {
            let d = rms_in[(y0 + dy) * rms_p.rgba_w + x0 + dx];
            noise_est += d * d;
        }
    }
    noise_est = 0.25 * sqrt(noise_est) / f32(tile_size);
    rms_out[i32(gid3.y) * rms_p.n_tiles_x + i32(gid3.x)] = noise_est;
}

// ====================================================== calculate_abs_diff_rgba
// Port of frequency.metal:calculate_abs_diff_rgba (element-wise).
// Params: w, h (rgba plane dims)
struct AdParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       ad_in1: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       ad_in2: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ad_out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             ad_p:   AdParams;

@compute @workgroup_size(8, 8)
fn calculate_abs_diff_rgba(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= ad_p.w || i32(gid3.y) >= ad_p.h) { return; }  // exact-dispatch guard
    let i = gid3.y * u32(ad_p.w) + gid3.x;
    ad_out[i] = abs(ad_in1[i] - ad_in2[i]);
}

// ==================================================== calculate_mismatch_rgba
// Port of frequency.metal:calculate_mismatch_rgba — motion mismatch per merge tile:
// raised-cosine-windowed absolute difference over a 2× tile-size support, normalized by
// the tile noise estimate (uniform exposure: exposure_factor = 1).
// Params: rgba_w, rgba_h, n_tiles_x
struct MmParams { rgba_w: i32, rgba_h: i32, n_tiles_x: i32, };
@group(0) @binding(0) var<storage, read>       mm_absdiff:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       mm_rms:      array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> mm_mismatch: array<f32>;
@group(0) @binding(3) var<uniform>             mm_p:        MmParams;

@compute @workgroup_size(8, 8)
fn calculate_mismatch_rgba(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= mm_p.n_tiles_x || i32(gid3.y) >= (mm_p.rgba_h + 7) / 8) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let x0 = i32(gid3.x) * tile_size;
    let y0 = i32(gid3.y) * tile_size;
    let noise_est = mm_rms[i32(gid3.y) * mm_p.n_tiles_x + i32(gid3.x)];

    // spatial support twice the merge tile size, clamped at the frame borders
    let x_start = max(0, x0 - tile_size / 2);
    let y_start = max(0, y0 - tile_size / 2);
    let x_end = min(mm_p.rgba_w - 1, x0 + tile_size * 3 / 2) + 1;
    let y_end = min(mm_p.rgba_h - 1, y0 + tile_size * 3 / 2) + 1;
    let x_shift = -(x0 - tile_size / 2);
    let y_shift = -(y0 - tile_size / 2);

    let angle = -2.0 * PI / f32(tile_size);
    var tile_diff = vec4<f32>(0.0);
    var n_total = 0.0;
    for (var dy = y_start; dy < y_end; dy++) {
        for (var dx = x_start; dx < x_end; dx++) {
            let norm_cosine =
                (0.5 - 0.17 * cos(-angle * (f32(dx + x_shift) + 0.5))) *
                (0.5 - 0.17 * cos(-angle * (f32(dy + y_shift) + 0.5)));
            tile_diff += norm_cosine * mm_absdiff[dy * mm_p.rgba_w + dx];
            n_total += norm_cosine;
        }
    }
    tile_diff /= n_total;

    // mismatch ratio (quadratic Wiener terms deliberately not used — see the original's
    // comment); uniform exposure: sqrt(0.5*n + 0.5*n/1 + 1)
    let mismatch4 = tile_diff / sqrt(0.5 * noise_est + 0.5 * noise_est + vec4<f32>(1.0));
    let mismatch = 0.25 * (mismatch4[0] + mismatch4[1] + mismatch4[2] + mismatch4[3]);
    mm_mismatch[i32(gid3.y) * mm_p.n_tiles_x + i32(gid3.x)] = mismatch;
}

// ========================================================= normalize_mismatch
// Port of frequency.metal:normalize_mismatch — scale so the interior mean maps to 0.12
// and clamp to [0, 1]. mean_mismatch is computed on the interior tile rectangle (CPU).
// Params: n (plane elements), mean_mismatch
struct NmParams { n: u32, mean_mismatch: f32, };
@group(0) @binding(0) var<storage, read_write> nm_mismatch: array<f32>;
@group(0) @binding(1) var<uniform>             nm_p:       NmParams;

@compute @workgroup_size(64)
fn normalize_mismatch(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= nm_p.n) { return; }  // exact-dispatch guard
    var m = nm_mismatch[i];
    m *= 0.12 / (nm_p.mean_mismatch + 1e-12);
    nm_mismatch[i] = clamp(m, 0.0, 1.0);
}

// ================================================================ forward_fft
// Port of frequency.metal:forward_fft (8×8 real forward DFT with raised-cosine tile
// windowing; exploits conjugate symmetry to transform rows 0..4 and mirror the rest).
// One thread per merge tile. Params: rgba_w, ft_w, n_tiles_x, n_tiles_y
struct FftParams { rgba_w: i32, ft_w: i32, n_tiles_x: i32, n_tiles_y: i32, norm: f32, };
@group(0) @binding(0) var<storage, read>       ff_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> ff_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             ff_p:   FftParams;

@compute @workgroup_size(8, 8)
fn forward_fft(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= ff_p.n_tiles_x || i32(gid3.y) >= ff_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let m0 = i32(gid3.x) * tile_size;
    let n0 = i32(gid3.y) * tile_size;
    let ts14 = tile_size / 4;
    let ts24 = tile_size / 2;
    let ts34 = ts14 * 3;
    let angle = -2.0 * PI / f32(tile_size);

    var tmp_data: array<vec4<f32>, 16>;
    var tmp_tile: array<vec4<f32>, 80>;
    let zeros4 = vec4<f32>(0.0);

    // column-wise one-dimensional DFT along y; the input is real, so only rows 0..tile/2
    // have to be computed (the rest follows from conjugate symmetry)
    for (var dm = 0; dm < tile_size; dm += 2) {
        let m = m0 + dm;
        for (var dn = 0; dn < tile_size; dn++) {
            tmp_data[2 * dn + 0] = ff_in[(n0 + dn) * ff_p.rgba_w + m];
            tmp_data[2 * dn + 1] = ff_in[(n0 + dn) * ff_p.rgba_w + m + 1];
        }
        for (var dn = 0; dn <= tile_size / 2; dn++) {
            let n_tmp = dn * 2 * tile_size;
            var Re0 = zeros4; var Im0 = zeros4;
            var Re1 = zeros4; var Im1 = zeros4;
            for (var dy = 0; dy < tile_size; dy++) {
                // modified raised cosine window for tile blending (overlapped tiles)
                let norm_cosine0 = (0.5 - 0.5 * cos(-angle * (f32(dm) + 0.5))) * (0.5 - 0.5 * cos(-angle * (f32(dy) + 0.5)));
                let norm_cosine1 = (0.5 - 0.5 * cos(-angle * (f32(dm) + 1.5))) * (0.5 - 0.5 * cos(-angle * (f32(dy) + 0.5)));
                let coefRe = cos(angle * f32(dn * dy));
                let coefIm = sin(angle * f32(dn * dy));
                let dataRe0 = norm_cosine0 * tmp_data[2 * dy + 0];
                Re0 += coefRe * dataRe0;
                Im0 += coefIm * dataRe0;
                let dataRe1 = norm_cosine1 * tmp_data[2 * dy + 1];
                Re1 += coefRe * dataRe1;
                Im1 += coefIm * dataRe1;
            }
            tmp_tile[n_tmp + 2 * dm + 0] = Re0;
            tmp_tile[n_tmp + 2 * dm + 1] = Im0;
            tmp_tile[n_tmp + 2 * dm + 2] = Re1;
            tmp_tile[n_tmp + 2 * dm + 3] = Im1;
        }
    }

    // row-wise FFT along x (rows 0..tile/2 only); four stride-4 sub-DFTs + two butterfly
    // stages. Note the deliberate Re1/Re2 swap of the sub-DFT accumulators, matching the
    // Metal original's output bin mapping.
    for (var dn = 0; dn <= tile_size / 2; dn++) {
        let n = n0 + dn;
        for (var dm = 0; dm < tile_size; dm++) {
            tmp_data[2 * dm + 0] = tmp_tile[dn * 2 * tile_size + 2 * dm + 0];
            tmp_data[2 * dm + 1] = tmp_tile[dn * 2 * tile_size + 2 * dm + 1];
        }
        for (var dm = 0; dm < tile_size / 4; dm++) {
            let m = 2 * (m0 + dm);
            var Re0 = zeros4; var Im0 = zeros4;
            var Re1 = zeros4; var Im1 = zeros4;
            var Re2 = zeros4; var Im2 = zeros4;
            var Re3 = zeros4; var Im3 = zeros4;
            var Re00: vec4<f32>; var Re11: vec4<f32>; var Re22: vec4<f32>; var Re33: vec4<f32>;
            var Im00: vec4<f32>; var Im11: vec4<f32>; var Im22: vec4<f32>; var Im33: vec4<f32>;
            for (var dx = 0; dx < tile_size; dx += 4) {
                let coefRe = cos(angle * f32(dm * dx));
                let coefIm = sin(angle * f32(dm * dx));
                var dataRe: vec4<f32>; var dataIm: vec4<f32>;
                // DFT0
                dataRe = tmp_data[2 * dx + 0]; dataIm = tmp_data[2 * dx + 1];
                Re0 += (coefRe * dataRe - coefIm * dataIm);
                Im0 += (coefIm * dataRe + coefRe * dataIm);
                // DFT1
                dataRe = tmp_data[2 * dx + 2]; dataIm = tmp_data[2 * dx + 3];
                Re2 += (coefRe * dataRe - coefIm * dataIm);
                Im2 += (coefIm * dataRe + coefRe * dataIm);
                // DFT2
                dataRe = tmp_data[2 * dx + 4]; dataIm = tmp_data[2 * dx + 5];
                Re1 += (coefRe * dataRe - coefIm * dataIm);
                Im1 += (coefIm * dataRe + coefRe * dataIm);
                // DFT3
                dataRe = tmp_data[2 * dx + 6]; dataIm = tmp_data[2 * dx + 7];
                Re3 += (coefRe * dataRe - coefIm * dataIm);
                Im3 += (coefIm * dataRe + coefRe * dataIm);
            }

            // first butterfly
            var bRe = cos(angle * 2.0 * f32(dm));
            var bIm = sin(angle * 2.0 * f32(dm));
            Re00 = Re0 + bRe * Re1 - bIm * Im1;
            Im00 = Im0 + bIm * Re1 + bRe * Im1;
            Re22 = Re2 + bRe * Re3 - bIm * Im3;
            Im22 = Im2 + bIm * Re3 + bRe * Im3;
            bRe = cos(angle * 2.0 * f32(dm + ts14));
            bIm = sin(angle * 2.0 * f32(dm + ts14));
            Re11 = Re0 + bRe * Re1 - bIm * Im1;
            Im11 = Im0 + bIm * Re1 + bRe * Im1;
            Re33 = Re2 + bRe * Re3 - bIm * Im3;
            Im33 = Im2 + bIm * Re3 + bRe * Im3;

            // second butterfly
            bRe = cos(angle * f32(dm)); bIm = sin(angle * f32(dm));
            Re0 = Re00 + bRe * Re22 - bIm * Im22;
            Im0 = Im00 + bIm * Re22 + bRe * Im22;
            bRe = cos(angle * f32(dm + ts24)); bIm = sin(angle * f32(dm + ts24));
            Re2 = Re00 + bRe * Re22 - bIm * Im22;
            Im2 = Im00 + bIm * Re22 + bRe * Im22;
            bRe = cos(angle * f32(dm + ts14)); bIm = sin(angle * f32(dm + ts14));
            Re1 = Re11 + bRe * Re33 - bIm * Im33;
            Im1 = Im11 + bIm * Re33 + bRe * Im33;
            bRe = cos(angle * f32(dm + ts34)); bIm = sin(angle * f32(dm + ts34));
            Re3 = Re11 + bRe * Re33 - bIm * Im33;
            Im3 = Im11 + bIm * Re33 + bRe * Im33;

            ff_out[n * ff_p.ft_w + m + 0] = Re0;
            ff_out[n * ff_p.ft_w + m + 1] = Im0;
            ff_out[n * ff_p.ft_w + m + ts24 + 0] = Re1;
            ff_out[n * ff_p.ft_w + m + ts24 + 1] = Im1;
            ff_out[n * ff_p.ft_w + m + tile_size + 0] = Re2;
            ff_out[n * ff_p.ft_w + m + tile_size + 1] = Im2;
            ff_out[n * ff_p.ft_w + m + ts24 * 3 + 0] = Re3;
            ff_out[n * ff_p.ft_w + m + ts24 * 3 + 1] = Im3;

            // conjugate-symmetric rows
            if (dn > 0 && dn != tile_size / 2) {
                let n2 = n0 + tile_size - dn;
                let m20 = 2 * (m0 + min(dm, 1) * (tile_size - dm));
                let m21 = 2 * (m0 + tile_size - dm - ts14);
                let m22 = 2 * (m0 + tile_size - dm - ts24);
                let m23 = 2 * (m0 + tile_size - dm - ts14 * 3);
                ff_out[n2 * ff_p.ft_w + m20 + 0] = Re0;
                ff_out[n2 * ff_p.ft_w + m20 + 1] = -Im0;
                ff_out[n2 * ff_p.ft_w + m21 + 0] = Re1;
                ff_out[n2 * ff_p.ft_w + m21 + 1] = -Im1;
                ff_out[n2 * ff_p.ft_w + m22 + 0] = Re2;
                ff_out[n2 * ff_p.ft_w + m22 + 1] = -Im2;
                ff_out[n2 * ff_p.ft_w + m23 + 0] = Re3;
                ff_out[n2 * ff_p.ft_w + m23 + 1] = -Im3;
            }
        }
    }
}

// ================================================================ backward_fft
// Port of frequency.metal:backward_fft — exact inverse of forward_fft (up to the
// 1/(n_textures·tile²) normalization (the norm field), so each iteration's output is the
// burst average including the reference, exactly like Swift's backward_ft).
@group(0) @binding(0) var<storage, read>       bf_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> bf_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             bf_p:   FftParams;

@compute @workgroup_size(8, 8)
fn backward_fft(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= bf_p.n_tiles_x || i32(gid3.y) >= bf_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let m0 = i32(gid3.x) * tile_size;
    let n0 = i32(gid3.y) * tile_size;
    let ts14 = tile_size / 4;
    let ts24 = tile_size / 2;
    let ts34 = ts14 * 3;
    let angle = -2.0 * PI / f32(tile_size);

    var tmp_data: array<vec4<f32>, 16>;
    var tmp_tile: array<vec4<f32>, 128>;
    let zeros4 = vec4<f32>(0.0);
    let norm_factor = bf_p.norm;  // n_textures·tile_size²

    // row-wise inverse FFT along x (all tile rows)
    for (var dn = 0; dn < tile_size; dn++) {
        let n_tmp = dn * 2 * tile_size;
        for (var dm = 0; dm < tile_size; dm++) {
            tmp_data[2 * dm + 0] = bf_in[(n0 + dn) * bf_p.ft_w + 2 * (m0 + dm) + 0];
            tmp_data[2 * dm + 1] = bf_in[(n0 + dn) * bf_p.ft_w + 2 * (m0 + dm) + 1];
        }
        for (var dm = 0; dm < tile_size / 4; dm++) {
            var Re0 = zeros4; var Im0 = zeros4;
            var Re1 = zeros4; var Im1 = zeros4;
            var Re2 = zeros4; var Im2 = zeros4;
            var Re3 = zeros4; var Im3 = zeros4;
            var Re00: vec4<f32>; var Re11: vec4<f32>; var Re22: vec4<f32>; var Re33: vec4<f32>;
            var Im00: vec4<f32>; var Im11: vec4<f32>; var Im22: vec4<f32>; var Im33: vec4<f32>;
            for (var dx = 0; dx < tile_size; dx += 4) {
                let coefRe = cos(angle * f32(dm * dx));
                let coefIm = sin(angle * f32(dm * dx));
                var dataRe: vec4<f32>; var dataIm: vec4<f32>;
                // DFT0
                dataRe = tmp_data[2 * dx + 0]; dataIm = tmp_data[2 * dx + 1];
                Re0 += (coefRe * dataRe + coefIm * dataIm);
                Im0 += (coefIm * dataRe - coefRe * dataIm);
                // DFT1
                dataRe = tmp_data[2 * dx + 2]; dataIm = tmp_data[2 * dx + 3];
                Re2 += (coefRe * dataRe + coefIm * dataIm);
                Im2 += (coefIm * dataRe - coefRe * dataIm);
                // DFT2
                dataRe = tmp_data[2 * dx + 4]; dataIm = tmp_data[2 * dx + 5];
                Re1 += (coefRe * dataRe + coefIm * dataIm);
                Im1 += (coefIm * dataRe - coefRe * dataIm);
                // DFT3
                dataRe = tmp_data[2 * dx + 6]; dataIm = tmp_data[2 * dx + 7];
                Re3 += (coefRe * dataRe + coefIm * dataIm);
                Im3 += (coefIm * dataRe - coefRe * dataIm);
            }

            // first butterfly
            var bRe = cos(angle * 2.0 * f32(dm));
            var bIm = sin(angle * 2.0 * f32(dm));
            Re00 = Re0 + bRe * Re1 - bIm * Im1;
            Im00 = Im0 + bIm * Re1 + bRe * Im1;
            Re22 = Re2 + bRe * Re3 - bIm * Im3;
            Im22 = Im2 + bIm * Re3 + bRe * Im3;
            bRe = cos(angle * 2.0 * f32(dm + ts14));
            bIm = sin(angle * 2.0 * f32(dm + ts14));
            Re11 = Re0 + bRe * Re1 - bIm * Im1;
            Im11 = Im0 + bIm * Re1 + bRe * Im1;
            Re33 = Re2 + bRe * Re3 - bIm * Im3;
            Im33 = Im2 + bIm * Re3 + bRe * Im3;

            // second butterfly
            bRe = cos(angle * f32(dm)); bIm = sin(angle * f32(dm));
            Re0 = Re00 + bRe * Re22 - bIm * Im22;
            Im0 = Im00 + bIm * Re22 + bRe * Im22;
            bRe = cos(angle * f32(dm + ts24)); bIm = sin(angle * f32(dm + ts24));
            Re2 = Re00 + bRe * Re22 - bIm * Im22;
            Im2 = Im00 + bIm * Re22 + bRe * Im22;
            bRe = cos(angle * f32(dm + ts14)); bIm = sin(angle * f32(dm + ts14));
            Re1 = Re11 + bRe * Re33 - bIm * Im33;
            Im1 = Im11 + bIm * Re33 + bRe * Im33;
            bRe = cos(angle * f32(dm + ts34)); bIm = sin(angle * f32(dm + ts34));
            Re3 = Re11 + bRe * Re33 - bIm * Im33;
            Im3 = Im11 + bIm * Re33 + bRe * Im33;

            tmp_tile[n_tmp + 2 * dm + 0] = Re0;
            tmp_tile[n_tmp + 2 * dm + 1] = -Im0;
            tmp_tile[n_tmp + 2 * dm + ts24 + 0] = Re1;
            tmp_tile[n_tmp + 2 * dm + ts24 + 1] = -Im1;
            tmp_tile[n_tmp + 2 * dm + tile_size + 0] = Re2;
            tmp_tile[n_tmp + 2 * dm + tile_size + 1] = -Im2;
            tmp_tile[n_tmp + 2 * dm + ts24 * 3 + 0] = Re3;
            tmp_tile[n_tmp + 2 * dm + ts24 * 3 + 1] = -Im3;
        }
    }

    // column-wise inverse DFT along y (real output: Im discarded)
    for (var dm = 0; dm < tile_size; dm++) {
        let m = m0 + dm;
        for (var dn = 0; dn < tile_size; dn++) {
            tmp_data[2 * dn + 0] = tmp_tile[dn * 2 * tile_size + 2 * dm + 0];
            tmp_data[2 * dn + 1] = tmp_tile[dn * 2 * tile_size + 2 * dm + 1];
        }
        for (var dn = 0; dn < tile_size / 4; dn++) {
            let n = n0 + dn;
            var Re0 = zeros4; var Im0 = zeros4;
            var Re1 = zeros4; var Im1 = zeros4;
            var Re2 = zeros4; var Im2 = zeros4;
            var Re3 = zeros4; var Im3 = zeros4;
            var Re00: vec4<f32>; var Re11: vec4<f32>; var Re22: vec4<f32>; var Re33: vec4<f32>;
            var Im00: vec4<f32>; var Im11: vec4<f32>; var Im22: vec4<f32>; var Im33: vec4<f32>;
            for (var dy = 0; dy < tile_size; dy += 4) {
                let coefRe = cos(angle * f32(dn * dy));
                let coefIm = sin(angle * f32(dn * dy));
                var dataRe: vec4<f32>; var dataIm: vec4<f32>;
                // DFT0
                dataRe = tmp_data[2 * dy + 0]; dataIm = tmp_data[2 * dy + 1];
                Re0 += (coefRe * dataRe + coefIm * dataIm);
                Im0 += (coefIm * dataRe - coefRe * dataIm);
                // DFT1
                dataRe = tmp_data[2 * dy + 2]; dataIm = tmp_data[2 * dy + 3];
                Re2 += (coefRe * dataRe + coefIm * dataIm);
                Im2 += (coefIm * dataRe - coefRe * dataIm);
                // DFT2
                dataRe = tmp_data[2 * dy + 4]; dataIm = tmp_data[2 * dy + 5];
                Re1 += (coefRe * dataRe + coefIm * dataIm);
                Im1 += (coefIm * dataRe - coefRe * dataIm);
                // DFT3
                dataRe = tmp_data[2 * dy + 6]; dataIm = tmp_data[2 * dy + 7];
                Re3 += (coefRe * dataRe + coefIm * dataIm);
                Im3 += (coefIm * dataRe - coefRe * dataIm);
            }

            // first butterfly
            var bRe = cos(angle * 2.0 * f32(dn));
            var bIm = sin(angle * 2.0 * f32(dn));
            Re00 = Re0 + bRe * Re1 - bIm * Im1;
            Im00 = Im0 + bIm * Re1 + bRe * Im1;
            Re22 = Re2 + bRe * Re3 - bIm * Im3;
            Im22 = Im2 + bIm * Re3 + bRe * Im3;
            bRe = cos(angle * 2.0 * f32(dn + ts14));
            bIm = sin(angle * 2.0 * f32(dn + ts14));
            Re11 = Re0 + bRe * Re1 - bIm * Im1;
            Im11 = Im0 + bIm * Re1 + bRe * Im1;
            Re33 = Re2 + bRe * Re3 - bIm * Im3;
            Im33 = Im2 + bIm * Re3 + bRe * Im3;

            // second butterfly
            bRe = cos(angle * f32(dn)); bIm = sin(angle * f32(dn));
            Re0 = Re00 + bRe * Re22 - bIm * Im22;
            bRe = cos(angle * f32(dn + ts24)); bIm = sin(angle * f32(dn + ts24));
            Re2 = Re00 + bRe * Re22 - bIm * Im22;
            bRe = cos(angle * f32(dn + ts14)); bIm = sin(angle * f32(dn + ts14));
            Re1 = Re11 + bRe * Re33 - bIm * Im33;
            bRe = cos(angle * f32(dn + ts34)); bIm = sin(angle * f32(dn + ts34));
            Re3 = Re11 + bRe * Re33 - bIm * Im33;

            let r0 = Re0 / norm_factor;
            let r1 = Re1 / norm_factor;
            let r2 = Re2 / norm_factor;
            let r3 = Re3 / norm_factor;
            bf_out[n * bf_p.rgba_w + m] = r0;
            bf_out[(n + ts14) * bf_p.rgba_w + m] = r1;
            bf_out[(n + ts24) * bf_p.rgba_w + m] = r2;
            bf_out[(n + ts34) * bf_p.rgba_w + m] = r3;
        }
    }
}

// =================================================== merge_frequency_domain
// Port of frequency.metal:merge_frequency_domain — the core pairwise Wiener merge with
// Fourier-shift-theorem sub-pixel alignment (7×7 candidate shifts per merge tile).
// uniform exposure: uniform_exposure == 1 and highlights_norm == 1 (dropped).
// Params: ft_w, n_tiles_x, n_tiles_y, robustness_norm, read_noise, max_motion_norm
struct MfParams {
    ft_w: i32, n_tiles_x: i32, n_tiles_y: i32,
    robustness_norm: f32, read_noise: f32, max_motion_norm: f32,
};
@group(0) @binding(0) var<storage, read>       mf_ref:      array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       mf_aligned:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> mf_out:      array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       mf_rms:      array<vec4<f32>>;
@group(0) @binding(4) var<storage, read>       mf_mismatch: array<f32>;
@group(0) @binding(5) var<uniform>             mf_p:        MfParams;

@compute @workgroup_size(8, 8)
fn merge_frequency_domain(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= mf_p.n_tiles_x || i32(gid3.y) >= mf_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let m0 = i32(gid3.x) * tile_size;
    let n0 = i32(gid3.y) * tile_size;
    let tile = i32(gid3.y) * mf_p.n_tiles_x + i32(gid3.x);

    // combine estimated shot noise and read noise; normalize with tile size + robustness
    let noise_est = mf_rms[tile] + vec4<f32>(mf_p.read_noise);
    let noise_norm = noise_est * f32(tile_size) * f32(tile_size) * mf_p.robustness_norm;

    // motion norm from the mismatch texture (Liba 2019 Fig. 9f-style linear ramp)
    let mismatch = mf_mismatch[tile];
    let mismatch_weight = clamp(1.0 - 10.0 * (mismatch - 0.2), 0.0, 1.0);
    let motion_norm = clamp(mf_p.max_motion_norm - (mismatch - 0.02) * (mf_p.max_motion_norm - 1.0) / 0.15, 1.0, mf_p.max_motion_norm);

    let angle = -2.0 * PI / f32(tile_size);
    let shift_step_size = 1.0 / 6.0;

    var total_diff: array<f32, 49>;
    for (var i = 0; i < 49; i++) { total_diff[i] = 0.0; }

    // sub-pixel alignment via the Fourier shift theorem: test shifts between -0.5 and
    // +0.5 px on the per-color-channel pixel scale (-1..+1 px on the sensor scale)
    for (var dn = 0; dn < tile_size; dn++) {
        for (var dm = 0; dm < tile_size; dm++) {
            let m = 2 * (m0 + dm);
            let n = n0 + dn;
            let refRe = mf_ref[n * mf_p.ft_w + m];
            let refIm = mf_ref[n * mf_p.ft_w + m + 1];
            let alignedRe = mf_aligned[n * mf_p.ft_w + m];
            let alignedIm = mf_aligned[n * mf_p.ft_w + m + 1];
            for (var i = 0; i < 49; i++) {
                let shift_x = -0.5 + f32(i % 7) * shift_step_size;
                let shift_y = -0.5 + f32(i / 7) * shift_step_size;
                let coefRe = cos(angle * (f32(dm) * shift_x + f32(dn) * shift_y));
                let coefIm = sin(angle * (f32(dm) * shift_x + f32(dn) * shift_y));
                let aRe2 = refRe - (coefRe * alignedRe - coefIm * alignedIm);
                let aIm2 = refIm - (coefIm * alignedRe + coefRe * alignedIm);
                let w4 = aRe2 * aRe2 + aIm2 * aIm2;
                total_diff[i] += w4[0] + w4[1] + w4[2] + w4[3];
            }
        }
    }

    var best_diff = 1e20;
    var best_i = 0;
    for (var i = 0; i < 49; i++) {
        if (total_diff[i] < best_diff) { best_diff = total_diff[i]; best_i = i; }
    }
    let best_shift_x = -0.5 + f32(best_i % 7) * shift_step_size;
    let best_shift_y = -0.5 + f32(best_i / 7) * shift_step_size;

    // pairwise merge of the two tiles (Hasinoff 2016 eq. 6 / Monod 2021 eq. 10)
    for (var dn = 0; dn < tile_size; dn++) {
        for (var dm = 0; dm < tile_size; dm++) {
            let m = 2 * (m0 + dm);
            let n = n0 + dn;
            let refRe = mf_ref[n * mf_p.ft_w + m];
            let refIm = mf_ref[n * mf_p.ft_w + m + 1];
            let alignedRe = mf_aligned[n * mf_p.ft_w + m];
            let alignedIm = mf_aligned[n * mf_p.ft_w + m + 1];

            let coefRe = cos(angle * (f32(dm) * best_shift_x + f32(dn) * best_shift_y));
            let coefIm = sin(angle * (f32(dm) * best_shift_x + f32(dn) * best_shift_y));
            let aRe2 = coefRe * alignedRe - coefIm * alignedIm;
            let aIm2 = coefIm * alignedRe + coefRe * alignedIm;

            // sharper tiles (larger frequency magnitude relative to the reference) merge
            // with more weight (Delbracio 2015 eq. 3); skipped at zero frequency and for
            // mismatched tiles (uniform_exposure == 1, so the boost is active)
            var magnitude_norm = 1.0;
            if (dm + dn > 0 && mismatch < 0.3) {
                let refMag = sqrt(refRe * refRe + refIm * refIm);
                let alignedMag2 = sqrt(aRe2 * aRe2 + aIm2 * aIm2);
                let ratio_mag = (alignedMag2[0] + alignedMag2[1] + alignedMag2[2] + alignedMag2[3])
                              / (refMag[0] + refMag[1] + refMag[2] + refMag[3]);
                magnitude_norm = mismatch_weight * clamp(ratio_mag * ratio_mag * ratio_mag * ratio_mag, 0.5, 3.0);
            }

            // Wiener shrinkage weight; per-channel weights → mean of the two central
            // values (a slight robustness tweak over the publications' max)
            var weight4 = (refRe - aRe2) * (refRe - aRe2) + (refIm - aIm2) * (refIm - aIm2);
            weight4 = weight4 / (weight4 + magnitude_norm * motion_norm * noise_norm);
            let min_weight = min(weight4[0], min(weight4[1], min(weight4[2], weight4[3])));
            let max_weight = max(weight4[0], max(weight4[1], max(weight4[2], weight4[3])));
            let weight = clamp(0.5 * (weight4[0] + weight4[1] + weight4[2] + weight4[3] - min_weight - max_weight), 0.0, 1.0);

            let idx_re = n * mf_p.ft_w + m;
            mf_out[idx_re] = mf_out[idx_re] + (1.0 - weight) * aRe2 + weight * refRe;
            mf_out[idx_re + 1] = mf_out[idx_re + 1] + (1.0 - weight) * aIm2 + weight * refIm;
        }
    }
}

// ============================================ deconvolute_frequency_domain
// Port of frequency.metal:deconvolute_frequency_domain — mild frequency-dependent gain
// to correct blur from sub-pixel misalignment; weighted down for mismatched tiles and
// strong frequencies. Fixed gains for the 8×8 merge tile (the 16-table in the original
// is unreachable: tile_size_merge is pinned to 8).
@group(0) @binding(0) var<storage, read_write> dc_ft:       array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       dc_mismatch: array<f32>;
@group(0) @binding(2) var<uniform>             dc_p:        MfParams;

@compute @workgroup_size(8, 8)
fn deconvolute_frequency_domain(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= dc_p.n_tiles_x || i32(gid3.y) >= dc_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let m0 = i32(gid3.x) * tile_size;
    let n0 = i32(gid3.y) * tile_size;
    let tile = i32(gid3.y) * dc_p.n_tiles_x + i32(gid3.x);
    var cw = array<f32, 16>(0.00, 0.02, 0.04, 0.08, 0.04, 0.08, 0.04, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mismatch = dc_mismatch[tile];
    let mismatch_weight = clamp(1.0 - 10.0 * (mismatch - 0.2), 0.0, 1.0);

    let convRe0 = dc_ft[n0 * dc_p.ft_w + 2 * m0];
    let convIm0 = dc_ft[n0 * dc_p.ft_w + 2 * m0 + 1];
    let convMag0 = sqrt(convRe0 * convRe0 + convIm0 * convIm0);
    let magnitude_zero = convMag0[0] + convMag0[1] + convMag0[2] + convMag0[3];

    for (var dn = 0; dn < tile_size; dn++) {
        for (var dm = 0; dm < tile_size; dm++) {
            if (dm + dn > 0 && mismatch < 0.3) {
                let m = 2 * (m0 + dm);
                let n = n0 + dn;
                let convRe = dc_ft[n * dc_p.ft_w + m];
                let convIm = dc_ft[n * dc_p.ft_w + m + 1];
                let convMag = sqrt(convRe * convRe + convIm * convIm);
                let magnitude = convMag[0] + convMag[1] + convMag[2] + convMag[3];
                // weight 0 for ratio >= 0.05, 1 for ratio <= 0.01
                let weight = mismatch_weight * clamp(1.25 - 25.0 * magnitude / magnitude_zero, 0.0, 1.0);
                let gain = (1.0 + weight * cw[dm]) * (1.0 + weight * cw[dn]);
                let idx = n * dc_p.ft_w + m;
                dc_ft[idx] = gain * convRe;
                dc_ft[idx + 1] = gain * convIm;
            }
        }
    }
}

// ===========================================================================
// ==   HANDHELD MULTI-FRAME SUPER-RESOLUTION (Wronski et al. 2019) — merge ==
// ===========================================================================
// Port of the merge half of the SIGGRAPH 2019 paper (Sections 5.1 + 5.2): the
// alignment half reuses this repo's pyramid block matcher, refined to subpixel
// accuracy per tile by Lucas-Kanade iterations on the level-0 planes (the
// pyramid base — half-res for Bayer, mosaic-res for X-Trans), exactly as the
// paper describes (3 iterations of LK image warping).
//
// CFA generalization: every stage that touches individual mosaic samples
// (the guide's channel means, the merge gather's color lookup) is driven by
// the mosaic repeat width + the mosaic² CFA table, so Bayer 2×2 and Fujifilm
// X-Trans 6×6 bursts share one code path. The guide is one texel per
// guideBlock×guideBlock sensor block (2×2 Bayer quad / 3×3 X-Trans block —
// every 3×3 quadrant of the X-Trans cell carries all three colors) instead
// of the paper's fixed half-res quad average; the gather window (3×3 by
// default) is the smallest
// window that still contains every color for BOTH mosaics (verified for the
// X-Trans table: worst 3×3 window 1R/5G/1B), and the nearest same-color site
// of any point is within √2 px for both — the kernel σ floor's guarantee
// carries over unchanged.
//
// Deviations / clarifications (following the two public reference
// implementations — kunzmi/ImageStackAlignator and the numba/cuda re-
// implementation of the algorithm — which document where the paper is
// ambiguous or outright wrong):
//  - Kernel covariance Ω is estimated from the REFERENCE frame only (the
//    paper's fig. 2 shows per-frame tensors, but the kernels must describe
//    the structure around the resampling grid point — the reference's
//    structure — and per-frame tensors would also cost a full extra pass
//    per frame). Sampled bilinearly at the scene point per the paper.
//  - The paper's λ1/λ2 "anisotropy in [0,1]" claim is wrong (λ1 ≥ λ2 makes
//    it ≥ 1); we use the standard coherence measure A = 1 + sqrt((λ1-λ2)/(λ1+λ2))
//    and the linear selection law for k1/k2 (supplemental-material values,
//    verified by both reference implementations).
//  - Gradient structure tensor operates on a variance-stabilized (GAT) CFA-
//    cell luma of the reference, so the D_tr detail threshold is meaningful.
//  - Robustness: MONOCHROME R = s·exp(-d²/σ²) - t — one weight per pixel,
//    broadcast to all three merge channels, with d² the channel-summed
//    squared color distance on the CFA-cell RGB guide (paper eq. 5 + fig.
//    11's single mask, matching both reference implementations). An earlier
//    per-channel variant let channels disagree in poorly aligned areas and
//    produced color fringing. σ clamped from below by the noise model
//    (fitted from the burst's reference frame, see merge_superres.js), d
//    Wiener-shrunk; s from the tile-flow motion prior (eq. 7-8); 5×5 min
//    erosion (eq. 9); nearest-neighbour upsample to the merge grid.
//  - Merging (eq. 1-2): for every output pixel, the nearest samples of the
//    aligned frame in a (2·radius+1)² gather window (9 for Bayer) are
//    gathered, weighted by exp(-½dᵀΩ⁻¹d)·R̂ per channel and accumulated; the
//    reference frame joins with flow 0, R̂ = 1.

// ---------------------------------------------------------------- sr_guide
// RGB guide image (+ luma in .w) from the padded CFA plane: one guide pixel
// per block×block sensor block (block = the guide texel size — 2 for Bayer,
// 3 for X-Trans), each channel the MEAN of that color's samples in the block
// (Bayer quad: 1R/2G/1B; X-Trans 3×3 block: 2R/5G/2B on real RAF phase),
// luma = block mean. Channel roles come from the period×period CFA table
// (0=R, 1=G, 2=B) indexed by GLOBAL sensor coordinates modulo the period,
// so a guide block smaller than the CFA cell (X-Trans 3 inside the 6×6
// repeat) still labels every sample correctly — the four 3×3 quadrants of
// the X-Trans cell are two transposes of each other.
// Params: frame_w, frame_h, pad_x, pad_y, block (guide texel size),
//         period (CFA repeat width), cfa[36]
// NOTE on uniform CFA tables (SgParams/SgGParams/MgParams/LkSolverParams/
// LkLoadParams below): they are array<vec4<...>, 9>, NOT array<..., 36>.
// Uniform-address-space arrays must have a 16-byte stride (WGSL host-shareable
// layout; Safari's Metal backend enforces it and rejects the whole module
// otherwise — Chrome's Tint tolerates the tight 4-byte stride, which is how
// this shipped). The flattened contents are identical (36 scalars sequential
// across the 9 vec4s); JS callers insert pad scalars before the table so it
// starts at a 16-byte boundary in the packed buffer.
struct SgParams { frame_w: i32, frame_h: i32, pad_x: i32, pad_y: i32, block: i32, period: i32, cfa: array<vec4<i32>, 9>, };
@group(0) @binding(0) var<storage, read>       sg_plane: array<f32>;
@group(0) @binding(1) var<storage, read_write> sg_out:   array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             sg_p:     SgParams;

@compute @workgroup_size(8, 8)
fn sr_guide(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gx = i32(gid3.x);
    let gy = i32(gid3.y);
    let gw = sg_p.frame_w / sg_p.block;
    let gh = sg_p.frame_h / sg_p.block;
    if (gx >= gw || gy >= gh) { return; }
    let wp = sg_p.frame_w + 2 * sg_p.pad_x;
    let x0 = sg_p.block * gx + sg_p.pad_x;
    let y0 = sg_p.block * gy + sg_p.pad_y;
    var r = 0.0; var g = 0.0; var b = 0.0;
    var nr = 0.0; var ng = 0.0; var nb = 0.0;
    for (var ly = 0; ly < sg_p.block; ly++) {
        for (var lx = 0; lx < sg_p.block; lx++) {
            let v = sg_plane[(y0 + ly) * wp + (x0 + lx)];
            let cfaIdx = ((gy * sg_p.block + ly) % sg_p.period) * sg_p.period
                       + ((gx * sg_p.block + lx) % sg_p.period);
            let cfa4 = sg_p.cfa[cfaIdx >> 2];
            let ch = cfa4[cfaIdx & 3];
            if (ch == 0) { r += v; nr += 1.0; }
            else if (ch == 1) { g += v; ng += 1.0; }
            else { b += v; nb += 1.0; }
        }
    }
    let n = nr + ng + nb;
    sg_out[gy * gw + gx] = vec4<f32>(r / max(nr, 1.0), g / max(ng, 1.0), b / max(nb, 1.0),
                                     (r + g + b) / max(n, 1.0));
}

// ---------------------------------------------------------------- sr_guide_gat
// Variance-stabilized guide for the merge-kernel covariance: each raw CFA
// sample is transformed by the generalized Anscombe transform BEFORE the CFA
// cell average (the reference applies gat() to the raw mosaic and then
// average_bayer_quads()). The order matters: GAT-ing the cell average with the
// average's own noise fit leaves guide noise at σ = 1 in stabilized units, so
// noise-driven gradients get λ1 ≈ 4 and the kernel law's noise parameter D
// (whose transition band sits at λ1 ∈ [~0.1, ~3]) stays in the anisotropic
// detail regime exactly where there is only noise — producing random-orientation
// kernels that smear noise into topo-map contours. GAT-first gives the cell
// luma σ = 1/block (block² unit-variance samples averaged), λ1(noise) ≈ 1
// and D lands in the wide isotropic denoise regime. α/β are the fitted
// guide-noise model (σ² = α·μ + β on cell-average values); the per-sample
// model is block²× that (independent samples average down by the cell size),
// scaled on the JS side. Deviation: the reference uses calibrated per-channel
// DNG NoiseProfile values — we scale our single global fit.
// Params: frame_w, frame_h, pad_x, pad_y, block (guide texel size),
//         period (CFA repeat width), cfa[36], alpha_s, beta_s,
//         white, lut_bins — size of the gain LUT (sgg_lut); 0 disables it
struct SgGParams {
    frame_w: i32, frame_h: i32, pad_x: i32, pad_y: i32, block: i32, period: i32, cfa: array<vec4<i32>, 9>,
    alpha_s: f32, beta_s: f32, white: f32, lut_bins: i32,
};
@group(0) @binding(0) var<storage, read>       sgg_plane: array<f32>;
@group(0) @binding(1) var<storage, read_write> sgg_out:   array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             sgg_p:     SgGParams;
@group(0) @binding(3) var<storage, read>       sgg_lut:   array<f32>;

// GAT of a white-normalized raw sample: variance-stabilizing (σ ≈ 1 per sample)
fn sgg_gat(v: f32, a: f32, b: f32) -> f32 {
    return 2.0 / a * sqrt(a * v + 0.375 * a * a + b);
}

// per-brightness-bin gain on the GAT output: rescaling the noise model
// (α,β) → s·(α,β) is, to within the negligible 0.375α² term, exactly I/√s —
// so the empirical calibration of the stabilized noise level is a gain LUT
// (see merge_superres.js: bins measure the stabilized guide's residual and
// normalize it to the design σ = 0.5)
fn sgg_gain(v: f32) -> f32 {
    if (sgg_p.lut_bins < 2) { return 1.0; }
    let x = clamp(v, 0.0, 1.0) * f32(sgg_p.lut_bins - 1);
    let i0 = min(i32(x), sgg_p.lut_bins - 2);
    let f = x - f32(i0);
    let g0 = sgg_lut[i0];
    return g0 + f * (sgg_lut[i0 + 1] - g0);
}

@compute @workgroup_size(8, 8)
fn sr_guide_gat(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gx = i32(gid3.x);
    let gy = i32(gid3.y);
    let gw = sgg_p.frame_w / sgg_p.block;
    let gh = sgg_p.frame_h / sgg_p.block;
    if (gx >= gw || gy >= gh) { return; }
    let wp = sgg_p.frame_w + 2 * sgg_p.pad_x;
    let x0 = sgg_p.block * gx + sgg_p.pad_x;
    let y0 = sgg_p.block * gy + sgg_p.pad_y;
    let a = max(sgg_p.alpha_s, 4e-6);
    let b = max(sgg_p.beta_s, 4e-6);
    var r = 0.0; var g = 0.0; var bsum = 0.0; var luma = 0.0;
    var nr = 0.0; var ng = 0.0; var nb = 0.0;
    for (var ly = 0; ly < sgg_p.block; ly++) {
        for (var lx = 0; lx < sgg_p.block; lx++) {
            let v = sgg_plane[(y0 + ly) * wp + (x0 + lx)] / sgg_p.white;
            let vi = sgg_gat(v, a, b) * sgg_gain(v);
            luma += vi;
            let cfaIdx = ((gy * sgg_p.block + ly) % sgg_p.period) * sgg_p.period
                       + ((gx * sgg_p.block + lx) % sgg_p.period);
            let cfa4 = sgg_p.cfa[cfaIdx >> 2];
            let ch = cfa4[cfaIdx & 3];
            if (ch == 0) { r += vi; nr += 1.0; }
            else if (ch == 1) { g += vi; ng += 1.0; }
            else { bsum += vi; nb += 1.0; }
        }
    }
    let n = nr + ng + nb;
    sgg_out[gy * gw + gx] = vec4<f32>(r / max(nr, 1.0), g / max(ng, 1.0), bsum / max(nb, 1.0),
                                      luma / max(n, 1.0));
}

// -------------------------------------------------------------- sr_gat_check
// Calibration pass: per guide pixel, the raw quad luma μ (binning variable) and
// the stabilized guide's high-pass residual² (the empirical noise level to
// equalize). merge_superres.js reads this back, takes per-bin medians, and
// derives the gain LUT that renormalizes every bin to σ ≈ 0.5.
struct GcParams { w: i32, h: i32, white: f32, };
@group(0) @binding(0) var<storage, read>       gc_raw:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       gc_gat:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       gc_blur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gc_out:  array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             gc_p:    GcParams;

@compute @workgroup_size(8, 8)
fn sr_gat_check(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= gc_p.w || y >= gc_p.h) { return; }
    let i = y * gc_p.w + x;
    let d = gc_gat[i].w - gc_blur[i].w;
    gc_out[i] = vec4<f32>(gc_raw[i].w / gc_p.white, d * d, 0.0, 0.0);
}

// --------------------------------------------------------------- blur_rgba
// Separable binomial blur (radius 2, weights 6/4/1 like the pyramid blur) on a
// vec4 plane — used to isolate high-frequency noise for the noise-model fit.
// Params: w, h, direction (0 = x, 1 = y)
struct BrParams { w: i32, h: i32, direction: i32, };
@group(0) @binding(0) var<storage, read>       br_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> br_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             br_p:   BrParams;

@compute @workgroup_size(8, 8)
fn blur_rgba(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= br_p.w || y >= br_p.h) { return; }
    // taps at offsets -2..2 along the blur direction, binomial weights (6,4,1)
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var d = -2; d <= 2; d++) {
        var wgt = 1.0;
        let ad = abs(d);
        if (ad == 0) { wgt = 6.0; } else if (ad == 1) { wgt = 4.0; } else { wgt = 1.0; }
        let xx = select(x, clampi(x + d, 0, br_p.w - 1), br_p.direction == 0);
        let yy = select(clampi(y + d, 0, br_p.h - 1), y, br_p.direction == 0);
        acc += wgt * br_in[yy * br_p.w + xx];
        wsum += wgt;
    }
    br_out[y * br_p.w + x] = acc / wsum;
}

// -------------------------------------------------------- sr_noise_moments
// Per-guide-pixel moments for the global noise-model least-squares fit
// σ²(μ) = α·μ + β (normalized units): m0 = μ, m1 = μ², m2 = μ·n², m3 = n²,
// where μ = luma/white and n² = mean squared high-frequency residual of the
// three color channels (guide minus its blurred copy, in white-normalized²).
// Params: w, h (guide dims), white
struct Nm2Params { w: i32, h: i32, white: f32, };
@group(0) @binding(0) var<storage, read>       nm2_guide: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       nm2_blur:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> nm2_m0:    array<f32>;
@group(0) @binding(3) var<storage, read_write> nm2_m1:    array<f32>;
@group(0) @binding(4) var<storage, read_write> nm2_m2:    array<f32>;
@group(0) @binding(5) var<storage, read_write> nm2_m3:    array<f32>;
@group(0) @binding(6) var<uniform>             nm2_p:     Nm2Params;

@compute @workgroup_size(8, 8)
fn sr_noise_moments(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= nm2_p.w || y >= nm2_p.h) { return; }
    let i = y * nm2_p.w + x;
    let g = nm2_guide[i];
    let b = nm2_blur[i];
    let d = g.xyz - b.xyz;
    let n2 = dot(d, d) / 3.0 / (nm2_p.white * nm2_p.white);
    let mu = g.w / nm2_p.white;
    nm2_m0[i] = mu;
    nm2_m1[i] = mu * mu;
    nm2_m2[i] = mu * n2;
    nm2_m3[i] = n2;
}

// ---------------------------------------------------------------- sr_stats
// 3×3 (clamped) per-channel means and variances of the guide image.
// means.w = luma mean (drives the noise model's brightness); vars.w = luma
// variance (the monochrome robustness's measured σ_ms²).
// Params: w, h (guide dims)
struct StParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       st_guide: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> st_means: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> st_vars:  array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             st_p:     StParams;

@compute @workgroup_size(8, 8)
fn sr_stats(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= st_p.w || y >= st_p.h) { return; }
    var sum = vec4<f32>(0.0);
    var sum2 = vec4<f32>(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let v = st_guide[clampu(y + dy, u32(st_p.h)) * u32(st_p.w) + clampu(x + dx, u32(st_p.w))];
            sum += v;
            sum2 += v * v;
        }
    }
    let mean = sum / 9.0;
    st_means[y * st_p.w + x] = mean;
    st_vars[y * st_p.w + x] = max(sum2 / 9.0 - mean * mean, vec4<f32>(0.0));
}

// ---------------------------------------------------------------- sr_tensor
// Merge-kernel covariance Ω per guide pixel, from the reference's
// variance-stabilized (GAT'd) guide produced by sr_guide_gat — gradients by
// 2×2 forward differencing (the paper's "3×3 color window" four gradient
// values), structure tensor summed over the 2×2 gradient neighborhood, then
// the supplemental-material kernel law. Output vec4 = (Ωxx, Ωyy, Ωxy, 0) in
// guide-px² units (pixel sigmas squared).
// Params: w, h (guide dims),
//         k_detail, k_denoise, d_th, d_tr, k_stretch, k_shrink, w_min,
//         grad_scale — 2/guideBlock: guide-texel gradients are scene gradients
//         per (guideBlock sensor px); scaling by 2/guideBlock puts them in
//         the Bayer per-2-sensor-px units the kernel law's D thresholds are
//         tuned for, so the same scene structure yields the same λ1 → same D
//         → same Ω on any mosaic (1.0 for Bayer — a no-op). Without it,
//         X-Trans gradients are smaller per texel (3-px texels), λ1 lands
//         low and the detail/denoise law widens every kernel relative to
//         the CFA geometry.
struct TxParams {
    w: i32, h: i32,
    k_detail: f32, k_denoise: f32, d_th: f32, d_tr: f32, k_stretch: f32, k_shrink: f32, w_min: f32,
    grad_scale: f32,
};
@group(0) @binding(0) var<storage, read>       tx_guide: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> tx_out:   array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             tx_p:     TxParams;

fn tx_gat(guide: ptr<storage, array<vec4<f32>>, read>, w: i32, h: i32, xx: i32, yy: i32) -> f32 {
    return (*guide)[clampu(yy, u32(h)) * u32(w) + clampu(xx, u32(w))].w;
}

@compute @workgroup_size(8, 8)
fn sr_tensor(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= tx_p.w || y >= tx_p.h) { return; }

    // corner gradients of the 2×2 window around (x, y): forward x-difference
    // averaged over two rows, forward y-difference averaged over two columns,
    // scaled into Bayer-equivalent units (grad_scale = 2/mosaic; 1.0 for Bayer)
    let gs = tx_p.grad_scale;
    let gxm = gs * (0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y - 1) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y - 1))
             + 0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y)));
    let gxp = gs * (0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x + 1, y - 1) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y - 1))
             + 0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x + 1, y) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y)));
    let gym = gs * (0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y - 1))
             + 0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y - 1)));
    let gyp = gs * (0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y + 1) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x - 1, y))
             + 0.5 * (tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y + 1) - tx_gat(&tx_guide, tx_p.w, tx_p.h, x, y)));

    // structure tensor over the four corner gradients (paper's "3×3 color
    // window → four different horizontal and vertical gradient values")
    var a11 = 0.0; var a22 = 0.0; var a12 = 0.0;
    var gx = gxm; var gy = gym;   // corner (x-1, y-1)
    a11 += gx * gx; a22 += gy * gy; a12 += gx * gy;
    gx = gxp; gy = gym;           // corner (x, y-1)
    a11 += gx * gx; a22 += gy * gy; a12 += gx * gy;
    gx = gxm; gy = gyp;           // corner (x-1, y)
    a11 += gx * gx; a22 += gy * gy; a12 += gx * gy;
    gx = gxp; gy = gyp;           // corner (x, y)
    a11 += gx * gx; a22 += gy * gy; a12 += gx * gy;

    // eigen-decomposition (closed form), dominant eigenvalue λ1 first
    let help = sqrt((a22 - a11) * (a22 - a11) + 4.0 * a12 * a12);
    let l1 = 0.5 * (a11 + a22 + help);
    let l2 = 0.5 * (a11 + a22 - help);
    // dominant eigenvector (gradient direction), normalized. Two equivalent
    // closed forms exist — (2a12, a22−a11+help) and (a11−a22+help, 2a12) — and each
    // degenerates to (0, ±ε) for one axis ordering (e.g. √(a11²) ≠ a11 by an ulp
    // when a12 = a22 = 0), which would silently flip the orientation. Pick the
    // form whose leading component is provably ≥ |a11 − a22| > 0.
    var ec: f32; var es: f32;
    if (a22 >= a11) { ec = 2.0 * a12; es = (a22 - a11) + help; }
    else { ec = (a11 - a22) + help; es = 2.0 * a12; }
    let enorm = sqrt(ec * ec + es * es);
    if (enorm > 0.0) { ec = ec / enorm; es = es / enorm; } else { ec = 1.0; es = 0.0; } // isotropic → (1,0)

    // kernel law (supplemental material, linear selection law; the paper's
    // λ1/λ2 ∈ [0,1] claim is a typo — coherence measure A = 1 + sqrt((λ1-λ2)/(λ1+λ2)) ∈ [1,2])
    let trace = a11 + a22;
    var coh = 0.0;
    if (trace > 1e-12) { coh = sqrt(max(l1 - l2, 0.0) / trace); }
    let A = 1.0 + coh;
    let D = clamp(1.0 - sqrt(max(l1, 0.0)) / tx_p.d_tr + tx_p.d_th, 0.0, 1.0);
    var k1 = tx_p.k_detail * ((1.0 - D) * ((2.0 - A) + (A - 1.0) / tx_p.k_shrink) + D * tx_p.k_denoise);
    var k2 = tx_p.k_detail * ((1.0 - D) * ((2.0 - A) + (A - 1.0) * tx_p.k_stretch) + D * tx_p.k_denoise);
    // σ floor: the nearest site of EVERY CFA color lies within √2 px of any scene
    // point, so a kernel never narrower than w_min guarantees every frame feeds
    // every channel (a 1×1 kernel leaves channels with zero support wherever the
    // frames' nearest sites share a color → complementary-color lattice; a σ
    // below ~0.1 px underflows exp(−d²/2σ²) to 0 in f32 for the same reason).
    k1 = max(k1, tx_p.w_min);
    k2 = max(k2, tx_p.w_min);

    // Ω = k1²·e1e1ᵀ + k2²·e2e2ᵀ with e1 = (ec, es) the DOMINANT (gradient,
    // across-edge) direction — k1 carries 1/k_shrink (narrow ACROSS the edge so
    // samples on the far side are excluded), k2 carries k_stretch (wide ALONG
    // the edge so same-side samples are averaged); e2 = (-es, ec) is tangential.
    let e1x = ec; let e1y = es;
    let e2x = -es; let e2y = ec;
    let oxx = k1 * k1 * e1x * e1x + k2 * k2 * e2x * e2x;
    let oyy = k1 * k1 * e1y * e1y + k2 * k2 * e2y * e2y;
    let oxy = k1 * k1 * e1x * e1y + k2 * k2 * e2x * e2y;
    tx_out[y * tx_p.w + x] = vec4<f32>(oxx, oyy, oxy, 0.0);
}

// ----------------------------------------------------------------- sr_grad
// Central-difference gradients of the reference's level-0 plane (LK input).
// Output vec4 = (gx, gy, 0, 0). Params: w, h (level-0 dims)
struct GrParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       gr_img: array<f32>;
@group(0) @binding(1) var<storage, read_write> gr_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             gr_p:   GrParams;

@compute @workgroup_size(8, 8)
fn sr_grad(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= gr_p.w || y >= gr_p.h) { return; }
    let xm = clampi(x - 1, 0, gr_p.w - 1);
    let xp = clampi(x + 1, 0, gr_p.w - 1);
    let ym = clampi(y - 1, 0, gr_p.h - 1);
    let yp = clampi(y + 1, 0, gr_p.h - 1);
    let gx = 0.5 * (gr_img[y * gr_p.w + xp] - gr_img[y * gr_p.w + xm]);
    let gy = 0.5 * (gr_img[yp * gr_p.w + x] - gr_img[ym * gr_p.w + x]);
    gr_out[y * gr_p.w + x] = vec4<f32>(gx, gy, 0.0, 0.0);
}

// -------------------------------------------------------------- sr_hessian
// Per-tile LK Hessian H = Σ ∇∇ᵀ over the tile window (precomputed once from
// the reference gradients; constant across frames and LK iterations).
// Output vec4 = (Hxx, Hxy, Hyy, 0).
// Params: grad_w, grad_h (level-0 dims), n_tiles_x, n_tiles_y, tile (level-0 px)
struct HeParams { grad_w: i32, grad_h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32, };
@group(0) @binding(0) var<storage, read>       he_grad: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> he_out:  array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             he_p:    HeParams;

@compute @workgroup_size(8, 8)
fn sr_hessian(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= he_p.n_tiles_x || ty >= he_p.n_tiles_y) { return; }
    let ht = he_p.tile / 2;
    var hxx = 0.0; var hyy = 0.0; var hxy = 0.0;
    for (var dy = 0; dy < he_p.tile; dy++) {
        for (var dx = 0; dx < he_p.tile; dx++) {
            let g = he_grad[(ty * ht + dy) * he_p.grad_w + (tx * ht + dx)];
            hxx += g.x * g.x;
            hyy += g.y * g.y;
            hxy += g.x * g.y;
        }
    }
    he_out[ty * he_p.n_tiles_x + tx] = vec4<f32>(hxx, hxy, hyy, 0.0);
}

// ----------------------------------------------------- sr_grid_i32_to_f32
// Cast an integer alignment grid (vec2<i32>, level-0 px) to float texels,
// scaled into LK-plane px (2 for X-Trans: 6-px level-0 → 3-px LK plane;
// 1 for Bayer where the two coincide).
// Params: n (texel count — exact-dispatch guard, like every other kernel)
struct GiParams { n: u32, scale: f32, };
@group(0) @binding(0) var<storage, read>       gi_in:  array<vec2<i32>>;
@group(0) @binding(1) var<storage, read_write> gi_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform>             gi_p:   GiParams;

@compute @workgroup_size(64)
fn sr_grid_i32_to_f32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (gid3.x >= gi_p.n) { return; }  // exact-dispatch guard — without it, whole
    // workgroups write past the grid and WebGPU clamps those writes back INTO the
    // buffer, corrupting neighboring texels (seen as 1.06e9-valued flow texels)
    gi_out[gid3.x] = vec2<f32>(gi_in[gid3.x]) * gi_p.scale;
}

// Float-input twin of sr_grid_i32_to_f32: scale a float alignment grid
// (e.g. a mesh-warped session grid with sub-texel precision) into LK-plane
// px without an integer round-trip.
struct GfParams { n: u32, scale: f32, };
@group(0) @binding(0) var<storage, read>       gf_in:  array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> gf_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform>             gf_p:   GfParams;

@compute @workgroup_size(64)
fn sr_grid_f32_to_f32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (gid3.x >= gf_p.n) { return; }  // exact-dispatch guard (see sr_grid_i32_to_f32)
    gf_out[gid3.x] = gf_in[gid3.x] * gf_p.scale;
}

// ============================================ reduce_artifacts_tile_border
// Port of frequency.metal:reduce_artifacts_tile_border — clamp negative (sub-black)
// values and blend tile-border pixels with the reference via the raised cosine window.
// Params: rgba_w, n_tiles_x, n_tiles_y, black0..3 (reference black levels)
struct RabParams { rgba_w: i32, n_tiles_x: i32, n_tiles_y: i32, black0: f32, black1: f32, black2: f32, black3: f32, };
@group(0) @binding(0) var<storage, read_write> rab_out: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       rab_ref: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             rab_p:   RabParams;

@compute @workgroup_size(8, 8)
fn reduce_artifacts_tile_border(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (i32(gid3.x) >= rab_p.n_tiles_x || i32(gid3.y) >= rab_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile_size = 8;
    let x0 = i32(gid3.x) * tile_size;
    let y0 = i32(gid3.y) * tile_size;
    let min_values = vec4<f32>(rab_p.black0 - 1.0, rab_p.black1 - 1.0, rab_p.black2 - 1.0, rab_p.black3 - 1.0);
    let max_values = vec4<f32>(UINT16_MAX_VAL);
    let angle = -2.0 * PI / f32(tile_size);

    for (var dy = 0; dy < tile_size; dy++) {
        for (var dx = 0; dx < tile_size; dx++) {
            let x = x0 + dx;
            let y = y0 + dy;
            let norm_cosine = (0.5 - 0.5 * cos(-angle * (f32(dx) + 0.5))) * (0.5 - 0.5 * cos(-angle * (f32(dy) + 0.5)));
            let idx = y * rab_p.rgba_w + x;
            var pixel_value = rab_out[idx];
            pixel_value = clamp(pixel_value, norm_cosine * min_values, max_values);
            if (dx == 0 || dx == tile_size - 1 || dy == 0 || dy == tile_size - 1) {
                pixel_value = 0.5 * (norm_cosine * rab_ref[idx] + pixel_value);
            }
            rab_out[idx] = pixel_value;
        }
    }
}

// -------------------------------------------------------------------- sr_lk
// One Lucas-Kanade iteration per tile (forward-additive, reference gradients
// as the derivative approximation — the paper's "refine the block matching
// alignment vectors by three iterations of Lucas-Kanade optical flow image
// warping"). residual = ref − warp(comp, flow) sampled bilinearly;
// Δ = H⁻¹·Σ ∇ref·residual, clamped to ±clamp_px LK-plane px per iteration
// (callers pass the ratio alignment-downscale/LK-plane-scale so the sensor-px
// correction range matches the old level-0 clamp: ±6 sensor px on X-Trans);
// flow += Δ.
// Params: w, h (LK-plane dims), n_tiles_x, n_tiles_y, tile (LK-plane px)
struct LkParams { w: i32, h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32, clamp_px: f32, };
@group(0) @binding(0) var<storage, read>       lk_ref:      array<f32>;
@group(0) @binding(1) var<storage, read>       lk_mov:      array<f32>;
@group(0) @binding(2) var<storage, read>       lk_grad:     array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       lk_hess:     array<vec4<f32>>;
@group(0) @binding(4) var<storage, read>       lk_flow_in:  array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> lk_flow_out: array<vec2<f32>>;
@group(0) @binding(6) var<uniform>             lk_p:        LkParams;

fn lk_sample(img: ptr<storage, array<f32>, read>, w: i32, h: i32, x: f32, y: f32) -> f32 {
    let x0 = clampi(i32(floor(x)), 0, w - 1);
    let y0 = clampi(i32(floor(y)), 0, h - 1);
    let x1 = clampi(x0 + 1, 0, w - 1);
    let y1 = clampi(y0 + 1, 0, h - 1);
    let fx = clamp(x - f32(x0), 0.0, 1.0);
    let fy = clamp(y - f32(y0), 0.0, 1.0);
    let a = (*img)[y0 * w + x0];
    let b = (*img)[y0 * w + x1];
    let c = (*img)[y1 * w + x0];
    let d = (*img)[y1 * w + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

@compute @workgroup_size(8, 8)
fn sr_lk(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= lk_p.n_tiles_x || ty >= lk_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile = lk_p.tile;
    let tile_idx = ty * lk_p.n_tiles_x + tx;
    let flow = lk_flow_in[tile_idx];
    let h = lk_hess[tile_idx];
    let x0 = tx * (tile / 2);
    let y0 = ty * (tile / 2);
    var bx = 0.0;
    var by = 0.0;
    for (var dy = 0; dy < tile; dy++) {
        for (var dx = 0; dx < tile; dx++) {
            let px = x0 + dx;
            let py = y0 + dy;
            let warped = lk_sample(&lk_mov, lk_p.w, lk_p.h, f32(px) + flow.x, f32(py) + flow.y);
            let res = lk_ref[py * lk_p.w + px] - warped;
            let g = lk_grad[py * lk_p.w + px];
            bx += g.x * res;
            by += g.y * res;
        }
    }
    // Δ solves H·Δ = b (the +1e-6 guard keeps flat tiles bounded,
    // Δ clamped to ±clamp_px plane px per iteration)
    let hxx = h.x;
    let hyy = h.z;
    let hxy = h.y;
    let det = hxx * hyy - hxy * hxy + 1e-6;
    let ddx = clamp((hyy * bx - hxy * by) / det, -lk_p.clamp_px, lk_p.clamp_px);
    let ddy = clamp((hxx * by - hxy * bx) / det, -lk_p.clamp_px, lk_p.clamp_px);
    lk_flow_out[tile_idx] = flow + vec2<f32>(ddx, ddy);
}

// ----------------------------------------------------- sr_lk_prior_slope
// Slope-adjusted twin of sr_lk ('pyramid+temporalPrior' LK refinement): the
// per-tile warp model is flow + G·(x−center), where G is the temporal
// prior's local flow gradient (host-computed, LK px per LK px, vec4 per
// tile: [dPx/dx, dPx/dy, dPy/dx, dPy/dy]). The unknown stays the tile
// translation, so the normal equations are sr_lk's unchanged — the prior
// contributes its deformation SHAPE inside the window, never a value
// penalty (see temporalPrior.js for the conditioning rationale). Zero
// gradients reproduce sr_lk's samples exactly (modulo fp association).
// Params: w, h (LK-plane dims), n_tiles_x, n_tiles_y, tile (LK-plane px)
struct LkPsParams { w: i32, h: i32, n_tiles_x: i32, n_tiles_y: i32, tile: i32, clamp_px: f32, };
@group(0) @binding(0) var<storage, read>       lkps_ref:      array<f32>;
@group(0) @binding(1) var<storage, read>       lkps_mov:      array<f32>;
@group(0) @binding(2) var<storage, read>       lkps_grad:     array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       lkps_hess:     array<vec4<f32>>;
@group(0) @binding(4) var<storage, read>       lkps_pgrad:    array<vec4<f32>>;
@group(0) @binding(5) var<storage, read>       lkps_flow_in:  array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> lkps_flow_out: array<vec2<f32>>;
@group(0) @binding(7) var<uniform>             lkps_p:        LkPsParams;

@compute @workgroup_size(8, 8)
fn sr_lk_prior_slope(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= lkps_p.n_tiles_x || ty >= lkps_p.n_tiles_y) { return; }  // exact-dispatch guard
    let tile = lkps_p.tile;
    let tile_idx = ty * lkps_p.n_tiles_x + tx;
    let flow = lkps_flow_in[tile_idx];
    let h = lkps_hess[tile_idx];
    let g = lkps_pgrad[tile_idx];
    let x0 = tx * (tile / 2);
    let y0 = ty * (tile / 2);
    let cx = f32(x0) + f32(tile) * 0.5;
    let cy = f32(y0) + f32(tile) * 0.5;
    var bx = 0.0;
    var by = 0.0;
    for (var dy = 0; dy < tile; dy++) {
        for (var dx = 0; dx < tile; dx++) {
            let px = x0 + dx;
            let py = y0 + dy;
            let ox = f32(px) - cx;
            let oy = f32(py) - cy;
            let warped = lk_sample(&lkps_mov, lkps_p.w, lkps_p.h,
                f32(px) + flow.x + g.x * ox + g.y * oy,
                f32(py) + flow.y + g.z * ox + g.w * oy);
            let res = lkps_ref[py * lkps_p.w + px] - warped;
            let gr = lkps_grad[py * lkps_p.w + px];
            bx += gr.x * res;
            by += gr.y * res;
        }
    }
    let hxx = h.x;
    let hyy = h.z;
    let hxy = h.y;
    let det = hxx * hyy - hxy * hxy + 1e-6;
    let ddx = clamp((hyy * bx - hxy * by) / det, -lkps_p.clamp_px, lkps_p.clamp_px);
    let ddy = clamp((hxx * by - hxy * bx) / det, -lkps_p.clamp_px, lkps_p.clamp_px);
    lkps_flow_out[tile_idx] = flow + vec2<f32>(ddx, ddy);
}

// -------------------------------------------------------------- ga_eval / ga_normal
// GPU twin of the CPU global-affine estimator's per-iteration evaluate():
// batched over a chunk of comparison frames (gid.y = frame in chunk), all
// sharing one sample table (u, v, refVal per sample; the reference is common).
// Comparison guide planes are packed side-by-side into one wide buffer
// (packedW = w * nChunk; frame f starts at x = f*w in each row), so one
// dispatch covers the chunk. Params per frame: 7 floats + pad (stride 8).
// ga_eval writes residuals (NaN = invalid: out of bounds / saturated comp /
// inactive frame) and a 512-bin sqrt-scaled |r| histogram per frame (the
// host derives the robust median/MAD from it — bin b covers
// sqrt(|r|) in [b/511, (b+1)/511), fine resolution near the median).
// ga_normal reduces per-workgroup partials: full 7x7 H (49) + g (7) + cost
// sums (huber cost sum, sum sq, inliers, valid) = 60 floats; mode 0 computes
// only the cost sums (trial evaluation), mode 1 also H/g (collect).
struct GaEvalParams { packed_w: i32, w: i32, h: i32, n_samples: u32, saturation: f32, };
@group(0) @binding(0) var<storage, read>       gae_comp:     array<f32>;
@group(0) @binding(1) var<storage, read>       gae_samples:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       gae_params:   array<f32>;
@group(0) @binding(3) var<storage, read>       gae_flags:    array<f32>;
@group(0) @binding(4) var<storage, read_write> gae_res:      array<f32>;
@group(0) @binding(5) var<storage, read_write> gae_hist:     array<atomic<u32>>;
@group(0) @binding(6) var<uniform>             gae_p:        GaEvalParams;

fn ga_px(img: ptr<storage, array<f32>, read>, packed_w: i32, base: i32, x: i32, y: i32) -> f32 {
    return (*img)[y * packed_w + base + x];
}

@compute @workgroup_size(256)
fn ga_eval(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let s = gid3.x;
    let f = gid3.y;
    if (s >= gae_p.n_samples) { return; }
    let idx = f * gae_p.n_samples + s;
    // Invalid-sample sentinel: a large finite value (Tint rejects NaN bitcasts).
    let nan = 1e30;
    if (gae_flags[f] < 0.5) { gae_res[idx] = nan; return; }
    let po = f * 8u;
    let smp = gae_samples[s];
    let qx = gae_params[po + 0u] * smp.x + gae_params[po + 1u] * smp.y + gae_params[po + 2u];
    let qy = gae_params[po + 3u] * smp.x + gae_params[po + 4u] * smp.y + gae_params[po + 5u];
    let w = gae_p.w;
    let h = gae_p.h;
    if (qx < 1.0 || qy < 1.0 || qx > f32(w - 2) || qy > f32(h - 2)) { gae_res[idx] = nan; return; }
    let x0 = i32(floor(qx));
    let y0 = i32(floor(qy));
    let fx = qx - f32(x0);
    let fy = qy - f32(y0);
    let base = i32(f) * w;
    let pw = gae_p.packed_w;
    let a = ga_px(&gae_comp, pw, base, x0, y0);
    let b = ga_px(&gae_comp, pw, base, x0 + 1, y0);
    let c = ga_px(&gae_comp, pw, base, x0, y0 + 1);
    let d = ga_px(&gae_comp, pw, base, x0 + 1, y0 + 1);
    let comp = mix(mix(a, b, fx), mix(c, d, fx), fy);
    if (comp >= gae_p.saturation) { gae_res[idx] = nan; return; }
    let r = comp + gae_params[po + 6u] - smp.z;
    gae_res[idx] = r;
    let bin = min(511u, u32(sqrt(abs(r)) * 511.0));
    atomicAdd(&gae_hist[f * 512u + bin], 1u);
}

struct GaNormParams { packed_w: i32, w: i32, h: i32, n_samples: u32, samples_per_wg: u32, mode: u32, n_wg: u32, };
@group(0) @binding(0) var<storage, read>       gan_comp:     array<f32>;
@group(0) @binding(1) var<storage, read>       gan_samples:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       gan_res:      array<f32>;
@group(0) @binding(3) var<storage, read>       gan_params:   array<f32>;
@group(0) @binding(4) var<storage, read>       gan_sigmas:   array<f32>;
@group(0) @binding(5) var<storage, read>       gan_flags:    array<f32>;
@group(0) @binding(6) var<storage, read_write> gan_partials: array<f32>;
@group(0) @binding(7) var<uniform>             gan_p:        GaNormParams;

var<workgroup> ga_red: array<f32, 256>;

// Bilinear sample of the comp plane's central-difference gradients at (x, y),
// matching the CPU estimator's gradients() planes (clamped neighbours,
// divided by the actual index span).
fn ga_grad(img: ptr<storage, array<f32>, read>, packed_w: i32, base: i32,
           w: i32, h: i32, x: f32, y: f32) -> vec2<f32> {
    let x0 = clampi(i32(floor(x)), 0, w - 1);
    let y0 = clampi(i32(floor(y)), 0, h - 1);
    let x1 = clampi(x0 + 1, 0, w - 1);
    let y1 = clampi(y0 + 1, 0, h - 1);
    let fx = clamp(x - f32(x0), 0.0, 1.0);
    let fy = clamp(y - f32(y0), 0.0, 1.0);
    var g00 = vec2<f32>(0.0);
    var g10 = vec2<f32>(0.0);
    var g01 = vec2<f32>(0.0);
    var g11 = vec2<f32>(0.0);
    for (var corner = 0u; corner < 4u; corner++) {
        let ix = select(x1, x0, corner == 0u || corner == 2u);
        let iy = select(y1, y0, corner < 2u);
        let xm = max(ix - 1, 0);
        let xp = min(ix + 1, w - 1);
        let ym = max(iy - 1, 0);
        let yp = min(iy + 1, h - 1);
        let g = vec2<f32>(
            (ga_px(img, packed_w, base, xp, iy) - ga_px(img, packed_w, base, xm, iy)) / f32(xp - xm),
            (ga_px(img, packed_w, base, ix, yp) - ga_px(img, packed_w, base, ix, ym)) / f32(yp - ym));
        if (corner == 0u) { g00 = g; }
        if (corner == 1u) { g10 = g; }
        if (corner == 2u) { g01 = g; }
        if (corner == 3u) { g11 = g; }
    }
    return mix(mix(g00, g10, fx), mix(g01, g11, fx), fy);
}

@compute @workgroup_size(256)
fn ga_normal(@builtin(global_invocation_id) gid3: vec3<u32>,
             @builtin(local_invocation_id)  lid:  vec3<u32>,
             @builtin(workgroup_id)         wid:  vec3<u32>) {
    let f = wid.y;
    let wg = wid.x;
    var acc: array<f32, 60>;
    for (var c = 0u; c < 60u; c++) { acc[c] = 0.0; }
    if (gan_flags[f] >= 0.5) {
        let k = gan_sigmas[f * 2u + 1u];
        let po = f * 8u;
        let base = i32(f) * gan_p.w;
        let start = wg * gan_p.samples_per_wg;
        let end = min(start + gan_p.samples_per_wg, gan_p.n_samples);
        var s = start + lid.x;
        loop {
            if (s >= end) { break; }
            let r = gan_res[f * gan_p.n_samples + s];
            if (abs(r) < 1e29) {  // valid (1e30 sentinel = inactive/out-of-bounds/saturated)
                let ar = abs(r);
                acc[56] += select(k * (ar - 0.5 * k), 0.5 * r * r, ar <= k);
                acc[57] += r * r;
                acc[58] += select(0.0, 1.0, ar <= k);
                acc[59] += 1.0;
                if (gan_p.mode == 1u) {
                    let smp = gan_samples[s];
                    let u = smp.x;
                    let v = smp.y;
                    let qx = gan_params[po + 0u] * u + gan_params[po + 1u] * v + gan_params[po + 2u];
                    let qy = gan_params[po + 3u] * u + gan_params[po + 4u] * v + gan_params[po + 5u];
                    let g = ga_grad(&gan_comp, gan_p.packed_w, base, gan_p.w, gan_p.h, qx, qy);
                    let wgt = select(k / ar, 1.0, ar <= k);
                    var J: array<f32, 7>;
                    J[0] = g.x * u; J[1] = g.x * v; J[2] = g.x;
                    J[3] = g.y * u; J[4] = g.y * v; J[5] = g.y;
                    J[6] = 1.0;
                    for (var i = 0u; i < 7u; i++) {
                        acc[49u + i] += wgt * J[i] * r;
                        for (var j = 0u; j < 7u; j++) {
                            acc[i * 7u + j] += wgt * J[i] * J[j];
                        }
                    }
                }
            }
            s += 256u;
        }
    }
    // Per-component workgroup reduction into the partials row for (frame, wg).
    let out_base = (f * gan_p.n_wg + wg) * 60u;
    for (var c = 0u; c < 60u; c++) {
        ga_red[lid.x] = acc[c];
        workgroupBarrier();
        for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
            if (lid.x < stride) { ga_red[lid.x] += ga_red[lid.x + stride]; }
            workgroupBarrier();
        }
        if (lid.x == 0u) { gan_partials[out_base + c] = ga_red[0]; }
        workgroupBarrier();
    }
}

// ----------------------------------------------------------- sr_highpass
// out = in − blurred (host supplies the blurred plane): the high-pass
// alignment plane. LK on high-pass content cannot be pulled by
// low-frequency brightness structure (bokeh balls, vignette, slow
// illumination drift) — only edges/texture constrain the flow.
// Params: w, h
struct HpParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       hp_in:   array<f32>;
@group(0) @binding(1) var<storage, read>       hp_blur: array<f32>;
@group(0) @binding(2) var<storage, read_write> hp_out:  array<f32>;
@group(0) @binding(3) var<uniform>             hp_p:    HpParams;

@compute @workgroup_size(8, 8)
fn sr_highpass(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= hp_p.w || y >= hp_p.h) { return; }
    let i = y * hp_p.w + x;
    hp_out[i] = hp_in[i] - hp_blur[i];
}

// -------------------------------------------------------------- sr_motion_s
// Motion prior (paper eq. 7-8): per tile, M = span of the flow over the 3×3
// tile neighborhood; s = s_motion if M > M_th else s_static. Stored as vec2
// (s, M) so other stages can reuse the same grid lookup.
// Params: n_tiles_x, n_tiles_y, m_th, s_static, s_motion
struct MsParams { n_tiles_x: i32, n_tiles_y: i32, m_th: f32, s_static: f32, s_motion: f32, };
@group(0) @binding(0) var<storage, read>       ms_flow: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> ms_out:  array<vec2<f32>>;
@group(0) @binding(2) var<uniform>             ms_p:    MsParams;

@compute @workgroup_size(8, 8)
fn sr_motion_s(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let tx = i32(gid3.x);
    let ty = i32(gid3.y);
    if (tx >= ms_p.n_tiles_x || ty >= ms_p.n_tiles_y) { return; }  // exact-dispatch guard
    var minx = 1e30; var miny = 1e30; var maxx = -1e30; var maxy = -1e30;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cx = clampi(tx + dx, 0, ms_p.n_tiles_x - 1);
            let cy = clampi(ty + dy, 0, ms_p.n_tiles_y - 1);
            let f = ms_flow[cy * ms_p.n_tiles_x + cx];
            minx = min(minx, f.x); maxx = max(maxx, f.x);
            miny = min(miny, f.y); maxy = max(maxy, f.y);
        }
    }
    let m = sqrt((maxx - minx) * (maxx - minx) + (maxy - miny) * (maxy - miny));
    let s = select(ms_p.s_static, ms_p.s_motion, m > ms_p.m_th);
    ms_out[ty * ms_p.n_tiles_x + tx] = vec2<f32>(s, m);
}

// Bilinear vec2 lookup of a per-tile grid at a PADDED sensor-space position
// (the tile grid lives on the padded level-0 plane, matching warp_bayer's
// u = (x + 0.5)/tile − 1 over the tile grid).
fn sr_grid_lookup(grid: ptr<storage, array<vec2<f32>>, read>, ntx: i32, nty: i32, ts: f32, sx: f32, sy: f32) -> vec2<f32> {
    let u = (sx + 0.5) / ts - 1.0;
    let v = (sy + 0.5) / ts - 1.0;
    let x0 = clampi(i32(floor(u)), 0, ntx - 1);
    let y0 = clampi(i32(floor(v)), 0, nty - 1);
    let x1 = clampi(x0 + 1, 0, ntx - 1);
    let y1 = clampi(y0 + 1, 0, nty - 1);
    let fx = clamp(u - f32(x0), 0.0, 1.0);
    let fy = clamp(v - f32(y0), 0.0, 1.0);
    let a = (*grid)[y0 * ntx + x0];
    let b = (*grid)[y0 * ntx + x1];
    let c = (*grid)[y1 * ntx + x0];
    let d = (*grid)[y1 * ntx + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

// Bilinear vec4 sample with the pixel-center convention (continuous position
// u; index coordinate = u − 0.5), clamped at the borders.
fn sr_sample_v4(img: ptr<storage, array<vec4<f32>>, read>, w: i32, h: i32, u: f32, v: f32) -> vec4<f32> {
    let x = u - 0.5;
    let y = v - 0.5;
    let x0 = clampi(i32(floor(x)), 0, w - 1);
    let y0 = clampi(i32(floor(y)), 0, h - 1);
    let x1 = clampi(x0 + 1, 0, w - 1);
    let y1 = clampi(y0 + 1, 0, h - 1);
    let fx = clamp(x - f32(x0), 0.0, 1.0);
    let fy = clamp(y - f32(y0), 0.0, 1.0);
    let a = (*img)[y0 * w + x0];
    let b = (*img)[y0 * w + x1];
    let c = (*img)[y1 * w + x0];
    let d = (*img)[y1 * w + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

// -------------------------------------------------------------- sr_hf_plane
// High-frequency-only photosite plane for the optional HF SR merge
// (srHfMerge): out[p] = in[p] - (same-colour blurred average around p), the
// average taken over nearby photosites OF THE SAME CFA COLOUR ONLY (a red
// photosite is compared to nearby red photosites, never to green/blue —
// mixing colours would leak the mosaic into the HF signal). Kernel weights
// are Gaussian over the neighbour offset with sigma (sensor px), truncated
// at ±radius sensor px and renormalized over in-frame same-colour taps.
// when=0 ("before warp"): offsets measured in the frame's own coordinates.
// when=1 ("after warp"): offsets measured in warped (reference) space via
// the local warp Jacobian at p's reference position (fixed-point inverted
// through the flow grid, then J = I + grad(flow) inverted per tap) — an
// isotropic blur in warped space, which for a pure translation (J = I, and
// the reference frame in both modes) reduces exactly to "before". The
// output plane has the input's padded dims/layout, so sr_merge gathers it
// exactly like a raw plane (HF values may be negative; sr_finalize encodes
// them around a pedestal — see there). out_mode=1 instead writes the blurred
// (LF) plane itself — the exact complement used to recombine the full
// spectrum after an HF merge (LF + HF = input, per photosite).
// Params: w, h (UNPADDED frame dims), pad_x, pad_y, mosaic, n_tiles_x,
//         n_tiles_y, tile_s, downscale (= guideBlock), radius, when,
//         out_mode (0=HF, 1=LF), sigma, cfa[36]
struct HfParams {
    w: i32, h: i32, pad_x: i32, pad_y: i32, mosaic: i32,
    n_tiles_x: i32, n_tiles_y: i32, tile_s: i32, downscale: i32,
    radius: i32, when: i32, out_mode: i32, sigma: f32,
    cfa: array<vec4<i32>, 9>,
};
@group(0) @binding(0) var<storage, read>       hf_in:   array<f32>;
@group(0) @binding(1) var<storage, read>       hf_flow: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> hf_out:  array<f32>;
@group(0) @binding(3) var<uniform>             hf_p:    HfParams;

fn hf_cfa_color(x: i32, y: i32) -> i32 {
    let idx = (y % hf_p.mosaic) * hf_p.mosaic + (x % hf_p.mosaic);
    let c4 = hf_p.cfa[idx >> 2];
    return c4[idx & 3];
}

@compute @workgroup_size(8, 8)
fn sr_hf_plane(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= hf_p.w || y >= hf_p.h) { return; }  // exact-dispatch guard
    let wp = hf_p.w + 2 * hf_p.pad_x;
    let v = hf_in[(y + hf_p.pad_y) * wp + (x + hf_p.pad_x)];
    let c0 = hf_cfa_color(x, y);
    // local warp Jacobian inverse (after-warp mode only): reference position
    // of this photosite by two fixed-point iterations through the flow grid
    // (x_ref = x - F(x_ref)), then J = I + grad F at x_ref from the grid
    // corner derivative (same math as sr_merge's area factor, inverted).
    var j00 = 1.0; var j01 = 0.0; var j10 = 0.0; var j11 = 1.0;
    if (hf_p.when == 1) {
        let ts = f32(hf_p.tile_s);
        var rx = f32(x);
        var ry = f32(y);
        for (var it = 0; it < 2; it++) {
            let f = sr_grid_lookup(&hf_flow, hf_p.n_tiles_x, hf_p.n_tiles_y, ts,
                rx + f32(hf_p.pad_x), ry + f32(hf_p.pad_y)) * f32(hf_p.downscale);
            rx = f32(x) - f.x;
            ry = f32(y) - f.y;
        }
        let u = (rx + f32(hf_p.pad_x) + 0.5) / ts - 1.0;
        let vv = (ry + f32(hf_p.pad_y) + 0.5) / ts - 1.0;
        let x0g = clampi(i32(floor(u)), 0, hf_p.n_tiles_x - 1);
        let y0g = clampi(i32(floor(vv)), 0, hf_p.n_tiles_y - 1);
        let x1g = clampi(x0g + 1, 0, hf_p.n_tiles_x - 1);
        let y1g = clampi(y0g + 1, 0, hf_p.n_tiles_y - 1);
        let gu = clamp(u - f32(x0g), 0.0, 1.0);
        let gv = clamp(vv - f32(y0g), 0.0, 1.0);
        let a = hf_flow[y0g * hf_p.n_tiles_x + x0g];
        let b = hf_flow[y0g * hf_p.n_tiles_x + x1g];
        let c = hf_flow[y1g * hf_p.n_tiles_x + x0g];
        let d = hf_flow[y1g * hf_p.n_tiles_x + x1g];
        let dFdu = mix(b - a, d - c, gv) * f32(hf_p.downscale) / ts;
        let dFdv = mix(c - a, d - b, gu) * f32(hf_p.downscale) / ts;
        let m00 = 1.0 + dFdu.x; let m01 = dFdv.x;
        let m10 = dFdu.y; let m11 = 1.0 + dFdv.y;
        let det = m00 * m11 - m01 * m10;
        if (abs(det) > 1e-9) {
            j00 = m11 / det; j01 = -m01 / det;
            j10 = -m10 / det; j11 = m00 / det;
        }
    }
    var sum = 0.0;
    var wsum = 0.0;
    let inv2s2 = 1.0 / (2.0 * hf_p.sigma * hf_p.sigma);
    for (var dy = -hf_p.radius; dy <= hf_p.radius; dy++) {
        for (var dx = -hf_p.radius; dx <= hf_p.radius; dx++) {
            let qx = x + dx;
            let qy = y + dy;
            if (qx < 0 || qy < 0 || qx >= hf_p.w || qy >= hf_p.h) { continue; }
            if (hf_cfa_color(qx, qy) != c0) { continue; }
            let ox = j00 * f32(dx) + j01 * f32(dy);
            let oy = j10 * f32(dx) + j11 * f32(dy);
            let wgt = exp(-(ox * ox + oy * oy) * inv2s2);
            sum += wgt * hf_in[(qy + hf_p.pad_y) * wp + (qx + hf_p.pad_x)];
            wsum += wgt;
        }
    }
    var blurred = v;
    if (wsum > 0.0) { blurred = sum / wsum; }
    hf_out[(y + hf_p.pad_y) * wp + (x + hf_p.pad_x)] = select(v - blurred, blurred, hf_p.out_mode == 1);
}

// -------------------------------------------------------------- sr_hf_box
// One separable same-colour BOX pass for the multi-box HF/LF separation
// (srHfKernel='box'): out[p] = mean of in[q] over photosites q on p's
// row (axis=0) or column (axis=1) within ±halfwidth whose CFA colour equals
// p's. Masking by colour on every pass keeps colours separate through all
// passes (a plain mosaic box blur would leak colours); three horizontal +
// three vertical passes (host-chained, ping-ponging) compose a separable
// same-colour kernel approximating a Gaussian (B-spline: box³ per axis) at
// O(halfwidth) taps per pass instead of the direct Gaussian's
// (2·radius+1)² — the only way large radii stay affordable. LF+HF = input
// still holds per photosite by construction (host subtracts via
// sr_highpass). Before-warp timing only: the metric is this frame's own
// coordinates (the after-warp Jacobian metric has no separable form here;
// the host falls back to the direct sr_hf_plane for that mode).
// Params: w, h (unpadded), pad_x, pad_y, mosaic, axis, halfwidth, cfa[36]
struct HfbParams {
    w: i32, h: i32, pad_x: i32, pad_y: i32, mosaic: i32,
    axis: i32, halfwidth: i32,
    cfa: array<vec4<i32>, 9>,
};
@group(0) @binding(0) var<storage, read>       hfb_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> hfb_out: array<f32>;
@group(0) @binding(2) var<uniform>             hfb_p:   HfbParams;

fn hfb_cfa_color(x: i32, y: i32) -> i32 {
    let idx = (y % hfb_p.mosaic) * hfb_p.mosaic + (x % hfb_p.mosaic);
    let c4 = hfb_p.cfa[idx >> 2];
    return c4[idx & 3];
}

@compute @workgroup_size(8, 8)
fn sr_hf_box(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= hfb_p.w || y >= hfb_p.h) { return; }  // exact-dispatch guard
    let wp = hfb_p.w + 2 * hfb_p.pad_x;
    let c0 = hfb_cfa_color(x, y);
    var sum = 0.0;
    var cnt = 0.0;
    for (var t = -hfb_p.halfwidth; t <= hfb_p.halfwidth; t++) {
        let qx = select(x + t, x, hfb_p.axis == 1);
        let qy = select(y, y + t, hfb_p.axis == 1);
        if (qx < 0 || qy < 0 || qx >= hfb_p.w || qy >= hfb_p.h) { continue; }
        if (hfb_cfa_color(qx, qy) != c0) { continue; }
        sum += hfb_in[(qy + hfb_p.pad_y) * wp + (qx + hfb_p.pad_x)];
        cnt += 1.0;
    }
    hfb_out[(y + hfb_p.pad_y) * wp + (x + hfb_p.pad_x)] = select(0.0, sum / cnt, cnt > 0.0);
}

// ---------------------------------------------------------------- sr_robust
// Monochrome robustness mask on the guide grid (paper eq. 5-9 + fig. 11's
// single mask, matching the numba reference exactly): d² = Σ_c (ref mean −
// comp mean sampled at +flow)² is the channel-summed squared color distance,
// σ² = max(Σ_c measured 3×3 variance, Σ_c noise model); d² Wiener-shrunk by
// the noise model; R = clamp(s·exp(−d²/σ²) − t, 0, 1). ONE weight per pixel,
// broadcast to all three merge channels — motion/misalignment displaces every
// channel equally, so per-channel weights can only disagree in exactly the
// poorly-aligned areas where uniformity matters (channel disagreement there
// = color fringing).
// Params: guide_w, guide_h, n_tiles_x, n_tiles_y, tile_s (sensor px),
//         downscale (level-0 → sensor), block (guide cell = mosaic width),
//         alpha, beta (normalized fit), white, t, pad_x, pad_y (alignment padding)
struct RbParams {
    guide_w: i32, guide_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_s: i32, downscale: i32, block: i32, alpha: f32, beta: f32, white: f32, t: f32,
    pad_x: i32, pad_y: i32, slope_k: f32,
};
@group(0) @binding(0) var<storage, read>       rb_ref_means: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       rb_ref_vars:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       rb_mov_means: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       rb_flow:      array<vec2<f32>>;
@group(0) @binding(4) var<storage, read>       rb_s:         array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> rb_out:       array<vec4<f32>>;
@group(0) @binding(6) var<uniform>             rb_p:         RbParams;

@compute @workgroup_size(8, 8)
fn sr_robust(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gx = i32(gid3.x);
    let gy = i32(gid3.y);
    if (gx >= rb_p.guide_w || gy >= rb_p.guide_h) { return; }  // exact-dispatch guard
    let gi = gy * rb_p.guide_w + gx;

    // scene point (guide-cell center) in unpadded sensor coordinates, plus padded
    // coordinates for the tile-grid lookups (flow and motion prior s live on the
    // padded level-0 grid)
    let sx = f32(rb_p.block * gx) + f32(rb_p.block) * 0.5;
    let sy = f32(rb_p.block * gy) + f32(rb_p.block) * 0.5;
    let psx = sx + f32(rb_p.pad_x);
    let psy = sy + f32(rb_p.pad_y);
    let flow = sr_grid_lookup(&rb_flow, rb_p.n_tiles_x, rb_p.n_tiles_y, f32(rb_p.tile_s), psx, psy) * f32(rb_p.downscale);
    let mx = sx + flow.x;
    let my = sy + flow.y;

    // comp local means at the aligned position; ref local stats at the scene point
    let mov = sr_sample_v4(&rb_mov_means, rb_p.guide_w, rb_p.guide_h, mx / f32(rb_p.block), my / f32(rb_p.block));
    let refm = rb_ref_means[gi];
    let refv = rb_ref_vars[gi];

    let s = sr_grid_lookup(&rb_s, rb_p.n_tiles_x, rb_p.n_tiles_y, f32(rb_p.tile_s), psx, psy).x;

    // channel-summed squared color distance (the reference's compute_d_sigma:
    // d_sq = Σ_c (mean_ref − mean_comp)², one scalar per pixel)
    let d3 = abs(refm.xyz - mov.xyz);
    let d2 = dot(d3, d3);

    // noise model (normalized luma fit → raw²): var_l is the quad-mean luma
    // variance; the distance sums the guide channels' noise (R: 4×, G: 2×,
    // B: 4× single-sample/averaged-green factors), the measured σ² likewise
    let var_l = (rb_p.alpha * (refm.w / rb_p.white) + rb_p.beta) * rb_p.white * rb_p.white;
    let sigma_md2 = 10.0 * var_l;
    let sigma_ms2 = refv.x + refv.y + refv.z;

    let sigma2 = max(sigma_ms2, sigma_md2) + 1e-9;
    // Wiener shrinkage of the measured distance (eq. 6 — the reference
    // implementations' reading: d² ← d²·(σ_ms²/(σ_ms² + σ_md²))²)
    let shrink = select(0.0, sigma_ms2 / (sigma_ms2 + sigma_md2), sigma_ms2 + sigma_md2 > 0.0);
    let dd2 = d2 * shrink * shrink;
    var r = clamp(s * exp(-dd2 / sigma2) - rb_p.t, 0.0, 1.0);
    // Optional alignment-slope rejection: where the flow field itself
    // changes rapidly (dimensionless |∇flow|, sensor px per sensor px),
    // the warp compresses/stretches content into lines even when the
    // local color distance looks fine — downweight by exp(−(slope/k)²).
    // slope_k = 0 disables (bit-identical to the paper mask).
    if (rb_p.slope_k > 0.0) {
        let ts = f32(rb_p.tile_s);
        let fx1 = sr_grid_lookup(&rb_flow, rb_p.n_tiles_x, rb_p.n_tiles_y, ts, psx + ts, psy) * f32(rb_p.downscale);
        let fx0 = sr_grid_lookup(&rb_flow, rb_p.n_tiles_x, rb_p.n_tiles_y, ts, psx - ts, psy) * f32(rb_p.downscale);
        let fy1 = sr_grid_lookup(&rb_flow, rb_p.n_tiles_x, rb_p.n_tiles_y, ts, psx, psy + ts) * f32(rb_p.downscale);
        let fy0 = sr_grid_lookup(&rb_flow, rb_p.n_tiles_x, rb_p.n_tiles_y, ts, psx, psy - ts) * f32(rb_p.downscale);
        let dfdx = (fx1 - fx0) / (2.0 * ts);
        let dfdy = (fy1 - fy0) / (2.0 * ts);
        let slope = sqrt(dot(dfdx, dfdx) + dot(dfdy, dfdy));
        r *= exp(-(slope / rb_p.slope_k) * (slope / rb_p.slope_k));
    }
    // broadcast: sr_merge reads .x for every channel
    rb_out[gi] = vec4<f32>(r, r, r, 0.0);
}

// ---------------------------------------------------------------- sr_erode
// 5×5 minimum (paper eq. 9): the morphological refinement of the robustness
// mask. Params: w, h (guide dims)
struct ErParams { w: i32, h: i32, };
@group(0) @binding(0) var<storage, read>       er_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> er_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>             er_p:   ErParams;

@compute @workgroup_size(8, 8)
fn sr_erode(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    if (x >= er_p.w || y >= er_p.h) { return; }  // exact-dispatch guard
    var m = vec4<f32>(1e30);
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            m = min(m, er_in[clampu(y + dy, u32(er_p.h)) * u32(er_p.w) + clampu(x + dx, u32(er_p.w))]);
        }
    }
    er_out[y * er_p.w + x] = m;
}

// ---------------------------------------------------------------- sr_merge
// The gather-merge (paper eq. 1-2), strip-tiled over the output grid: for
// every output pixel, look up the tile flow (bilinear), gather the 9 nearest
// Bayer samples of the (subpixel-)aligned comparison frame around the scene
// point, weight each by exp(−½dᵀΩ⁻¹d) — Ω bilinearly upsampled from the
// reference's guide grid — and the robustness (one monochrome weight applied
// to every channel); accumulate
// weighted values and weights per channel. One thread per output pixel;
// num/den accumulate across frames and are never reset by this kernel.
// Params: w, h (UNPADDED frame dims — the plane stride is w + 2·pad_x),
//         pad_x, pad_y, out_w, strip_y0, strip_y1, zoom,
//         n_tiles_x, n_tiles_y, tile_s, downscale, guide_w, guide_h, is_ref,
//         mosaic (CFA repeat width), guide_block (guide texel size in sensor
//         px — 2 Bayer, 3 X-Trans; Ω/R sampling divides by this, NOT mosaic),
//         CFA cfa[36] (0=R, 1=G, 2=B, indexed
//         (y % mosaic)*mosaic + x % mosaic), radius (gather window half-size),
//         x0, x1 (output-pixel WINDOW: this dispatch merges only ox ∈ [x0, x1)
//         into a (y1−y0)×(x1−x0) buffer — the full merge passes 0/out_w; the
//         diagnostics recompute (inspect.js) passes the visible band's range),
//         y_phase (sensor px added to sy: the striped streaming path renders
//         bands whose global output-row lattice is offset by a fraction of an
//         output pixel from the band-local one; 0 for full-frame merges)
struct MgParams {
    w: i32, h: i32, pad_x: i32, pad_y: i32,
    out_w: i32, strip_y0: i32, strip_y1: i32, zoom: f32,
    n_tiles_x: i32, n_tiles_y: i32, tile_s: i32, downscale: i32,
    guide_w: i32, guide_h: i32, is_ref: i32,
    mosaic: i32, guide_block: i32, cfa: array<vec4<i32>, 9>,
    radius: i32, x0: i32, x1: i32,
    area_min: f32, area_max: f32,     // Jacobian (local input-area) clamp for the gather weights
    y_phase: f32,
};
@group(0) @binding(0) var<storage, read>       mg_plane: array<f32>;
@group(0) @binding(1) var<storage, read>       mg_align: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read>       mg_omega: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       mg_rob:   array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> mg_num:   array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> mg_den:   array<vec4<f32>>;
@group(0) @binding(6) var<uniform>             mg_p:     MgParams;

@compute @workgroup_size(8, 8)
fn sr_merge(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let ox = i32(gid3.x) + mg_p.x0;
    let oy = i32(gid3.y) + mg_p.strip_y0;
    if (ox >= mg_p.x1 || oy >= mg_p.strip_y1) { return; }  // exact-dispatch guard

    // output grid point → scene position in base-frame sensor coordinates
    // (y_phase nonzero only for striped bands — see MgParams)
    let zf = mg_p.zoom;
    let sx = (f32(ox) + 0.5) / zf - 0.5;
    let sy = (f32(oy) + 0.5) / zf - 0.5 + mg_p.y_phase;

    // tile flow (level-0 px → sensor px); zero for the reference frame. Also the
    // flow's LOCAL GRADIENT from the bilinear grid (exact derivative, per axis),
    // which gives the Jacobian of the output→input map: J = det(I + ∇F). Where the
    // map compresses (J < 1 — a stripe of output pixels gathers from near the same
    // input site) the gathered weights shrink by J, so each input site's total
    // output weight stays ~constant no matter how stretched it ends up. ASYMMETRIC
    // clamp (area_max = 1): stretch never upweights — det > 1 in practice is bad-flow
    // shear, not genuine zoom, and boosting it amplifies the least trustworthy frames
    // (see SR_AREA_MAX in merge_superres.js). J ≤ 0 (folds) clamps to area_min — the
    // frame essentially abstains there. Uniform flow → J = 1 → weights unchanged
    // (bit-identical to the uncorrected merge).
    var fx = 0.0;
    var fy = 0.0;
    var area = 1.0;
    if (mg_p.is_ref == 0) {
        // bilinear grid lookup with corners exposed (same index math as sr_grid_lookup;
        // the tile grid lives in padded sensor coordinates)
        let u = (sx + f32(mg_p.pad_x) + 0.5) / f32(mg_p.tile_s) - 1.0;
        let v = (sy + f32(mg_p.pad_y) + 0.5) / f32(mg_p.tile_s) - 1.0;
        let x0g = clampi(i32(floor(u)), 0, mg_p.n_tiles_x - 1);
        let y0g = clampi(i32(floor(v)), 0, mg_p.n_tiles_y - 1);
        let x1g = clampi(x0g + 1, 0, mg_p.n_tiles_x - 1);
        let y1g = clampi(y0g + 1, 0, mg_p.n_tiles_y - 1);
        let gu = clamp(u - f32(x0g), 0.0, 1.0);
        let gv = clamp(v - f32(y0g), 0.0, 1.0);
        let a = mg_align[y0g * mg_p.n_tiles_x + x0g];
        let b = mg_align[y0g * mg_p.n_tiles_x + x1g];
        let c = mg_align[y1g * mg_p.n_tiles_x + x0g];
        let d = mg_align[y1g * mg_p.n_tiles_x + x1g];
        let fl = mix(mix(a, b, gu), mix(c, d, gu), gv);
        fx = fl.x * f32(mg_p.downscale);
        fy = fl.y * f32(mg_p.downscale);
        let ts = f32(mg_p.tile_s);
        // ∇F in sensor-px-per-sensor-px: dFdu is level-0 px per node (node pitch = ts
        // sensor px), and 1 l0 px = downscale sensor px — so the per-sensor gradient
        // is downscale · dFdu / ts. J = det(I + ∇F) in those units.
        let dFdu = mix(b - a, d - c, gv) * f32(mg_p.downscale) / ts;
        let dFdv = mix(c - a, d - b, gu) * f32(mg_p.downscale) / ts;
        area = clamp((1.0 + dFdu.x) * (1.0 + dFdv.y) - dFdu.y * dFdv.x, mg_p.area_min, mg_p.area_max);
    }
    let mx = sx + fx;
    let my = sy + fy;

    // kernel covariance at the scene point (bilinear upsample through the
    // guide grid — one guide texel per guide_block×guide_block cell), then
    // inverted: dᵀΩ⁻¹d for the Gaussian RBF weight (eq. 2)
    let o = sr_sample_v4(&mg_omega, mg_p.guide_w, mg_p.guide_h, sx / f32(mg_p.guide_block), sy / f32(mg_p.guide_block));
    let det = max(o.x * o.y - o.z * o.z, 1e-9);
    let ixx = o.y / det;
    let iyy = o.x / det;
    let ixy = -o.z / det;

    // robustness: 1 for the reference frame, else the nearest guide texel of
    // the eroded mask at the scene point — one MONOCHROME weight applied to
    // every channel (sr_robust broadcasts it into .xyz)
    var r = array<f32, 3>(1.0, 1.0, 1.0);
    if (mg_p.is_ref == 0) {
        let ri = clampu(i32(floor(sy / f32(mg_p.guide_block))), u32(mg_p.guide_h)) * u32(mg_p.guide_w)
               + clampu(i32(floor(sx / f32(mg_p.guide_block))), u32(mg_p.guide_w));
        let rob = mg_rob[ri].x;
        r[0] = rob;
        r[1] = rob;
        r[2] = rob;
    }

    let wp = mg_p.w + 2 * mg_p.pad_x;
    let ci = i32(floor(my));
    let cj = i32(floor(mx));
    var val = array<f32, 3>(0.0, 0.0, 0.0);
    var wsum = array<f32, 3>(0.0, 0.0, 0.0);
    // gather radius (paper: 1 → 3×3 Bayer samples; 2 → 5×5 as in the CUDA
    // reference — see the deviations note in merge_superres.js)
    let rad = mg_p.radius;
    for (var di = -rad; di <= rad; di++) {
        for (var dj = -rad; dj <= rad; dj++) {
            let iy = ci + di;
            let ix = cj + dj;
            if (iy < 0 || iy >= mg_p.h || ix < 0 || ix >= mg_p.w) { continue; }
            // CFA color of this sensor site → accumulation channel (0=R, 1=G, 2=B).
            // mosaic=2 reproduces the Bayer quad expression (iy & 1)*2 + (ix & 1)
            // exactly (iy, ix ≥ 0 here); mosaic=6 walks the X-Trans 6×6 table.
            let cell = (iy % mg_p.mosaic) * mg_p.mosaic + (ix % mg_p.mosaic);
            let cfa4 = mg_p.cfa[cell >> 2];
            let ch = cfa4[cell & 3];

            let v = mg_plane[(iy + mg_p.pad_y) * wp + (ix + mg_p.pad_x)];
            let dx = f32(ix) + 0.5 - mx;
            let dy = f32(iy) + 0.5 - my;
            var z = ixx * dx * dx + 2.0 * ixy * dx * dy + iyy * dy * dy;
            z = max(z, 0.0);   // numerical guard: Ω⁻¹ is PSD but roundoff can dip below 0
            let wgt = exp(-0.5 * z) * area;
            val[ch] += wgt * r[ch] * v;
            wsum[ch] += wgt * r[ch];
        }
    }
    let oi = (oy - mg_p.strip_y0) * (mg_p.x1 - mg_p.x0) + (ox - mg_p.x0);
    mg_num[oi] += vec4<f32>(val[0], val[1], val[2], 0.0);
    mg_den[oi] += vec4<f32>(wsum[0], wsum[1], wsum[2], 0.0);
}

// ---------------------------------------------------------------- sr_diag
// Per-frame merge diagnostics (inspector "Contribution" / "Weights" / "Σ Weights"
// tabs): box-average the D×D output-pixel block of BOTH strip accumulators into one
// diagnostic texel, channels kept separate (per-channel weight sums are exactly the
// color-cast/RGB-stripe signal). Runs once per merge frame after its sr_merge
// dispatches; successive CPU readbacks of the running sums are differenced into
// per-frame planes (merge_superres.js collects them into payload.srDiagnostics).
// Strip heights are snapped to multiples of D at setup, so a strip never splits a
// diagnostic row; only the right/bottom edges of the LAST strip/column average a
// partial box (count-normalized).
// Params: diag_w, D (output px per diagnostic texel), out_w, rows (source rows in
//         this strip), row0_div (strip_y0 / D — this strip's first diagnostic row)
struct DgParams { diag_w: i32, D: i32, out_w: i32, rows: i32, row0_div: i32, };
@group(0) @binding(0) var<storage, read>       dg_num:     array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       dg_den:     array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dg_num_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dg_den_out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             dg_p:       DgParams;

@compute @workgroup_size(8, 8)
fn sr_diag(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let dx = i32(gid3.x);
    let dy = i32(gid3.y);
    if (dx >= dg_p.diag_w || dy * dg_p.D >= dg_p.rows) { return; }  // exact-dispatch guard
    let cntx = min(dg_p.D, dg_p.out_w - dx * dg_p.D);
    let cnty = min(dg_p.D, dg_p.rows - dy * dg_p.D);
    var sn = vec4<f32>(0.0);
    var sd = vec4<f32>(0.0);
    for (var yy = 0; yy < cnty; yy++) {
        let srcRow = (dy * dg_p.D + yy) * dg_p.out_w;
        for (var xx = 0; xx < cntx; xx++) {
            let si = srcRow + dx * dg_p.D + xx;
            sn += dg_num[si];
            sd += dg_den[si];
        }
    }
    let inv = 1.0 / f32(cntx * cnty);
    let oi = (dg_p.row0_div + dy) * dg_p.diag_w + dx;
    dg_num_out[oi] = sn * inv;
    dg_den_out[oi] = sd * inv;
}

// -------------------------------------------------------------- sr_finalize
// Normalize the accumulated merge (eq. 1's division) and clamp to 16-bit raw
// units. The per-channel black pedestal is RETAINED (like the Bayer merges and
// convert_to_u16) — the linear DNG carries it as BlackLevel, so developing the
// file subtracts it exactly once. Output: one u32 per RGB sample.
// HF-only merges (hf_gain != 1 or hf_offset != 0) instead encode the signed
// HF signal around a pedestal: clamp(hf_offset + hf_gain * rgb) — without
// this the negative lobes clamp to 0 here and the DNG writer's black-level
// subtraction would then wipe the small positive lobes to exactly black.
// With lf_enable (recombined HF merges), fn_lf holds the reference's
// same-colour blurred (LF) mosaic plane and the encoded value additionally
// ADDS the LF sampled at the output pixel (per-channel gather of nearby
// photosites, Gaussian sigma 1.5 sensor px — the LF plane is smooth, so
// this sampling is not the critical path); host passes gain 1 / offset 0 in
// that mode, giving the true full-spectrum recombination LF + HF.
// Params: out_w, strip_y0, strip_y1, white, hf_gain, hf_offset, lf_enable,
//         mosaic, lf_w, lf_h (unpadded LF dims), pad_x, pad_y, zoom,
//         y_phase, cfa[36]
struct FnParams {
    out_w: i32, strip_y0: i32, strip_y1: i32, white: f32, hf_gain: f32, hf_offset: f32,
    lf_enable: i32, mosaic: i32, lf_w: i32, lf_h: i32, pad_x: i32, pad_y: i32,
    zoom: f32, y_phase: f32,
    cfa: array<vec4<i32>, 9>,
};
@group(0) @binding(0) var<storage, read>       fn_num:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       fn_den:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fn_out:  array<u32>;
@group(0) @binding(3) var<uniform>             fn_p:    FnParams;
@group(0) @binding(4) var<storage, read>       fn_lf:   array<f32>;

@compute @workgroup_size(8, 8)
fn sr_finalize(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let ox = i32(gid3.x);
    let oy = i32(gid3.y) + fn_p.strip_y0;
    if (ox >= fn_p.out_w || oy >= fn_p.strip_y1) { return; }  // exact-dispatch guard
    let oi = (oy - fn_p.strip_y0) * fn_p.out_w + ox;
    // NOTE: the den floor must stay far below the smallest legitimate weight —
    // narrow detail kernels can make every matching sample weigh ~1e-7 (the
    // reference frame's contribution is included, so den is only ever exactly 0
    // when every weight underflowed; then rgb = 0 and the black clamp catches it)
    var rgb = fn_num[oi].xyz / max(fn_den[oi].xyz, vec3<f32>(1e-20)) * fn_p.hf_gain + fn_p.hf_offset;
    if (fn_p.lf_enable != 0) {
        // LF (blurred reference) at this output pixel: per-channel Gaussian
        // gather of nearby LF photosites (radius 2 sensor px, sigma 1.5)
        let sx = (f32(ox) + 0.5) / fn_p.zoom - 0.5;
        let sy = (f32(oy) + 0.5) / fn_p.zoom - 0.5 + fn_p.y_phase;
        let wp = fn_p.lf_w + 2 * fn_p.pad_x;
        let ci = i32(floor(sy));
        let cj = i32(floor(sx));
        var lsum = array<f32, 3>(0.0, 0.0, 0.0);
        var lwsum = array<f32, 3>(0.0, 0.0, 0.0);
        for (var di = -2; di <= 2; di++) {
            for (var dj = -2; dj <= 2; dj++) {
                let iy = ci + di;
                let ix = cj + dj;
                if (iy < 0 || iy >= fn_p.lf_h || ix < 0 || ix >= fn_p.lf_w) { continue; }
                let cell = (iy % fn_p.mosaic) * fn_p.mosaic + (ix % fn_p.mosaic);
                let cfa4 = fn_p.cfa[cell >> 2];
                let ch = cfa4[cell & 3];
                let dx = f32(ix) + 0.5 - sx;
                let dy = f32(iy) + 0.5 - sy;
                let wgt = exp(-(dx * dx + dy * dy) * 0.222222);
                let v = fn_lf[(iy + fn_p.pad_y) * wp + (ix + fn_p.pad_x)];
                lsum[ch] += wgt * v;
                lwsum[ch] += wgt;
            }
        }
        let lf = vec3<f32>(
            select(0.0, lsum[0] / lwsum[0], lwsum[0] > 0.0),
            select(0.0, lsum[1] / lwsum[1], lwsum[1] > 0.0),
            select(0.0, lsum[2] / lwsum[2], lwsum[2] > 0.0));
        rgb += lf;
    }
    let lim = i32(min(fn_p.white, UINT16_MAX_VAL));
    let o = oi * 3;
    fn_out[o + 0] = u32(clampi(i32(round(rgb.x)), 0, lim));
    fn_out[o + 1] = u32(clampi(i32(round(rgb.y)), 0, lim));
    fn_out[o + 2] = u32(clampi(i32(round(rgb.z)), 0, lim));
}


// =====================================================================
// == LK-Reloaded solver (Lecouat, Ponce, Mairal, ICCV 2021) — port of  ==
// == matthew777777/LK-Reloaded-Super-Resolution tools/lkr-pipeline    ==
// == src/main/cpp/shaders/*.comp (Vulkan GLSL → WGSL). One solve tile ==
// == at a time: LR raw mosaic (K frames) → HR linear camera RGB.      ==
// =====================================================================
//
// Conventions (identical to the Vulkan original's lkr_common.glsl):
//   * LR raw is black/white-normalized [0,1], h x w per frame; the HR image
//     is 3 planar channel planes, H = s*h, W = s*w (plane c = Bayer channel
//     c, so a vec4 view of the same buffer packs 4 consecutive px of a plane).
//   * Pixel centres at integer + 0.5. p_k = (a11 a12 tx a21 a22 ty) maps a
//     point u of frame k (LR coords) to the reference LR frame: A u + t.
//   * U_k = D B W_{p_k}: each LR pixel averages s*s sub-samples at
//     u = (j + (ox+.5)/s, i + (oy+.5)/s), each bilinearly sampled from its
//     own Bayer channel of the HR image at q = s * (A u + t).
//   * An LR sample is valid only if every sub-sample has all 4 bilinear
//     taps inside the HR image; invalid/clip samples contribute nothing.
//   * The adjoint accumulates into a FIXED-POINT int32 buffer (scale 2^25):
//     integer atomicAdd is associative, so the accumulation is independent
//     of GPU invocation order (the Vulkan original relies on the same trick).
//
// Differences from the Vulkan original (equivalent results unless noted):
//   * Push constants → one uniform block per kernel (WebGPU has none).
//   * RGGB hard-coding → the 2x2 CFA arrives in the param block (lkChanOf).
//   * Subgroup reductions (jac/jacblk) → workgroup shared-memory trees.
//   * Classic frame-outer dispatch (z = K); the Vulkan original's optional
//     frame-inner cache-order trick is dropped (same result either way).
//   * The fused gather adjoint paths (zstep_gather/zstep_gw), quad variants,
//     packed/half taps, guide-confidence (guide_stats/weight_guide) and the
//     deep-shadow wide temporal window (weight_tv/weight_td) are not ported;
//     the scatter + residual-confidence path is used instead — see
//     merge_lkreloaded.js for the complete deviation list.

// Shared param block: field-for-field the Vulkan Push struct, with the four
// CFA cells (0=R,1=G,2=B) and the jac chunk count G added as integers.
// Packed by lkPackParams() in merge_lkreloaded.js.
//
// CFA generalization: cfa0..3 are the Bayer 2x2 cells; the mosaic param
// (2 Bayer / 6 X-Trans) selects. For mosaic 6 the LR sample's color comes
// from the cfa36 table, the 36-entry row-major repeat-cell table (packed
// tightly in the uniform — Chrome's WGSL uses a 4-byte element stride; verified by
// test/tools/probe_lkr_cfa.mjs). The forward model is color-blind otherwise:
// LR sample (i,j) reads the HR plane OF ITS OWN COLOR, which is exactly the
// paper's U = D·B·W on any mosaic.
struct LkSolverParams {
    h: i32, w: i32, s: i32, K: i32,
    H: i32, W: i32, kOff: i32, mode: i32,
    cfa0: i32, cfa1: i32, cfa2: i32, cfa3: i32,
    G: i32,
    eta: f32, mu: f32, scale: f32, invScale: f32,
    f0: f32, f1: f32, f2: f32, f3: f32,
    rob_a: f32, rob_b: f32, rob_k: f32, rob_on: f32,
    hf_mode: i32, _pad0: i32, _pad1: i32,
    mosaic: i32,
    cfa36: array<vec4<i32>, 9>,
};

// ---------------------------------------------------------------- helpers
// Color channel (0=R, 1=G, 2=B) of LR sample (i, j) under the burst CFA:
// the Bayer 2x2 cells for mosaic 2, the 36-entry repeat-cell table for
// mosaic 6 (X-Trans).
fn lkChanOf(P: LkSolverParams, i: i32, j: i32) -> i32 {
    if (P.mosaic == 6) {
        let idx = (i % 6) * 6 + (j % 6);
        let cfa4 = P.cfa36[idx >> 2];
        return cfa4[idx & 3];
    }
    let q = ((i & 1) << 1) | (j & 1);
    if (q == 0) { return P.cfa0; }
    if (q == 1) { return P.cfa1; }
    if (q == 2) { return P.cfa2; }
    return P.cfa3;
}

// Bilinear tap setup for HR pixel-centre coordinate q:
// returns (x0, y0, ax, ay); validity via lkTapValid (python rule).
fn lkTaps(q: vec2<f32>) -> vec4<f32> {
    let f = q - vec2<f32>(0.5);
    let fl = floor(f);
    return vec4<f32>(fl.x, fl.y, f.x - fl.x, f.y - fl.y);
}
fn lkTapValid(t: vec4<f32>, W: i32, H: i32) -> bool {
    let x0 = i32(t.x);
    let y0 = i32(t.y);
    return x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H;
}

fn lkSubPos(i: i32, j: i32, ox: i32, oy: i32, s: i32) -> vec2<f32> {
    let sf = f32(s);
    return vec2<f32>(f32(j) + (f32(ox) + 0.5) / sf, f32(i) + (f32(oy) + 0.5) / sf);
}

// Local motion (beyond the tile affine): per-frame translation per BxB LR
// block on top of the affine, B = kOff (0 = off). Port of lkr_common.glsl's
// localD() (LKR_LOCAL_BINDING buffer).
fn lkLocalD(dloc: ptr<storage, array<vec2<f32>>, read>, k: i32, u: vec2<f32>, B: i32, w: i32, h: i32) -> vec2<f32> {
    if (B <= 0) { return vec2<f32>(0.0); }
    let nbx = (w + B - 1) / B;
    let nby = (h + B - 1) / B;
    let bx = clampi(i32(u.x) / B, 0, nbx - 1);
    let by = clampi(i32(u.y) / B, 0, nby - 1);
    return (*dloc)[(k * nby + by) * nbx + bx];
}

// ---------------------------------------------------------- lk_resid
// Residual r_k = m (U_k z - y_k) for all K frames into a float buffer
// (mode 0); mode 1: r = U z; mode 2: r = 1 on valid samples (coverage
// adjoint input). Invalid and clipped samples get 0. Port of resid.comp.
@group(0) @binding(0) var<storage, read>       lkR_z:    array<f32>;
@group(0) @binding(1) var<storage, read>       lkR_y:    array<f32>;
@group(0) @binding(2) var<storage, read>       lkR_p:    array<f32>;
@group(0) @binding(3) var<storage, read_write> lkR_r:    array<f32>;
@group(0) @binding(4) var<storage, read>       lkR_dloc: array<vec2<f32>>;
@group(0) @binding(5) var<uniform>             lkP_resid: LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_resid(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_resid.w || i >= lkP_resid.h) { return; }
    let P = lkP_resid;
    let o = (k * P.h + i) * P.w + j;
    let yv = lkR_y[o];
    if (P.mode == 0 && yv >= P.f2) { lkR_r[o] = 0.0; return; }   // clipped: no data
    let base = lkChanOf(P, i, j) * P.H * P.W;
    let a0 = lkR_p[k * 6 + 0]; let a1 = lkR_p[k * 6 + 1]; let a2 = lkR_p[k * 6 + 2];
    let a3 = lkR_p[k * 6 + 3]; let a4 = lkR_p[k * 6 + 4]; let a5 = lkR_p[k * 6 + 5];
    let sf = f32(P.s);
    var sum = 0.0;
    var ok = true;
    for (var oy = 0; oy < P.s; oy++) {
        for (var ox = 0; ox < P.s; ox++) {
            let u = lkSubPos(i, j, ox, oy, P.s);
            let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(&lkR_dloc, k, u, P.kOff, P.w, P.h));
            let t = lkTaps(q);
            if (!lkTapValid(t, P.W, P.H)) { ok = false; }
            if (!ok) { continue; }
            let x0 = i32(t.x); let y0 = i32(t.y); let ax = t.z; let ay = t.w;
            let tp = base + y0 * P.W + x0;
            sum = sum + (lkR_z[tp] * (1.0 - ax) + lkR_z[tp + 1] * ax) * (1.0 - ay)
                      + (lkR_z[tp + P.W] * (1.0 - ax) + lkR_z[tp + P.W + 1] * ax) * ay;
        }
    }
    if (!ok) { lkR_r[o] = 0.0; return; }   // invalid LR sample
    let v = sum / (sf * sf);
    lkR_r[o] = select(select(v - yv, v, P.mode == 1), 1.0, P.mode == 2);
}

// -------------------------------------------------- lk_resid_adj(_w)
// Fused residual + adjoint: U^T (m (U z - y)) scattered onto the SAME
// bilinear taps as fixed-point int32 atomics. lk_resid_adj applies no
// weights (non-robust data steps, coverage / L-bound); lk_resid_adj_w
// multiplies by this iteration's robust weights wt (z-steps 2..n).
// Ports of resid_adj.comp / resid_adj_w.comp. One shared body; the weight
// arrives through the wt binding and useW selects it (1.0 when unused).
fn lkFusedBody(z: ptr<storage, array<f32>, read>,
               y: ptr<storage, array<f32>, read>,
               p: ptr<storage, array<f32>, read>,
               acc: ptr<storage, array<atomic<i32>>, read_write>,
               dloc: ptr<storage, array<vec2<f32>>, read>,
               wt: ptr<storage, array<f32>, read>,
               P: LkSolverParams, k: i32, i: i32, j: i32, useW: bool) {
    let o = (k * P.h + i) * P.w + j;
    // Clipped samples break the linear model y = U x (the true value is
    // above white): leave them out of the data term like invalid samples.
    if (P.mode == 0 && (*y)[o] >= P.f2) { return; }
    let wk = select(1.0, (*wt)[o], useW);
    if (wk == 0.0) { return; }   // fully rejected
    let base = lkChanOf(P, i, j) * P.H * P.W;
    let a0 = (*p)[k * 6 + 0]; let a1 = (*p)[k * 6 + 1]; let a2 = (*p)[k * 6 + 2];
    let a3 = (*p)[k * 6 + 3]; let a4 = (*p)[k * 6 + 4]; let a5 = (*p)[k * 6 + 5];
    let sf = f32(P.s);
    let invn = 1.0 / (sf * sf);
    var sum = 0.0;
    var ok = true;
    for (var oy = 0; oy < P.s; oy++) {
        for (var ox = 0; ox < P.s; ox++) {
            let u = lkSubPos(i, j, ox, oy, P.s);
            let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(dloc, k, u, P.kOff, P.w, P.h));
            let t = lkTaps(q);
            if (!lkTapValid(t, P.W, P.H)) { ok = false; }
            if (!ok) { continue; }
            let x0 = i32(t.x); let y0 = i32(t.y); let ax = t.z; let ay = t.w;
            let tp = base + y0 * P.W + x0;
            sum = sum + ((*z)[tp] * (1.0 - ax) + (*z)[tp + 1] * ax) * (1.0 - ay)
                      + ((*z)[tp + P.W] * (1.0 - ax) + (*z)[tp + P.W + 1] * ax) * ay;
        }
    }
    if (!ok) { return; }   // invalid LR sample
    var r = sum * invn;
    if (P.mode == 2) { r = 1.0; }          // coverage: U^T 1
    if (P.mode == 0) { r = r - (*y)[o]; }
    let rs = r * wk * invn * P.scale;
    for (var oy = 0; oy < P.s; oy++) {
        for (var ox = 0; ox < P.s; ox++) {
            let u = lkSubPos(i, j, ox, oy, P.s);
            let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(dloc, k, u, P.kOff, P.w, P.h));
            let t = lkTaps(q);
            let x0 = i32(t.x); let y0 = i32(t.y); let ax = t.z; let ay = t.w;
            let tp = base + y0 * P.W + x0;
            // A sample landing exactly on an HR pixel (every reference sample
            // under identity motion) puts its whole weight on one tap.
            if (ax == 0.0 && ay == 0.0) {
                atomicAdd(&(*acc)[tp], i32(round(rs)));
            } else {
                atomicAdd(&(*acc)[tp], i32(round(rs * (1.0 - ax) * (1.0 - ay))));
                atomicAdd(&(*acc)[tp + 1], i32(round(rs * ax * (1.0 - ay))));
                atomicAdd(&(*acc)[tp + P.W], i32(round(rs * (1.0 - ax) * ay)));
                atomicAdd(&(*acc)[tp + P.W + 1], i32(round(rs * ax * ay)));
            }
        }
    }
}

@group(0) @binding(0) var<storage, read>       lkF_z:    array<f32>;
@group(0) @binding(1) var<storage, read>       lkF_y:    array<f32>;
@group(0) @binding(2) var<storage, read>       lkF_p:    array<f32>;
@group(0) @binding(3) var<storage, read_write> lkF_acc:  array<atomic<i32>>;
@group(0) @binding(4) var<storage, read>       lkF_dloc: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read>       lkF_wt:   array<f32>;
@group(0) @binding(6) var<uniform>             lkP_adj:  LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_resid_adj(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_adj.w || i >= lkP_adj.h) { return; }
    lkFusedBody(&lkF_z, &lkF_y, &lkF_p, &lkF_acc, &lkF_dloc, &lkF_wt, lkP_adj, k, i, j, false);
}

@compute @workgroup_size(16, 16)
fn lk_resid_adj_w(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_adj.w || i >= lkP_adj.h) { return; }
    lkFusedBody(&lkF_z, &lkF_y, &lkF_p, &lkF_acc, &lkF_dloc, &lkF_wt, lkP_adj, k, i, j, true);
}

// ------------------------------------------------------- lk_scatter
// Exact adjoint U^T rw of PRECOMPUTED weighted residuals (robust first
// z-step; the weighted-coverage pass binds wv instead). Port of scatter.comp.
@group(0) @binding(0) var<storage, read>       lkS_rw:   array<f32>;
@group(0) @binding(1) var<storage, read>       lkS_p:    array<f32>;
@group(0) @binding(2) var<storage, read_write> lkS_acc:  array<atomic<i32>>;
@group(0) @binding(3) var<storage, read>       lkS_dloc: array<vec2<f32>>;
@group(0) @binding(4) var<uniform>             lkP_scat: LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_scatter(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_scat.w || i >= lkP_scat.h) { return; }
    let P = lkP_scat;
    let r = lkS_rw[(k * P.h + i) * P.w + j];
    if (r == 0.0) { return; }   // invalid / clipped / fully rejected
    let base = lkChanOf(P, i, j) * P.H * P.W;
    let a0 = lkS_p[k * 6 + 0]; let a1 = lkS_p[k * 6 + 1]; let a2 = lkS_p[k * 6 + 2];
    let a3 = lkS_p[k * 6 + 3]; let a4 = lkS_p[k * 6 + 4]; let a5 = lkS_p[k * 6 + 5];
    let sf = f32(P.s);
    let invn = 1.0 / (sf * sf);
    let rs = r * invn * P.scale;
    for (var oy = 0; oy < P.s; oy++) {
        for (var ox = 0; ox < P.s; ox++) {
            let u = lkSubPos(i, j, ox, oy, P.s);
            let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(&lkS_dloc, k, u, P.kOff, P.w, P.h));
            let t = lkTaps(q);
            if (!lkTapValid(t, P.W, P.H)) { continue; }   // out of frame under the CURRENT motion
            let x0 = i32(t.x); let y0 = i32(t.y); let ax = t.z; let ay = t.w;
            let o = base + y0 * P.W + x0;
            if (ax == 0.0 && ay == 0.0) {
                atomicAdd(&lkS_acc[o], i32(round(rs)));
            } else {
                atomicAdd(&lkS_acc[o], i32(round(rs * (1.0 - ax) * (1.0 - ay))));
                atomicAdd(&lkS_acc[o + 1], i32(round(rs * ax * (1.0 - ay))));
                atomicAdd(&lkS_acc[o + P.W], i32(round(rs * (1.0 - ax) * ay)));
                atomicAdd(&lkS_acc[o + P.W + 1], i32(round(rs * ax * ay)));
            }
        }
    }
}

// ------------------------------------------------------------- lk_rhf
// HF-only data term (lkrSplitHF): high-pass the residual buffer r = U z - y
// in place, per LR frame, with the 5-tap binomial [1,4,6,4,1]/16 so that the
// robust weights, the Jacobian and the scatter all see HF(y_k) - HF(U_k z).
// Rationale: per-frame inconsistencies that survive the global gain gate
// (AE steps below 0.2%, flicker, vignetting drift) are LOW-frequency; they
// enter the site pattern not through the warp but through the site-dependent
// weighting as (frame brightness) x (local gradient). Removing them from the
// data term makes the merge of detail immune to them, while the LF of the
// result still comes from the reference via the z-step's mu (z - x) anchor
// to the start image. The low-pass is applied on the LR grid of each frame
// separately, so it never mixes CFA channels. Not in the Vulkan original.
@group(0) @binding(0) var<storage, read_write> lkHF_r:   array<f32>;
@group(0) @binding(1) var<uniform>             lkP_hf:  LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_rhf(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    let P = lkP_hf;
    if (j >= P.w || i >= P.h) { return; }
    let base = k * P.h * P.w;
    // separable [1,4,6,4,1]/16 (2D = outer product / 256), clamped at the
    // frame border. Written as the explicit 5x5 sum: 25 taps, no temps.
    var acc = 0.0;
    let w = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    for (var dy = -2; dy <= 2; dy++) {
        let ii = clampi(i + dy, 0, P.h - 1);
        for (var dx = -2; dx <= 2; dx++) {
            let jj = clampi(j + dx, 0, P.w - 1);
            acc = acc + w[dy + 2] * w[dx + 2] * lkHF_r[base + ii * P.w + jj];
        }
    }
    lkHF_r[base + i * P.w + j] = lkHF_r[base + i * P.w + j] - acc / 256.0;
}

// Apply EXISTING robust weights (the step-0 min-filtered wtb) to the
// high-passed residual: rw = w * r_hf. The split-mode z-steps 1..n recompute
// the residual (it changes with z) but must NOT re-estimate the weights
// (IRLS: weights are fixed within an iteration); lk_weight would both
// re-estimate them and read the step-0 e-buffer. Invalid samples (r == 0
// exactly from lk_resid) stay 0, so lk_scatter skips them.
@group(0) @binding(0) var<storage, read>       lkRW_r:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkRW_wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> lkRW_rw: array<f32>;
@group(0) @binding(3) var<uniform>             lkP_rw:  LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_rwt(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    let P = lkP_rw;
    if (j >= P.w || i >= P.h) { return; }
    let o = (k * P.h + i) * P.w + j;
    lkRW_rw[o] = lkRW_r[o] * lkRW_wt[o];
}

// --------------------------------------------------------- lk_zstep
// HQS z-update: z <- z - eta [U^T(Uz - y) + mu (z - x)], reading U^T(...)
// from the fixed-point accumulator (cleared for the next adjoint pass).
// mode 1: z <- acc * invScale (coverage reads). Port of zstep.comp.
@group(0) @binding(0) var<storage, read_write> lkZ_z:   array<f32>;
@group(0) @binding(1) var<storage, read>       lkZ_x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> lkZ_acc: array<atomic<i32>>;
@group(0) @binding(3) var<uniform>             lkP_zst: LkSolverParams;

@compute @workgroup_size(256)
fn lk_zstep(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let idx = i32(gid3.x);
    if (idx >= 3 * lkP_zst.H * lkP_zst.W) { return; }
    let g = f32(atomicLoad(&lkZ_acc[idx])) * lkP_zst.invScale;
    atomicStore(&lkZ_acc[idx], 0);
    if (lkP_zst.mode == 1) {
        lkZ_z[idx] = g;
    } else {
        let zi = lkZ_z[idx];
        lkZ_z[idx] = zi - lkP_zst.eta * (g + lkP_zst.mu * (zi - lkZ_x[idx]));
    }
}

// ------------------------------------------------------- lk_weight_e
// Per-sample normalized squared residual e = r^2 / (a y + b + (tau*grad)^2)
// for the robust weights (the tau term tolerates edge misregistration; the
// same-colour 3x3 range also covers thin ridges with ~0 central gradient).
// Port of weight_e.comp.
@group(0) @binding(0) var<storage, read>       lkE_r:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkE_y:  array<f32>;
@group(0) @binding(2) var<storage, read_write> lkE_e:  array<f32>;
@group(0) @binding(3) var<uniform>             lkP_we: LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_weight_e(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let jj = i32(gid3.x);
    let ii = i32(gid3.y);
    let k = i32(gid3.z);
    if (jj >= lkP_we.w || ii >= lkP_we.h) { return; }
    let P = lkP_we;
    let base = k * P.h * P.w;
    let t = base + ii * P.w + jj;
    let jl = clampi(jj - 2, 0, P.w - 1);
    let jr = clampi(jj + 2, 0, P.w - 1);
    let iu = clampi(ii - 2, 0, P.h - 1);
    let id = clampi(ii + 2, 0, P.h - 1);
    let gx = (lkE_y[base + ii * P.w + jr] - lkE_y[base + ii * P.w + jl]) * 0.25;
    let gy = (lkE_y[base + id * P.w + jj] - lkE_y[base + iu * P.w + jj]) * 0.25;
    var lo = lkE_y[t];
    var hi = lo;
    for (var di = -2; di <= 2; di = di + 2) {
        for (var dj = -2; dj <= 2; dj = dj + 2) {
            let v = lkE_y[base + clampi(ii + di, 0, P.h - 1) * P.w + clampi(jj + dj, 0, P.w - 1)];
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    let rg = (hi - lo) * 0.25;
    let edge = P.f3 * P.f3 * max(gx * gx + gy * gy, rg * rg);
    let varn = max(P.rob_a * max(lkE_y[t], 0.0) + P.rob_b + edge, 1e-12);
    let rv = lkE_r[t];
    lkE_e[t] = rv * rv / varn;
}

// -------------------------------------------------------- lk_weight
// Robust data-term weights from a 3x3 NEIGHBOURHOOD of normalized residuals
// (all colours of a Bayer area share one decision, so rejecting a moving
// object never mixes colours from different frames). w = 1/(1 + xe^p) with
// steepness p = rob_on (1 = Cauchy, 2 = steep: no half-weight blending of
// moving foliage). Writes rw = w r (scatter input), wt = w (Gauss-Newton),
// wv = valid*w (coverage). f0 < 0: raw weights for the spread min-filter
// only (rw/wv are rewritten by lk_weight_min). Port of weight.comp.
@group(0) @binding(0) var<storage, read>       lkW_r:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkW_ev: array<f32>;
@group(0) @binding(2) var<storage, read_write> lkW_rw: array<f32>;
@group(0) @binding(3) var<storage, read_write> lkW_wt: array<f32>;
@group(0) @binding(4) var<storage, read_write> lkW_wv: array<f32>;
@group(0) @binding(5) var<uniform>             lkP_w:  LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_weight(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_w.w || i >= lkP_w.h) { return; }
    let P = lkP_w;
    let base = k * P.h * P.w;
    let o = base + i * P.w + j;
    var w = 1.0;
    if (P.rob_on > 0.5 && k != 0) {
        var e = 0.0;
        var n = 0.0;
        for (var di = -1; di <= 1; di++) {
            for (var dj = -1; dj <= 1; dj++) {
                let ii = clampi(i + di, 0, P.h - 1);
                let jj = clampi(j + dj, 0, P.w - 1);
                e = e + lkW_ev[base + ii * P.w + jj];
                n = n + 1.0;
            }
        }
        let xr = (e / n) / (P.rob_k * P.rob_k);
        w = 1.0 / (1.0 + pow(xr, max(P.rob_on, 1.0)));
    }
    lkW_wt[o] = w;
    if (P.f0 < 0.0) { return; }   // raw weights only (spread min-filter input)
    let r = lkW_r[o];
    lkW_rw[o] = r * w;
    lkW_wv[o] = select(0.0, w, r != 0.0);   // r == 0 exactly: invalid / clipped sample
}

// ------------------------------------------- lk_weight_minh / lk_weight_min
// Spread rejection (Wronski-style minimum filter): a frame that disagrees
// anywhere in a (2R+1)^2 LR neighbourhood is rejected across it — without
// this, the low-contrast interior of a moving object next to its rejected
// edges kept other frames (ghosted object). Separable: rows first
// (lk_weight_minh: min over |dj|<=R of min(wraw, wtr)), then columns
// (lk_weight_min). Ports of weight_minh.comp / weight_min.comp.
@group(0) @binding(0) var<storage, read>       lkMH_wraw: array<f32>;
@group(0) @binding(1) var<storage, read>       lkMH_wtr:  array<f32>;
@group(0) @binding(2) var<storage, read_write> lkMH_tmp:  array<f32>;
@group(0) @binding(3) var<uniform>             lkP_mh:    LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_weight_minh(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_mh.w || i >= lkP_mh.h) { return; }
    let P = lkP_mh;
    let row = (k * P.h + i) * P.w;
    let R = i32(P.f3);
    var w = 1.0;
    if (k != 0 && P.rob_on > 0.5) {
        for (var dj = -R; dj <= R; dj++) {
            let t = row + clampi(j + dj, 0, P.w - 1);
            w = min(w, min(lkMH_wraw[t], lkMH_wtr[t]));
        }
    }
    lkMH_tmp[row + j] = w;
}

@group(0) @binding(0) var<storage, read>       lkMN_r:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkMN_wr: array<f32>;
@group(0) @binding(2) var<storage, read_write> lkMN_rw: array<f32>;
@group(0) @binding(3) var<storage, read_write> lkMN_wt: array<f32>;
@group(0) @binding(4) var<storage, read_write> lkMN_wv: array<f32>;
@group(0) @binding(5) var<uniform>             lkP_mn:  LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_weight_min(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_mn.w || i >= lkP_mn.h) { return; }
    let P = lkP_mn;
    let base = k * P.h * P.w;
    let o = base + i * P.w + j;
    let R = i32(P.f3);
    var w = 1.0;
    if (k != 0 && P.rob_on > 0.5) {
        for (var di = -R; di <= R; di++) {
            let ii = clampi(i + di, 0, P.h - 1);
            w = min(w, lkMN_wr[base + ii * P.w + j]);
        }
    }
    let r = lkMN_r[o];
    lkMN_rw[o] = r * w;
    lkMN_wt[o] = w;
    lkMN_wv[o] = select(0.0, w, r != 0.0);
}

// -------------------------------------------- lk_tdet / lk_wth / lk_wtemp
// Temporal weight of frame k: residual r = U_k z0 - y_k against the
// REFERENCE-ONLY start image z0 (not the running merge, which already holds
// the average of e.g. moving water). Both the mean and the energy of a 5x5
// LR neighbourhood are tested: var(mean) = 2 (a y + b) / n (frame k +
// reference noise) plus a misregistration term (tau * gradient)^2 that does
// not average out. Separable: lk_tdet (per-sample model-error tolerance,
// computed once per sample instead of per row tap), lk_wth (5-wide row
// sums), lk_wtemp (5-tall column sums -> weight). The Vulkan original's
// deep-shadow wide window (weight_tv/weight_td) is not ported (PoC scope).
// Ports of weight_tdet.comp / weight_th.comp / weight_t.comp.
@group(0) @binding(0) var<storage, read>       lkTD_r:   array<f32>;
@group(0) @binding(1) var<storage, read>       lkTD_y:   array<f32>;
@group(0) @binding(2) var<storage, read_write> lkTD_det: array<f32>;
@group(0) @binding(3) var<uniform>             lkP_td:   LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_tdet(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let c = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (c >= lkP_td.w || i >= lkP_td.h) { return; }
    let P = lkP_td;
    let row = (k * P.h + i) * P.w;
    let t = row + c;
    let cl = row + max(c - 2, 0);
    let cr = row + min(c + 2, P.w - 1);
    let cu = (k * P.h + max(i - 2, 0)) * P.w + c;
    let cd = (k * P.h + min(i + 2, P.h - 1)) * P.w + c;
    let yh = lkTD_y[t] - 0.5 * (lkTD_y[cl] + lkTD_y[cr]);
    let yv = lkTD_y[t] - 0.5 * (lkTD_y[cu] + lkTD_y[cd]);
    let rh = lkTD_r[t] - 0.5 * (lkTD_r[cl] + lkTD_r[cr]);
    let rv = lkTD_r[t] - 0.5 * (lkTD_r[cu] + lkTD_r[cd]);
    let dy = yh * yh + yv * yv;
    let dp = (yh + rh) * (yh + rh) + (yv + rv) * (yv + rv);
    lkTD_det[t] = 0.5 * min(dy, dp);
}

@group(0) @binding(0) var<storage, read>       lkTH_r:   array<f32>;
@group(0) @binding(1) var<storage, read>       lkTH_y:   array<f32>;
@group(0) @binding(2) var<storage, read_write> lkTH_tm:  array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lkTH_td:  array<f32>;
@group(0) @binding(4) var<storage, read>       lkTH_det: array<f32>;
@group(0) @binding(5) var<uniform>             lkP_th:   LkSolverParams;

@compute @workgroup_size(16, 16)
fn lk_wth(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_th.w || i >= lkP_th.h) { return; }
    let P = lkP_th;
    let row = (k * P.h + i) * P.w;
    var acc = vec4<f32>(0.0);
    var det = 0.0;
    for (var dj = -2; dj <= 2; dj++) {
        let t = row + clampi(j + dj, 0, P.w - 1);
        if (lkTH_r[t] == 0.0) { continue; }   // invalid / clipped
        acc = acc + vec4<f32>(lkTH_r[t], P.rob_a * max(lkTH_y[t], 0.0) + P.rob_b, 1.0, lkTH_r[t] * lkTH_r[t]);
        det = det + lkTH_det[t];
    }
    lkTH_tm[row + j] = acc;
    lkTH_td[row + j] = det;
}

// (the C++ declares the residual buffer too, but its row sums already carry r —
// unused bindings are omitted from WebGPU's auto layouts, so this kernel binds
// only what it reads: y, row sums, weight out, model-error sums, params)
@group(0) @binding(0) var<storage, read>       lkTW_y:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkTW_tm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> lkTW_wt: array<f32>;
@group(0) @binding(3) var<storage, read>       lkTW_td: array<f32>;
@group(0) @binding(4) var<uniform>             lkP_tw:  LkSolverParams;

// Mean + energy test of one window (sums of r, a y + b, count, r^2, model error).
fn lkWindowWeight(sr: f32, sv: f32, n: f32, ss: f32, sd: f32, g2: f32, kk: f32) -> f32 {
    let m = sr / n;
    let varn = max(2.0 * sv / (n * n) + lkP_tw.f3 * lkP_tw.f3 * g2, 1e-12);
    let e = m * m / varn;
    let k2 = kk * kk;
    let w = 1.0 / (1.0 + max(e - k2, 0.0) / k2);
    let energyVar = max(2.0 * sv / n + lkP_tw.f3 * lkP_tw.f3 * g2 + lkP_tw.f0 * sd / n, 1e-12);
    let energy = ss / n / energyVar;
    let limit = 1.0 + kk * sqrt(2.0 / n);
    let support = clamp(2.0 - energy / limit, 0.0, 1.0);
    return min(w, support * support);
}

@compute @workgroup_size(16, 16)
fn lk_wtemp(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let k = i32(gid3.z);
    if (j >= lkP_tw.w || i >= lkP_tw.h) { return; }
    let P = lkP_tw;
    let base = k * P.h * P.w;
    var w = 1.0;
    if (k != 0) {
        var sr = 0.0;
        var sv = 0.0;
        var n = 0.0;
        var ss = 0.0;
        var sd = 0.0;
        for (var di = -2; di <= 2; di++) {   // columns over the row sums
            let rowt = base + clampi(i + di, 0, P.h - 1) * P.w + j;
            let q = lkTW_tm[rowt];
            sd = sd + lkTW_td[rowt];
            sr = sr + q.x;
            sv = sv + q.y;
            n = n + q.z;
            ss = ss + q.w;
        }
        if (n > 0.0) {
            let jl = clampi(j - 2, 0, P.w - 1);
            let jr = clampi(j + 2, 0, P.w - 1);
            let iu = clampi(i - 2, 0, P.h - 1);
            let id = clampi(i + 2, 0, P.h - 1);
            let gx = (lkTW_y[base + i * P.w + jr] - lkTW_y[base + i * P.w + jl]) * 0.25;
            let gy = (lkTW_y[base + id * P.w + j] - lkTW_y[base + iu * P.w + j]) * 0.25;
            let g2 = gx * gx + gy * gy;
            w = lkWindowWeight(sr, sv, n, ss, sd, g2, P.rob_k);
        }
    }
    lkTW_wt[base + i * P.w + j] = w;
}

// ---------------------------------------------------------- lk_jac
// Gauss-Newton normal-equation partials per frame (one workgroup row per
// non-reference frame): J = dU/dp from the HR gradients sampled at the same
// bilinear taps; 8 pixels per lane accumulate 27 sums (J^T W J upper
// triangle + J^T W r) in registers, then one shared-memory tree per term.
// The Vulkan original used subgroup adds; the per-pixel (Jx, Jy, r) cache
// for jacblk (jac_fuse) is not ported — lk_jacblk recomputes its taps.
// Port of jac.comp. f2 = clip level; rob_on carries the curve steepness.
@group(0) @binding(0) var<storage, read>       lkJ_z:    array<f32>;
@group(0) @binding(1) var<storage, read>       lkJ_y:    array<f32>;
@group(0) @binding(2) var<storage, read>       lkJ_p:    array<f32>;
@group(0) @binding(3) var<storage, read_write> lkJ_part: array<f32>;
@group(0) @binding(4) var<storage, read>       lkJ_wt:   array<f32>;
@group(0) @binding(5) var<storage, read>       lkJ_dloc: array<vec2<f32>>;
@group(0) @binding(6) var<uniform>             lkP_j:    LkSolverParams;
// hf_mode (split data term): the residual r is taken from the high-passed
// buffer written by lk_rhf at step 0 of this iteration (stale by the z-steps,
// like the weights) instead of the full-band sum/s - y recomputed here — so
// the motion step is driven by detail, not by frame brightness. The taps
// are still computed for J = dU/dp.
@group(0) @binding(7) var<storage, read>       lkJ_rh:   array<f32>;

var<workgroup> lkJacSh: array<array<f32, 64>, 27>;

@compute @workgroup_size(64)
fn lk_jac(@builtin(local_invocation_id) lid: vec3<u32>,
          @builtin(workgroup_id) wid: vec3<u32>) {
    let P = lkP_j;
    let k = i32(wid.y) + 1;
    let HW = P.H * P.W;
    let a0 = lkJ_p[k * 6 + 0]; let a1 = lkJ_p[k * 6 + 1]; let a2 = lkJ_p[k * 6 + 2];
    let a3 = lkJ_p[k * 6 + 3]; let a4 = lkJ_p[k * 6 + 4]; let a5 = lkJ_p[k * 6 + 5];
    let sf = f32(P.s);
    let invn = 1.0 / (sf * sf);
    var acc: array<f32, 27>;
    for (var t = 0; t < 27; t++) { acc[t] = 0.0; }
    for (var t = 0; t < 8; t++) {   // PPT = 8 pixels per lane
        let pix = (i32(wid.x) * 8 + t) * 64 + i32(lid.x);
        if (pix >= P.h * P.w) { break; }
        let i = pix / P.w;
        let j = pix - i * P.w;
        let lr = (k * P.h + i) * P.w + j;
        let yv = lkJ_y[lr];
        if (yv >= P.f2) { continue; }   // clipped: no data
        let base = lkChanOf(P, i, j) * HW;
        var sum = 0.0;
        var J0 = 0.0; var J1 = 0.0; var J2 = 0.0;
        var J3 = 0.0; var J4 = 0.0; var J5 = 0.0;
        var ok = true;
        let useHf = P.hf_mode == 1;
        if (useHf && lkJ_rh[lr] == 0.0) { continue; }   // invalid / clipped / rejected under the HF residual too
        for (var oy = 0; oy < P.s; oy++) {
            for (var ox = 0; ox < P.s; ox++) {
                let u = lkSubPos(i, j, ox, oy, P.s);
                let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(&lkJ_dloc, k, u, P.kOff, P.w, P.h));
                let tv = lkTaps(q);
                if (!lkTapValid(tv, P.W, P.H)) { ok = false; }
                if (!ok) { continue; }
                let x0 = i32(tv.x); let y0 = i32(tv.y); let ax = tv.z; let ay = tv.w;
                let o = base + y0 * P.W + x0;
                let w00 = (1.0 - ax) * (1.0 - ay);
                let w01 = ax * (1.0 - ay);
                let w10 = (1.0 - ax) * ay;
                let w11 = ax * ay;
                sum = sum + lkJ_z[o] * w00 + lkJ_z[o + 1] * w01 + lkJ_z[o + P.W] * w10 + lkJ_z[o + P.W + 1] * w11;
                // Exact derivative of the bilinear warp, same four taps.
                let sx = ((lkJ_z[o + 1] - lkJ_z[o]) * (1.0 - ay) + (lkJ_z[o + P.W + 1] - lkJ_z[o + P.W]) * ay) * sf;
                let sy = ((lkJ_z[o + P.W] - lkJ_z[o]) * (1.0 - ax) + (lkJ_z[o + P.W + 1] - lkJ_z[o + 1]) * ax) * sf;
                J0 = J0 + sx * u.x; J1 = J1 + sx * u.y; J2 = J2 + sx;
                J3 = J3 + sy * u.x; J4 = J4 + sy * u.y; J5 = J5 + sy;
            }
        }
        if (!ok) { continue; }
        var r = select(sum * invn - yv, lkJ_rh[lr], useHf);
        // IRLS normal equations J^T W J, J^T W r: scale J and r by sqrt(w).
        let sw = select(1.0, sqrt(lkJ_wt[lr]), P.rob_on > 0.5);
        r = r * sw;
        J0 = J0 * invn * sw; J1 = J1 * invn * sw; J2 = J2 * invn * sw;
        J3 = J3 * invn * sw; J4 = J4 * invn * sw; J5 = J5 * invn * sw;
        acc[0] = acc[0] + J0 * J0; acc[1] = acc[1] + J0 * J1; acc[2] = acc[2] + J0 * J2;
        acc[3] = acc[3] + J0 * J3; acc[4] = acc[4] + J0 * J4; acc[5] = acc[5] + J0 * J5;
        acc[6] = acc[6] + J1 * J1; acc[7] = acc[7] + J1 * J2; acc[8] = acc[8] + J1 * J3;
        acc[9] = acc[9] + J1 * J4; acc[10] = acc[10] + J1 * J5;
        acc[11] = acc[11] + J2 * J2; acc[12] = acc[12] + J2 * J3; acc[13] = acc[13] + J2 * J4; acc[14] = acc[14] + J2 * J5;
        acc[15] = acc[15] + J3 * J3; acc[16] = acc[16] + J3 * J4; acc[17] = acc[17] + J3 * J5;
        acc[18] = acc[18] + J4 * J4; acc[19] = acc[19] + J4 * J5;
        acc[20] = acc[20] + J5 * J5;
        acc[21] = acc[21] + J0 * r; acc[22] = acc[22] + J1 * r; acc[23] = acc[23] + J2 * r;
        acc[24] = acc[24] + J3 * r; acc[25] = acc[25] + J4 * r; acc[26] = acc[26] + J5 * r;
    }
    for (var t = 0; t < 27; t++) { lkJacSh[t][lid.x] = acc[t]; }
    workgroupBarrier();
    for (var st = 32u; st >= 1u; st = st >> 1u) {
        if (lid.x < st) {
            for (var t = 0; t < 27; t++) { lkJacSh[t][lid.x] = lkJacSh[t][lid.x] + lkJacSh[t][lid.x + st]; }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let o = (i32(wid.y) * P.G + i32(wid.x)) * 27;
        for (var t = 0; t < 27; t++) { lkJ_part[o + t] = lkJacSh[t][0]; }
    }
}

// --------------------------------------------------------- lk_solve
// One Gauss-Newton step per frame: p_k <- p_k - (J^T J)^-1 J^T r. One
// workgroup per non-reference frame: 64 lanes sum the lk_jac partials
// (strided), lane 0 solves the 6x6 system with Jacobi (diagonal) scaling +
// Gaussian elimination with partial pivoting. f0 = Tikhonov term (1e-9),
// G = number of partial chunks. Port of solve.comp.
@group(0) @binding(0) var<storage, read>       lkSV_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> lkSV_p:    array<f32>;
@group(0) @binding(2) var<uniform>             lkP_sv:    LkSolverParams;

var<workgroup> lkSolveSh: array<array<f32, 64>, 27>;

@compute @workgroup_size(64)
fn lk_solve(@builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(workgroup_id) wid: vec3<u32>) {
    let P = lkP_sv;
    let k = i32(wid.x) + 1;
    var acc: array<f32, 27>;
    for (var t = 0; t < 27; t++) { acc[t] = 0.0; }
    for (var gi = i32(lid.x); gi < P.G; gi = gi + 64) {
        let o = ((k - 1) * P.G + gi) * 27;
        for (var t = 0; t < 27; t++) { acc[t] = acc[t] + lkSV_part[o + t]; }
    }
    for (var t = 0; t < 27; t++) { lkSolveSh[t][lid.x] = acc[t]; }
    workgroupBarrier();
    for (var st = 32u; st >= 1u; st = st >> 1u) {
        if (lid.x < st) {
            for (var t = 0; t < 27; t++) { lkSolveSh[t][lid.x] = lkSolveSh[t][lid.x] + lkSolveSh[t][lid.x + st]; }
        }
        workgroupBarrier();
    }
    if (lid.x != 0u) { return; }
    var A: array<array<f32, 7>, 6>;
    var m = 0;
    for (var a = 0; a < 6; a++) {
        for (var b = a; b < 6; b++) { A[a][b] = lkSolveSh[m][0]; A[b][a] = lkSolveSh[m][0]; m = m + 1; }
    }
    for (var a = 0; a < 6; a++) { A[a][a] = A[a][a] + P.f0; A[a][6] = lkSolveSh[21 + a][0]; }
    // Jacobi scaling: columns of J differ by ~W in magnitude (ux vs 1).
    var d: array<f32, 6>;
    for (var a = 0; a < 6; a++) { d[a] = select(1.0, inverseSqrt(A[a][a]), A[a][a] > 0.0); }
    for (var a = 0; a < 6; a++) {
        for (var b = 0; b < 6; b++) { A[a][b] = A[a][b] * d[a] * d[b]; }
        A[a][6] = A[a][6] * d[a];
    }
    for (var col = 0; col < 6; col++) {
        var piv = col;
        for (var rr = col + 1; rr < 6; rr++) { if (abs(A[rr][col]) > abs(A[piv][col])) { piv = rr; } }
        if (piv != col) {
            for (var cc = 0; cc < 7; cc++) { let t = A[col][cc]; A[col][cc] = A[piv][cc]; A[piv][cc] = t; }
        }
        let pv = A[col][col];
        if (abs(pv) < 1e-20) { return; }   // singular: keep p
        for (var rr = col + 1; rr < 6; rr++) {
            let f = A[rr][col] / pv;
            for (var cc = col; cc < 7; cc++) { A[rr][cc] = A[rr][cc] - f * A[col][cc]; }
        }
    }
    var x: array<f32, 6>;
    for (var a = 5; a >= 0; a--) {
        var v = A[a][6];
        for (var b = a + 1; b < 6; b++) { v = v - A[a][b] * x[b]; }
        x[a] = v / A[a][a];
    }
    for (var a = 0; a < 6; a++) { lkSV_p[k * 6 + a] = lkSV_p[k * 6 + a] - x[a] * d[a]; }
}

// ------------------------------------------------------- lk_jacblk
// Gauss-Newton normal equations of the LOCAL per-block translation d (on
// top of the tile affine): one workgroup = one BxB LR block of frame k
// (B = 16 = workgroup size). dq/dd = s I, so J = s * (sampled HR gradient),
// the translation columns of lk_jac; same robust weights when on.
// Writes blk[((k-1)*nby + by)*nbx + bx] = {JxJx, JxJy, JyJy, Jx r, Jy r, n}.
// Port of jacblk.comp (recompute path — the fused jb cache is not ported).
@group(0) @binding(0) var<storage, read>       lkJB_z:    array<f32>;
@group(0) @binding(1) var<storage, read>       lkJB_y:    array<f32>;
@group(0) @binding(2) var<storage, read>       lkJB_p:    array<f32>;
@group(0) @binding(3) var<storage, read_write> lkJB_blk:  array<f32>;
@group(0) @binding(4) var<storage, read>       lkJB_wt:   array<f32>;
@group(0) @binding(5) var<storage, read>       lkJB_dloc: array<vec2<f32>>;
@group(0) @binding(6) var<uniform>             lkP_jb:    LkSolverParams;
@group(0) @binding(7) var<storage, read>       lkJB_rh:   array<f32>;   // hf_mode: high-passed residual (see lk_jac)

var<workgroup> lkBlkSh: array<array<f32, 256>, 6>;

@compute @workgroup_size(16, 16)
fn lk_jacblk(@builtin(local_invocation_index) lix: u32,
             @builtin(workgroup_id) wid: vec3<u32>) {
    let P = lkP_jb;
    let k = i32(wid.z) + 1;
    let j = i32(wid.x) * 16 + i32(lix % 16u);
    let i = i32(wid.y) * 16 + i32(lix / 16u);
    var v0 = 0.0; var v1 = 0.0; var v2 = 0.0;
    var v3 = 0.0; var v4 = 0.0; var v5 = 0.0;
    if (j < P.w && i < P.h) {
        let yv = lkJB_y[(k * P.h + i) * P.w + j];
        if (yv < P.f2) {
            let HW = P.H * P.W;
            let base = lkChanOf(P, i, j) * HW;
            let a0 = lkJB_p[k * 6 + 0]; let a1 = lkJB_p[k * 6 + 1]; let a2 = lkJB_p[k * 6 + 2];
            let a3 = lkJB_p[k * 6 + 3]; let a4 = lkJB_p[k * 6 + 4]; let a5 = lkJB_p[k * 6 + 5];
            let sf = f32(P.s);
            let invn = 1.0 / (sf * sf);
            var sum = 0.0; var Jx = 0.0; var Jy = 0.0;
            var ok = true;
            for (var oy = 0; oy < P.s; oy++) {
                for (var ox = 0; ox < P.s; ox++) {
                    let u = lkSubPos(i, j, ox, oy, P.s);
                    let q = sf * (vec2<f32>(a0 * u.x + a1 * u.y + a2, a3 * u.x + a4 * u.y + a5) + lkLocalD(&lkJB_dloc, k, u, P.kOff, P.w, P.h));
                    let tv = lkTaps(q);
                    if (!lkTapValid(tv, P.W, P.H)) { ok = false; }
                    if (!ok) { continue; }
                    let x0 = i32(tv.x); let y0 = i32(tv.y); let ax = tv.z; let ay = tv.w;
                    let o = base + y0 * P.W + x0;
                    let w00 = (1.0 - ax) * (1.0 - ay); let w01 = ax * (1.0 - ay);
                    let w10 = (1.0 - ax) * ay; let w11 = ax * ay;
                    sum = sum + lkJB_z[o] * w00 + lkJB_z[o + 1] * w01 + lkJB_z[o + P.W] * w10 + lkJB_z[o + P.W + 1] * w11;
                    Jx = Jx + ((lkJB_z[o + 1] - lkJB_z[o]) * (1.0 - ay) + (lkJB_z[o + P.W + 1] - lkJB_z[o + P.W]) * ay) * sf;
                    Jy = Jy + ((lkJB_z[o + P.W] - lkJB_z[o]) * (1.0 - ax) + (lkJB_z[o + P.W + 1] - lkJB_z[o + 1]) * ax) * sf;
                }
            }
            if (ok) {
                var r = select(sum * invn - yv, lkJB_rh[(k * P.h + i) * P.w + j], P.hf_mode == 1);
                let sw = select(1.0, sqrt(lkJB_wt[(k * P.h + i) * P.w + j]), P.rob_on > 0.5);
                r = r * sw; Jx = Jx * invn * sw; Jy = Jy * invn * sw;
                v0 = Jx * Jx; v1 = Jx * Jy; v2 = Jy * Jy;
                v3 = Jx * r; v4 = Jy * r; v5 = 1.0;
            }
        }
    }
    lkBlkSh[0][lix] = v0; lkBlkSh[1][lix] = v1; lkBlkSh[2][lix] = v2;
    lkBlkSh[3][lix] = v3; lkBlkSh[4][lix] = v4; lkBlkSh[5][lix] = v5;
    workgroupBarrier();
    if (lix == 0u) {
        var s0 = 0.0; var s1 = 0.0; var s2 = 0.0;
        var s3 = 0.0; var s4 = 0.0; var s5 = 0.0;
        for (var t = 0u; t < 256u; t++) {
            s0 = s0 + lkBlkSh[0][t]; s1 = s1 + lkBlkSh[1][t]; s2 = s2 + lkBlkSh[2][t];
            s3 = s3 + lkBlkSh[3][t]; s4 = s4 + lkBlkSh[4][t]; s5 = s5 + lkBlkSh[5][t];
        }
        let B = P.kOff;
        let nbx = (P.w + B - 1) / B;
        let nby = (P.h + B - 1) / B;
        let b = i32(wid.y) * nbx + i32(wid.x);
        let o = ((k - 1) * nbx * nby + b) * 6;
        lkJB_blk[o + 0] = s0; lkJB_blk[o + 1] = s1; lkJB_blk[o + 2] = s2;
        lkJB_blk[o + 3] = s3; lkJB_blk[o + 4] = s4; lkJB_blk[o + 5] = s5;
    }
}

// ------------------------------------------------------- lk_solveblk
// One regularized Gauss-Newton step of the local block translations:
//   (J^T J + lam I) delta = -(J^T r + lam (d - dbar)),  d <- d + delta
// dbar = mean of the 4-neighbour blocks (Jacobi; reads din, writes dout), so
// flat blocks (J^T J ~ 0) follow their neighbours instead of drifting.
// lam = f0 * (trace + f1). Step clamped to +-1 LR px. Frame 0 fixed.
// Port of solveblk.comp.
@group(0) @binding(0) var<storage, read>       lkSB_blk:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkSB_din:  array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> lkSB_dout: array<vec2<f32>>;
@group(0) @binding(3) var<uniform>             lkP_sb:    LkSolverParams;

@compute @workgroup_size(64)
fn lk_solveblk(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let P = lkP_sb;
    let B = P.kOff;
    let nbx = (P.w + B - 1) / B;
    let nby = (P.h + B - 1) / B;
    let nb = nbx * nby;
    let idx = i32(gid3.x);
    if (idx >= P.K * nb) { return; }
    let k = idx / nb;
    let b = idx - k * nb;
    if (k == 0) { lkSB_dout[idx] = vec2<f32>(0.0); return; }
    let by = b / nbx;
    let bx = b - by * nbx;
    let d = lkSB_din[idx];
    var dbar = vec2<f32>(0.0);
    var nn = 0.0;
    if (bx > 0) { dbar = dbar + lkSB_din[idx - 1]; nn = nn + 1.0; }
    if (bx + 1 < nbx) { dbar = dbar + lkSB_din[idx + 1]; nn = nn + 1.0; }
    if (by > 0) { dbar = dbar + lkSB_din[idx - nbx]; nn = nn + 1.0; }
    if (by + 1 < nby) { dbar = dbar + lkSB_din[idx + nbx]; nn = nn + 1.0; }
    dbar = select(dbar / nn, d, nn <= 0.0);
    let o = ((k - 1) * nb + b) * 6;
    let a = lkSB_blk[o]; let c = lkSB_blk[o + 1]; let e = lkSB_blk[o + 2];
    let jr = vec2<f32>(lkSB_blk[o + 3], lkSB_blk[o + 4]);
    let lam = P.f0 * (a + e + P.f1);
    let A00 = a + lam; let A01 = c; let A11 = e + lam;
    let rhs = -(jr + lam * (d - dbar));
    let det = A00 * A11 - A01 * A01;
    var delta = select(vec2<f32>(A11 * rhs.x - A01 * rhs.y, -A01 * rhs.x + A00 * rhs.y) / det, vec2<f32>(0.0), det <= 1e-20);
    delta = clamp(delta, vec2<f32>(-1.0), vec2<f32>(1.0));
    lkSB_dout[idx] = d + delta;
}

// ------------------------------------------- lk_max_partials / lk_max_final
// Two-stage max reduction — the Schur bound ||U^T U|| <= max(U^T 1) over the
// coverage vector (each LR row of U sums to 1, so the bound never lies below
// the true norm and eta = c/(L+mu) is stable for any c < 2). Same shape as
// the sum_partials/sum_final pair above, with max instead of +.
struct LkMaxParams { n: u32, };
@group(0) @binding(0) var<storage, read>       lkMX_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> lkMX_out: array<f32>;
@group(0) @binding(2) var<uniform>             lkP_mx:   LkMaxParams;

var<workgroup> lkMaxAux: array<f32, 256>;

@compute @workgroup_size(256)
fn lk_max_partials(@builtin(local_invocation_id) lid: vec3<u32>,
                   @builtin(workgroup_id) wid: vec3<u32>,
                   @builtin(num_workgroups) nw: vec3<u32>) {
    let n = lkP_mx.n;
    let chunk = (n + nw.x - 1u) / nw.x;
    let start = wid.x * chunk;
    let end = min(start + chunk, n);
    var s = -3.4e38;
    for (var i = start + lid.x; i < end; i += 256u) { s = max(s, lkMX_in[i]); }
    lkMaxAux[lid.x] = s;
    workgroupBarrier();
    for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
        if (lid.x < stride) { lkMaxAux[lid.x] = max(lkMaxAux[lid.x], lkMaxAux[lid.x + stride]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { lkMX_out[wid.x] = lkMaxAux[0]; }
}

@compute @workgroup_size(256)
fn lk_max_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = lkP_mx.n;
    var s = -3.4e38;
    for (var i = lid.x; i < n; i += 256u) { s = max(s, lkMX_in[i]); }
    lkMaxAux[lid.x] = s;
    workgroupBarrier();
    for (var stride = 128u; stride >= 1u; stride = stride >> 1u) {
        if (lid.x < stride) { lkMaxAux[lid.x] = max(lkMaxAux[lid.x], lkMaxAux[lid.x + stride]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { lkMX_out[0] = lkMaxAux[0]; }
}

// ------------------------------------------------------------- lk_load
// GPU tile load: read the tile crop (gx, gy, n×n) of ONE frame's full-frame
// packed raw buffer (two 16-bit samples per u32, the prepare_bayer layout)
// and write the solver's normalized LR frame slice k of y:
//   y = (sample - black[cell]) / ws[cell], clipped at 1.0, × frame gain.
// Identical math to the host tile-load loop in alignMergeLkr. One dispatch
// per frame (z slices would need dynamically-indexed bindings), so the
// whole burst uploads to the GPU ONCE per merge instead of K×n² floats
// re-uploaded by every tile.
struct LkLoadParams {
    W: i32, H: i32, gx: i32, gy: i32,
    n: i32, k: i32,
    black0: f32, black1: f32, black2: f32, black3: f32,
    ws0: f32, ws1: f32, ws2: f32, ws3: f32,
    gain: f32, clip: f32, _pad0: i32, _pad1: i32,
    _pad2: i32, _pad3: i32,   // round the scalar block to the uniform 16-byte stride
    mosaic: i32,
    // mosaic² per-position black levels and white-scale denominators (indexed
    // [(y % mosaic) * mosaic + (x % mosaic)]; vec4-strided like every uniform
    // array here — see the note at SgParams). Bayer keeps using
    // black0..3 / ws0..3, so its packed layout is unchanged.
    black: array<vec4<f32>, 9>,
    ws: array<vec4<f32>, 9>,
};
@group(0) @binding(0) var<storage, read>       lkL_raw: array<u32>;
@group(0) @binding(1) var<storage, read_write> lkL_y:   array<f32>;
@group(0) @binding(2) var<uniform>             lkL_p:   LkLoadParams;

@compute @workgroup_size(16, 16)
fn lk_load(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let P = lkL_p;
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    if (j >= P.n || i >= P.n) { return; }
    let x = P.gx + j;
    let y = P.gy + i;
    let idx = y * P.W + x;
    let word = lkL_raw[idx >> 1];   // W is even: (y*W + x) >> 1 stays in-frame
    let sample = select(word >> 16u, word & 0xffffu, (idx & 1) == 0);
    var black = P.black0;
    var ws = P.ws0;
    if (P.mosaic == 6) {   // X-Trans: 36 per-position levels, repeat-cell indexed
        let cell = (y % 6) * 6 + (x % 6);
        let black4 = P.black[cell >> 2];
        let ws4 = P.ws[cell >> 2];
        black = black4[cell & 3];
        ws = ws4[cell & 3];
    } else {
        let cell = ((y & 1) << 1) | (x & 1);
        if (cell == 1) { black = P.black1; ws = P.ws1; }
        else if (cell == 2) { black = P.black2; ws = P.ws2; }
        else if (cell == 3) { black = P.black3; ws = P.ws3; }
    }
    let v = (f32(sample) - black) / ws;
    lkL_y[(P.k * P.n + i) * P.n + j] = select(v * P.gain, 1.0, v >= P.clip);
}

// ------------------------------------------------------------- lk_fill1
// Fill an f32 buffer with a constant. Replaces the per-tile host uploads of
// the temporal-weight start state (K·n² floats of ones — 21 MB/tile at K=20).
struct LkFillParams { n: u32, value: f32, _pad0: u32, _pad1: u32, };
@group(0) @binding(0) var<storage, read_write> lkF1_out: array<f32>;
@group(0) @binding(1) var<uniform>             lkP_f1:   LkFillParams;

@compute @workgroup_size(256)
fn lk_fill1(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= lkP_f1.n) { return; }
    lkF1_out[i] = lkP_f1.value;
}

// ------------------------------------------------------------ lk_wtpool
// Pool the K·n² robust-weight map into per-B×B-block means (K·nb floats) on
// the GPU — the inspector's Robustness view reads only the block means, but
// the host used to read back the full weight map (K·n² floats = 21 MB/tile
// at K=20) and pool it in JS. B must equal the solver's localBlock (16); the
// workgroup covers one block, sums in thread order (row-major, like the JS
// pooling loop it replaces).
struct LkPoolParams { n: i32, nbx: i32, nby: i32, B: i32, K: i32, _pad0: i32, _pad1: i32, _pad2: i32 };
@group(0) @binding(0) var<storage, read>       lkWP_wt:  array<f32>;
@group(0) @binding(1) var<storage, read_write> lkWP_out: array<f32>;
@group(0) @binding(2) var<uniform>             lkP_wp:   LkPoolParams;

var<workgroup> lkWpAux: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn lk_wtpool(@builtin(local_invocation_id) lid: vec3<u32>,
             @builtin(workgroup_id) wid: vec3<u32>) {
    let P = lkP_wp;
    let k = i32(wid.z);
    let bx = i32(wid.x);
    let by = i32(wid.y);
    if (bx >= P.nbx || by >= P.nby || k >= P.K) { return; }
    let x = bx * P.B + i32(lid.x);
    let y = by * P.B + i32(lid.y);
    var v = 0.0;
    if (x < P.n && y < P.n) { v = lkWP_wt[(k * P.n + y) * P.n + x]; }
    lkWpAux[lid.y * 16u + lid.x] = v;
    workgroupBarrier();
    var s = 0.0;
    var cnt = 0.0;
    if (lid.x == 0u && lid.y == 0u) {
        let bw = min(P.B, P.n - bx * P.B);
        let bh = min(P.B, P.n - by * P.B);
        for (var t = 0u; t < 256u; t++) {
            let tx = i32(t % 16u);
            let ty = i32(t / 16u);
            if (tx < bw && ty < bh) { s = s + lkWpAux[t]; cnt = cnt + 1.0; }
        }
        lkWP_out[(k * P.nby + by) * P.nbx + bx] = s / max(cnt, 1.0);
    }
}

// -------------------------------------------------------- lk_nscale
// Noise-equalization map: per HR pixel, f = sqrt(cov / cov_w) where cov is
// the plain coverage U^T 1 and cov_w the robust-weighted coverage. 1 where
// every frame contributed (static areas stay untouched), up to sqrt(K) where
// only the reference did (rho < 0.8 counts as reduced). Output is VEC4-
// PACKED (4 consecutive HR px per slot) — exactly the layout the DCT x-step's
// per-pixel noise buffer reads. Port of the host loop in lkr_solver.cpp
// (turned into a kernel so no HR-sized readback is needed per prior call).
@group(0) @binding(0) var<storage, read>       lkNS_cov:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkNS_covw: array<f32>;
@group(0) @binding(2) var<storage, read_write> lkNS_ns:   array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             lkP_ns:    LkSolverParams;

@compute @workgroup_size(64)
fn lk_nscale(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let q = i32(gid3.x);   // one invocation per 4 HR pixels
    let HW = lkP_ns.H * lkP_ns.W;
    if (q * 4 >= HW) { return; }
    var out4 = vec4<f32>(1.0);
    for (var t = 0; t < 4; t++) {
        let p = q * 4 + t;
        if (p >= HW) { break; }
        let a = lkNS_cov[p] + lkNS_cov[HW + p] + lkNS_cov[2 * HW + p];
        let b = lkNS_covw[p] + lkNS_covw[HW + p] + lkNS_covw[2 * HW + p];
        let rho = min(select(b / a, 1.0, a <= 0.0), 1.0);
        out4[t] = min(sqrt(max(0.8 / max(rho, 1e-3), 1.0)), sqrt(f32(lkP_ns.K)));
    }
    lkNS_ns[q] = out4;
}

// --------------------------------------------------- sliding-DCT prior
// Non-learned x-step: sliding 8x8 orthonormal DCT (stride 4), empirical-
// Wiener coefficient shrinkage in luma / colour-difference space, Hann
// overlap-add. Port of dct_x.glsl: the CH preprocessor specializations
// become a channel parameter; the block grid is dispatched in four phases
// (blocks of one phase never overlap, so x accumulates with plain
// read-modify-write, in place, without atomics). Requires H, W % 4 == 0.
struct DctParams {
    H: i32, W: i32, ny: i32, nx: i32,
    py: i32, px: i32, ixo: i32, has_ns: i32,
    sigma2: f32, lv_a: f32, lv_b: f32, k_y2: f32,
    k_c2: f32, wb_r: f32, wb_g: f32, wb_b: f32,
    dark_level: f32, dark_cap: f32, dark_luma: f32,
};

@group(0) @binding(0) var<storage, read>       dct_z:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dct_x:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       dct_ns: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       dct_iw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dct_nv:  array<f32>;
@group(0) @binding(5) var<uniform>             dctP:   DctParams;

const DCT_C4 = 0.35355339;
const DCT_C1 = 0.98078528;
const DCT_C2 = 0.92387953;
const DCT_C3 = 0.83146961;
const DCT_C5 = 0.55557023;
const DCT_C6 = 0.38268343;
const DCT_C7 = 0.19509032;
const DCT_WIN_A = vec4<f32>(0.03806023, 0.30865828, 0.69134172, 0.96193977);

// The 1D DCT pair across the 8 "rows" of a block. The GLSL original passed
// the 8 packed vec4s as inout parameters; Tint's pointer-aliasing rule
// rejects multiple element pointers of one matrix, so the rows arrive as two
// mat4x4 (columns = rows 0..3 / 4..7) — same arithmetic.
fn dctFwdM(m0: ptr<function, mat4x4<f32>>, m1: ptr<function, mat4x4<f32>>) {
    var v0 = (*m0)[0]; var v1 = (*m0)[1]; var v2 = (*m0)[2]; var v3 = (*m0)[3];
    var v4 = (*m1)[0]; var v5 = (*m1)[1]; var v6 = (*m1)[2]; var v7 = (*m1)[3];
    let s07 = v0 + v7; let d07 = v0 - v7;
    let s16 = v1 + v6; let d16 = v1 - v6;
    let s25 = v2 + v5; let d25 = v2 - v5;
    let s34 = v3 + v4; let d34 = v3 - v4;
    let a = s07 + s34; let b = s16 + s25; let c = s16 - s25; let d = s07 - s34;
    v0 = DCT_C4 * (a + b);
    v4 = DCT_C4 * (a - b);
    v2 = 0.5 * (DCT_C2 * d + DCT_C6 * c);
    v6 = 0.5 * (DCT_C6 * d - DCT_C2 * c);
    v1 = 0.5 * (DCT_C1 * d07 + DCT_C3 * d16 + DCT_C5 * d25 + DCT_C7 * d34);
    v3 = 0.5 * (DCT_C3 * d07 - DCT_C7 * d16 - DCT_C1 * d25 - DCT_C5 * d34);
    v5 = 0.5 * (DCT_C5 * d07 - DCT_C1 * d16 + DCT_C7 * d25 + DCT_C3 * d34);
    v7 = 0.5 * (DCT_C7 * d07 - DCT_C5 * d16 + DCT_C3 * d25 - DCT_C1 * d34);
    (*m0)[0] = v0; (*m0)[1] = v1; (*m0)[2] = v2; (*m0)[3] = v3;
    (*m1)[0] = v4; (*m1)[1] = v5; (*m1)[2] = v6; (*m1)[3] = v7;
}

fn dctInvM(m0: ptr<function, mat4x4<f32>>, m1: ptr<function, mat4x4<f32>>) {
    var v0 = (*m0)[0]; var v1 = (*m0)[1]; var v2 = (*m0)[2]; var v3 = (*m0)[3];
    var v4 = (*m1)[0]; var v5 = (*m1)[1]; var v6 = (*m1)[2]; var v7 = (*m1)[3];
    let o0 = 0.5 * (DCT_C1 * v1 + DCT_C3 * v3 + DCT_C5 * v5 + DCT_C7 * v7);
    let o1 = 0.5 * (DCT_C3 * v1 - DCT_C7 * v3 - DCT_C1 * v5 - DCT_C5 * v7);
    let o2 = 0.5 * (DCT_C5 * v1 - DCT_C1 * v3 + DCT_C7 * v5 + DCT_C3 * v7);
    let o3 = 0.5 * (DCT_C7 * v1 - DCT_C5 * v3 + DCT_C3 * v5 - DCT_C1 * v7);
    let p = DCT_C4 * (v0 + v4); let q = DCT_C4 * (v0 - v4);
    let r = 0.5 * (DCT_C2 * v2 + DCT_C6 * v6); let s = 0.5 * (DCT_C6 * v2 - DCT_C2 * v6);
    let e0 = p + r; let e3 = p - r; let e1 = q + s; let e2 = q - s;
    v0 = e0 + o0; v7 = e0 - o0;
    v1 = e1 + o1; v6 = e1 - o1;
    v2 = e2 + o2; v5 = e2 - o2;
    v3 = e3 + o3; v4 = e3 - o3;
    (*m0)[0] = v0; (*m0)[1] = v1; (*m0)[2] = v2; (*m0)[3] = v3;
    (*m1)[0] = v4; (*m1)[1] = v5; (*m1)[2] = v6; (*m1)[3] = v7;
}

fn dctShrink(c: vec4<f32>, t: f32) -> vec4<f32> {
    let c2 = c * c;
    return c * c2 / max(c2 + vec4<f32>(t), vec4<f32>(1e-20));
}

// Full 8x8 forward DCT -> empirical-Wiener shrinkage -> inverse DCT on one
// block held as four mat4x4 (columns = packed pixel rows, as in the GLSL
// original's filt()). gate > 0 (luma only): dark blocks may raise their
// noise level to the block's measured AC energy, up to dark_cap x the model;
// returns the factor applied, which the colour passes reuse through nv.
fn dctFilt(a0: ptr<function, mat4x4<f32>>, a1: ptr<function, mat4x4<f32>>,
           b0: ptr<function, mat4x4<f32>>, b1: ptr<function, mat4x4<f32>>,
           tIn: f32, sm2: f32, gate: f32) -> f32 {
    var t = tIn;
    dctFwdM(a0, a1);
    dctFwdM(b0, b1);
    var p0 = transpose((*a0)); var q0 = transpose((*a1));
    var p1 = transpose((*b0)); var q1 = transpose((*b1));
    dctFwdM(&p0, &p1);
    dctFwdM(&q0, &q1);
    let dc = p0[0].x;
    var boost = 1.0;
    if (gate > 0.0 && sm2 > 0.0) {
        let e = p0[0] * p0[0] + p0[1] * p0[1] + p0[2] * p0[2] + p0[3] * p0[3]
              + p1[0] * p1[0] + p1[1] * p1[1] + p1[2] * p1[2] + p1[3] * p1[3]
              + q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]
              + q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2] + q1[3] * q1[3];
        let ac = (dot(e, vec4<f32>(1.0)) - dc * dc) / 63.0;
        boost = mix(1.0, clamp(ac / sm2, 1.0, dctP.dark_cap), gate);
        t = t * mix(1.0, boost, dctP.dark_luma);   // colour passes always get the full boost (through nv)
    }
    for (var i = 0; i < 4; i++) {
        p0[i] = dctShrink(p0[i], t); p1[i] = dctShrink(p1[i], t);
        q0[i] = dctShrink(q0[i], t); q1[i] = dctShrink(q1[i], t);
    }
    p0[0] = vec4<f32>(dc, p0[0].y, p0[0].z, p0[0].w);
    dctInvM(&p0, &p1);
    dctInvM(&q0, &q1);
    (*a0) = transpose(p0); (*a1) = transpose(q0); (*b0) = transpose(p1); (*b1) = transpose(q1);
    dctInvM(a0, a1);
    dctInvM(b0, b1);
    return boost;
}

// One DCT block per invocation: 2x2 block-of-blocks phase (px, py) so blocks
// of one phase never overlap and x accumulates race-free.
fn dctMain(ch: i32, gid: vec3<u32>) {
    let iy = i32(gid.y) * 2 + dctP.py;
    let ix = i32(gid.x) * 2 + dctP.px;
    if (iy >= dctP.ny || ix >= dctP.nx) { return; }
    let row = dctP.W / 4;
    let plane = dctP.H * row;
    let o0 = iy * 4 * row + ix;
    var a0 = mat4x4<f32>(); var a1 = mat4x4<f32>();
    var b0 = mat4x4<f32>(); var b1 = mat4x4<f32>();
    var acc = 0.0;
    // LOAD rows 0..7: mat column C carries row C (a0/b0) and row C+4 (a1/b1);
    // a* = first 4-px vec4 of the row, b* = second.
    for (var C = 0; C < 4; C++) {
        let o = o0 + C * row;
        if (ch == 0) {
            let ya = 0.25 * (dct_z[o] * dctP.wb_r + dct_z[o + 2 * plane] * dctP.wb_b) + 0.5 * dct_z[o + plane] * dctP.wb_g;
            let yb = 0.25 * (dct_z[o + 1] * dctP.wb_r + dct_z[o + 2 * plane + 1] * dctP.wb_b) + 0.5 * dct_z[o + plane + 1] * dctP.wb_g;
            a0[C] = ya; b0[C] = yb;
            var la = max(dctP.lv_a * max(ya, vec4<f32>(0.0)) + vec4<f32>(dctP.lv_b), vec4<f32>(0.0));
            var lb = max(dctP.lv_a * max(yb, vec4<f32>(0.0)) + vec4<f32>(dctP.lv_b), vec4<f32>(0.0));
            if (dctP.has_ns != 0) {
                let na = dct_ns[o];
                let nb = dct_ns[o + 1];
                la = la * (na * na);
                lb = lb * (nb * nb);
            }
            acc = acc + dot(la, vec4<f32>(1.0)) + dot(lb, vec4<f32>(1.0));
        } else {
            a0[C] = select(dct_z[o] * dctP.wb_r, dct_z[o + 2 * plane] * dctP.wb_b, ch == 2) - dct_z[o + plane] * dctP.wb_g;
            b0[C] = select(dct_z[o + 1] * dctP.wb_r, dct_z[o + 2 * plane + 1] * dctP.wb_b, ch == 2) - dct_z[o + plane + 1] * dctP.wb_g;
        }
    }
    for (var C = 0; C < 4; C++) {
        let o = o0 + (C + 4) * row;
        if (ch == 0) {
            let ya = 0.25 * (dct_z[o] * dctP.wb_r + dct_z[o + 2 * plane] * dctP.wb_b) + 0.5 * dct_z[o + plane] * dctP.wb_g;
            let yb = 0.25 * (dct_z[o + 1] * dctP.wb_r + dct_z[o + 2 * plane + 1] * dctP.wb_b) + 0.5 * dct_z[o + plane + 1] * dctP.wb_g;
            a1[C] = ya; b1[C] = yb;
            var la = max(dctP.lv_a * max(ya, vec4<f32>(0.0)) + vec4<f32>(dctP.lv_b), vec4<f32>(0.0));
            var lb = max(dctP.lv_a * max(yb, vec4<f32>(0.0)) + vec4<f32>(dctP.lv_b), vec4<f32>(0.0));
            if (dctP.has_ns != 0) {
                let na = dct_ns[o];
                let nb = dct_ns[o + 1];
                la = la * (na * na);
                lb = lb * (nb * nb);
            }
            acc = acc + dot(la, vec4<f32>(1.0)) + dot(lb, vec4<f32>(1.0));
        } else {
            a1[C] = select(dct_z[o] * dctP.wb_r, dct_z[o + 2 * plane] * dctP.wb_b, ch == 2) - dct_z[o + plane] * dctP.wb_g;
            b1[C] = select(dct_z[o + 1] * dctP.wb_r, dct_z[o + 2 * plane + 1] * dctP.wb_b, ch == 2) - dct_z[o + plane + 1] * dctP.wb_g;
        }
    }
    if (ch == 0) {
        let level = acc / 64.0;
        let ymean = (dot(a0[0] + a0[1] + a0[2] + a0[3] + a1[0] + a1[1] + a1[2] + a1[3], vec4<f32>(1.0))
                   + dot(b0[0] + b0[1] + b0[2] + b0[3] + b1[0] + b1[1] + b1[2] + b1[3], vec4<f32>(1.0))) / 64.0;
        let gate = select(0.0, 1.0 - smoothstep(0.25 * dctP.dark_level, dctP.dark_level, ymean), dctP.dark_cap > 1.0);
        let sm2 = dctP.sigma2 * level;
        let boost = dctFilt(&a0, &a1, &b0, &b1, dctP.k_y2 * sm2, sm2, gate);
        dct_nv[iy * dctP.nx + ix] = level * boost;
    } else {
        dctFilt(&a0, &a1, &b0, &b1, dctP.k_c2 * dctP.sigma2 * dct_nv[iy * dctP.nx + ix], 0.0, 0.0);
    }
    // Hann overlap-add: wxa/wxb scale the two 4-px column windows of the
    // block pair, wya/wyb the two 4-row windows.
    let wxa = dct_iw[dctP.ixo + ix] * DCT_WIN_A;
    let wxb = dct_iw[dctP.ixo + ix + 1] * DCT_WIN_A.wzyx;
    let wya = dct_iw[iy] * DCT_WIN_A;
    let wyb = dct_iw[iy + 1] * DCT_WIN_A.wzyx;
    for (var I = 0; I < 8; I++) {
        let wyv = select(wya, wyb, I >= 4);
        let wy = wyv[u32(I & 3)];
        let C = select(I, I - 4, I >= 4);
        let o = o0 + I * row + ch * plane;
        let am = select(a0[C], a1[C], I >= 4);
        let bm = select(b0[C], b1[C], I >= 4);
        dct_x[o] = dct_x[o] + wxa * wy * am;
        dct_x[o + 1] = dct_x[o + 1] + wxb * wy * bm;
    }
}

@compute @workgroup_size(4, 4)
fn lk_dct_y(@builtin(global_invocation_id) gid3: vec3<u32>) {
    dctMain(0, gid3);
}
@compute @workgroup_size(4, 4)
fn lk_dct_u(@builtin(global_invocation_id) gid3: vec3<u32>) {
    dctMain(1, gid3);
}
@compute @workgroup_size(4, 4)
fn lk_dct_v(@builtin(global_invocation_id) gid3: vec3<u32>) {
    dctMain(2, gid3);
}

// Final step of the DCT x-step: planes (Y, R-G, B-G) in white-balanced space
// to planar camera RGB, in place. Port of dct_yuv.comp.
@group(0) @binding(0) var<storage, read_write> dctY_x: array<vec4<f32>>;
@group(0) @binding(1) var<uniform>             dctYP:  DctParams;

@compute @workgroup_size(16, 16)
fn lk_dct_yuv(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let j = i32(gid3.x);
    let i = i32(gid3.y);
    let row = dctYP.W / 4;
    if (j >= row || i >= dctYP.H) { return; }
    let plane = dctYP.H * row;
    let o = i * row + j;
    let y = dctY_x[o];
    let u = dctY_x[o + plane];
    let v = dctY_x[o + 2 * plane];
    let g = y - 0.25 * (u + v);
    dctY_x[o] = (u + g) / dctYP.wb_r;
    dctY_x[o + plane] = g / dctYP.wb_g;
    dctY_x[o + 2 * plane] = (v + g) / dctYP.wb_b;
}

// -------------------------------------------------- lk_dzsub / lk_boxblur / lk_dadd
// Mean preservation after each prior call: d = z - x; d <- boxblur_r^2(d)
// (two separable passes ~ Gaussian); x += d. The C++ host loop (MeanPreserve)
// turned into kernels so no HR-sized readback is needed mid-solve.
struct LkBlurParams { w: i32, h: i32, r: i32, dir: i32, };

@group(0) @binding(0) var<storage, read>       lkD_z:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkD_x:  array<f32>;
@group(0) @binding(2) var<storage, read_write> lkD_d:  array<f32>;
@group(0) @binding(3) var<uniform>             lkD_p:  LkMaxParams;

@compute @workgroup_size(256)
fn lk_dzsub(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let idx = i32(gid3.x);
    if (idx >= i32(lkD_p.n)) { return; }
    lkD_d[idx] = lkD_z[idx] - lkD_x[idx];
}

// Separable box blur (radius r), direction 0 = rows / 1 = columns, clamped
// edges. The dispatch z walks the 3 channel planes.
@group(0) @binding(0) var<storage, read>       lkBB_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> lkBB_out: array<f32>;
@group(0) @binding(2) var<uniform>             lkBB_bp:  LkBlurParams;

@compute @workgroup_size(16, 16)
fn lk_boxblur(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    let P = lkBB_bp;
    if (x >= P.w || y >= P.h) { return; }
    let plane = i32(gid3.z);
    let HW = P.w * P.h;
    let o = plane * HW + y * P.w + x;
    var s = 0.0;
    if (P.dir == 0) {
        for (var d = -P.r; d <= P.r; d++) { s = s + lkBB_in[o + clampi(d, -x, P.w - 1 - x)]; }
    } else {
        for (var d = -P.r; d <= P.r; d++) { s = s + lkBB_in[o + clampi(d, -y, P.h - 1 - y) * P.w]; }
    }
    lkBB_out[o] = s / f32(2 * P.r + 1);
}

@group(0) @binding(0) var<storage, read>       lkA_d:  array<f32>;
@group(0) @binding(1) var<storage, read_write> lkA_x:  array<f32>;
@group(0) @binding(2) var<uniform>             lkA_p:  LkMaxParams;

@compute @workgroup_size(256)
fn lk_dadd(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let idx = i32(gid3.x);
    if (idx >= i32(lkA_p.n)) { return; }
    lkA_x[idx] = lkA_x[idx] + lkA_d[idx];
}

// ------------------------------------------------------- lk_notch_* / lk_x_*
// GPU port of lkr_host.js notchBayerPeriod (NotchBayerPeriod) and of
// finishLook's Bayer-period notch section: remove the three Bayer-period
// components (-1)^x, (-1)^y, (-1)^(x+y) of a plane (period 1) or the four
// sensor-site components at ω = π/period (site scale on an s× upsampled
// grid). Demodulate by the carrier, 5x5 separable low-pass, remodulate,
// subtract. The low-pass MUST be zero on the carrier's harmonic comb: B3 at
// the per-pixel period (H(π) = 0), [1,2,2,2,1]/8 at the site scale (zero on
// the whole comb). Period 1 uses square-wave demodulation (carrier phase
// locked to the CFA grid); the site scale uses quadrature demodulation (4
// modes: ωx, ωy, ωx±ωy) so arbitrary carrier phase is removed — see the
// CPU reference for the full rationale. Identical math to the host loops;
// run per solve tile for the start image's site-chroma clean and
// finishLook's chroma/luma notches (~800 ms/tile of JS FIRs → ~2 ms GPU).
//
// One notch = per mode: lk_notch_mod (demodulate) → lk_notch_box (H, V)
// → lk_notch_sub (remodulate + subtract). Carrier planes are built once
// per merge by lk_notch_carrier. The luma/chroma glue (lk_x_*) mirrors
// finishLook: L = q·x, C = wb·x_c − L, notch(C), x_c = (L + C)/wb, plus the
// noise-gated luma notch and the clip-halo keep (hot count, 7×7 dilate,
// restore of pre-notch values).
struct NotchParams {
    hw: i32, w: i32, h: i32, mode: i32,
    period: i32, complex: i32, axis: i32, _pad0: i32,
    sr: f32, sq: f32,
};
struct LcParams {
    hw: i32, chan: i32, _pad0: i32, _pad1: i32,
    q0: f32, q1: f32, q2: f32, wb_c: f32,
    wb0: f32, wb1: f32, wb2: f32, _pad2: f32,
};
struct HotParams {
    hw: i32, w: i32, h: i32, _pad0: i32,
    level: f32, _pad1: f32, _pad2: f32, _pad3: f32,
};

fn nb_refl(i: i32, n: i32) -> i32 {
    if (i < 0) { return -i; }
    if (i >= n) { return 2 * n - 2 - i; }
    return i;
}

// Carrier planes for one mode: real modes 0..2 (square wave, S unwritten),
// complex modes 3..6 (quadrature pairs at ω = π/period).
@group(0) @binding(0) var<storage, read_write> lkNTc_c: array<f32>;
@group(0) @binding(1) var<storage, read_write> lkNTc_s: array<f32>;
@group(0) @binding(2) var<uniform>             lkP_nc:  NotchParams;

@compute @workgroup_size(16, 16)
fn lk_notch_carrier(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    let P = lkP_nc;
    if (x >= P.w || y >= P.h) { return; }
    let i = y * P.w + x;
    if (P.complex == 0) {
        var sg = 1.0;
        if (P.mode == 1) { sg = select(1.0, -1.0, (y & 1) == 1); }
        else if (P.mode == 2) { sg = select(1.0, -1.0, ((x + y) & 1) == 1); }
        else { sg = select(1.0, -1.0, (x & 1) == 1); }
        lkNTc_c[i] = sg;
    } else {
        let om = 3.14159265 / f32(P.period);
        let cx = cos(om * f32(x)); let sx = sin(om * f32(x));
        let cy = cos(om * f32(y)); let sy = sin(om * f32(y));
        if (P.mode == 3) { lkNTc_c[i] = cx; lkNTc_s[i] = sx; }
        else if (P.mode == 4) { lkNTc_c[i] = cy; lkNTc_s[i] = sy; }
        else if (P.mode == 5) { lkNTc_c[i] = cx * cy - sx * sy; lkNTc_s[i] = sx * cy + cx * sy; }
        else { lkNTc_c[i] = cx * cy + sx * sy; lkNTc_s[i] = sx * cy - cx * sy; }
    }
}

// Demodulate: r = sr·P·C, q = sq·P·S (real modes: sq = 0, q ≡ 0).
@group(0) @binding(0) var<storage, read>       lkNTm_p: array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTm_c: array<f32>;
@group(0) @binding(2) var<storage, read>       lkNTm_s: array<f32>;
@group(0) @binding(3) var<storage, read_write> lkNTm_r: array<f32>;
@group(0) @binding(4) var<storage, read_write> lkNTm_q: array<f32>;
@group(0) @binding(5) var<uniform>             lkP_nm:  NotchParams;

@compute @workgroup_size(256)
fn lk_notch_mod(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_nm;
    if (i >= P.hw) { return; }
    let v = lkNTm_p[i];
    lkNTm_r[i] = P.sr * v * lkNTm_c[i];
    lkNTm_q[i] = select(0.0, P.sq * v * lkNTm_s[i], P.complex == 1);
}

// One axis of the separable low-pass, REFLECT boundary (as the CPU box()).
@group(0) @binding(0) var<storage, read>       lkNTb_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> lkNTb_out: array<f32>;
@group(0) @binding(2) var<uniform>             lkP_nb:  NotchParams;

@compute @workgroup_size(16, 16)
fn lk_notch_box(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    let P = lkP_nb;
    if (x >= P.w || y >= P.h) { return; }
    var k = array<f32, 5>(0.125, 0.25, 0.25, 0.25, 0.125);
    if (P.period == 1) { k = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625); }
    var acc = 0.0;
    if (P.axis == 0) {
        for (var d = -2; d <= 2; d++) { acc = acc + k[d + 2] * lkNTb_in[y * P.w + nb_refl(x + d, P.w)]; }
    } else {
        for (var d = -2; d <= 2; d++) { acc = acc + k[d + 2] * lkNTb_in[nb_refl(y + d, P.h) * P.w + x]; }
    }
    lkNTb_out[y * P.w + x] = acc;
}

// Remodulate + subtract: P -= box(sr·P·C)·C - box(sq·P·S)·S.
@group(0) @binding(0) var<storage, read_write> lkNTn2_p: array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTn2_r: array<f32>;
@group(0) @binding(2) var<storage, read>       lkNTn2_q: array<f32>;
@group(0) @binding(3) var<storage, read>       lkNTn2_c: array<f32>;
@group(0) @binding(4) var<storage, read>       lkNTn2_s: array<f32>;
@group(0) @binding(5) var<uniform>             lkP_nts:  NotchParams;

@compute @workgroup_size(256)
fn lk_notch_sub(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_nts;
    if (i >= P.hw) { return; }
    lkNTn2_p[i] = lkNTn2_p[i] - (lkNTn2_r[i] * lkNTn2_c[i] - lkNTn2_q[i] * lkNTn2_s[i]);
}

// Luma of a 3-plane RGB image: L = q0·x + q1·x_G + q2·x_B (wb-space weights).
@group(0) @binding(0) var<storage, read>       lkNTl_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> lkNTl_l: array<f32>;
@group(0) @binding(2) var<uniform>             lkP_ntl: LcParams;

@compute @workgroup_size(256)
fn lk_x_luma(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_ntl;
    if (i >= P.hw) { return; }
    lkNTl_l[i] = P.q0 * lkNTl_x[i] + P.q1 * lkNTl_x[P.hw + i] + P.q2 * lkNTl_x[2 * P.hw + i];
}

// Chroma of channel chan: C = wb·x_c - L.
@group(0) @binding(0) var<storage, read>       lkNTk_x: array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTk_l: array<f32>;
@group(0) @binding(2) var<storage, read_write> lkNTk_c: array<f32>;
@group(0) @binding(3) var<uniform>             lkP_ntk: LcParams;

@compute @workgroup_size(256)
fn lk_x_chroma(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_ntk;
    if (i >= P.hw) { return; }
    lkNTk_c[i] = P.wb_c * lkNTk_x[P.chan * P.hw + i] - lkNTk_l[i];
}

// Recombine channel chan after its chroma notch: x_c = (L + C) / wb.
@group(0) @binding(0) var<storage, read_write> lkNTg_x: array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTg_l: array<f32>;
@group(0) @binding(2) var<storage, read>       lkNTg_c: array<f32>;
@group(0) @binding(3) var<uniform>             lkP_ntg: LcParams;

@compute @workgroup_size(256)
fn lk_x_chmerge(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_ntg;
    if (i >= P.hw) { return; }
    lkNTg_x[P.chan * P.hw + i] = (lkNTg_l[i] + lkNTg_c[i]) / P.wb_c;
}

// Noise-gated luma notch apply: t = clamp((ns-1)/0.4142, 0, 1),
// x_c += t·(Ln - L)/wb_c. ns is the vec4-packed noise-equalization map
// (lk_nscale layout: slot q covers pixels 4q..4q+3).
@group(0) @binding(0) var<storage, read_write> lkNTo_x:  array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTo_l:  array<f32>;
@group(0) @binding(2) var<storage, read>       lkNTo_ln: array<f32>;
@group(0) @binding(3) var<storage, read>       lkNTo_ns: array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             lkP_nto:  LcParams;

@compute @workgroup_size(256)
fn lk_x_lnapply(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_nto;
    if (i >= P.hw) { return; }
    let t = clamp((lkNTo_ns[i >> 2][i & 3] - 1.0) / 0.4142, 0.0, 1.0);
    if (t <= 0.0) { return; }
    let d = t * (lkNTo_ln[i] - lkNTo_l[i]);
    lkNTo_x[i] = lkNTo_x[i] + d / P.wb0;
    lkNTo_x[P.hw + i] = lkNTo_x[P.hw + i] + d / P.wb1;
    lkNTo_x[2 * P.hw + i] = lkNTo_x[2 * P.hw + i] + d / P.wb2;
}

// Clip-halo keep: count pixels with max channel ≥ level (0.92·clip), then
// dilate to the 7×7 halo and restore the PRE-notch values there (the notches
// ring around a clipped point and pull the clipped core below clip level).
@group(0) @binding(0) var<storage, read>       lkNTh_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> lkNTh_n: atomic<u32>;
@group(0) @binding(2) var<uniform>             lkP_nth: HotParams;

@compute @workgroup_size(256)
fn lk_hot_count(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_nth;
    if (i >= P.hw) { return; }
    let mx = max(lkNTh_x[i], max(lkNTh_x[P.hw + i], lkNTh_x[2 * P.hw + i]));
    if (mx >= P.level) { atomicAdd(&lkNTh_n, 1u); }
}

@group(0) @binding(0) var<storage, read>       lkNTd_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> lkNTd_h: array<u32>;
@group(0) @binding(2) var<uniform>             lkP_ntd: HotParams;

@compute @workgroup_size(16, 16)
fn lk_halo_dilate(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x);
    let y = i32(gid3.y);
    let P = lkP_ntd;
    if (x >= P.w || y >= P.h) { return; }
    var hot = 0u;
    for (var dy = -3; dy <= 3; dy++) {
        let yy = clampi(y + dy, 0, P.h - 1);
        for (var dx = -3; dx <= 3; dx++) {
            let xx = clampi(x + dx, 0, P.w - 1);
            let j = yy * P.w + xx;
            let mx = max(lkNTd_x[j], max(lkNTd_x[P.hw + j], lkNTd_x[2 * P.hw + j]));
            if (mx >= P.level) { hot = 1u; }
        }
    }
    lkNTd_h[y * P.w + x] = hot;
}

@group(0) @binding(0) var<storage, read>       lkNTr_k: array<f32>;
@group(0) @binding(1) var<storage, read>       lkNTr_h: array<u32>;
@group(0) @binding(2) var<storage, read_write> lkNTr_x: array<f32>;
@group(0) @binding(3) var<uniform>             lkP_ntr: HotParams;

@compute @workgroup_size(256)
fn lk_halo_restore(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = i32(gid3.x);
    let P = lkP_ntr;
    if (i >= P.hw) { return; }
    if (lkNTr_h[i] == 0u) { return; }
    lkNTr_x[i] = lkNTr_k[i];
    lkNTr_x[P.hw + i] = lkNTr_k[P.hw + i];
    lkNTr_x[2 * P.hw + i] = lkNTr_k[2 * P.hw + i];
}




// ===========================================================================
// ==   WEIGHTED-AVERAGE MERGE + FLOAT PACKED WARP (composable plans)       ==
// ===========================================================================
// New for the phase-5 hybrid operators (src/burst/mergeWeightedAverage.js):
// a global Sigma(w*x)/Sigma(w) combiner over materialized warped frames,
// the small adapters that resample foreign trust maps into sensor-res
// weights, and a float-field warp that operates on PACKED (2x2-grouped)
// planes — per-phase interpolation, so fractional shifts never mix CFA
// colors the way a float warp on the mosaic plane would.

struct WaAccParams { w: i32, h: i32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read>       wa_plane:  array<f32>;
@group(0) @binding(1) var<storage, read>       wa_weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> wa_num:    array<f32>;
@group(0) @binding(3) var<storage, read_write> wa_den:    array<f32>;
@group(0) @binding(4) var<uniform>             wa_p:      WaAccParams;

@compute @workgroup_size(8, 8)
fn wa_accumulate(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x); let y = i32(gid3.y);
    if (x >= wa_p.w || y >= wa_p.h) { return; }
    let i = y * wa_p.w + x;
    let wt = wa_weight[i];
    wa_num[i] += wt * wa_plane[i];
    wa_den[i] += wt;
}

struct WaDivParams { w: i32, h: i32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read>       wd_num: array<f32>;
@group(0) @binding(1) var<storage, read>       wd_den: array<f32>;
@group(0) @binding(2) var<storage, read_write> wd_out: array<f32>;
@group(0) @binding(3) var<uniform>             wd_p:   WaDivParams;

@compute @workgroup_size(8, 8)
fn wa_divide(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x); let y = i32(gid3.y);
    if (x >= wd_p.w || y >= wd_p.h) { return; }
    let i = y * wd_p.w + x;
    let d = wd_den[i];
    wd_out[i] = select(wd_num[i] / d, 0.0, d <= 1e-6);
}

struct WaChParams { n: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<storage, read>       wc_in:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> wc_out: array<f32>;
@group(0) @binding(2) var<uniform>             wc_p:   WaChParams;

@compute @workgroup_size(256)
fn wa_extract_x(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= wc_p.n) { return; }
    wc_out[i] = wc_in[i].x;
}

@group(0) @binding(0) var<storage, read>       wm_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> wm_out: array<f32>;
@group(0) @binding(2) var<uniform>             wm_p:   WaChParams;

@compute @workgroup_size(256)
fn wa_mismatch_weight(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= wm_p.n) { return; }
    wm_out[i] = clamp(1.0 - 10.0 * (wm_in[i] - 0.2), 0.0, 1.0);
}

// Float-grid warp on a packed vec4 plane. The grid holds flow in LK-plane px
// (srLK convention): sensor displacement = flow * (guideBlock), packed-px
// displacement = flow * flow_scale with flow_scale = guideBlock/2. Texel
// centers are at integer+0.5 in sensor coords; the packed texel (x,y)
// covers sensor (2x,2y)+0.5-ish, and every channel's sample point in its own
// plane is exactly (x + disp.x, y + disp.y) (the per-channel offsets cancel
// between the channel's sensor position and its plane index).
struct WfpParams {
    in_w: i32, in_h: i32, n_tiles_x: i32, n_tiles_y: i32,
    tile_s: f32, flow_scale: f32, _p0: u32, _p1: u32,
};
@group(0) @binding(0) var<storage, read>       wf_in:   array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> wf_out:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       wf_grid: array<vec2<f32>>;
@group(0) @binding(3) var<uniform>             wf_p:    WfpParams;

fn wf_sample(x: f32, y: f32) -> vec4<f32> {
    let x0 = clampi(i32(floor(x)), 0, wf_p.in_w - 1);
    let y0 = clampi(i32(floor(y)), 0, wf_p.in_h - 1);
    let x1 = clampi(x0 + 1, 0, wf_p.in_w - 1);
    let y1 = clampi(y0 + 1, 0, wf_p.in_h - 1);
    let fx = clamp(x - f32(x0), 0.0, 1.0);
    let fy = clamp(y - f32(y0), 0.0, 1.0);
    let a = wf_in[y0 * wf_p.in_w + x0];
    let b = wf_in[y0 * wf_p.in_w + x1];
    let c = wf_in[y1 * wf_p.in_w + x0];
    let d = wf_in[y1 * wf_p.in_w + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

@compute @workgroup_size(8, 8)
fn warp_float_packed(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x); let y = i32(gid3.y);
    if (x >= wf_p.in_w || y >= wf_p.in_h) { return; }
    // bilinear grid lookup at this texel's padded-sensor position
    // (same index math as sr_grid_lookup: u = (sx + 0.5)/tile_s - 1)
    let px = f32(2 * x + 1);
    let py = f32(2 * y + 1);
    let u = (px + 0.5) / wf_p.tile_s - 1.0;
    let v = (py + 0.5) / wf_p.tile_s - 1.0;
    let x0 = clampi(i32(floor(u)), 0, wf_p.n_tiles_x - 1);
    let y0 = clampi(i32(floor(v)), 0, wf_p.n_tiles_y - 1);
    let x1 = clampi(x0 + 1, 0, wf_p.n_tiles_x - 1);
    let y1 = clampi(y0 + 1, 0, wf_p.n_tiles_y - 1);
    let gu = clamp(u - f32(x0), 0.0, 1.0);
    let gv = clamp(v - f32(y0), 0.0, 1.0);
    let a = wf_grid[y0 * wf_p.n_tiles_x + x0];
    let b = wf_grid[y0 * wf_p.n_tiles_x + x1];
    let c = wf_grid[y1 * wf_p.n_tiles_x + x0];
    let d = wf_grid[y1 * wf_p.n_tiles_x + x1];
    let fl = mix(mix(a, b, gu), mix(c, d, gu), gv) * wf_p.flow_scale;
    wf_out[y * wf_p.in_w + x] = wf_sample(f32(x) + fl.x, f32(y) + fl.y);
}

// ---- robustness override blending (src/robustness.js) ---------------------
// w' = mix(w, v, s) in place, with an optional block window (blk_* in plane
// texels, the usual convention). strength/value planes are pre-resampled to
// the weight plane's dims by the host.

struct RobOvParams { w: i32, h: i32, blk_x0: i32, blk_y0: i32, blk_x1: i32, blk_y1: i32, };
@group(0) @binding(0) var<storage, read_write> robov_weight:   array<f32>;
@group(0) @binding(1) var<storage, read>       robov_strength: array<f32>;
@group(0) @binding(2) var<storage, read>       robov_value:    array<f32>;
@group(0) @binding(3) var<uniform>             robov_p:        RobOvParams;

@compute @workgroup_size(8, 8)
fn robustness_blend(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let x = i32(gid3.x) + robov_p.blk_x0;
    let y = i32(gid3.y) + robov_p.blk_y0;
    if (x >= robov_p.blk_x1 || y >= robov_p.blk_y1) { return; }
    let i = y * robov_p.w + x;
    robov_weight[i] = mix(robov_weight[i], robov_value[i], clamp(robov_strength[i], 0.0, 1.0));
}

// Same blend on the SR robustness vec4 plane (weight broadcast in .xyz;
// .w preserved).

struct RbvParams { n: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<storage, read_write> rbv_rob:      array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       rbv_strength: array<f32>;
@group(0) @binding(2) var<storage, read>       rbv_value:    array<f32>;
@group(0) @binding(3) var<uniform>             rbv_p:        RbvParams;

@compute @workgroup_size(256)
fn robustness_blend_vec4(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= rbv_p.n) { return; }
    let w = mix(rbv_rob[i].x, rbv_value[i], clamp(rbv_strength[i], 0.0, 1.0));
    rbv_rob[i] = vec4<f32>(w, w, w, rbv_rob[i].w);
}

// Frequency-domain merge derives its per-tile weight from the mismatch
// plane in-kernel (clamp(1-10(m-0.2))); blend in weight space and store the
// mismatch that reproduces the blended weight under the same ramp.

struct RbmParams { n: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<storage, read_write> rbm_mismatch: array<f32>;
@group(0) @binding(1) var<storage, read>       rbm_strength: array<f32>;
@group(0) @binding(2) var<storage, read>       rbm_value:    array<f32>;
@group(0) @binding(3) var<uniform>             rbm_p:        RbmParams;

@compute @workgroup_size(256)
fn robustness_mismatch(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= rbm_p.n) { return; }
    let w = clamp(1.0 - 10.0 * (rbm_mismatch[i] - 0.2), 0.0, 1.0);
    let w2 = mix(w, rbm_value[i], clamp(rbm_strength[i], 0.0, 1.0));
    rbm_mismatch[i] = 0.2 + (1.0 - w2) / 10.0;
}

// Generic zero-fill for recycled pooled buffers (GPUContext buffer pooling):
// n f32 elements, stride = gridDim.x * workgroup_size for >65535 groups.
struct ClParams { n: u32, stride: u32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read_write> cl_buf: array<f32>;
@group(0) @binding(1) var<uniform>            cl_p:   ClParams;
@compute @workgroup_size(256)
fn clear_buffer(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x + gid3.y * cl_p.stride;
    if (i >= cl_p.n) { return; }
    cl_buf[i] = 0.0;
}

`;
