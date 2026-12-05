// CPU-side stages of the LK-Reloaded merge — direct ports of the C++ in
// matthew777777/LK-Reloaded-Super-Resolution (tools/lkr-pipeline/src/main/cpp):
//
//   lkr_host.cpp    noiseSigma / noiseAB (burst's own noise fit),
//                   demosaicBilinear, upsampleBilinear
//   lkr_mhc.cpp     mhcCoherent (the coherent MHC demosaic start image;
//                   generalized from RGGB to the burst's 2x2 CFA)
//   lkr_solver.cpp  boxBlur, meanPreserve, shadowWeight, notchBayerPeriod,
//                   finishLook (the "DSLR look" finishing)
//   lkr_full.cpp    binnedGrey, exposure-gain estimation, feather weights
//
// Everything here runs per solve tile (512 LR px) or once per merge on the
// reference frame; arrays are planar f32 unless noted. Unlike the C++, the
// CFA is carried explicitly (cfa = [c0,c1,c2,c3], 0=R 1=G 2=B, row-major) —
// generalized to any repeat-cell width (2 Bayer / 6 X-Trans) via the color-
// site lists below; `mosaic` defaults to 2 everywhere.

// ----------------------------------------------------------- noise fit

// Positions (row, col) within the mosaic cell of every site of one color
// channel. `idx` picks a site (mod length) — Bayer's two green quads are the
// classic case; X-Trans yields the 20 green / 8 red / 8 blue sites.
function colorSites(cfa, mosaic, color) {
  const m = mosaic ?? 2;
  const sites = [];
  for (let q = 0; q < m * m; q++) if ((cfa[q] | 0) === color) sites.push([(q / m) | 0, q % m]);
  if (!sites.length) for (let q = 0; q < m * m; q++) sites.push([(q / m) | 0, q % m]);
  return sites;
}

// Robust scalar noise sigma of one normalized raw frame (MAD of a 5-point
// Laplacian on a green plane, /sqrt(20)). Port of NoiseSigma; for non-Bayer
// mosaics the plane is one repeat-cell site of the dominant color, sampled at
// stride mosaic — the Laplacian taps stay same-color (the /sqrt(20)
// normalization depends only on the coefficient structure and per-sample
// noise independence, not on the site distance).
export function noiseSigma(raw, h, w, cfa, mosaic = 2) {
  const m = mosaic ?? 2;
  const [gy, gx] = colorSites(cfa, m, 1)[0];
  const gh = Math.floor((h - gy) / m), gw = Math.floor((w - gx) / m);
  const g = (i, j) => raw[(m * i + gy) * w + m * j + gx];
  const d = [];
  for (let i = 1; i < gh - 1; i++)
    for (let j = 1; j < gw - 1; j++)
      d.push(4 * g(i, j) - g(i - 1, j) - g(i + 1, j) - g(i, j - 1) - g(i, j + 1));
  if (d.length === 0) return 0.01;
  const med = medianOf(d.slice());
  for (let i = 0; i < d.length; i++) d[i] = Math.abs(d[i] - med);
  return 1.4826 * medianOf(d) / Math.sqrt(20.0);
}

// Poisson-Gaussian fit var = a x + b from one normalized raw frame: block
// Laplacian energy, binned by level, bias-corrected 5th percentile per bin,
// weighted NNLS over the active sets {a,b}, {a}, {b}. Port of NoiseAB; the
// two sampled planes are the first two sites of the dominant color (the
// Bayer green quads) at stride mosaic. Returns { a, b }; falls back to
// a = 0, b = 1e-6 on degenerate input.
export function noiseAB(raw, h, w, cfa, mosaic = 2) {
  const mos = mosaic ?? 2;
  const sites = colorSites(cfa, mos, 1);
  const B = 8;
  const ms = [], vs = [];
  for (let plane = 0; plane < 2; plane++) {
    const [py, px] = sites[plane % sites.length];
    const gh = Math.floor((h - py) / mos), gw = Math.floor((w - px) / mos);
    const g = (i, j) => raw[(mos * i + py) * w + mos * j + px];
    const dh = gh - 2, dw = gw - 2;
    const Hb = Math.floor(dh / B), Wb = Math.floor(dw / B);
    for (let bi = 0; bi < Hb; bi++)
      for (let bj = 0; bj < Wb; bj++) {
        let sum = 0, n = 0, peak = 0;
        const d2 = new Float64Array(B * B);
        for (let y = 0; y < B; y++)
          for (let x = 0; x < B; x++) {
            const i = 1 + bi * B + y, j = 1 + bj * B + x;
            const dd = (4 * g(i, j) - g(i - 1, j) - g(i + 1, j) - g(i, j - 1) - g(i, j + 1)) / Math.sqrt(20.0);
            d2[n++] = dd * dd;
            sum += g(i, j);
            peak = Math.max(peak, g(i, j), g(i - 1, j), g(i + 1, j), g(i, j - 1), g(i, j + 1));
          }
        // A block touching the white level has its variance clipped away —
        // mark it unusable.
        ms.push(peak > 0.97 ? -1.0 : sum / (B * B));
        let energy = 0;
        for (let t = 0; t < d2.length; t++) energy += d2[t];
        vs.push(energy / (B * B));
      }
  }
  const m = [], v = [];
  for (let i = 0; i < ms.length; i++)
    if (ms[i] > 0.002 && ms[i] < 0.9) { m.push(ms[i]); v.push(vs[i]); }
  if (m.length < 40) return { a: 0, b: 1e-6 };
  const BINS = Math.max(2, Math.min(16, Math.floor(m.length / 40)));
  const edges = Array.from({ length: BINS + 1 }, (_, e) => quantile(m, e / BINS));
  const X = [], Y = [], Wt = [];
  for (let e = 0; e < BINS; e++) {
    const sm = [], sv = [];
    for (let i = 0; i < m.length; i++)
      if (m[i] >= edges[e] && m[i] <= edges[e + 1]) { sm.push(m[i]); sv.push(v[i]); }
    if (sm.length < 20) continue;
    X.push(medianOf(sm));
    // Flattest 5% of blocks per level (texture is never flatter than noise);
    // 0.67 approximates the 5% quantile of the 8x8 mean Laplacian energy
    // under white Gaussian noise.
    Y.push(Math.max(quantile(sv, 0.05) / 0.67, 1e-10));
    Wt.push(Math.sqrt(sm.length));
  }
  // Noise variance never falls as the level rises: drop a bin at < half the
  // variance of every brighter bin (crushed / smoothed shadows).
  {
    const X2 = [], Y2 = [], W2 = [];
    let floorAbove = Infinity;
    const keep = new Array(X.length).fill(true);
    for (let i = X.length - 1; i >= 0; i--) {
      if (Y[i] < 0.5 * floorAbove) keep[i] = floorAbove === Infinity;
      floorAbove = Math.min(floorAbove, Y[i]);
    }
    for (let i = 0; i < X.length; i++)
      if (keep[i]) { X2.push(X[i]); Y2.push(Y[i]); W2.push(Wt[i]); }
    if (X2.length >= 2) { X.length = 0; Y.length = 0; Wt.length = 0; X.push(...X2); Y.push(...Y2); Wt.push(...W2); }
  }
  if (X.length < 2) return { a: 0, b: 1e-6 };
  // Weighted NNLS on rows (X, 1) * (Wt/Y) = Wt: enumerate active sets.
  const fit = (ua, ub) => {
    let s11 = 0, s12 = 0, s22 = 0, r1 = 0, r2 = 0;
    for (let i = 0; i < X.length; i++) {
      const c = Wt[i] / Y[i], x1 = ua ? X[i] * c : 0, x2 = ub ? c : 0;
      s11 += x1 * x1; s12 += x1 * x2; s22 += x2 * x2; r1 += x1 * Wt[i]; r2 += x2 * Wt[i];
    }
    let a = 0, b = 0;
    if (ua && ub) {
      const det = s11 * s22 - s12 * s12;
      if (Math.abs(det) < 1e-300) return null;
      a = (r1 * s22 - r2 * s12) / det;
      b = (s11 * r2 - s12 * r1) / det;
    } else if (ua) {
      a = s11 > 0 ? r1 / s11 : 0;
    } else {
      b = s22 > 0 ? r2 / s22 : 0;
    }
    return a >= 0 && b >= 0 ? { a, b } : null;
  };
  const resid = (a, b) => {
    let r = 0;
    for (let i = 0; i < X.length; i++) {
      const e = (a * X[i] + b) * Wt[i] / Y[i] - Wt[i];
      r += e * e;
    }
    return r;
  };
  let best = Infinity, ba = 0, bb = 1e-10;
  for (const [ua, ub] of [[true, true], [true, false], [false, true]]) {
    const f = fit(ua, ub);
    if (f) {
      const r = resid(f.a, f.b);
      if (r < best) { best = r; ba = f.a; bb = f.b; }
    }
  }
  return { a: ba, b: Math.max(bb, 1e-10) };
}

// First and second green quad (row, col) of a 2x2 CFA; RGGB -> (0,1), (1,0).
// (Kept for compatibility with older callers/tests; the merge path uses
// colorSites.)
function greenQuad(cfa, idx) {
  const found = [];
  for (let q = 0; q < 4; q++) if (cfa[q] === 1) found.push([q >> 1, q & 1]);
  return found[idx % found.length] ?? [0, 1];
}

function medianOf(arr) {
  if (!arr.length) return 0;
  arr.sort((x, y) => x - y);
  const n = arr.length, m = n >> 1;
  return (n & 1) ? arr[m] : 0.5 * (arr[m - 1] + arr[m]);
}

function quantile(v, q) {   // numpy 'linear'
  const s = v.slice().sort((x, y) => x - y);
  const pos = q * (s.length - 1);
  const i = Math.floor(pos), f = pos - i;
  return i + 1 < s.length ? s[i] * (1 - f) + s[i + 1] * f : s[i];
}

// ------------------------------------------------------- start image

// Coherent Mallinaka-style demosaic ("MHC", the encoded-video coherent start
// image of the RawLens/LK-Reloaded app family): directional green estimation
// followed by gradient-weighted colour interpolation. Port of lkr_mhc.cpp's
// RunCoherent / MhcCoherentRggb, generalized to the burst's 2x2 CFA.
// raw: normalized [0,1] mosaic h*w; returns 3 planar planes (R,G,B).
export function mhcCoherent(raw, h, w, cfa) {
  const HW = h * w;
  const rgb = new Float32Array(3 * HW);
  // quad -> channel, channel -> quads
  const chanOf = (x, y) => cfa[((y & 1) << 1) | (x & 1)];
  const mir = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
  const fetch = (x, y) => Math.min(1, Math.max(0, raw[mir(y, h) * w + mir(x, w)]));
  const green = new Float32Array(HW);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const c = fetch(x, y);
      let g;
      if (chanOf(x, y) === 1) {
        g = c;
      } else {
        const n = fetch(x, y - 1), south = fetch(x, y + 1);
        const we = fetch(x - 1, y), e = fetch(x + 1, y);
        const ch = 2 * c - fetch(x - 2, y) - fetch(x + 2, y);
        const cv = 2 * c - fetch(x, y - 2) - fetch(x, y + 2);
        const gh = 0.5 * (we + e) + 0.25 * ch, gv = 0.5 * (n + south) + 0.25 * cv;
        const dh = Math.abs(we - e) + 0.5 * Math.abs(ch), dv = Math.abs(n - south) + 0.5 * Math.abs(cv);
        const hh = dh * dh + 1e-8, vv = dv * dv + 1e-8;
        g = Math.max(0, (gh * vv + gv * hh) / (hh + vv));
      }
      green[y * w + x] = g;
    }
  const gAt = (x, y) => green[mir(y, h) * w + mir(x, w)];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const col = chanOf(x, y);
      const c = fetch(x, y);
      const g = col === 1 ? c : gAt(x, y);
      let red, blue;
      if (col === 1) {
        const we = fetch(x - 1, y), e = fetch(x + 1, y);
        const n = fetch(x, y - 1), south = fetch(x, y + 1);
        const gw = gAt(x - 1, y), ge = gAt(x + 1, y);
        const gn = gAt(x, y - 1), gs = gAt(x, y + 1);
        const ww = 0.001 + Math.abs(g - ge) + Math.abs(c - fetch(x + 2, y));
        const w2 = 0.001 + Math.abs(g - gw) + Math.abs(c - fetch(x - 2, y));
        const wn = 0.001 + Math.abs(g - gs) + Math.abs(c - fetch(x, y + 2));
        const ws = 0.001 + Math.abs(g - gn) + Math.abs(c - fetch(x, y - 2));
        const ew = g + (ww * (we - ge) + w2 * (e - gw)) / (ww + w2);
        const ns = g + (wn * (n - gn) + ws * (south - gs)) / (wn + ws);
        const redEW = chanOf(x + 1, y) === 0;
        red = redEW ? ew : ns;
        blue = redEW ? ns : ew;
      } else {
        const nw = fetch(x - 1, y - 1), ne = fetch(x + 1, y - 1);
        const sw = fetch(x - 1, y + 1), se = fetch(x + 1, y + 1);
        const gnw = gAt(x - 1, y - 1), gne = gAt(x + 1, y - 1);
        const gsw = gAt(x - 1, y + 1), gse = gAt(x + 1, y + 1);
        const wnw = 1 / (0.001 + Math.abs(g - gnw) + Math.abs(nw - se));
        const wse = 1 / (0.001 + Math.abs(g - gse) + Math.abs(nw - se));
        const wne = 1 / (0.001 + Math.abs(g - gne) + Math.abs(ne - sw));
        const wsw = 1 / (0.001 + Math.abs(g - gsw) + Math.abs(ne - sw));
        const opposite = g + (wnw * (nw - gnw) + wne * (ne - gne) + wsw * (sw - gsw) + wse * (se - gse))
          / (wnw + wne + wsw + wse);
        red = col === 0 ? c : opposite;
        blue = col === 2 ? c : opposite;
      }
      const i = y * w + x;
      rgb[i] = Math.min(4, Math.max(0, red));
      rgb[HW + i] = Math.min(4, Math.max(0, g));
      rgb[2 * HW + i] = Math.min(4, Math.max(0, blue));
    }
  return rgb;
}

// scipy-style bilinear demosaic of one normalized mosaic frame
// (convolve(raw*mask, k, 'mirror') / convolve(mask, k)); returns 3 planes.
// (x0, y0) = the crop's position in the SENSOR grid: the CFA is indexed by
// ABSOLUTE coordinates — a solve tile crop starts at arbitrary mosaic phase
// (the last tile column starts at W − tileEdge, e.g. 128 for a 384-px frame,
// ≡ 2 mod 6), and demosaicing it with tile-local coordinates scrambles the
// pattern. Bayer is immune in practice (tile origins are always even), but
// the phase is carried for both.
//
// Bayer: the original 3x3 normalized convolution, kept verbatim so the Bayer
// path stays bit-identical.
//
// Larger mosaics (X-Trans 6x6): a GREEN-BASED construction — the solver's
// HQS anchor pulls toward this start image with strength comparable to the
// data term (mu = lambda at the end of the noise schedule), so the start
// must carry real detail or the solve settles at (data + start)/2. Direct
// per-color convolution smooths every channel; instead L = the green plane
// (20 of 36 sites — dense) and each other channel interpolates its
// difference-to-green (smooth even across edges), then x_c = L + interp(c−L).
// Radius 2 covers every color's nearest same-color site (Chebyshev ≤ 2 on
// real X-Trans patterns); den == 0 falls back to the center sample.
export function demosaicBilinear(raw, h, w, cfa, mosaic = 2, x0 = 0, y0 = 0) {
  const m = mosaic ?? 2;
  if (m <= 2) {
    const HW = h * w;
    const rgb = new Float32Array(3 * HW);
    const k = [[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]];
    const mir = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
    const chanOf = (x, y) => cfa[((y + y0) % m) * m + ((x + x0) % m)];
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        const num = [0, 0, 0], den = [0, 0, 0];
        for (let di = -1; di <= 1; di++)
          for (let dj = -1; dj <= 1; dj++) {
            const ii = mir(i + di, h), jj = mir(j + dj, w);
            const c = chanOf(jj, ii);   // (x = column, y = row)
            const kv = k[di + 1][dj + 1];
            num[c] += kv * raw[ii * w + jj];
            den[c] += kv;
          }
        const here = chanOf(j, i);
        for (let c = 0; c < 3; c++) {
          rgb[(c * h + i) * w + j] = den[c] > 0 ? num[c] / den[c]
            : (c === here ? raw[i * w + j] : 0);
        }
      }
    return rgb;
  }
  // green-based start (mosaic > 2)
  const HW = h * w;
  const rgb = new Float32Array(3 * HW);
  const R = 2;
  const w1 = [1, 4, 6, 4, 1];   // 1-D binomial; the 2-D kernel is its outer product
  const k = [];
  for (let di = 0; di < 5; di++) {
    const row = [];
    for (let dj = 0; dj < 5; dj++) row.push((w1[di] * w1[dj]) / 256);
    k.push(row);
  }
  const mir = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
  const chanOf = (x, y) => cfa[((y + y0) % m) * m + ((x + x0) % m)];
  // pass 1: the green plane — exact at green sites, normalized convolution of
  // the green mask only at the other sites (X-Trans has green neighbors within
  // ±2, so a plain normalized convolution would blur the sites too)
  const green = new Float32Array(HW);
  for (let i = 0; i < h; i++)
    for (let j = 0; j < w; j++) {
      if (chanOf(j, i) === 1) { green[i * w + j] = raw[i * w + j]; continue; }
      let num = 0, den = 0;
      for (let di = -R; di <= R; di++)
        for (let dj = -R; dj <= R; dj++) {
          const ii = mir(i + di, h), jj = mir(j + dj, w);
          if (chanOf(jj, ii) === 1) {
            const kv = k[di + R][dj + R];
            num += kv * raw[ii * w + jj];
            den += kv;
          }
        }
      green[i * w + j] = den > 0 ? num / den : raw[i * w + j];
    }
  // pass 2: per non-green channel c: interpolate (c − green) over c-sites,
  // add green; the green plane is already the sharp estimate
  const diff = new Float32Array(HW);
  for (let c = 0; c < 3; c++) {
    if (c === 1) {
      rgb.set(green, HW);
      continue;
    }
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        if (chanOf(j, i) === c) { diff[i * w + j] = raw[i * w + j] - green[i * w + j]; continue; }
        let num = 0, den = 0;
        for (let di = -R; di <= R; di++)
          for (let dj = -R; dj <= R; dj++) {
            const ii = mir(i + di, h), jj = mir(j + dj, w);
            if (chanOf(jj, ii) === c) {
              const kv = k[di + R][dj + R];
              num += kv * (raw[ii * w + jj] - green[ii * w + jj]);
              den += kv;
            }
          }
        diff[i * w + j] = den > 0 ? num / den : 0;
      }
    for (let i = 0; i < HW; i++) {
      rgb[c * HW + i] = Math.min(4, Math.max(0, green[i] + diff[i]));
    }
  }
  return rgb;
}

// torch.nn.functional.interpolate(mode='bilinear', align_corners=False):
// src = (dst + 0.5)/s - 0.5, clamped at 0; upper neighbour clamped to n-1.
export function upsampleBilinear(src, C, h, w, s) {
  const H = s * h, W = s * w;
  const dst = new Float32Array(C * H * W);
  for (let c = 0; c < C; c++)
    for (let Y = 0; Y < H; Y++) {
      const sy = Math.max((Y + 0.5) / s - 0.5, 0.0);
      const y0 = Math.min(Math.floor(sy), h - 1), y1 = Math.min(y0 + 1, h - 1);
      const ay = sy - y0;
      for (let X = 0; X < W; X++) {
        const sx = Math.max((X + 0.5) / s - 0.5, 0.0);
        const x0 = Math.min(Math.floor(sx), w - 1), x1 = Math.min(x0 + 1, w - 1);
        const ax = sx - x0;
        const P = c * h * w;
        const top = src[P + y0 * w + x0] * (1 - ax) + src[P + y0 * w + x1] * ax;
        const bot = src[P + y1 * w + x0] * (1 - ax) + src[P + y1 * w + x1] * ax;
        dst[(c * H + Y) * W + X] = top * (1 - ay) + bot * ay;
      }
    }
  return dst;
}

// ---------------------------------------------------------- finishing

// Separable running-sum box blur (radius r, clamped edges), in place.
function boxBlur(a, H, W, r) {
  const tmp = new Float32Array(Math.max(H, W));
  for (let i = 0; i < H; i++) {
    const row = i * W;
    let s = 0;
    for (let j = -r; j <= r; j++) s += a[row + Math.min(Math.max(j, 0), W - 1)];
    for (let j = 0; j < W; j++) {
      tmp[j] = s / (2 * r + 1);
      s += a[row + Math.min(j + r + 1, W - 1)] - a[row + Math.max(j - r, 0)];
    }
    for (let j = 0; j < W; j++) a[row + j] = tmp[j];
  }
  for (let j = 0; j < W; j++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += a[Math.min(Math.max(i, 0), H - 1) * W + j];
    for (let i = 0; i < H; i++) {
      tmp[i] = s / (2 * r + 1);
      s += a[Math.min(i + r + 1, H - 1) * W + j] - a[Math.max(i - r, 0) * W + j];
    }
    for (let i = 0; i < H; i++) a[i * W + j] = tmp[i];
  }
}

// x += lowpass(z - x), per plane (two box passes ~ Gaussian). The prior must
// not move the local mean: GAT-domain denoising lifts night shadows.
export function meanPreserve(z, x, H, W, r) {
  const HW = H * W;
  const d = new Float32Array(HW);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < HW; i++) d[i] = z[c * HW + i] - x[c * HW + i];
    boxBlur(d, H, W, r);
    boxBlur(d, H, W, r);
    for (let i = 0; i < HW; i++) x[c * HW + i] += d[i];
  }
}

// 0..1 shadow weight per HR pixel from the local luma of z (box r=4) and the
// noise model: ratio of relative noise at L to that at mid-grey 0.18, ramped
// over 1.5..5. Port of ShadowWeight.
export function shadowWeight(z, H, W, { noiseA, noiseB, wb }) {
  const HW = H * W;
  const q = [0.25 * wb[0], 0.5 * wb[1], 0.25 * wb[2]];
  const L = new Float32Array(HW);
  for (let i = 0; i < HW; i++) L[i] = q[0] * z[i] + q[1] * z[HW + i] + q[2] * z[2 * HW + i];
  boxBlur(L, H, W, 4);
  const a = noiseA, b = Math.max(noiseB, 1e-12);
  const relMid = Math.sqrt(a * 0.18 + b) / 0.18;
  const out = new Float32Array(HW);
  for (let i = 0; i < HW; i++) {
    const l = Math.max(L[i], 1e-5);
    const rho = Math.sqrt(a * l + b) / l / relMid;
    out[i] = Math.min(Math.max((rho - 1.5) / 3.5, 0.0), 1.0);
  }
  return out;
}

// Removes the three Bayer-period components (-1)^x, (-1)^y, (-1)^(x+y) of a
// plane: demodulate, B3 low-pass (local amplitude), remodulate, subtract.
// Random grain and real texture are barely touched; periodic zipper/maze
// structure left by the CFA sampling is removed. Port of NotchBayerPeriod.
// `period` (1 or the zoom factor s) sets the square size of the alternating
// sign: 1 = per-pixel Bayer period; s = the sensor-SITE scale on an s×
// upsampled grid (2×2 output px per CFA site at 2×).
export function notchBayerPeriod(P, H, W, period = 1) {
  // Demodulate by the carrier, lowpass the local amplitude, remodulate,
  // subtract. The lowpass MUST be zero on the carrier's harmonic comb: a
  // response ε at the comb leaks ε·|sg| of ANY constant signal into the
  // estimate, and subtracting sg·ε·A cuts that signal's DC by ε (sg² = 1)
  // — reusing the B3 binomial at the site scale (H(π/2) = 0.25) desaturated
  // chroma ~25% per stripe mode. Period 1 (per-pixel carrier, comb at π):
  // B3, H(π) = 0. Site scale (comb at π/2, π, 3π/2): [1,2,2,2,1]/8, zero
  // on the whole comb, centered, DC-preserving.
  const k = period === 1
    ? [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16]
    : [1 / 8, 2 / 8, 2 / 8, 2 / 8, 1 / 8];
  const refl = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
  const HW = H * W;
  const t = new Float32Array(HW);
  const box = (a) => {
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        let s = 0;
        for (let d = -2; d <= 2; d++) s += k[d + 2] * a[row + refl(x + d, W)];
        t[row + x] = s;
      }
    }
    for (let y = 0; y < H; y++) {
      const rows = [-2, -1, 0, 1, 2].map((d) => refl(y + d, H) * W);
      for (let x = 0; x < W; x++) {
        let s = 0;
        for (let d = 0; d < 5; d++) s += k[d] * t[rows[d] + x];
        a[y * W + x] = s;
      }
    }
  };
  if (period === 1) {
    // Per-pixel Bayer carrier: the artifact is hard phase-locked to the CFA
    // grid, so square-wave demodulation suffices (and touches only the
    // square-wave-aligned projection of the spectrum).
    const m = new Float32Array(HW);
    for (let mode = 0; mode < 3; mode++) {
      const sg = (x, y) => {
        const px = (x / period) | 0, py = (y / period) | 0;
        return ((mode === 0 ? px : mode === 1 ? py : px + py) & 1) ? -1 : 1;
      };
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) m[y * W + x] = P[y * W + x] * sg(x, y);
      box(m);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) P[y * W + x] -= m[y * W + x] * sg(x, y);
    }
    return;
  }
  // Site scale: complex (quadrature) demodulation at the site carrier
  // ω = π/period, per mode (x, y, diagonal). Square-wave demodulation only
  // removes the carrier's IN-PHASE projection: a period-4 pattern at
  // arbitrary phase φ demodulates to ∝cos φ, which vanishes at φ = 90° —
  // exactly the phase that half-pixel-shifted demosaic interpolation leaves
  // on the start image's complementary sites (cosine through a half-pixel
  // delay comes out as sine). Complex demodulation shifts the carrier to DC
  // in both quadratures (2·Re[v·e^{-iφ}] → amplitude A e^{iφ}), while every
  // other component lands on the kernel's H(ω) = 0: P's DC → −ω, the other
  // two modes' carriers → (0,ω)/(ω,0) or their sum — all killed by the
  // separable kernel, so each mode removes only its own carrier in any
  // phase.
  const w = Math.PI / period;
  const cosX = new Float32Array(W), sinX = new Float32Array(W);
  const cosY = new Float32Array(H), sinY = new Float32Array(H);
  for (let x = 0; x < W; x++) { cosX[x] = Math.cos(w * x); sinX[x] = Math.sin(w * x); }
  for (let y = 0; y < H; y++) { cosY[y] = Math.cos(w * y); sinY[y] = Math.sin(w * y); }
  const dr = new Float32Array(HW), di = new Float32Array(HW);
  // Four carrier phases: x, y, and BOTH diagonals. At period 1 the anti-
  // diagonal (ω,−ω) coincides with the diagonal (π ≡ −π), so three modes
  // suffice there; at the site frequency ω = π/2 they are distinct — and
  // both are real: the quincunx green lattice's reciprocal vectors lie on
  // both diagonals, so its sampling artifacts appear in either.
  const NM = 4;
  const cosP = [], sinP = [];
  for (let m = 0; m < NM; m++) { cosP.push(new Float32Array(HW)); sinP.push(new Float32Array(HW)); }
  for (let y = 0; y < H; y++) {
    const cy = cosY[y], sy = sinY[y], row = y * W;
    for (let x = 0; x < W; x++) {
      const cx = cosX[x], sx = sinX[x], i = row + x;
      cosP[0][i] = cx; sinP[0][i] = sx;                          // φ = wx
      cosP[1][i] = cy; sinP[1][i] = sy;                          // φ = wy
      cosP[2][i] = cx * cy - sx * sy; sinP[2][i] = sx * cy + cx * sy; // wx+wy
      cosP[3][i] = cx * cy + sx * sy; sinP[3][i] = sx * cy - cx * sy; // wx−wy
    }
  }
  for (let mode = 0; mode < NM; mode++) {
    const C = cosP[mode], S = sinP[mode];
    for (let i = 0; i < HW; i++) { const v = P[i]; dr[i] = 2 * v * C[i]; di[i] = -2 * v * S[i]; }
    box(dr); box(di);
    for (let i = 0; i < HW; i++) P[i] -= dr[i] * C[i] - di[i] * S[i]; // Re(â·e^{iφ}) = Re·cos − Im·sin
  }
}

/**
 * The "DSLR look" finish (not in the paper): colour of x without Bayer-period
 * structure, plus luminance-only grain = grain * notch(L(z - x)); shadow
 * chroma cleanup toward the local mean; highlight desaturation of fully
 * clipped pixels. Port of FinishLook. Operates in place on x (3 planar
 * planes of H*W, camera-linear [0,1]); z = the data-fit image.
 *
 * @param {object} p { notch, grain, clip, highlightDesat, shadowChroma,
 *                     wb: [r,g,b], equalizeStrength, shadowBoost }
 */
export function finishLook(z, x, H, W, p, noiseScale = null, shadow = null) {
  if (!p.notch && p.grain <= 0 && !shadow && !p.highlightDesat) return;
  const HW = H * W;
  const q = [0.25 * p.wb[0], 0.5 * p.wb[1], 0.25 * p.wb[2]];
  const L = new Float32Array(HW), C = new Float32Array(HW);
  // Clip halo: the Bayer-period notches ring around a clipped point and pull
  // the clipped core below the clip level (stays magenta otherwise). Keep
  // the solved values within 3 px of any near-clipped pixel.
  let halo = null, keep = null;
  if (p.notch) {
    const hot = new Uint8Array(HW);
    let any = false;
    for (let i = 0; i < HW; i++)
      if (Math.max(x[i], x[HW + i], x[2 * HW + i]) >= 0.92 * p.clip) { hot[i] = 1; any = true; }
    if (any) {
      halo = new Uint8Array(HW);
      const r = 3;
      for (let Y = 0; Y < H; Y++)
        for (let X = 0; X < W; X++) {
          if (!hot[Y * W + X]) continue;
          for (let dy = -r; dy <= r; dy++)
            for (let dx = -r; dx <= r; dx++) {
              const yy = Y + dy, xx = X + dx;
              if (yy >= 0 && yy < H && xx >= 0 && xx < W) halo[yy * W + xx] = 1;
            }
        }
      keep = x.slice();
    }
  }
  if (p.notch) {
    for (let i = 0; i < HW; i++) L[i] = q[0] * x[i] + q[1] * x[HW + i] + q[2] * x[2 * HW + i];
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < HW; i++) C[i] = p.wb[c] * x[c * HW + i] - L[i];
      notchBayerPeriod(C, H, W);
      // Site-scale pass (2×): at the sensor-site scale each channel's plane
      // is measured only on its own CFA sites — the complementary sites hold
      // interpolated/solver-carried chroma whose Bayer-phase error reads as
      // a green/magenta site checker. Real chroma has no sensor-Nyquist
      // energy through real optics, so this is safe where luma is not.
      if (p.site > 1) notchBayerPeriod(C, H, W, p.site);
      for (let i = 0; i < HW; i++) x[c * HW + i] = (L[i] + C[i]) / p.wb[c];
    }
  }
  // Luma Bayer-period notch ONLY where frames were rejected: there each
  // Bayer site is measured by a different subset of frames, leaving a
  // regular site-to-site brightness pattern. Strength follows the
  // contributing-frame factor (full at f >= sqrt(2)).
  if (p.notch && noiseScale) {
    for (let i = 0; i < HW; i++) L[i] = q[0] * x[i] + q[1] * x[HW + i] + q[2] * x[2 * HW + i];
    const Ln = L.slice();
    notchBayerPeriod(Ln, H, W);
    for (let i = 0; i < HW; i++) {
      const t = Math.min(Math.max((noiseScale[i] - 1.0) / 0.4142, 0.0), 1.0);
      if (t <= 0.0) continue;
      const d = t * (Ln[i] - L[i]);
      for (let c = 0; c < 3; c++) x[c * HW + i] += d / p.wb[c];
    }
  }
  if (halo)
    for (let i = 0; i < HW; i++)
      if (halo[i]) for (let c = 0; c < 3; c++) x[c * HW + i] = keep[c * HW + i];
  finishLookRest(z, x, H, W, p, noiseScale, shadow);
}

// The notch-free remainder of FinishLook — luminance grain re-injection
// (its luma difference is still Bayer-period notched on the host when
// p.notch is set), shadow chroma cleanup toward the local mean (two box
// passes r=3, luma untouched), and highlight desaturation of fully clipped
// pixels. Split from finishLook so the merge can run the Bayer-period
// notch section on the GPU (lk_notch_* / lk_x_* kernels during solveTile)
// and only this part on the host; finishLook = notch section + this.
export function finishLookRest(z, x, H, W, p, noiseScale = null, shadow = null) {
  if (p.grain <= 0 && !shadow && !p.highlightDesat) return;
  const HW = H * W;
  const q = [0.25 * p.wb[0], 0.5 * p.wb[1], 0.25 * p.wb[2]];
  const L = new Float32Array(HW);
  if (p.grain > 0) {
    for (let i = 0; i < HW; i++)
      L[i] = q[0] * (z[i] - x[i]) + q[1] * (z[HW + i] - x[HW + i]) + q[2] * (z[2 * HW + i] - x[2 * HW + i]);
    if (p.notch) notchBayerPeriod(L, H, W);
    // Grain where fewer frames contributed is noisier by noiseScale: return
    // proportionally less, so the grain level matches across the image.
    for (let c = 0; c < 3; c++)
      for (let i = 0; i < HW; i++)
        x[c * HW + i] += p.grain * L[i]
          / (noiseScale ? 1 + p.equalizeStrength * (noiseScale[i] - 1.0) : 1.0)
          / (shadow ? 1 + p.shadowBoost * shadow[i] : 1.0)
          / p.wb[c];
  }
  // Shadow chroma: blend chroma (wb-space, minus luma) toward its local mean
  // (two box passes r=3) by shadowChroma * shadow weight. Luma untouched.
  if (shadow && p.shadowChroma > 0) {
    for (let i = 0; i < HW; i++) L[i] = q[0] * x[i] + q[1] * x[HW + i] + q[2] * x[2 * HW + i];
    const tmp = new Float32Array(HW);
    for (let c = 0; c < 3; c++) {
      const Cc = new Float32Array(HW);
      for (let i = 0; i < HW; i++) Cc[i] = p.wb[c] * x[c * HW + i] - L[i];
      const Cb = Cc.slice();
      boxBlur(Cb, H, W, 3);
      boxBlur(Cb, H, W, 3);
      for (let i = 0; i < HW; i++) {
        const t = p.shadowChroma * shadow[i];
        x[c * HW + i] = (L[i] + Cc[i] + t * (Cb[i] - Cc[i])) / p.wb[c];
      }
    }
  }
  // Neutralise only pixels with no remaining unsaturated colour channel.
  // One-channel clipping is common in sunsets: the other channels still
  // contain valid colour. Do not expand this mask into coloured neighbours.
  if (p.highlightDesat) {
    const lo = 0.92 * p.clip, hi = p.clip;
    for (let i = 0; i < HW; i++) {
      const mn = Math.min(x[i], x[HW + i], x[2 * HW + i]);
      const m = Math.min(Math.max((mn - lo) / Math.max(hi - lo, 1e-6), 0.0), 1.0);
      if (m <= 0.0) continue;
      const Lw = q[0] * x[i] + q[1] * x[HW + i] + q[2] * x[2 * HW + i];   // wb-space luma
      for (let c = 0; c < 3; c++) {
        const neutral = Lw / p.wb[c];
        x[c * HW + i] += m * (neutral - x[c * HW + i]);
      }
    }
  }
}

// ------------------------------------------------- coarse alignment aid

// Grey image at 1/bin of the sensor grid: mean of all bin x bin raw samples
// (per-position black subtracted, white-normalized). Port of BinnedGrey,
// reading directly from a u16 mosaic frame (Bayer 2x2 or X-Trans 6x6).
export function binnedGrey(data, W, x0, y0, gw, gh, bin, black, white, mosaic = 2) {
  const m = mosaic ?? 2;
  const out = new Float32Array(gw * gh);
  const inv = 1.0 / (bin * bin);
  for (let bi = 0; bi < gh; bi++)
    for (let bj = 0; bj < gw; bj++) {
      let s = 0;
      for (let i = 0; i < bin; i++) {
        const y = y0 + bi * bin + i;
        const ry = (y % m) * m;
        for (let j = 0; j < bin; j++) {
          const x = x0 + bj * bin + j;
          const cell = ry + (x % m);
          s += (data[y * W + x] - black[cell]) / (white - black[cell]);
        }
      }
      out[bi * gw + bj] = s * inv;
    }
  return out;
}

// Median of the in-range values (0.01..0.9) of a binned grey frame — the
// per-frame exposure gain estimator (AE steps inside a burst: up to 4%
// measured; an uncompensated step biases the merge and makes every robust /
// temporal test see "motion"). Port of lkr_full.cpp's median_of.
export function greyMedian(g) {
  const u = [];
  for (let i = 0; i < g.length; i++) if (g[i] > 0.01 && g[i] < 0.9) u.push(g[i]);
  return u.length ? medianOf(u) : 0.0;
}

/**
 * Least-squares 6-param affine (a11 a12 tx a21 a22 ty) mapping frame-k
 * coords u to reference coords q, from the alignment-grid samples
 * (u_i, q_i). Solves the normal equations in closed form; degenerate input
 * (too few samples, rank collapse) returns the identity. All units LR px.
 */
export function fitAffine(samples) {
  // normal equations of sum ||q - A u - t||^2 with unknowns
  // (a11, a12, tx, a21, a22, ty); the x/y rows decouple into two 3x3 systems.
  let sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, n = 0;
  let bx00 = 0, bx01 = 0, bx02 = 0, by00 = 0, by01 = 0, by02 = 0;
  for (const [u, q] of samples) {
    sxx += u[0] * u[0]; sxy += u[0] * u[1]; syy += u[1] * u[1];
    sx += u[0]; sy += u[1]; n += 1;
    bx00 += u[0] * q[0]; bx01 += u[1] * q[0]; bx02 += q[0];
    by00 += u[0] * q[1]; by01 += u[1] * q[1]; by02 += q[1];
  }
  if (n < 6) return [1, 0, 0, 0, 1, 0];
  const solve3 = (m, b) => {
    // Gaussian elimination with partial pivoting on a symmetric 3x3.
    const M = [
      [m[0][0] + 1e-9, m[0][1], m[0][2], b[0]],
      [m[1][0], m[1][1] + 1e-9, m[1][2], b[1]],
      [m[2][0], m[2][1], m[2][2] + 1e-9, b[2]],
    ];
    for (let c = 0; c < 3; c++) {
      let p = c;
      for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-20) return null;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < 3; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = [0, 0, 0];
    for (let i = 2; i >= 0; i--) {
      let v = M[i][3];
      for (let j = i + 1; j < 3; j++) v -= M[i][j] * x[j];
      x[i] = v / M[i][i];
    }
    return x;
  };
  const mx = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]];
  const xa = solve3(mx, [bx00, bx01, bx02]);
  const ya = solve3(mx, [by00, by01, by02]);
  if (!xa || !ya) return [1, 0, 0, 0, 1, 0];
  return [xa[0], xa[1], xa[2], ya[0], ya[1], ya[2]];
}
