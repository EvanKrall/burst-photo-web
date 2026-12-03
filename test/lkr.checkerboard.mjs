// Checkerboard diagnostic for the LK-Reloaded merge (2px*2px pattern, 4px
// period at 2x). Builds controlled synthetic bursts (realistic aperture
// sampling at per-frame subpixel phases + optional per-frame exposure
// differences) and measures the LR-scale (sensor-Nyquist) structure of the
// merged output:
//   * coherent  (-1)^(x+y), (-1)^x, (-1)^y amplitudes of the 2x2 box means,
//   * total LR-scale high-pass RMS (catches sinusoidal/varying-phase forms),
//   * correlation of that structure with local scene detail,
//   * the start image's own Bayer-period content (the mu*(z-x) attractor).
//
// Usage: node test/lkr.checkerboard.mjs

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { notchBayerPeriod } from '../src/lkr_host.js';

// ---- unit: the site-scale notch must remove the carrier in ANY phase ----
// Square-wave demodulation only removes the in-phase projection (a sine-
// phase carrier demodulates to ∝cos φ = 0 at φ=90°). The complex pass must
// kill all phases, leave carrier-free signal alone, and not move the DC.
const unitNotch = () => {
  const H = 128, W = 128, M = 12;
  const smooth = (x, y) => 0.1 + 0.05 * Math.sin((2 * Math.PI * x) / W) * Math.cos((2 * Math.PI * y) / H);
  const meanIn = (P) => {
    let s = 0, n = 0;
    for (let y = M; y < H - M; y++) for (let x = M; x < W - M; x++) { s += P[y * W + x]; n++; }
    return s / n;
  };
  let worstResid = 0, worstDc = 0;
  for (const deg of [0, 30, 45, 60, 90, 137]) {
    const fx = (deg * Math.PI) / 180, fy = (((deg * 137) % 360) * Math.PI) / 180;
    const P = new Float32Array(H * W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        P[y * W + x] = smooth(x, y)
          + 0.03 * Math.sin((Math.PI * x) / 2 + fx) * Math.sin((Math.PI * y) / 2 + fy);
    const dc0 = meanIn(P);
    notchBayerPeriod(P, H, W, 2);
    // residual amplitude of the injected carrier (interior projection on the
    // pattern and its quadrature partner; product-of-sines normalization 1/4)
    let cr = 0, ci = 0, n = 0;
    for (let y = M; y < H - M; y++)
      for (let x = M; x < W - M; x++) {
        const px = (Math.PI * x) / 2 + fx, py = (Math.PI * y) / 2 + fy;
        const v = P[y * W + x];
        cr += v * Math.sin(px) * Math.sin(py);
        ci += v * Math.cos(px) * Math.sin(py);
        n++;
      }
    worstResid = Math.max(worstResid, (4 / n) * Math.hypot(cr, ci));
    worstDc = Math.max(worstDc, Math.abs(meanIn(P) - dc0));
  }
  // carrier-free signal must pass untouched
  const Q = new Float32Array(H * W);
  let maxErr = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) Q[y * W + x] = smooth(x, y);
  notchBayerPeriod(Q, H, W, 2);
  for (let y = M; y < H - M; y++) for (let x = M; x < W - M; x++) maxErr = Math.max(maxErr, Math.abs(Q[y * W + x] - smooth(x, y)));
  const ok = worstResid < 0.002 && worstDc < 0.001 && maxErr < 0.002;
  const DN = (v) => v * (4095 - 64);
  console.log(`unit notch(site, phase sweep): resid=${DN(worstResid).toFixed(2)} DN  dcErr=${DN(worstDc).toFixed(2)} DN  smoothErr=${DN(maxErr).toFixed(2)} DN  ${ok ? 'PASS' : 'FAIL'}`);
  return ok;
};

if (!unitNotch()) process.exit(1);

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8131;
const chromePath = process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json',
};

const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    if (!res.headersSent) {
      res.writeHead(200, { 'Content-Type': MIME[extname(file)] ?? 'application/octet-stream' });
      res.end(data);
    }
  } catch {
    if (!res.headersSent) res.writeHead(404);
    res.end('nope');
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: false,
  protocolTimeout: 600000,
  args: ['--window-size=900,700', '--enable-unsafe-webgpu'],
});

const log = (...a) => console.log(...a);
let failed = false;

try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('[pageexception]', String(e).slice(0, 400)));
  page.on('console', (m) => {
    if (m.type() === 'error') console.log('[page error]', m.text().slice(0, 300));
  });
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  // The synthetic lives on window so a second evaluate (the crop round-trip)
  // can rerun it at a different grid size. `keep` also returns the C0 burst
  // and its full merge for the crop comparison.
  await page.evaluate(async () => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
    const { mhcCoherent, upsampleBilinear } = await import('/src/lkr_host.js');
    window.__gpuErrors = [];
    const dev = (await initGPU()).device;
    dev.addEventListener('uncapturederror', (e) => window.__gpuErrors.push(String(e.error?.message || e.message).slice(0, 300)));
    window.__lkrSynthetic = async ({ W, H }, { runs = true, keep = false } = {}) => {
    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error')
      .map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- continuous scene on the HR grid (2W x 2H), smooth + detail patches
    const HW = 2 * W, HH = 2 * H;              // HR grid
    const BLACK = [64, 64, 64, 64], WHITE = 4095;
    const clamp01 = (v) => Math.max(0.02, Math.min(0.95, v));
    const scene = (x, y) => {
      const u = x / HW, v = y / HH;
      let s = 0.20
        + 0.10 * Math.sin(2 * Math.PI * 3 * u) * Math.cos(2 * Math.PI * 2 * v)
        + 0.06 * Math.sin(2 * Math.PI * 13 * u + 1.7)
        + 0.05 * Math.cos(2 * Math.PI * 11 * v + 0.4);
      // 3-4 px (HR) detail patches — this is where demosaic/phase errors live
      const g1 = Math.exp(-(((x - HW * 0.3) ** 2 + (y - HH * 0.5) ** 2) / (34 * 34)));
      const g2 = Math.exp(-(((x - HW * 0.7) ** 2 + (y - HH * 0.4) ** 2) / (28 * 28)));
      const g3 = Math.exp(-(((x - HW * 0.5) ** 2 + (y - HH * 0.75) ** 2) / (30 * 30)));
      s += 0.06 * g1 * Math.sin(x * 1.9) * Math.sin(y * 2.1);
      s += 0.05 * g2 * Math.sin((x + y) * 1.6);
      s += 0.05 * g3 * Math.sin(x * 1.3 + 2 * y * 0.9);
      return clamp01(s);
    };

    // low-frequency chroma over the grayscale luminance scene — real images
    // have chroma, and the desaturation bug was invisible on grayscale tests
    const chromaR = (x, y) => 1 + 0.35 * Math.sin(2 * Math.PI * 2.3 * x / HW + 0.7) * Math.cos(2 * Math.PI * 1.7 * y / HH + 1.1);
    const chromaB = (x, y) => 1 + 0.35 * Math.cos(2 * Math.PI * 1.9 * x / HW + 2.0) * Math.sin(2 * Math.PI * 2.6 * y / HH + 0.3);

    // frame: 4x4 aperture box sample at subpixel phase (fx, fy) in sensor px
    const mkFrame = ({ fx = 0, fy = 0, gR = 1, gB = 1, gG = 1, flick = 0, noise = 0.006, seed = 7 }) => {
      const data = new Uint16Array(W * H);
      let st = (seed * 2654435761) >>> 0 || 1;
      const rnd = () => {
        st |= 0; st = (st + 0x6D2B79F5) | 0;
        let t = Math.imul(st ^ (st >>> 15), 1 | st);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      const gauss = () => (rnd() + rnd() + rnd() + rnd() - 2) * 1.732;
      for (let i = 0; i < H; i++) {
        // flicker: row-band luminance modulation (rolling-shutter beat), 12-px bands
        const band = flick * (((i / 12) | 0) % 2 ? 1 : -1);
        for (let j = 0; j < W; j++) {
          const cell = (i % 2) * 2 + (j % 2);
          let acc = 0;
          for (let oy = 0; oy < 4; oy++)
            for (let ox = 0; ox < 4; ox++) {
              const x = 2 * j + 0.25 * (ox + 0.5) + 2 * fx;
              const y = 2 * i + 0.25 * (oy + 0.5) + 2 * fy;
              const cx = Math.min(HW - 0.01, Math.max(0, x));
              const cy = Math.min(HH - 0.01, Math.max(0, y));
              acc += scene(cx, cy) * (cell === 0 ? chromaR(cx, cy) : cell === 3 ? chromaB(cx, cy) : 1);
            }
          let v = acc / 16;
          const g = cell === 0 ? gR : cell === 3 ? gB : gG;
          v = v * g + band * 0.2 + noise * gauss();
          data[i * W + j] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + v * (WHITE - BLACK[cell]))));
        }
      }
      return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2] };
    };

    // tremor-like subpixel phases (sensor px); ref is (0,0)
    const PHASES = [
      [0, 0], [0.42, -0.18], [-0.31, 0.52], [0.57, 0.28], [-0.48, -0.61],
      [0.21, 0.66], [-0.66, 0.12], [0.49, -0.47], [-0.18, -0.31],
    ];

    // ---- metrics --------------------------------------------------------
    // LR-scale structure of the merged output: A = 2x2 box mean (per-output
    // pixel-group), S = A − 4-neighbour mean. Report coherent checker/stripe
    // amplitudes plus total demodulated RMS (catches varying-phase patterns).
    const pattern = (pixels, outW, outH, margin = 24) => {
      const N = outW * outH;
      const L = new Float64Array(N);
      for (let p = 0; p < N; p++)
        L[p] = 0.25 * pixels[3 * p] + 0.5 * pixels[3 * p + 1] + 0.25 * pixels[3 * p + 2];
      const aw = outW >> 1, ah = outH >> 1;
      const A = new Float64Array(aw * ah);
      for (let y = 0; y < ah; y++)
        for (let x = 0; x < aw; x++) {
          const o = 2 * y * outW + 2 * x;
          A[y * aw + x] = 0.25 * (L[o] + L[o + 1] + L[o + outW] + L[o + outW + 1]);
        }
      const mx = margin >> 1, my = margin >> 1;
      let n = 0, s2 = 0, cCheck = 0, cX = 0, cY = 0, d2 = 0, bias = 0;
      for (let y = my + 1; y < ah - my - 1; y++)
        for (let x = mx + 1; x < aw - mx - 1; x++) {
          const S = A[y * aw + x]
            - 0.25 * (A[y * aw + x - 1] + A[y * aw + x + 1] + A[(y - 1) * aw + x] + A[(y + 1) * aw + x]);
          const eC = ((x + y) & 1) ? -1 : 1, eX = (x & 1) ? -1 : 1, eY = (y & 1) ? -1 : 1;
          n++; s2 += S * S; bias += S;
          cCheck += S * eC; cX += S * eX; cY += S * eY;
          const mc = S * eC; d2 += mc * mc;
        }
      const rmsS = Math.sqrt(s2 / n);
      const aCheck = cCheck / n, aX = cX / n, aY = cY / n;
      const mMean = cCheck / n;
      const rmsDemod = Math.sqrt(Math.max(0, d2 / n - mMean * mMean));
      return { rmsS, aCheck, aX, aY, rmsDemod, meanBias: bias / n, dn: (v) => v * (WHITE - 64) };
    };

    // RMS chroma (wb-space minus luma, R and B planes) over the interior —
    // the desaturation detector
    const saturation = (pixels, outW, outH, margin = 24) => {
      let n = 0, s2 = 0;
      for (let y = margin; y < outH - margin; y++)
        for (let x = margin; x < outW - margin; x++) {
          const p = y * outW + x;
          const L = 0.25 * pixels[3 * p] + 0.5 * pixels[3 * p + 1] + 0.25 * pixels[3 * p + 2];
          s2 += (pixels[3 * p] - L) ** 2 + (pixels[3 * p + 2] - L) ** 2;
          n++;
        }
      return Math.sqrt(s2 / (2 * n));
    };

    // Quadrature site-carrier energy of the chroma planes — sees period-4
    // content in ANY phase. The square-wave demod metrics above only project
    // on the in-phase component; a sine-phase site checker (what half-pixel-
    // shifted demosaic interpolation leaves) is invisible to them. Complex-
    // demodulate each chroma plane at the site frequency per mode, lowpass
    // both quadratures with the comb-zero kernel, reconstruct, RMS.
    const quadCarrier = (pixels, outW, outH, margin = 24) => {
      const k = [1 / 8, 2 / 8, 2 / 8, 2 / 8, 1 / 8];
      const refl = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
      const N = outW * outH;
      const cosX = new Float32Array(outW), sinX = new Float32Array(outW);
      const cosY = new Float32Array(outH), sinY = new Float32Array(outH);
      for (let x = 0; x < outW; x++) { cosX[x] = Math.cos((Math.PI / 2) * x); sinX[x] = Math.sin((Math.PI / 2) * x); }
      for (let y = 0; y < outH; y++) { cosY[y] = Math.cos((Math.PI / 2) * y); sinY[y] = Math.sin((Math.PI / 2) * y); }
      const tt = new Float32Array(N);
      const lp = (a) => {
        for (let y = 0; y < outH; y++) {
          const row = y * outW;
          for (let x = 0; x < outW; x++) {
            let s = 0;
            for (let d = -2; d <= 2; d++) s += k[d + 2] * a[row + refl(x + d, outW)];
            tt[row + x] = s;
          }
        }
        for (let y = 0; y < outH; y++) {
          const rows = [-2, -1, 0, 1, 2].map((d) => refl(y + d, outH) * outW);
          for (let x = 0; x < outW; x++) {
            let s = 0;
            for (let d = 0; d < 5; d++) s += k[d] * tt[rows[d] + x];
            a[y * outW + x] = s;
          }
        }
      };
      const recon = (c) => {
        const P = new Float32Array(N), R = new Float32Array(N);
        for (let p = 0; p < N; p++)
          P[p] = pixels[3 * p + c] - (0.25 * pixels[3 * p] + 0.5 * pixels[3 * p + 1] + 0.25 * pixels[3 * p + 2]);
        const dr = new Float32Array(N), di = new Float32Array(N);
        // four carrier phases: x, y, both diagonals (distinct at ω = π/2)
        const cosP = [], sinP = [];
        for (let m = 0; m < 4; m++) { cosP.push(new Float32Array(N)); sinP.push(new Float32Array(N)); }
        for (let y = 0; y < outH; y++) {
          const cy = cosY[y], sy = sinY[y], row = y * outW;
          for (let x = 0; x < outW; x++) {
            const cx = cosX[x], sx = sinX[x], i = row + x;
            cosP[0][i] = cx; sinP[0][i] = sx;
            cosP[1][i] = cy; sinP[1][i] = sy;
            cosP[2][i] = cx * cy - sx * sy; sinP[2][i] = sx * cy + cx * sy;
            cosP[3][i] = cx * cy + sx * sy; sinP[3][i] = sx * cy - cx * sy;
          }
        }
        for (let mode = 0; mode < 4; mode++) {
          const C = cosP[mode], S = sinP[mode];
          for (let i = 0; i < N; i++) { const v = P[i]; dr[i] = 2 * v * C[i]; di[i] = -2 * v * S[i]; }
          lp(dr); lp(di);
          for (let i = 0; i < N; i++) R[i] += dr[i] * C[i] - di[i] * S[i]; // Re(â·e^{iφ})
        }
        return R;
      };
      const rms = (A) => {
        let n = 0, s = 0;
        for (let y = margin; y < outH - margin; y++)
          for (let x = margin; x < outW - margin; x++) { const v = A[y * outW + x]; s += v * v; n++; }
        return Math.sqrt(s / n);
      };
      const RA = recon(0), GA = recon(1), BA = recon(2);
      let n = 0, s = 0;
      for (let y = margin; y < outH - margin; y++)
        for (let x = margin; x < outW - margin; x++) {
          const v = 0.5 * (RA[y * outW + x] - BA[y * outW + x]);
          s += v * v; n++;
        }
      return {
        q: Math.sqrt((rms(RA) ** 2 + rms(BA) ** 2) / 2),
        gmQ: Math.sqrt(s / n),
        per: { R: rms(RA), G: rms(GA), B: rms(BA) },
      };
    };

    // per-channel version of the same decomposition — which Bayer-period
    // components live in which colour plane (checker-only for the quincunx G
    // lattice vs stripes+checker for the period-2 R/B lattices)
    const patternPerChannel = (pixels, outW, outH, margin = 24) => {
      const N = outW * outH;
      const aw = outW >> 1, ah = outH >> 1;
      const out = {};
      for (let c = 0; c < 3; c++) {
        const A = new Float64Array(aw * ah);
        for (let y = 0; y < ah; y++)
          for (let x = 0; x < aw; x++) {
            const o = 2 * y * outW + 2 * x;
            A[y * aw + x] = 0.25 * (pixels[3 * o + c] + pixels[3 * (o + 1) + c]
              + pixels[3 * (o + outW) + c] + pixels[3 * (o + outW + 1) + c]);
          }
        const mx = margin >> 1, my = margin >> 1;
        let n = 0, s2 = 0, cCheck = 0, cX = 0, cY = 0;
        for (let y = my + 1; y < ah - my - 1; y++)
          for (let x = mx + 1; x < aw - mx - 1; x++) {
            const S = A[y * aw + x]
              - 0.25 * (A[y * aw + x - 1] + A[y * aw + x + 1] + A[(y - 1) * aw + x] + A[(y + 1) * aw + x]);
            n++; s2 += S * S;
            cCheck += S * (((x + y) & 1) ? -1 : 1);
            cX += S * ((x & 1) ? -1 : 1);
            cY += S * ((y & 1) ? -1 : 1);
          }
        out['RGB'[c]] = { rmsS: Math.sqrt(s2 / n), aCheck: cCheck / n, aX: cX / n, aY: cY / n };
      }
      return out;
    };

    // local-detail correlation: per-8x8-LR-block pattern energy vs texture energy
    const detailCorrelation = (pixels, outW, outH, margin = 24) => {
      const N = outW * outH;
      const L = new Float64Array(N);
      for (let p = 0; p < N; p++)
        L[p] = 0.25 * pixels[3 * p] + 0.5 * pixels[3 * p + 1] + 0.25 * pixels[3 * p + 2];
      const aw = outW >> 1, ah = outH >> 1;
      const A = new Float64Array(aw * ah);
      for (let y = 0; y < ah; y++)
        for (let x = 0; x < aw; x++) {
          const o = 2 * y * outW + 2 * x;
          A[y * aw + x] = 0.25 * (L[o] + L[o + 1] + L[o + outW] + L[o + outW + 1]);
        }
      const B = 8, bx = (aw / B) | 0, by = (ah / B) | 0;
      const pat = [], det = [];
      for (let byi = 1; byi < by - 1; byi++)
        for (let bxi = 1; bxi < bx - 1; bxi++) {
          let pe = 0, de = 0, cnt = 0, mean = 0;
          for (let y = byi * B; y < (byi + 1) * B; y++)
            for (let x = bxi * B; x < (bxi + 1) * B; x++) {
              const S = A[y * aw + x]
                - 0.25 * (A[y * aw + x - 1] + A[y * aw + x + 1] + A[(y - 1) * aw + x] + A[(y + 1) * aw + x]);
              pe += S * S;
              mean += A[y * aw + x];
              de += Math.abs(A[y * aw + x] - A[y * aw + Math.min(aw - 1, x + 2)]); // LR-2px detail probe
              cnt++;
            }
          mean /= cnt;
          let tex = 0;
          for (let y = byi * B; y < (byi + 1) * B; y++)
            for (let x = bxi * B; x < (bxi + 1) * B; x++) tex += (A[y * aw + x] - mean) ** 2;
          pat.push(Math.sqrt(pe / cnt)); det.push(Math.sqrt(tex / cnt));
        }
      const mp = pat.reduce((a, b) => a + b, 0) / pat.length;
      const md = det.reduce((a, b) => a + b, 0) / det.length;
      let cov = 0, vp = 0, vd = 0;
      for (let i = 0; i < pat.length; i++) { cov += (pat[i] - mp) * (det[i] - md); vp += (pat[i] - mp) ** 2; vd += (det[i] - md) ** 2; }
      return { corr: cov / Math.sqrt(vp * vd || 1), meanPat: mp, meanDet: md };
    };

    const asciiMap = (pixels, outW, outH) => {
      const N = outW * outH;
      const L = new Float64Array(N);
      for (let p = 0; p < N; p++)
        L[p] = 0.25 * pixels[3 * p] + 0.5 * pixels[3 * p + 1] + 0.25 * pixels[3 * p + 2];
      const aw = outW >> 1, ah = outH >> 1;
      const A = new Float64Array(aw * ah);
      for (let y = 0; y < ah; y++)
        for (let x = 0; x < aw; x++) {
          const o = 2 * y * outW + 2 * x;
          A[y * aw + x] = 0.25 * (L[o] + L[o + 1] + L[o + outW] + L[o + outW + 1]);
        }
      const B = 8, rows = [];
      for (let byi = 2; byi * B + B < ah; byi += 2) {
        let row = '';
        for (let bxi = 2; bxi * B + B < aw; bxi += 2) {
          let pe = 0, cnt = 0;
          for (let y = byi * B; y < (byi + 1) * B; y++)
            for (let x = bxi * B; x < (bxi + 1) * B; x++) {
              const S = A[y * aw + x]
                - 0.25 * (A[y * aw + x - 1] + A[y * aw + x + 1] + A[(y - 1) * aw + x] + A[(y + 1) * aw + x]);
              pe += S * S; cnt++;
            }
          const dn = Math.sqrt(pe / cnt);   // already DN (pixels are 16-bit code values)
          row += dn < 0.3 ? '.' : dn < 0.8 ? '-' : dn < 1.6 ? '+' : dn < 3 ? 'X' : '#';
        }
        rows.push(row);
      }
      return rows;
    };

    // start image (reference MHC demosaic + bilinear 2x) pattern — the
    // mu*(z-x) prox attractor's own Bayer-period content
    const startPattern = () => {
      const raw = new Float32Array(W * H);
      const d = mkFrame({}).data;
      for (let i = 0; i < W * H; i++) {
        const cell = ((i / W | 0) % 2) * 2 + (i % 2);
        raw[i] = (d[i] - BLACK[cell]) / (WHITE - BLACK[cell]);
      }
      const rgb = mhcCoherent(raw, H, W, [0, 1, 1, 2]);
      const up = upsampleBilinear(rgb, 3, W, H, 2);
      const pixels = new Float32Array(up.length);
      for (let i = 0; i < up.length; i++) pixels[i] = Math.round(up[i] * (WHITE - 64) + 64);
      return { p: pattern(pixels, 2 * W, 2 * H), m: detailCorrelation(pixels, 2 * W, 2 * H), map: asciiMap(pixels, 2 * W, 2 * H), sat: saturation(pixels, 2 * W, 2 * H), q: quadCarrier(pixels, 2 * W, 2 * H) };
    };

    const run = async (name, frames, opts) => {
      const r = await alignMergeLkr(gpu, frames, { tileSize: 32, searchDistance: 32, zoom: 2, noiseReduction: 13, ...opts }, null);
      const p = pattern(r.pixels, r.width, r.height);
      const pc = patternPerChannel(r.pixels, r.width, r.height);
      const d = detailCorrelation(r.pixels, r.width, r.height);
      const sat = saturation(r.pixels, r.width, r.height);
      const qd = quadCarrier(r.pixels, r.width, r.height);
      // per-frame weight summary (mean wt over blocks of last tile)
      const wt = r.lkrDiagnostics?.wt;
      const K = frames.length;
      const wMean = [];
      if (wt) {
        const nb = wt.length / K;
        for (let k = 0; k < K; k++) {
          let s = 0;
          for (let b = 0; b < nb; b++) s += wt[k * nb + b];
          wMean.push(s / nb);
        }
      }
      const wtMeta = wt ? { type: wt.constructor?.name, len: wt.length, k: K } : null;
      return { name, p, pc, d, sat, q: qd, map: asciiMap(r.pixels, r.width, r.height), wMean, wtMeta, noise: r.noise };
    };

    const out = { runs: [] };
    out.start = startPattern();
    out.startPC = (() => {
      const raw = new Float32Array(W * H);
      const d = mkFrame({}).data;
      for (let i = 0; i < W * H; i++) {
        const cell = ((i / W | 0) % 2) * 2 + (i % 2);
        raw[i] = (d[i] - BLACK[cell]) / (WHITE - BLACK[cell]);
      }
      const rgb = mhcCoherent(raw, H, W, [0, 1, 1, 2]);
      const up = upsampleBilinear(rgb, 3, W, H, 2);
      const pixels = new Float32Array(up.length);
      for (let i = 0; i < up.length; i++) pixels[i] = Math.round(up[i] * (WHITE - 64) + 64);
      return patternPerChannel(pixels, 2 * W, 2 * H);
    })();

    const mkBurst = (per) => PHASES.map((ph, k) => mkFrame({ fx: ph[0], fy: ph[1], ...(per ? per(k, ph) : {}) }));

    // C0 baseline: equal exposure
    out.runs.push(await run('C0 baseline (equal exposure)', mkBurst(), { dctPrior: false }));    // C0p: same with DCT prior on
    out.runs.push(await run('C0p baseline + DCT prior', mkBurst(), { dctPrior: true }));
    // C1: ±2% global luminance steps (the per-frame gain estimator should absorb)
    out.runs.push(await run('C1 ±2% luminance steps', mkBurst((k) => ({ gG: 1 + 0.02 * ((k % 2) ? 1 : -1) })), { dctPrior: false }));
    // C2: per-channel WB drift R+B antisymmetric (passes the luminance gain gate!)
    out.runs.push(await run('C2 ±1% WB drift (R vs B)', mkBurst((k) => ({ gR: 1 + 0.01 * ((k % 2) ? 1 : -1), gB: 1 - 0.01 * ((k % 2) ? 1 : -1) })), { dctPrior: false }));
    // C3: brightness correlated with subpixel phase (user's hypothesis)
    out.runs.push(await run('C3 ±0.8% luminance ∥ phase', mkBurst((k, [fx]) => ({ gG: 1 + 0.008 * Math.sign(fx || 1) })), { dctPrior: false }));
    // C3b: same shape but ±0.15% — below the auto-gain estimator's 0.2% gate,
    // i.e. the residual that survives correction in a real burst
    out.runs.push(await run('C3b ±0.15% luminance ∥ phase (sub-gate)', mkBurst((k, [fx]) => ({ gG: 1 + 0.0015 * Math.sign(fx || 1) })), { dctPrior: false }));
    // C3c: ±0.05% — far below any global-gain estimator's noise floor; the
    // decomposition experiment (lkrSplitHF) must still neutralize this
    out.runs.push(await run('C3c ±0.05% luminance ∥ phase (far sub-gate)', mkBurst((k, [fx]) => ({ gG: 1 + 0.0005 * Math.sign(fx || 1) })), { dctPrior: false }));
    // C3d/C3e: C3b/C3c with the LF/HF decomposition on — if the brightness
    // inconsistency is low-frequency, an HF-only data term should not see it
    out.runs.push(await run('C3d C3b + HF-only data term (split)', mkBurst((k, [fx]) => ({ gG: 1 + 0.0015 * Math.sign(fx || 1) })), { dctPrior: false, lkrSplitHF: true }));
    out.runs.push(await run('C3e C3c + HF-only data term (split)', mkBurst((k, [fx]) => ({ gG: 1 + 0.0005 * Math.sign(fx || 1) })), { dctPrior: false, lkrSplitHF: true }));
    // C4: flicker bands (spatially varying, uncorrectable by a global gain)
    out.runs.push(await run('C4 flicker bands', mkBurst((k) => ({ flick: 0.008 * ((k % 2) ? 1 : -1) })), { dctPrior: false }));
    // C5: no motion at all + WB drift — isolates the phase interaction
    out.runs.push(await run('C5 zero motion + WB drift', PHASES.map((_, k) => mkFrame({ gR: 1 + 0.01 * ((k % 2) ? 1 : -1), gB: 1 - 0.01 * ((k % 2) ? 1 : -1) })), { dctPrior: false }));
    // C6: zero motion, equal exposure — pure identity sanity (must be flat)
    if (runs) out.runs.push(await run('C6 zero motion, equal exposure', PHASES.map(() => mkFrame({})), { dctPrior: false }));

    if (keep) {
      out.gpu = gpu;
      out.burst = mkBurst();
      out.full = await alignMergeLkr(gpu, out.burst, { tileSize: 32, searchDistance: 32, zoom: 2, noiseReduction: 13, dctPrior: false }, null);
    }
    return out;
    };
  });

  const result = await page.evaluate(() => window.__lkrSynthetic({ W: 144, H: 108 }));
  const gpuErrs = await page.evaluate(() => (window.__gpuErrors || []).slice(0, 6));
  if (gpuErrs.length) { console.log('GPU UNCAPTURED ERRORS:'); for (const e of gpuErrs) console.log('  ' + e); }

  // ---- crop round-trip: a merge of CROPPED frames must reproduce the same
  // region of the full merge (interior; tile edges differ by construction).
  // Validates the crop geometry (even origin, x4 size, CFA phase intact), that
  // the pipeline accepts non-full-size frames end to end, and that the result
  // is a faithful small image of the region. The crop here mirrors raw.js
  // cropBayerFrame's geometry (unit-tested in test/raw_crop.mjs).
  const cropResult = await page.evaluate(async () => {
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
    const M = await window.__lkrSynthetic({ W: 576, H: 432 }, { runs: false, keep: true });
    const cropFrame = (f, r) => {
      const w = r.x1 - r.x0, h = r.y1 - r.y0;
      const data = new Uint16Array(w * h);
      for (let y = 0; y < h; y++) data.set(f.data.subarray((r.y0 + y) * f.width + r.x0, (r.y0 + y) * f.width + r.x0 + w), y * w);
      return { ...f, width: w, height: h, data };
    };
    const r = { x0: 192, y0: 120, x1: 384, y1: 312 };   // 192x192, even origin, mid-texture
    const cropped = M.burst.map((f) => cropFrame(f, r));
    const cr = await alignMergeLkr(M.gpu, cropped, { tileSize: 32, searchDistance: 32, zoom: 2, noiseReduction: 13, dctPrior: false }, null);
    // in-situ prior MTF: same burst merged with and without the DCT prior —
    // the per-band luma amplitude ratio C0p/C0 IS the prior's effective
    // transfer function inside the solve (the user-facing question: is it a
    // uniform Gaussian-like lowpass or a content-adaptive shrinkage?)
    const cp = await alignMergeLkr(M.gpu, M.burst, { tileSize: 32, searchDistance: 32, zoom: 2, noiseReduction: 13, dctPrior: true }, null);
    const mtf = () => {
      // luma of both outputs; radially binned 2D DFT ratio on a 256² interior
      const Wm = M.full.width, hm = M.full.height;
      const lum = (px) => { const L = new Float64Array(Wm * hm); for (let i = 0; i < Wm * hm; i++) L[i] = 0.25 * px[3 * i] + 0.5 * px[3 * i + 1] + 0.25 * px[3 * i + 2]; return L; };
      const La = lum(M.full.pixels), Lb = lum(cp.pixels);
      const MM = 256, xx0 = (Wm - MM) >> 1, yy0 = (hm - MM) >> 1;
      const dft2 = (get) => {
        // separable: Hann-taper in space, then 1D DFT along rows, then columns
        const t = new Float64Array(MM * MM);
        for (let y = 0; y < MM; y++) for (let x = 0; x < MM; x++)
          t[y * MM + x] = get(xx0 + x, yy0 + y) * (0.5 - 0.5 * Math.cos(2 * Math.PI * x / (MM - 1))) * (0.5 - 0.5 * Math.cos(2 * Math.PI * y / (MM - 1)));
        const rows = new Float64Array(MM * MM * 2);   // [re, im] interleaved per row-DFT
        for (let y = 0; y < MM; y++) for (let u = 0; u < MM; u++) {
          let sr = 0, si = 0;
          for (let x = 0; x < MM; x++) {
            const a = 2 * Math.PI * u * x / MM;
            sr += t[y * MM + x] * Math.cos(a); si -= t[y * MM + x] * Math.sin(a);
          }
          rows[(y * MM + u) * 2] = sr; rows[(y * MM + u) * 2 + 1] = si;
        }
        const re = new Float64Array(MM * MM), im = new Float64Array(MM * MM);
        for (let u = 0; u < MM; u++) for (let v = 0; v < MM; v++) {
          let sr = 0, si = 0;
          for (let y = 0; y < MM; y++) {
            const a = 2 * Math.PI * v * y / MM;
            const r = rows[(y * MM + u) * 2], ii = rows[(y * MM + u) * 2 + 1];
            sr += r * Math.cos(a) - ii * Math.sin(a);
            si += r * Math.sin(a) + ii * Math.cos(a);
          }
          re[v * MM + u] = sr; im[v * MM + u] = si;
        }
        return { re, im };
      };
      const A = dft2((x, y) => La[y * Wm + x] - 128);   // remove DC before the DFT
      const B = dft2((x, y) => Lb[y * Wm + x] - 128);
      const bands = [[1, 4], [4, 8], [8, 16], [16, 32], [32, 64], [64, 128]];
      return bands.map(([a, b]) => {
        let ea = 0, eb = 0;
        for (let v = 0; v < MM; v++) for (let u = 0; u < MM; u++) {
          const ky = v > MM / 2 ? v - MM : v, kx = u > MM / 2 ? u - MM : u;
          const k = Math.hypot(kx, ky);
          if (k < a || k >= b) continue;
          ea += A.re[v * MM + u] ** 2 + A.im[v * MM + u] ** 2;
          eb += B.re[v * MM + u] ** 2 + B.im[v * MM + u] ** 2;
        }
        return Math.sqrt(eb / ea);
      });
    };
    const bands = mtf();
    const fw = M.full.width, cw = cr.width;
    let s2 = 0, n = 0, maxAbs = 0;
    const E = 24;   // skip the crop's own tile-edge band
    for (let y = E; y < cr.height - E; y++) for (let x = E; x < cw - E; x++) {
      for (let c = 0; c < 3; c++) {
        const a = cr.pixels[(y * cw + x) * 3 + c];
        const b = M.full.pixels[((2 * r.y0 + y) * fw + 2 * r.x0 + x) * 3 + c];
        const d = a - b; s2 += d * d; n++; if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
      }
    }
    return { size: [cw, cr.height], rmsDiff: Math.sqrt(s2 / n), maxAbs, fullSize: [fw, M.full.height], mtf: bands };
  });
  log(`\ncrop round-trip: crop ${cropResult.size.join('x')} of ${cropResult.fullSize.join('x')} — interior rms diff vs full merge ${cropResult.rmsDiff.toFixed(2)} DN, max ${cropResult.maxAbs.toFixed(0)} DN  ${cropResult.rmsDiff < 4 ? 'PASS' : 'FAIL'}`);
  if (cropResult.rmsDiff >= 4) failed = true;
  const bl = ['1-4', '4-8', '8-16', '16-32', '32-64', '64-128'];
  log(`\nin-situ DCT-prior MTF (luma amplitude ratio prior-on/off; band = cycles per the 256px window, period = 256/k output px):`);
  log(`  ${bl.map((b) => b.padStart(8)).join('')}`);
  log(`  ${cropResult.mtf.map((v) => v.toFixed(3).padStart(8)).join('')}`);

  if (result.stage === 'wgsl-compile') {
    log('WGSL COMPILE FAILED'); log(result.errors.join('\n')); failed = true;
  } else {
    const dn = (v) => Number(v).toFixed(2);   // metrics are already in 16-bit DN
    const pcLine = (pc) => ['R', 'G', 'B'].map((c) =>
      `${c}: rms=${dn(pc[c].rmsS)} chk=${dn(pc[c].aCheck)} xs=${dn(pc[c].aX)} ys=${dn(pc[c].aY)}`).join('  ')
      + `  || green/magenta=${dn(pc.G.aCheck - (pc.R.aCheck + pc.B.aCheck) / 2)}`;
    log(`\n=== start image (MHC demosaic of ref, upsampled 2x) — the mu*(z−x) attractor ===`);
    log(`  rmsS(dn)=${dn(result.start.p.rmsS)}  coherent checker=${dn(result.start.p.aCheck)}  xStripe=${dn(result.start.p.aX)}  yStripe=${dn(result.start.p.aY)}  demodRMS=${dn(result.start.p.rmsDemod)}  detailCorr=${result.start.m.corr.toFixed(2)}`);
    log(`  per-channel:  ${pcLine(result.startPC)}  sat=${dn(result.start.sat)}  q(R/G/B dn)=${dn(result.start.q.per.R)}/${dn(result.start.q.per.G)}/${dn(result.start.q.per.B)}  gmQ=${dn(result.start.q.gmQ)}`);
    log('  pattern map (LR-scale high-pass RMS per 16x16 output block):');
    for (const row of result.start.map) log('   ', row);

    for (const r of result.runs) {
      log(`\n=== ${r.name} ===`);
      log(`  rmsS(dn)=${dn(r.p.rmsS)}  coherent checker=${dn(r.p.aCheck)}  xStripe=${dn(r.p.aX)}  yStripe=${dn(r.p.aY)}  demodRMS=${dn(r.p.rmsDemod)}  meanBias=${dn(r.p.meanBias)}  detailCorr=${r.d.corr.toFixed(2)}  noise(sigma=${r.noise.sigma.toFixed(4)}, a=${(r.noise.a ?? 0).toExponential(2)}, b=${(r.noise.b ?? 0).toExponential(2)})`);
      log(`  per-channel:  ${pcLine(r.pc)}  sat=${dn(r.sat)}  q=${dn(r.q.q)}  gmQ=${dn(r.q.gmQ)}`);
      if (r.wMean) log(`  per-frame robust wt (last tile) [${JSON.stringify(r.wtMeta)}]: ${r.wMean.map((w) => String(w)).join(' ')}`);
      log('  pattern map:');
      for (const row of r.map) log('   ', row);
    }
  }
} catch (e) {
  console.error('HARNESS FAIL', e);
  failed = true;
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);
