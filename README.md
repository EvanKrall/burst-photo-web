# Burst Photo Web

Just want to use it? [Click here.](https://www.evankrall.com/burst-photo-web/)

A browser-based proof-of-concept port of [Burst Photo](https://github.com/martin-marek/hdr-plus-swift)
(Google's HDR+ burst-photography pipeline in Swift/Metal), rebuilt with:

- **HTML5** — UI, drag & drop, canvas preview
- **flashraw** — RAW/DNG decoding to Bayer mosaic pixels (WASM, fast)
- **WebGPU** — all align+merge compute on the GPU (WGSL compute shaders)
- **Extra algorithms** - additional super-resolution algorithms.

## Status

**Warning: 🫟 AI slop ahead 🫟**

This is a **proof of concept**: uniform-exposure bursts, no hot-pixel
suppression, no exposure bracketing. Both of Burst Photo's merging algorithms
are ported: **Fast** (spatial domain) and **Higher quality** (frequency domain
— 8×8-merge-tile FFTs with Wiener shrinkage, sub-pixel alignment via the
Fourier shift theorem, and four displaced tile grids whose raised-cosine
windows sum to exactly 1) — plus two further families Burst Photo doesn't
have: **Handheld Multi-Frame Super-Resolution** (Wronski et al. 2019, the
algorithm behind Google's Super-Res Zoom / Night Sight merge) and
**LK-Reloaded** (Lecouat, Ponce & Mairal, ICCV 2021 — see below). Both merge
algorithms handle **Bayer (2×2) and Fujifilm X-Trans (6×6) CFA mosaics** — the
Swift app's X-Trans support (pyramid base = mosaic width, the diamond-weight
X-Trans warp, per-position black levels), which it offers for the Fast
algorithm only, plus a frequency-domain extension the Swift app refuses (see
"X-Trans support" below), and both Wronski super-resolution and LK-Reloaded
generalized the same way (see below). Super-res
merges the raw burst straight to a full RGB image —
no demosaic step — at 1×, 2× or 3× the input resolution, and downloads as a
**linear DNG** (PhotometricInterpretation 34892, pre-demosaicked RGB raw,
lossless-JPEG or lossless/lossy JPEG XL compressed raw data) instead of a
Bayer DNG. The reference frame
can be designated freely from the alignment inspector (its integer alignment
grids seed the super-res pipeline's Lucas-Kanade subpixel refinement), and by
default it is auto-selected for sharpness (see "Automatic reference selection"
below). See "PoC scope" below.

### X-Trans support

The Swift original detects the CFA repeat-cell width (`mosaic_pattern_width`,
2 Bayer / 6 X-Trans) from the DNG and scales everything by it; this port does
the same (`frame.mosaic` from flashraw's sensor layout):

- **Decode** — flashraw reports `layout: 'x-trans'`, the 36-letter CFA pattern
  and 6×6 per-position black levels (verified: synthetic X-Trans DNG → exact
  pixel round-trip; `auto`/`bilinear`/`edge-aware`/`ahd`/`half-size` demosaic
  all develop it; only `ppg`/`rcd` demand Bayer).
- **Alignment** — the pyramid base is the frame downscaled by the mosaic width
  (Swift's `downscale_factor_array[0]`), so tiles/search distances are defined
  on 6×-pooled planes; the warp is `warp_texture_xtrans`'s kernel (tiles on a
  normalized span, diamond weights `(tile_width − |dx| − |dy|)²`, the Metal
  original's duplicated floor/ceil candidates and out-of-bounds-reads-return-
  zero behavior replicated verbatim).
- **Spatial merge** — the same-color blur runs at stride 6, robustness cells
  are 6×6 sums, and the output converts back to u16 with all 36 per-position
  black levels. This is Burst Photo's actual X-Trans behavior.
- **Frequency merge** — the Swift app refuses non-Bayer mosaics here
  ("Currently only supports Bayer raw files"). This port generalizes the
  mosaic→RGBA packing instead: the pipeline survives it because every geometry
  stage is translation-only — warp shifts are multiples of 6 (so the 2×2
  packing phase is stable under the warp) and the packing/unpacking just groups
  and ungroups canvas neighborhoods without looking at colors. Each packed
  channel then carries a fixed mix of colors instead of one color, which
  inflates the per-tile noise estimate (inter-color variance counts in): X-Trans
  denoising reads slightly softer than Bayer at the same noise-reduction
  setting. Merging identical frames stays exact and shifted frames still track
  (both verified on synthetic bursts).
- **LK-Reloaded merge** — the Swift app has no such algorithm; this port
  generalizes it: the solver's raw forward model U = D·B·W reads each mosaic
  sample from the HR plane OF ITS OWN COLOR (a 36-entry repeat-cell table in
  the kernel param block), the tile load normalizes with all 36 per-position
  black levels, the noise fit runs on one repeat-cell site plane at stride 6
  (same-color Laplacian, same estimators), the start image comes from a
  normalized-convolution demosaic (MHC's directional stage assumes the Bayer
  2×2), and the coarse-seed helpers place grid nodes on warp_xtrans's
  normalized-span tile centers. Verified on synthetic X-Trans bursts (T18
  below) and real Fuji RAFs.
- **Wronski super-resolution merge** — the guide is one texel per CFA cell
  (per-color means of the 6×6 block's samples instead of the Bayer 2×2 quad
  average), the merge gather looks each site's color up in the 36-entry CFA
  table, and the alignment pyramid/LK/grid lookups run on the mosaic-scaled
  base (tile pitch = mosaic·tile/2, warp_xtrans geometry). The kernel law,
  3×3 gather radius and σ floor are the Bayer-tuned values unchanged —
  verified properties that carry over: every 3×3 window of the X-Trans table
  still contains all three colors (worst 1R/5G/1B) and the nearest same-color
  site of any point is still within √2 px (max 1.58 px for R/B). The GAT's
  per-sample noise model scales with the cell size (36× the guide fit instead
  of 4×), the structure-tensor gradients are rescaled into Bayer-equivalent
  units (`grad_scale = 2/mosaic`, a no-op for Bayer), and the empirical
  gain-LUT calibration re-levels the stabilized guide per burst regardless.
  Verified on synthetic X-Trans bursts (T19 below) and real Fuji RAFs via
  `test/tools/sr_raf_bench.mjs`. Known gaps (deliberate follow-up work, not
  correctness issues): (1) the kernel law keeps its Bayer-tuned widths, which
  read slightly SOFT on X-Trans at default settings (the CFA averages
  same-color neighbour pairs by construction — a 3×3 window holds up to 5
  greens) — retune via the `kernelScale`/`noiseReduction` knobs (and a
  mosaic-aware σ floor / gather radius) per burst profile; (2) per-position
  black pedestals are averaged as-is across CFA cells and the output DNG
  declares the per-channel mean pedestal — the same convention as the Bayer
  path, exact for real Fuji per-position blacks (a few levels), lossy only
  for synthetic bursts with a large spread.
- **Output DNG** — written with `CFARepeatPatternDim [6,6]`, the 36-entry
  `CFAPattern` and 36 per-position black levels; decodes in flashraw and raw
  converters.
- **Still Bayer-only** — the inspector's alignment-field
  visualization on X-Trans (it mirrors warp_bayer's bilinear grid interpolation,
  an approximation of the diamond-weight warp), and Burst Photo's X-Trans
  hot-pixel table (hot-pixel suppression is out of scope entirely).

The flashraw integration and the DNG writer are verified headlessly
(`npm test`: synthetic Bayer frame → DNG → flashraw decode → exact pixel +
metadata round-trip, plus the same for a linear RGB DNG — including its
lossless-JPEG raw compression, verified against flashraw's independent decoder
across restart-interval boundaries, full-range samples and flashraw's
parallel-decode paths — and both JPEG XL options, whose tiled Compression
52546 output flashraw decodes bit-exactly in lossless mode and within
calibrated error bounds at every white level in lossy mode — and a synthetic
6×6-CFA X-Trans DNG round-trip with
36 per-position black levels and the app's demosaic modes — 300+ checks). The
WGSL kernels are verified on a real GPU
(`npm run smoke`: opens a Chrome window, compiles the shader module, then runs
the full pipeline plus the alignment inspection on synthetic bursts on your
actual GPU — identical frames must round-trip exactly, a (2,1)-shifted
comparison frame must be motion-rejected, the inspection must recover the
known shift, and ROI scoring must separate rigid frames from a moved subject;
the frequency-domain merge additionally verifies the FFT pair against the
raised-cosine window, geometry/robustness derivations against the Swift
formulas, identical-frame exactness, shift tracking, determinism, and
bit-identical alignment-grid reuse; the super-resolution merge additionally
verifies 1× per-channel exactness (also on a frame with non-zero padding and
a GBRG CFA), the kernel-anisotropy orientation (Ω's narrow axis must be
perpendicular to vertical, horizontal and ±45° gratings), Lucas-Kanade
refinement of a 0.5 px sub-pixel shift, 2× output that beats nearest-neighbor
upscaling against a true sub-pixel scene, determinism, noise robustness, and
bit-identical grid reuse; the LK-Reloaded merge additionally verifies
identical-frame convergence (exact without the prior), a (2,1) shift absorbed
by the affine Gauss-Newton refinement, determinism of the fixed-point adjoint,
2× output dims, CFA handling, prealigned-grid reuse, and — the coarse-seed
regressions — a 12-px uniform shift and a 14-px subject-vs-background split
that must end up aligned (measured by noise averaging and the solver's final
motion field, not just output error, so a reference-only fallback cannot
pass), plus solver-warped content thumbnails (the LKR Warped view) verified
to land on the reference scene; `npm run test:lkr`
runs the same LK-Reloaded GPU checks standalone). Both grid-based merge
algorithms get a
full X-Trans GPU section (T17): identical frames reproduce the reference, a
12-px-shifted comparison frame (integer at every pyramid depth — a whole
couple of mosaic cells) is aligned far below the unaligned baseline, the
inspection session reports the matching (2,2) level-0 shift on the mosaic-
scaled grid, inspection-grid reuse stays bit-identical, and the frequency
merge tracks the shift (its X-Trans packing caveat is verified, not assumed).
The Wronski super-resolution merge gets its own X-Trans GPU section (T19):
identical frames reproduce the reference sample at every CFA site, a
per-channel-offset scene pins the 36-entry CFA table, a (12,12)-shifted frame
reports the matching (±2,±2) level-0 flow and merges far below the unaligned
baseline, inspection-grid reuse is bit-identical, and 2× zoom stays finite.
LK-Reloaded gets its own X-Trans GPU section (T18): identical frames converge
to the reference sample at every CFA site (exact without the prior — the
forward model reads each mosaic sample from its own color's plane), a
(12,12)-shifted frame is absorbed by the solver's Gauss-Newton (reported by
the final motion field, not just output error), the prior, determinism, 2×
zoom and prealigned-grid reuse all behave like Bayer.
The LK-Reloaded CPU-side
port (noise fit, MHC start image, affine fit, finishing) is checked headlessly
in `test/lkr.mjs` (part of `npm test`), including the grid→affine/field seed
helpers (RANSAC consensus, node pitch, seed sign, subject-differential
seeding, clamping) with matching X-Trans cases: the noise fit on a 6×6 CFA,
the normalized-convolution start demosaic, per-position black normalization,
and the affine/field seeds on warp_xtrans's normalized-span node centers (a
Bayer-pitch regression lands the fitted rotation far off −θ).
Automatic burst detection (`src/burst/detect.js`) is checked headlessly in
`test/burst_detect.mjs` (capture-time parsing and adjacent-gap bridging,
histogram distance, greedy run grouping, lazy pairing, preview picking/
rotation/synthesis, and a real preview decode that chooses the 1620×1080 CR3
preview over the full-size one) and on GPU in the smoke test (T24:
identical/shifted/unrelated align variation, bridging a non-matching middle frame,
capture-time splitting, preview-synthesized frames).
`npm run e2e` additionally drives the real page (decode → inspector → frame
selection → merge → preview) with a synthetic DNG burst, including re-merges
through the UI with the frequency-domain, super-resolution and LK-Reloaded
algorithms (the latter verifying the linear-DNG download name, the inspector's
developed linear-RGB view, and that the grid-dependent inspector tabs are
removed while an LK-Reloaded algorithm is selected). All suites currently
pass.

## flashraw integration notes (verified against v0.5.3 source)

- `FlashRaw.open(ArrayBuffer)` → `raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' })`
  → `frame.data: Uint16Array` (Bayer mosaic of the DNG ActiveArea), never
  falling back to the embedded preview, keeping raw black-offset sensor values.
- Burst frames decode in a pool of workers (`createWorkerPool` from
  `flashraw/worker`: Web Workers in the browser, worker_threads in Node).
  `pool.open(file)` opens the file inside a free worker and returns a remote
  handle with `metadata` attached; decode + close happen on that worker, so
  concurrent files decode N-at-a-time and the main thread stays free. Files
  are passed as `File`/`Blob` and streamed inside the worker (no main-thread
  copy). Workers spawn lazily; `src/raw.js` probes the pool once
  (`getCapabilities()`) and falls back to same-thread decoding if the entry
  script cannot load (e.g. exotic CDN hosting).
- `frame.blackLevel: {rows, cols, samples, values[], mean}` is anchored at the
  **sensor buffer** origin while the cropped frame's `cfa.pattern` is anchored
  at the frame origin — `src/raw.js` pre-rotates the black pattern by
  `frame.origin` so the GPU kernels can assume plane-anchored 2×2 levels.
- The `.wasm` binaries are `new URL(..., import.meta.url)` assets → local
  `npm install` + the bundled static server is the reliable loading path
  (CDN ESM fallbacks are attempted but best-effort).
- flashraw also runs in Node, which is what makes `npm test` possible.

## Deploying (static hosting)

The app is pure static files — no bundler, no transpilation. Build the
 deployable artifact with:

```bash
npm install && npm run build     # → dist/
ROOT=dist npm start              # local check of the built artifact
```

dist/ contains exactly what a web server needs:

```
dist/
├── index.html
├── src/                    # the JS modules, unchanged
├── vendor/flashraw/dist/   # flashraw JS glue + .wasm binaries
├── vendor/libjxl/          # JPEG XL encoder glue + .wasm (lossy DNG option)
└── compare/                # merge-comparison page + lightweight AVIF assets
                            # (only when compare/web/ is generated; see 
                            # compare/README.md)
```

- **HTTPS is required** — WebGPU only exists in secure contexts (localhost
  excepted).
- Serve `.wasm` as `application/wasm` (required for streaming compilation;
  GitHub Pages and most hosts do this already).
- No COOP/COEP headers needed (the decode workers use the single-threaded
  WASM build; the threaded build would parallelize one decode instead and
  needs those headers).
- Works at a subpath (e.g. `example.com/burst-photo-web/`) — the vendored
  flashraw path is resolved relative to `dist/src/raw.js`.
- Size: ~24 MB of files on the server; visitors download ~1.5 MB gzipped
  (app JS + `flashraw_simd.wasm`; other wasm variants are fetched only if the
  corresponding feature is used, which this app never does).

### Continuous deployment to evankrall.github.io

`.github/workflows/deploy-pages.yml` builds `dist/` on every push to `main`
and pushes it into Github Pages, published at https://www.evankrall.com/burst-photo-web/.

## Running Locally

```bash
cd burst-photo-web
npm install       # fetches flashraw (~1 MB JS + WASM binaries served locally)
npm start         # zero-dependency static server on http://localhost:8080
```

Open http://localhost:8080 in a WebGPU-capable browser (Chrome/Edge 113+,
Safari 26, Firefox with WebGPU). Drop ≥2 RAW files from the same burst. With
**Inspect alignment first** checked (the default — a port of Burst Photo's
alignment inspector), the burst is aligned without merging and an inspection
view opens: per-frame alignment fields (optical-flow colors: hue = shift
direction, brightness = magnitude), warped/original/reference frames, signed
difference images, per-algorithm robustness masks, and automatic
per-frame scoring (mean brightness-matched difference and alignment-field
variation inside a draggable subject area). Uncheck bad frames, then press
the bottom-right *Merge* button — the pipeline runs on the checked frames
only (reusing the inspection alignment) and the result appears as a
developed RGB **Merged** view plus a 16-bit uncompressed Bayer DNG to
download. With **Auto-download when done** checked (the default) the merged
DNG is saved to your downloads folder as soon as the merge finishes — the
browser may ask permission for automatic downloads on repeat merges. Uncheck
the box to merge automatically instead. Linear RGB DNGs (super-res /
LK-Reloaded output) are lossless-JPEG compressed by default (typically about
half the file size); the **DNG compression** setting in the panel switches
between *Uncompressed* (best compatibility, full size), *Lossless (JPEG)*
(good compatibility — Adobe, darktable, LibRaw — typically ~half), *Lossless
(JPEG XL)* (bit-exact too and usually smaller still) and *Lossy (JPEG XL)*
(best size — typically 5–15% of the raw bytes at a very slight image penalty).
Both JPEG XL options need a DNG 1.7 reader: Adobe and LibRaw decode them,
darktable does not. The lossy mode shows a **JPEG XL quality** select —
*Fast* (the originally calibrated point), *Balanced*, *High* (the default)
and *Maximum* (distance multipliers 1, ½, ¼ and ⅛) — trading file size
(roughly 1.3–2× per step on 14–16-bit cameras) for smaller error; on
10–12-bit cameras the presets differ little, and the encoder saturates
below *Maximum* on 14-bit content. Linear DNGs
also bake the black level into
the sample data (`BlackLevel` 0) — darktable doesn't subtract `BlackLevel` from
LinearRaw samples and would otherwise render them with a pink cast; every other
converter reads both layouts identically. Afterwards the bottom-right button
tracks the merge state: *Re-process burst* when settings have changed since
the merge, *Merge M of N images* when the checked frames (or crop) differ
from what was merged, and *Download DNG* when everything still matches; the
▾ menu next to it also offers *Re-process burst* even in that clean state,
forcing a fresh merge with the current settings. The
settings panel on the left collapses by itself once a stack finishes
processing (reopen it with the «/» toggle at its edge); error log lines
reopen it automatically at the newest log entry, while ordinary progress
messages leave the collapsed panel alone.

The inspector's controls mirror the Swift app: click sets an **anchor point**
(alignment/flow views show the field relative to it, difference fits
brightness locally and robustly around it), drag marks the **subject area**
(drag a rectangle on the image), the wheel zooms (uncheck *Scroll wheel
zooms* in the settings to let it scroll/pan instead; trackpad pinch always
zooms), ↑/↓ scrub frames,
←/→ switches modes, space toggles a frame's checkbox, esc clears the
subject area, and **r** (or the merge bar's *Make reference* button)
designates the selected frame as the burst's reference — the whole burst is
re-aligned against it and the inspection view rebuilds with your frame
selection and subject area carried over. The **Merge algorithm** select in
the left panel switches between *Fast (spatial)* — Burst Photo's default —
*Higher quality (frequency)*, which merges in the frequency domain for
less noise at the cost of ~9× the merge time (measured on a 10-frame 24 MP
burst: 1.3 s vs 12 s after inspection), *Super-resolution 1×/2×/3×*
(Wronski et al. 2019), which produces a full-RGB merged image at up to 3×
the input resolution — hand tremor supplies the sub-pixel offsets, per-tile
Lucas-Kanade refinement measures them, anisotropic Gaussian kernels merge
the aliased samples, and a monochrome robustness model (with a noise model
fitted from the burst itself) rejects motion and misalignment — and
*LK-Reloaded 1×/2×* (Lecouat et al. ICCV 2021, ported from
LK-Reloaded-Super-Resolution — no neural weights), which reconstructs the
image from all frames' RAW measurements directly (half-quadratic splitting
with per-tile affine motion refinement and an optional sliding-DCT prior).
Super-res and LK-Reloaded output download as a linear DNG (RGB raw — no
demosaic needed downstream; the raw SubIFD is lossless-JPEG compressed,
ISO/IEC 14495-1, typically 60–75% of the uncompressed size, or tiled
JPEG XL under the *DNG compression* setting — DNG 1.7 Compression 52546,
one bare codestream per 1024 px tile: *Lossless* is bit-exact and usually
~10% smaller than the LJPEG encoding, *Lossy* encodes at a white-level-scaled
butteraugli distance (max error ≲1% of white) and lands at 5–15% of the
uncompressed size; both need a DNG 1.7 reader such as Adobe or LibRaw —
darktable/RawSpeed still reject them). While an
LK-Reloaded algorithm is selected the
inspector drops its grid-dependent views (Alignment, Robustness, manual
refinement): the solver performs its own affine alignment and robustness
inside the reconstruction and only uses the block-matching grids as a coarse
starting point.

**Automatic reference selection** (*Reference frame* dropdown, “Sharpest
frame” by default): every aligner measures comparison tiles against the
reference, so a motion-blurred reference — weak, shallow cost minima — makes
the per-tile argmin flip ±1 level-0 texel on textured tiles (1–2 px
alignment errors over small areas), while a sharp one locks cleanly. Instead
of Burst Photo's always-center default, the dropdown picks between three
modes. *Center frame* is Burst Photo's behavior. *Sharpest frame* ranks the
burst intrinsically: on sampled patches of the pyramid level-0 plane, each
frame's structure-tensor λmin (the tile Hessian's worst-direction
information — it drops under directional blur) is compared patch-by-patch
against the burst median, normalized for brightness flicker. The sharpest
frame simply wins — outright, no center prior and no trial confirmation
(ties go to the center) — and becomes the reference. The per-frame scores
are logged at load and shown in the inspector's frame list (with a
*sharpest* badge; the column there follows the current subject selection).
*Best alignment (trial)* decides by measurement instead: every frame of the
burst is a reference candidate; the automatically-selected subject's
bounding box (SlimSAM mask bbox when segmented, else the AF-area box,
expanded outward to level-0 tile boundaries) is cropped out of every frame,
each candidate's crop is trial-aligned against every other frame's crop
with the merge's own pyramid search, and the candidate's score is the total
post-alignment residual (∑ align(candidate, frameᵢ): per pair, per-tile mean
|ref − shifted comparison| on the pyramid level-0 plane, trimmed-meaned over
the guarded interior tiles — the trim keeps widespread degradation (blur
mismatch, sub-pixel residual, parallax strain) visible while a few
search-missed tiles cannot swamp the comparison; burst frames share one
exposure, so no brightness match). The lowest total wins
outright: a blurred candidate leaves its blur-mismatch residual in every
pair it anchors and a pose-outlier leaves parallax strain in every pair, so
the winner is sharp on the subject AND central in the burst's pose
distribution. In both modes a subject is required for the subject-area
behavior (without AF notes or a mask the trial falls back to the sharpest
pick); *Make reference* always overrides. Verified headlessly
(`test/reference.mjs`: ranking, directional blur, flicker normalization,
roughness, probes, trial-rect snapping, pair scoring) and on GPU (`npm run smoke` T21
exercises the probe trial and the bbox-align trial).

Focus is depth-dependent, so a global ranking can crown the frame that is
sharpest on a large textured background while another frame is sharpest on
the subject (measured on a real owl burst: the globally-worst frame was
subject-sharpest, and aligning to it cut subject-area field variation by
~23%). When the maker notes carry an AF area/point (Nikon box, or a
Fujifilm focus point turned into a 12% box), the pick therefore also ranks
patches inside a fixed 12%-of-frame box centered on the AF point for
scoring (the recorded AF box size is a camera setting, not subject
information — and is often a few tiles across — with patch size adapted
down to keep enough paired patches). When that subject-area ranking is
scoreable, its sharpest frame replaces the global pick outright. With
*Segment subject (SlimSAM)* on (default), the subject is instead segmented
at the AF point on the center frame (SlimSAM-77 in-browser via
transformers.js; the weights are vendored locally by `npm run fetch-models`
into `vendor/models/` and shipped in `dist/`, with Hugging Face as fallback
when not fetched) and the ranking runs over patches inside the mask (≥50% coverage)
— the mask tracks the subject wherever it sits in the frame; any failure
falls back to the AF-box ranking. The same subject also anchors the
*Best alignment* trial mode (its bbox becomes the trial crop). In the
inspector the mask is drawn tinted over the image (the mask color menu can
instead hide the tint, or replace it with an animated dashed *dot crawl* outline
along the mask boundary), and the diff/align
scores run inside it (instead of the subject box) whenever the mask is the
most recently set subject: the auto-segmentation at load sets it first;
dragging a box overrides it (box wins, crop-to-subject follows the box);
the subject toolbar (*Box / Lasso / SlimSAM / Paint / Erase*, keys
B/L/S/P/E) picks the editing tool: SlimSAM previews its mask as you hover
(decode ~60ms with the cached image embedding; click applies it — on the
reference frame, so warped/reference views are exact), Lasso
fills a dragged freehand outline into a mask, and Paint/Erase brush-edit
the subject mask directly (size = hard-edged brush diameter as % of
frame width, shown as a circular cursor — while the brush-size slider
is being dragged, a circle of the current size follows your mouse so
you can judge it live; a hardness slider applies
only to robustness painting, below). Ctrl+click paints/erases a straight
line from the last paint point (a capsule outline previews it). Masks are
kept at input-frame resolution (model-produced SlimSAM masks are lifted
from the ~1024px embedding on adoption). Most-
recent-wins in all directions, with *Clear subject* (Esc) turning it off. `test/tools/reference_bench.mjs --afroi`
reproduces this on a real burst
(global trial, AF trial, and full center/pick/extra inspections).

**Input formats**: everything flashraw decodes — DNG, NEF/NRW, ARW/SR2/SRF/ARQ,
CR2/CR3/CRW, RAF, RW2/RWL, ORF, PEF, SRW, MRW, IIQ, 3FR/FFF, KDC/DCR/DCS, ERF,
MEF, X3F, ARI (no Adobe DNG Converter needed; one uniform format per burst).
flashraw normalizes metadata (per-camera black levels — including ones measured
from masked areas — white level, CFA, color matrices) into the same shape the
pipeline consumes, so the GPU stage is format-agnostic. X-Trans (Fujifilm
RAF/DNG) is supported by every merge algorithm (see "X-Trans support" above);
monochrome sensors are still out of PoC scope. Some formats (Nikon sNEF,
Sony lossless YCbCr) have white balance already applied by the camera; that
flag is honored end-to-end so WB is never applied twice.

The merged result is **fully developed by flashraw from our own merged DNG** —
the same bytes you download — so the Merged view shows exactly what a RAW
converter will see: full-resolution bilinear demosaic, as-shot white balance,
camera color matrix, sRGB encoding and orientation. The same development
chain renders the Original/Warped/Reference photo views from each frame's
Bayer data, and also develops the DNG's embedded thumbnail (what macOS
Finder shows for file icons). The merged DNG carries `AsShotNeutral` derived
from the camera's as-shot multipliers, so converters reproduce the camera's
white balance instead of guessing.

Note the division of labor: HDR+ *must* align and merge on the raw mosaic
(pre-demosaic temporal denoising is the whole point of the algorithm), but
preview/development is delegated to flashraw — we don't hand-roll color
science.

A local flashraw install is the reliable path: its `.wasm` binaries are
`new URL(..., import.meta.url)` assets, which the bundled `server.mjs` serves
with the correct MIME type from `node_modules/`. CDN imports (jsDelivr/esm.sh)
are attempted as fallback but are best-effort.

`npm install` (or `npm run vendor`) also materializes `vendor/exiftool/` from
the `@uswriting/exiftool` package — the lazy-loaded WASM exiftool used for
AF-area detection — and `vendor/libjxl/` from `@cornerstonejs/codec-libjxl`,
the WASM libjxl encoder behind the JPEG XL DNG options (its decoder half
is not shipped; flashraw decodes JPEG XL DNGs). `npm start` serves both from
the repo root; `npm run build` copies them into `dist/`.

Headless check of the DNG writer + flashraw integration (no browser needed,
flashraw also runs in Node):

```bash
node test/roundtrip.mjs
```

## Architecture

```
index.html            UI: drop zone, settings, progress, inspector, download
src/main.js           orchestration: load → decode → inspection → pipeline → DNG output
src/raw.js            flashraw wrapper: DNG → {CFA u16 (Bayer/X-Trans), mosaic width,
                      black/white levels, CFA, color matrix};
                      decodes burst frames in a flashraw/worker pool (parallel), main-thread fallback
src/pipeline.js       port of merge/spatial.swift + align/align.swift orchestration
src/merge_frequency.js port of merge/frequency.swift ("Higher quality" algorithm):
                      FFT-based merge over four displaced merge-tile grids; aligns once
                      on the shared alignment padding and re-places frames into
                      per-iteration canvases so inspection grids stay reusable
src/merge_superres.js Handheld Multi-Frame Super-Resolution (Wronski et al. 2019):
                      pyramid block matching + per-tile Lucas-Kanade subpixel
                      refinement, structure-tensor merge kernels, noise-model-
                      corrected monochrome robustness, gather-merge to an RGB
                      grid at 1×/2×/3× zoom (strip-tiled accumulation bounds the
                      GPU memory; output is linear RGB, written as a linear DNG)
src/merge_lkreloaded.js LK-Reloaded (Lecouat, Ponce & Mairal, ICCV 2021 — port of
                      matthew777777/LK-Reloaded-Super-Resolution, the Vulkan
                      RawLens implementation): half-quadratic-splitting
                      reconstruction from the RAW forward model with per-tile
                      affine Gauss-Newton motion refinement, a 16-px local
                      translation field, Cauchy + temporal robustness against
                      the burst's own noise fit, the optional non-learned
                      sliding-DCT prior, and the repo's finishing (Bayer notch,
                      grain, shadow chroma, highlight desat). Tiled like the
                      desktop CLI (512 px tiles, 32 px overlap, feathered
                      blending); output is camera-linear RGB at 1×/2×, written
                      as a linear DNG
src/lkr_host.js       LK-Reloaded CPU stages (ports of lkr_host.cpp, lkr_mhc.cpp
                      and the solver's host helpers): MAD/binned noise fit,
                      coherent MHC start image, bilinear demosaic + upsample,
                      mean preservation, shadow weights, Bayer-notch finishing,
                      exposure-gain estimation, grid→affine least squares
src/kernels.js        WGSL compute kernels (ports of the Metal kernels)
src/inspect.js        alignment inspection session (port of inspect/inspect.swift):
                      align-only pass, per-frame alignment grids, on-demand warped/
                      difference rendering, background calibration, ROI scoring
src/burst/detect.js   folder scanning: preview-based detection frames
                      (embedded-preview luma, CFA-cell fallback), coarse
                      pyramid pair alignment + align-variation gate, time/
                      histogram gating,
                      greedy run grouping with bridging over non-matching
                      frames
src/viz.js            CPU visualization + scoring math (port of viz/visualize.swift):
                      alignment-field renderer, robust brightness matching, ROI metrics
src/reference_frame.js automatic reference-frame ranking: sampled-patch
                      structure-tensor λmin sharpness per frame (paired
                      log-ratios vs the burst median, brightness-normalized);
                      the sharpest frame wins outright (sharpestIdx). The
                      “Best alignment” mode instead picks the reference by a
                      trial alignment of the subject bbox inside
                      src/inspect.js (bboxAlignTrialRect + the bbox-align
                      trial in performInspection: lowest total
                      post-alignment residual over all frames)
src/segment.js        SlimSAM-77 subject segmentation at the AF point (transformers.js
                      from CDN, weights fetched from HF hub on first use) → subject
                      mask for reference sharpness ranking; encode-once/decode-many
                      (prepareSegmentation + decodeSegmentation) for multi-prompt use
src/segment_prior.js  segmentation-aware alignment prior (pure JS): per-tile subject
                      coverage/α grids, robust per-segment affine motion fits, the
                      bimodal (subject/background) edge prior, and the ICM relaxation
                      behind the inspector's segment-aware refinement
src/mesh_warp.js      control-point mesh warp (pure JS): thin-plate-spline field
                      through user pins' absolute targets, overriding the pyramid
                      grid inside each warp's own mask (feathered back to the
                      incoming grid outside it); float texels, rounded only for
                      integer-warp consumers (see "Mesh warp" below)
src/af_area.js        reference-frame autofocus-area detection via WASM exiftool
                      (@uswriting/exiftool under zeroperl — lazy-loaded, ~25 MB, run on
                      the reference frame only) → default inspector subject area
src/inspector.js      inspection UI (port of inspect/AlignmentInspectorView.swift):
                      frame list with scores/checkboxes, zoomable image with anchor
                      point + subject-area selection, render queue, merge bar
src/gpu.js            WebGPU helpers (buffers, dispatch, readback, uniform packing)
src/dng_writer.js     minimal 16-bit DNG writer — uncompressed CFA
                      (Bayer 2×2 / X-Trans 6×6, phone-DNG style) and linear RGB
                      (PhotometricInterpretation 34892) variants; linear raw is
                      lossless-JPEG compressed (ISO/IEC 14495-1, src/ljpeg.js,
                      one worker per restart-interval band) or tiled
                      JPEG XL (DNG 1.7 Compression 52546, src/jxl.js, one bare
                      codestream per tile, lossless or lossy)
src/ljpeg_worker.js   entropy-encodes one band for the parallel DNG encoder
                      (browser module worker or Node worker_threads)
src/jxl.js            JPEG XL tile encoder for the linear-DNG JPEG XL options
                      (loads the vendored WASM libjxl, strips the lossless
                      container back to a bare codestream, parallel tile
                      workers, streamed variant for OPFS-backed output)
src/jxl_worker.js     encodes one band of tiles for the parallel JXL encoder
                      (browser module worker or Node worker_threads)
server.mjs            zero-dependency static server
```

### Alignment inspector

The pre-merge inspection view ("Inspect alignment first") ports the Swift
branch's alignment inspector (`docs/plan-alignment-inspection.md` upstream):
after decoding, every comparison frame is aligned against the reference with
exactly the merge pipeline's parameters, keeping only the small per-tile
alignment grids. The session then renders, on demand and per selected frame:

- **Alignment** — the shift field as optical-flow color (hue =
  direction, brightness = magnitude), saturating at a burst-wide shared
  scale (2 × median mean |shift|), optionally relative to the anchor tile.
  Rendered the way the warp applies it: each display pixel bilinearly
  interpolates the four surrounding tiles' shifts with the warp kernel's
  exact weights, so the smooth deformation field — not a blocky per-tile
  map — is what you see (frame-list thumbnails keep the per-tile look).
- **Difference** — signed, brightness-matched difference to the reference
  (warped brighter = red, darker = blue), white-pointed at a shared median
  scale × user gain; the brightness match is a global least-squares fit, or
  an inlier-maximizing robust fit around the anchor.
- **Robustness** — the merge's keep/discard weights for the selected
  algorithm, computed on demand from the session's alignment grids (the same
  grids the merge reuses): spatial = per-Bayer-quad merge weight
  `clamp(1 − |Δblur|/(noise σ / robustness))` (gray, half-res); frequency =
  per-merge-tile mismatch weight `clamp(1 − 10·(mismatch − 0.2))` after the
  merge's interior-mean normalization (gray, 16-px tile grid);
  super-resolution = the paper's monochrome robustness R̂ (eq. 5–9, fig. 11:
  the channel-summed squared color distance, one weight applied to every
  channel) with the tile-flow motion prior and 5×5 erosion (gray).
  Black = discarded, white = fully trusted; the
  frame list shows the same masks as thumbnails. The view mirrors the *Merge algorithm* / *Noise
  reduction* selects live. The collapsible **Robustness panel** (sidebar, any frame tab) edits the displayed
  frame's robustness instead: its Box/Lasso/SlimSAM/Paint tools with the Include/Exclude toggle paint white (force weight 1)
  or black (force 0) — the brush has a hardness slider softening the edge — and the override
  blends into the view and into subsequent merges (LK-Reloaded excepted). The collapsible
  **Select panel** (sidebar, above Robustness) holds the subject tools (Box/Lasso/SlimSAM/
  Paint/Erase, the AF-point and clear buttons, brush size, and the box/mask color gear).
  The three tool panels are mutually exclusive (exactly one panel's tools own the pointer
  at a time; a collapsed panel's tools are disabled — with all three collapsed, image
  clicks/drags do nothing and the cursor is the default), but the subject selection itself
  stays active regardless of which panel is open. Overrides live on
  the frame records, so they survive reference changes within the loaded burst. The
  Alignment/Difference/Original/Warped tabs additionally interpret the effective robustness
  mask as opacity: discarded or painted-exclude areas become transparent holes, trusted areas
  stay opaque. What shows through the holes is chosen with the **transparency** menu in the
  inspector toolbar — over the reference frame, white, black, or a window-fixed grey
  checkerboard (the default; the canvas holder's `background-attachment: fixed` background,
  which the browser clips to the image bounds and the viewport) — or **ignore transparency**
  to suppress the opacity entirely. (The
  Robustness tab itself shows the mask as brightness, opaque, as before.) The same tabs
  also carry an **overlay** menu (toolbar): blend the reference frame, its Sobel luma
  edges, or the semantic edge map behind the edge prior (computed on demand when the
  session aligned without it) over the image, at the **overlay strength** slider's blend.
- **Original / Warped / Reference** — developed RGB previews of each frame
  (the original optionally shifted through the anchor's tile so it stays
  registered).
- **Merged** (appears after merging from the inspector) — the developed RGB
  merged result as a burst-level view; the bottom-right button offers
  *Download DNG* while settings and selection still match it. The inspection
  stays alive so you can go back to scoring and re-merge with a different
  frame selection.

**Manual refinement** (the collapsible **Refinement panel** in the sidebar):
segment-aware re-alignment of a *refine area* — deliberately separate from
the subject selection (which it never modifies: scoring/crop keep using the
subject). The panel carries its own clone of the selection tools
(Box/Lasso/SlimSAM/Paint/Erase) that draw/edit that temporary refine area
— shown only while it is being drawn, never as a committed selection —
and **finishing a selection runs refinement on it automatically**; the
**Refine selection** button re-runs the whole area on demand (greyed out
when no refine area is drawn; a Box click inside the area instead seeds
a biased run, and with no refine area a Box click inside the subject seeds
a run on the subject read-only). Slider, Apply-to scope and frame-selection
changes never re-run refinement by themselves — they apply to the next run;
the selected frame is solved first so the preview updates immediately, and
*all frames* on by default.
The subject's motion mode is chosen by
multi-hypothesis scoring (the core-median fit, texture-confident
seed-search votes from strong core tiles, and — if you click inside the
subject — that tile's seed as a preferred hypothesis; each hypothesis is
scored by its summed best data cost over core tiles). It then re-solves
the subject's tiles (+ edge band) coherently: per-tile level-0 cost
surfaces around the current flow and both segment-mode predictions are
scored host-side with a bimodal motion prior (`src/segment_prior.js`) —
inside the segment, tiles follow a robustly fit per-segment affine motion
(rotation/pose gradients are free); near the boundary both the subject
and background modes are available (SAM's edges are conservative — they
miss feathers and feet — so the band is where a missed part can still
claim its own motion). The prior is capped at ~15% of a tile's best data
cost (× the *prior* slider), so it only breaks near-tie ambiguities from
noise/blur; a tile whose data clearly demands a discontinuous flow keeps
it, and a data-cost guard rejects the whole solve if the summed data cost
rises too far. Sliders (shown in refine mode, persisted): prior strength,
search radius, edge band (tiles), gradient allowance σ, and a *band*
highlight showing the bimodal tiles. Refinement runs checkpoint into the
global Undo/Redo history like every other edit (bottom bar / Ctrl+Z) —
there is no refinement-specific undo stack. A click outside the subject
(beyond the band) is a no-op with a
hint. Changes feed straight into the session's grids (the next merge
reuses them) and refresh all scores. The
reference frame needs no refinement (its alignment is zero by
definition). With the **all frames** checkbox (shown while the mode is
on), every comparison frame refines independently (each with its own
auto-seeded hypothesis scoring). On the owl burst this cuts the in-mask
alignment variation of
DSC_4557 (vs DSC_4555) from 0.065 to 0.036 level-0 px, changing only
in-region tiles.

**Mesh warp** (the collapsible **Mesh warp** panel in the sidebar):
manual fine-tuning of a subject's alignment with control points, as one
of possibly several independent warps. Each warp has its **own mask**
(edited with the panel's Box/Lasso/SlimSAM/Paint/Erase tools — the same
shared selection-tool pipeline as Select/Refinement: same icons, Shift=add /
Alt=subtract, SlimSAM hover preview — but writing to the warp's mask instead
of the subject selection, so you can warp one object while
scoring/selecting another; no mask yet = whole frame), its own feather/
smoothness, and pins with one **shared reference-space anchor** but
**per-frame absolute target shifts**: each frame's shift is seeded from
that frame's own original alignment at creation (the local deformation
differs per frame), and a drag changes only the drag frame's shift —
except that moving the anchor moves it for every frame. Pins are shown
whichever frame is selected — including the reference frame. In the Warped/Difference/Alignment tab
with the Pins tool, click to drop a pin and drag it: the pictured content
follows your hand (puppet semantics — the pin's comparison-frame material
point stays fixed while its reference end moves). Each pin carries a
per-frame **absolute target shift**, and a thin-plate spline (`src/mesh_warp.js`,
with a *smooth* slider for ridge relaxation and constant/affine/RBF
fallbacks for 1–2 or collinear pins) spreads those targets smoothly over
the tile mesh. The result **overrides the pyramid alignment inside the
warp's mask** (the pyramid field contributes nothing there; it only seeds
a fresh pin's per-frame initial targets), feathered by the mask (full override on
majority-covered tiles, falling off over the *feather* slider's tiles
outside the mask): inside the mask the grid follows the
pins, and outside the feather band the incoming grid stands
**bit-identical** — with no warps active that is the original alignment
exactly. Warps compose in list order (later warps blend over earlier ones
where masks overlap). The *fine tune pins* checkbox scales pin-drag travel
to 1/10 (in every tab) for sub-pixel adjustments. The bottom bar's *Save state*
button downloads a JSON file sufficient to recalculate the burst later —
input filenames with their checked/reference status, merge algorithm +
settings, every warp (mask embedded as a PNG, feather/smoothness, pins
with per-frame shifts), segment-refinement tile overrides (sparse absolute
texels vs the original alignment grids), per-frame robustness paint planes,
and the subject/refine-area selections; it contains no pixel data. *Load state*
(next to it, and linked from the intro drop box) reverses the process: pick
the JSON, then the matching RAW files (matched by filename; in Chromium
the RAW folder can be remembered across sessions so later loads find the
files automatically); settings, checked frames, reference, warps,
refinements, robustness paint and selections are restored and the burst
re-aligned (v1 state files without the newer sections still load). The
same state is also autosaved per burst to IndexedDB (immediately on
mesh/exclusion/subject/robustness/refinement/merge-setting edits — the put
itself is milliseconds; the cost is the PNG mask encode), so reopening
from *Recently opened* restores it. The bottom bar's **Undo**/**Redo**
buttons (Ctrl/Cmd+Z, Ctrl/Cmd+Shift+Z) step through the same document
model — frame inclusion, subject/refine-area selections, mesh warps and
pins, robustness paint and refinement runs. The loaded folder and burst
are mirrored in the URL fragment (`#dir=…`, `#burst=<stateKey>`) via
`History.pushState`: Back from a burst returns to its folder's burst
list, and reloading with a burst open reopens it (silently via the
remembered folder handle — in Chrome those stay granted across reloads
and restarts; where no granted handle exists, on the first click, which
file/folder access requires).
*Optimize pins*
refines the pins' per-frame target shifts with Lucas–Kanade over the whole
mask (per frame: gain/offset-fit, Huber-robust Gauss–Newton on the exact
TPS basis Jacobian — every pin sees the full-mask residual, anchors stay).
Alt+click
a pin (or select it and press Delete) removes it; *Clear pins* empties
the active warp; *Delete* removes the warp itself. Grids stay **float**
(level-0 px): float-aware merges (super-res and weighted-average LK
seeds, the LK-Reloaded seed paths) keep the sub-texel precision, while
the integer-warp merges (spatial/frequency) round at upload — the same
mosaic-multiple shifts they always used. Dragging re-solves live from a
snapshot base grid, so edits never accumulate; the results feed the merge
grids exactly like refinement (LK-Reloaded excepted — it closes its own
loop, so the panel closes with that algorithm), and the Merged view
patches in the changed region. Verified headlessly (`test/mesh_warp.mjs`:
TPS interpolation/smoothness, override + mask feathering, multi-warp
composition, snapshot restore) and in the browser (`npm run test:mesh`:
warp-local box mask with the subject untouched, pin drag → in-mask grid
change, second warp create/delete, clear-restore).

After a refinement that changed something, the inspector asks the app for
a background **region update of the Merged view** (immediately when that
tab is up, deferred until it is opened otherwise). The update re-merges
with the refined alignment using the merge context of the result being
updated (same frames, algorithm and noise reduction) and patches only the
refined region into the displayed result — outside it the output is
pixel-identical — then re-renders once: the old image stays up until the
new one is ready, so nothing flashes. For the spatial and LK-Reloaded
operators the re-merge itself is block-windowed (same-size buffers,
compute dispatched only inside the rect + halo; pixels inside are
bit-identical to a full merge — on the owl burst a spatial region update
drops from ~800ms to ~430ms for a ~2MP block; frame uploads and
reference setup remain full-frame costs). The DNG download keeps
reflecting the last full merge; re-merge to refresh it.

Every frame is scored inside the subject area — mean brightness-matched
difference and alignment-field variation (mean per-tile deviation from the
region's median shift, the same metric the Swift app uses for automatic
frame rejection) — and the list sorts by either. Frames excluded via their
checkbox are left out of the merge. Merging from the inspector keeps the
inspection's reference frame and feeds the inspection's per-frame
alignment grids straight into the merge — the per-frame pyramid search is
skipped entirely (verified bit-identical against a full align+merge) —
and returns to the inspection view with the result as an extra "Merged"
view. The session stays alive, so scoring and re-merging with a different
frame selection costs no new alignment; the DNG downloads from the
bottom-right button. *Make reference* (merge-bar button, or **r** on a selected
frame) designates a different frame as the reference: the burst is
re-aligned against it and the view is rebuilt with the frame selection and
subject area carried over. Changing the tile size / search distance between
inspection and merge, or excluding the inspection reference, falls back
to a full re-alignment. Loading a burst always opens the inspection view
first (merging automatically when *Inspect alignment first* is unchecked),
so merging always happens from there. A
background calibration pass (pooled values, per-frame brightness matches,
thumbnail data) warms the caches and measures the shared difference scale.

The default subject area is the camera's autofocus area when the reference
frame's maker notes carry it: a WASM exiftool (@uswriting/exiftool — the
full exiftool under a WASM Perl interpreter, vendored into `vendor/exiftool/`
by `npm install`/`npm run vendor`) reads `AFAreaXPosition/YPosition/Width/
Height` from the reference frame while the burst is still aligning, and the
result becomes the subject area unless you have already drawn one. The
interpreter (~25 MB) downloads lazily on the first inspection and is run on
the reference frame only (~0.5 s). Verified for Nikon Z bodies (full AF box);
Fujifilm bodies record only a focus point (`FocusPixel`, in EXIF-image
coordinates — verified on a real X-Trans burst), so a 12%-of-frame box is
synthesized around it. Sony (`FocusLocation` [W H x y]), Panasonic
(`AFPointPosition` fractions, plus `AFAreaSize` where recorded) and
Olympus/OM (`AFSelectedArea` in `AFFrameSize` coordinates) and Canon
(AFInfo2/3 center-origin point lists + selection bitmasks, Y-up on EOS —
verified on EOS RP/R5 samples) are likewise handled and verified against
sample files (`test/tools/af_check.mjs`); Pentax AF geometry (binary AFInfo
tables) is not yet decoded.
Other makes fall back to the centered half of the frame. The Select panel's *Set subject from autofocus point* button (next to
*Clear subject*) re-applies the detected area at any time and re-places the
anchor at the area's center.

Not ported from the Swift branch: stack record files (a browser can't write
next to the download; re-open the original RAWs instead). The Swift branch's
Nikon AF-area maker-note parsing is covered by the WASM exiftool above.

### Folder input & automatic burst detection

Dropping (or choosing) a **folder** scans it for bursts instead of treating every
file as one burst (`src/burst/detect.js`). Files are sorted naturally by name and
decoded in a bounded sliding window — only a few frames are ever resident, so a
large folder costs the same working set as a small one. Detection runs on each
file's embedded preview when a usable one exists (rotated to display
orientation, reduced to luma at ≤1280 px — no RAW decode, no demosaic); files
without one fall back to a full decode reduced to CFA-cell means. Pairs are
scored lazily:
the greedy grouper asks for the next link it needs (adjacent first, wider only
when that failed), so a healthy burst costs one alignment per frame instead of
one per pair within the bridge limit. Each pair is scored with the same
coarse-to-fine pyramid alignment the merges use, restricted
to its coarse levels: the pyramid base is the half-size debayer pooling and at
most three levels are aligned. The pair's alignment quality is the inspector's
**align** score — mean deviation of tile shifts from the region's median shift
over the centered-half subject region (the inspector's default subject),
computed on that coarse grid within the rigid motion populations (the
mask-equivalent via motion segmentation: a rigidly translating subject or
background scores ~0 whatever the overall shift, and a tracking shot's
subject+background pair of populations counts even when neither alone is a
majority); unrelated content scatters the tile matcher so two populations
cover only a minority. Link threshold: first-population variation ≤2.0
level-0 px with two-population coverage ≥0.7.

Two extra signals gate a pair: EXIF capture time (default limit 1 s, the
**Burst gap** setting; a bridged span is judged by its largest *adjacent* delta,
so a continuous burst never splits just because a frame was skipped) and a
coarse luma histogram (also used to skip the GPU alignment for clearly different
photos).

Runs are grouped greedily. When frame N does not align to N+1 (a blurry shot, a
hand in front of the lens), the detector still tries N+2, N+3 (up to three
positions ahead): if one aligns, the run continues and the frames in between are
carried along marked **excluded** — they load into the inspector unchecked,
where they can be reviewed and re-enabled. The runs pane opens as soon as the
scan starts and bursts appear in it as each one is finished — no waiting for
the whole folder to be processed (cards become loadable once the scan
completes). Detected runs appear as cards
("Bursts in this folder" — each with a thumbnail from a representative frame's
embedded preview, falling back to a developed half-size frame) with the frame
range, time span, mean/max align variation
and bridged frames, listed as a table (mirroring the inspector's frame list,
but larger) with frames / avg align / max align / time columns — click a
column header to sort by it, click again to reverse (burst numbers always
stay chronological).
The **Minimum burst frames** slider (2–10, in the settings panel) hides bursts
spanning fewer frames than the chosen minimum — a live filter over the
detected runs, no rescan needed. Hovering a
card's thumbnail pops up a larger preview that cycles through every photo in
the burst at 5 fps while the pointer stays on the thumbnail (bridged frames
included, labelled as such); moving the pointer onto the larger preview
freezes the current frame, and ‹/› step through frames manually from there;
**Load in
inspector** decodes just that run and opens
the normal inspection view (merging automatically afterward when
*Inspect alignment first* is unchecked, as with any burst load — including
the single-burst folder auto-load). The **Bursts** button in the inspector toolbar
returns to the list, and the whole folder can still be loaded as one burst.

Images are handled as **storage buffers** (`array<f32>` planes), not textures:
the Metal code reads/writes texels only via explicit `.read()/.write()` (no
sampler hardware), so buffers map 1:1, dodge WebGPU storage-texture format
restrictions, and have no `maxTextureDimension` size limit. Raw sensor data is
uploaded as a packed `array<u32>` (2×16-bit pixels per u32, zero-copy view).

## Kernel mapping (Metal → WGSL)

Full Metal kernel census of Burst Photo (52 kernels) and their PoC status:

### align/align.metal (9)

| Kernel | Purpose | PoC |
|---|---|---|
| `avg_pool` | 2D average-pooling for pyramid levels | ✅ ported |
| `avg_pool_normalization` | same + per-channel color-factor normalization (bracketed/non-Bayer) | ❌ not needed |
| `compute_tile_differences` | per-tile, per-candidate-offset cost (generic search distance), L1/L2 | ✅ ported |
| `compute_tile_differences25` | optimized variant for the always-25-candidate case: one workgroup per tile, the (tile+4)² union of candidate windows loaded once into workgroup storage (tile ≤ 32; larger tiles and other search distances take the generic kernel) | ✅ ported |
| `compute_tile_differences_exposure25` | 25-candidate variant with exposure weighting (bracketing) | ❌ bracketing out of scope |
| `correct_upsampling_error` | re-tests 3 candidate alignments per tile to fix upsampled borders | ✅ ported |
| `find_best_tile_alignment` | argmin over candidate costs → alignment vector | ✅ ported |
| `warp_texture_bayer` | warp comparison frame by alignment grid (bilinear blend) | ✅ ported |
| `warp_texture_xtrans` | same for Fujifilm X-Trans 6×6 sensors (diamond weights, duplicated floor/ceil candidates, normalized-span tile centers) | ✅ ported (`warp_xtrans` — chosen whenever the pyramid base downscale ≠ 2) |

### merge/spatial.metal (2)

| Kernel | Purpose | PoC |
|---|---|---|
| `color_difference` | per-superpixel SAD between two frames (robustness metric) | ✅ ported |
| `compute_merge_weight` | per-superpixel merge weight from diff vs noise estimate | ✅ ported |

### merge/frequency.metal (12) — "Higher quality" merge

| Kernel | Purpose | PoC |
|---|---|---|
| `forward_fft` / `backward_fft` | radix-2 tiled 2D DFT (4 channels packed in RGBA) | ✅ ported |
| `forward_dft` / `backward_dft` | generic tiled 2D DFT | ❌ unreachable (merge tile pinned to 8×8 = FFT path) |
| `merge_frequency_domain` | robust merge per frequency tile + subpixel alignment via Fourier shift theorem | ✅ ported |
| `calculate_rms_rgba` | per-tile shot-noise estimate | ✅ ported |
| `calculate_mismatch_rgba` | per-tile motion-mismatch estimate | ✅ ported (exposure factor 1) |
| `normalize_mismatch` | global mismatch normalization (reduction) | ✅ ported (mean via `crop_rect` + sum reduction) |
| `calculate_abs_diff_rgba` | per-tile abs diff helper | ✅ ported |
| `calculate_highlights_norm_rgba` | per-tile clipped-highlight weight | ❌ uniform exposure → writes 1.0, dropped |
| `deconvolute_frequency_domain` | Wiener-style deconvolution of merged Fourier data | ✅ ported |
| `reduce_artifacts_tile_border` | smooths tile-border artifacts of windowed inverse FFT | ✅ ported |

The frequency pipeline adds two infrastructure kernels (`place_f32` — embed/
crop a prepared frame into a per-iteration merge canvas at the Swift padding
offsets, keeping alignment on the shared padding so inspection grids stay
bit-identical — and `crop_rect`, an asymmetric crop for the canvas output and
the mismatch-mean rectangle). Note the FFT pair's output bins are mirrored in
x relative to a naive DFT (intrinsic to the Metal original's butterfly
mapping); everything downstream is self-consistent with it — the sub-pixel
shift search stays empirical, and the deconvolution gain tables are
symmetric.

### texture/texture.metal (25)

| Kernel | Purpose | PoC |
|---|---|---|
| `add_texture` | accumulator: `out += in / n_frames` | ✅ ported (`accumulate`) |
| `add_texture_weighted` | per-pixel weighted average of ref/aligned frame | ✅ ported |
| `blur_mosaic_texture` | separable binomial filter (pyramid + robustness blur) | ✅ ported (`blur`) |
| `prepare_texture_bayer` | raw u16 → f32 plane: hot pixels, black level, exposure diff, zero-pad | ✅ ported (no hot pixels / exposure diff; the uniform-exposure form is CFA-agnostic, so it covers X-Trans too) |
| `prepare_texture_xtrans` | same for X-Trans (6×6 black levels, X-Trans hot-pixel offsets) | ✅ covered (the hot-pixel offset table is the only X-Trans-specific part; hot pixels are out of scope) |
| `crop_texture` | remove alignment padding | ✅ ported (`crop`) |
| `fill_with_zeros` | clear plane | ✅ via `writeBuffer(0)` |
| `copy_texture` | plane copy | ✅ via `copyBufferToBuffer` |
| `convert_float_to_uint16` | final float → 16-bit with black/white level scaling | ✅ ported (`convert_to_u16`) |
| `convert_to_rgba` | pack 2×2 CFA quad → RGBA (UI preview / helpers) | ✅ done on CPU in preview; GPU port in the frequency merge |
| `convert_to_bayer` | RGBA → mosaic (used by other modes) | ✅ ported (frequency merge) |
| `add_texture_uint16` | accumulate raw u16 plane (temporal-average path) | ❌ |
| `add_texture_exposure` | exposure-weighted accumulation (bracketing) | ❌ |
| `add_texture_highlights` | highlight reconstruction from R/B (bracketing) | ❌ |
| `calculate_weight_highlights` | highlight-clipping weight map (bracketing) | ❌ |
| `find_hotpixels_bayer` | per-frame-static hot pixel detection | ❌ |
| `find_hotpixels_xtrans` | same for X-Trans | ❌ |
| `normalize_texture` | `out /= norm` (bracketed temporal-average path) | ❌ |
| `sum_rect_columns_float` / `sum_rect_columns_uint` | column sums for global reductions | ✅ replaced by 2-stage workgroup reduction (`sum_partials`/`sum_final`) |
| `sum_row` | row sum (reduction stage 2) | ✅ same |
| `divide_buffer` / `sum_divide_buffer` | buffer-wide divide / mean (reduction stage 3) | ✅ done on CPU (one scalar) |
| `upsample_bilinear_float` | bilinear upsampling (merge weight map) | ✅ ported (`upsample_bilinear`) |
| `upsample_nearest_int` | nearest upsampling of alignment grid | ✅ ported (`upsample_nearest_i32`) |

### exposure/exposure.metal (4)

| Kernel | Purpose | PoC |
|---|---|---|
| `correct_exposure` / `correct_exposure_linear` | shadow lift, linear/curve tone control | ❌ |
| `max_x` / `max_y` | 1D argmax helpers (curve construction) | ❌ |

**PoC uses 26 of 52 kernels** (22 ported verbatim-ish + copy/fill via buffer ops
+ reduction re-implemented). The excluded kernels belong to: exposure
bracketing, highlights normalization (uniform-exposure no-op), the generic DFT
fallback, hot-pixel suppression, exposure correction, and performance-optimized
variants of ported kernels. (X-Trans-specific code is no longer excluded: the
warp is ported, the prepare/hot-pixel halves are covered by the CFA-agnostic
uniform-exposure path.)

The alignment inspector adds 5 more kernels, ported or adapted from the Swift
visualize branch (`viz/visualize.metal`): `diff_f32` (abs-difference plane for
render-time statistics = `abs_difference`), `diff_rgba8` (signed difference →
red/blue tonemap, pooled readback = `signed_difference_rgba8`), `gray_rgba8`
(tonemapped gray preview = `gray_to_rgba8`), plus `area_pool_f32` (fractional-box
resampling, the GPU counterpart of the Swift CPU `downsample_values`). The
alignment-field color mapping (`render_alignment_color`) runs on the CPU in
`src/viz.js` — the tile grids are tiny, and the texels are already read back
for scoring. The inspector's **Robustness** view reuses the merge kernels
themselves (`compute_merge_weight` for the spatial algorithm, the mismatch
chain + `warp_bayer` for the frequency algorithm, and the whole `sr_*`
robustness chain `sr_guide`/`sr_lk`/`sr_motion_s`/`sr_robust`/`sr_erode` for
super-resolution), so it shows exactly the weights the selected merge would
apply, computed on demand from the session's retained alignment grids.

### Super-resolution merge (15 new WGSL kernels, `sr_*` prefix)

New for the Wronski 2019 port — no Metal originals exist (Google shipped
OpenGL ES shaders): all kernels written from the paper + its supplemental
parameters, cross-checked against the two public reference implementations
(kunzmi/ImageStackAlignator and
[Jamy-L/Handheld-Multi-Frame-Super-Resolution](https://github.com/Jamy-L/Handheld-Multi-Frame-Super-Resolution)),
which document where the paper is ambiguous or wrong (see the WGSL comments
for the point-by-point list).

| Kernel | Purpose |
|---|---|
| `sr_guide` | half-res RGB guide image (+ luma) from the padded Bayer plane |
| `sr_guide_gat` | variance-stabilized guide for the tensor: GAT per raw sample (with calibrated per-brightness gains), then quad average |
| `sr_gat_check` | per-pixel (raw μ, stabilized residual²) — feeds the empirical GAT gain calibration |
| `blur_rgba` | separable binomial vec4 blur (isolates high-freq noise for the fit) |
| `sr_noise_moments` | per-pixel moments for the σ² = α·μ + β noise-model fit |
| `sr_stats` | 3×3 per-channel means/variances of the guide image |
| `sr_tensor` | structure tensor of the GAT'd guide → merge-kernel covariance Ω (eq. 3-4), σ floored at KERNEL_SIGMA_MIN |
| `sr_grad` | central-difference gradients of the reference's level-0 plane |
| `sr_hessian` | per-tile LK Hessian (constant across frames/iterations) |
| `sr_grid_i32_to_f32` | integer alignment grid → float grid (LK input) |
| `sr_lk` | one Lucas-Kanade iteration per tile (subpixel alignment, §3.2) |
| `sr_motion_s` | motion prior M over 3×3 tiles → robustness scale s (eq. 7-8) |
| `sr_hf_plane` / `sr_hf_box` | optional HF-only merge planes: photosite minus its same-CFA-colour Gaussian blur (or the blur itself, LF mode, for recombination; "after warp" measures offsets in warped space via the local Jacobian inverse), or the 3-pass separable same-colour box approximation for large radii |
| `sr_robust` | monochrome robustness R = s·exp(−d²/σ²) − t; d² = channel-summed squared color distance (eq. 5-6) |
| `sr_erode` | 5×5 min erosion of the robustness mask (eq. 9) |
| `sr_merge` | gather-merge: 9 nearest Bayer samples, exp(−½dᵀΩ⁻¹d)·R̂ weights |
| `sr_finalize` | per-channel normalization → 16-bit RGB (HF merges: pedestal/gain encoding, or LF+HF recombination when adding the blurred reference back) |

Alignment reuses the existing pyramid block matcher, then refines each tile
by 3 LK iterations on the level-0 planes (the paper's registration recipe).
The noise model is fitted from the burst's reference frame (least squares on
high-frequency residual moments vs brightness — no per-camera calibration),
and the estimated SNR selects the kernel tuning (§7.2). Output accumulation
is strip-tiled so the num/den buffers stay bounded even at 3× zoom on 24 MP
bursts. The result is interleaved 16-bit linear RGB in raw units, written as
a linear DNG (PhotometricInterpretation 34892, one black level per channel,
ColorMatrix1/AsShotNeutral preserved, lossless-JPEG compressed raw — or tiled
JPEG XL, lossless or lossy, under the *DNG compression* setting) that
both flashraw (in-app preview) and desktop RAW converters decode directly.

### LK-Reloaded merge (29 new WGSL kernels, `lk_*` prefix + sliding-DCT prior)

A port of [LK-Reloaded Super-Resolution](https://github.com/matthew777777/LK-Reloaded-Super-Resolution)
(the Vulkan implementation used by RawLens) of **Lucas-Kanade Reloaded**
(Lecouat, Ponce & Mairal, ICCV 2021). Like that repo — unlike the paper's
trained model — it needs **no neural-network weights**: reconstruction is a
pure optimization on the RAW measurements, with the repo's non-learned
**sliding-DCT prior** as the only spatial regularizer (optional, off by
default like the desktop CLI — it trades detail for spatial denoising, most
visibly where the robust weights are low). Select *LK-Reloaded 1×/2×* in the
algorithm menu; output is camera-linear RGB written as a linear DNG, like
super-res.

**When to use it**: the motion model is one smooth affine per 512-px solve
tile plus a smoothness-regularized 16-px block correction field seeded from
the block-matching grid at its full range (±`localSeedMax`, default 32 sensor
px), and the robustness is sub-pixel-strict (0.1 px edge tolerance). The
course-to-fine pyramid alignment is what carries large motion into the model:
uniform shifts, rotation, and tracked-subject motion up to the grid's search
range are seeded into the affine + field before the solver's Gauss-Newton
polishes sub-pixel (regression-tested: 12-px shifts and 14-px
subject-vs-background splits end up aligned, not rejected). Bursts beyond the
pyramid's own alignment quality — shakes larger than the search distance, or
content the coarse levels can't lock onto — still fall back to
reference-dominated output there; the inspector's Alignment tab shows what
the grid managed. The grid-based merges remain the safer default for wild
bursts (their per-tile fields need no consensus), but LK-Reloaded no longer
collapses to the reference the moment motion grows.

The solver (one 512-px tile at a time, 32-px overlap, feather-blended — the
desktop CLI's tiling) alternates, per HQS iteration on a DPIR-style noise
schedule 10σ → 1σ:

1. **Image steps (×3).** Residual against every frame through the RAW forward
   model `U = D·B·W` (per-tile affine warp, s×s box integration, per-sample
   CFA sampling — Bayer 2×2 or X-Trans 6×6: each mosaic sample reads the HR
   plane of its own color, exactly the paper's model on any mosaic), exact
   adjoint back onto the HR grid via fixed-point **int32
   atomicAdd** (order-independent → deterministic across GPUs), gradient step
   `z ← z − η[Uᵀ(Uz−y) + μ(z−x)]` with `η = 1.8/(L+μ)` and the Schur bound
   `L = max Uᵀ1`.
2. **Prior x-step** (alternating iterations): the repo's sliding 8×8
   orthonormal DCT (stride 4, empirical-Wiener coefficient shrinkage in
   luma/chroma space with per-pixel noise maps and a dark-block energy gate,
   Hann overlap-add), followed by mean preservation. The *LK-Reloaded DCT
   prior* checkbox (default off) enables it; the *Noise reduction* select then
   scales its strength (2^((13−NR)/10)).
3. **Motion step:** Gauss-Newton refinement of each tile's 6-parameter affine
   against the current estimate (the paper's Eq. 7 — exact bilinear-warp
   Jacobians), plus a regularized 16-px local translation field (Jacobi
   smoothing toward the 4-neighbour mean) for wind and moving subjects.

Robustness follows the burst's own noise fit `σ² = a·y + b` (MAD Laplacian σ;
binned Poisson-Gaussian NNLS fit — no per-camera calibration): Cauchy/steep
IRLS weights on a 3×3 neighbourhood with a 3-px min-filter spread,
a 5×5 temporal test of every frame against the reference-only start image,
and noise-equalization of the prior where frames were rejected. The start
image is the repo's coherent MHC demosaic (Bayer; X-Trans starts from a
radius-2 normalized-convolution demosaic — MHC's directional stage assumes
the 2×2). Finishing is the repo's
"DSLR look": Bayer-period notch (zipper/maze removal, chroma always + luma
where frames were rejected), luminance-only grain re-injection, shadow chroma
cleanup, and clipped-highlight neutralization.

**X-Trans**: the forward model, tile load, noise fit, exposure-gain estimate
and output DNG all generalize to the 6×6 repeat cell (36-entry CFA table in
the kernel param block — packed tightly, Chrome's WGSL gives uniform arrays a
4-byte stride; per-position black levels — normalized against the PER-CHANNEL
black pedestal, the convention the linear-RGB output inverts; noise fit on
one repeat-cell site plane at stride 6 — same-color Laplacian, same
estimators; the start demosaic runs on the tile crop with the tile's
ABSOLUTE mosaic phase). Three Bayer-specific behaviors remain as documented
deviations: the weight_e edge-tolerance term samples its ±2 gradient/range
window on the LR grid, which for Bayer is same-color by construction but
mixes colors on X-Trans (a slightly more permissive robustness there); MHC
stays Bayer (X-Trans starts from a green-based normalized-convolution
demosaic — exact at every CFA site on static scenes); and FinishLook's notch
section (Bayer-period chroma notch, noise-gated luma notch, start-image
site-chroma clean) is skipped — it treats carrier-frequency energy in each
chroma plane as CFA artifact, which on X-Trans is real signal (each color's
solved plane legitimately carries structure at its own irregular sites) and
the notch measurably damaged the merge. The optional sliding-DCT prior runs
but its strength is not yet tuned for X-Trans (it over-smooths noisy X-Trans
bursts relative to Bayer at the same noise-reduction setting — use prior=off
there for now; this is the one known quality gap). Verified by the T18 GPU
section (including a per-channel-offset scene that pins the CFA table) and
the real-RAF benchmark below.

Deviations from the Vulkan original (all scoped in `src/merge_lkreloaded.js`
and `src/kernels.js` headers): the coarse initialization reuses this repo's
pyramid block matcher — a RANSAC-consensus least-squares affine per frame
plus a median-filtered, sub-pixel-refined (Gauss-Newton on the level-0
pyramid greys, `lk_grid_refine`) grid-derived local-field seed at the full
alignment range — instead of the CLI's binned-grey global Lucas-Kanade. The
solver's own Gauss-Newton does the sub-pixel refinement from there, and
inspection alignment reuse works unchanged (`refineGrids: false` skips the
sub-pixel pass). The guide-confidence weight path and the deep-shadow wide
temporal window are not ported (the residual-confidence weights and base
5×5 temporal test are used, as in the repo's `--paper 1` ablation); one GPU
worker (the browser is single-threaded), tiles blended deterministically in
job order. The inspector's **Alignment** and **Robustness** tabs and *Refine
alignment* are hidden while an LK-Reloaded algorithm is selected — they
visualize the block-matching grids, which the solver only consumes as a
starting point, not the affine motion and robust weights it computes itself;
LK-Reloaded-specific **lkr-alignment**/**lkr-weights** tabs take their place
(the solver's final motion field and robust weights from the merge result's
diagnostics), and the **Warped** view switches to solver-warped thumbnails —
each comparison frame resampled through the solver's final motion (available
after the first merge; before that it shows the seed grid's warp). Difference,
Original, Reference and Merged remain.

| Kernel | Purpose (port of) |
|---|---|
| `lk_resid` | per-frame residuals r_k = m(U_k z − y_k) (resid.comp) |
| `lk_resid_adj` / `lk_resid_adj_w` | fused residual + adjoint, unweighted/robust (resid_adj*.comp) |
| `lk_scatter` | exact adjoint of precomputed weighted residuals (scatter.comp) |
| `lk_zstep` | HQS gradient update, fixed-point accumulator (zstep.comp) |
| `lk_weight_e` / `lk_weight` | per-sample normalized residuals; 3×3 Cauchy/steep weights (weight_e/weight.comp) |
| `lk_weight_minh` / `lk_weight_min` | 3-px spread rejection, separable min filter (weight_minh/weight_min.comp) |
| `lk_tdet` / `lk_wth` / `lk_wtemp` | temporal test vs the reference-only start image (weight_tdet/th/t.comp) |
| `lk_jac` / `lk_solve` | affine Gauss-Newton partials + 6×6 solve (jac/solve.comp) |
| `lk_jacblk` / `lk_solveblk` | 16-px local translation field (jacblk/solveblk.comp) |
| `lk_grid_refine` | sub-pixel GN polish of the coarse grid, seeded at the integer pyramid flows (new — no Vulkan counterpart; the port's seeds need better-than-texel precision for the strict robustness stage) |
| `lk_max_partials` / `lk_max_final` | Schur bound L = max Uᵀ1 |
| `lk_load` | GPU tile load: per-frame crop + normalization straight from full-frame packed raw buffers (the burst uploads once per merge, not K·n² floats per tile) |
| `lk_fill1` | constant fill (the temporal-weight start state — no K·n² host upload) |
| `lk_wtpool` | per-block mean of the robust-weight map on the GPU (diagnostics readback is K·nb floats, not K·n²) |
| `lk_nscale` | noise-equalization map (host loop → kernel) |
| `lk_dzsub` / `lk_boxblur` / `lk_dadd` | mean preservation (MeanPreserve → kernels) |
| `lk_dct_y/u/v` / `lk_dct_yuv` | sliding-DCT prior, luma/chroma + YUV→RGB (dct_x.glsl/dct_yuv.comp) |

**Large-burst performance** (M3-class MacBook, 6064×4040 Nikon Z6_3 NEFs,
117 solve tiles at 1×, DCT prior off — measured with
`node test/tools/lkr_nef_bench.mjs`): a 20-frame burst merges in ~35–40 s
(previously ~55 s), and per-tile time now grows with K only through the
solver's own GPU work — the host↔GPU traffic that used to scale with K
(per-tile crop uploads, the zero-init uploads of the LR-sized scratch
buffers, the K·n² diagnostics readback) is either gone or one-time per
merge. Tiles are solved with a one-tile-deep pipeline (tile N+1's host prep
and tile N's finish overlap tile N's GPU drain), so the CPU phases are
hidden whenever the GPU has backlog. Falls back to the host tile-load path
when the K full frames don't fit the GPU-side budget (~1.5 GB).

`node test/tools/lkr_raf_bench.mjs` runs the same merge end-to-end on a real
Fujifilm X-Trans burst (RAFs from `~/Downloads/Fuji RAWs/`, decoded through
the app's flashraw pool, cropped to a workable window): it writes the app's
linear DNG plus a developed PNG preview and checks the output is finite and
that the solver's per-frame affine translations track the independently
measured inter-frame shifts — the test burst is handheld (~120 px between
frames), so a static-camera assumption would be vacuous; only a solver that
actually recovers the measured motion passes. This is the real-data end-to-end
check behind the T18 synthetic guarantees.

`node test/tools/sr_raf_bench.mjs` is the Wronski super-resolution counterpart
on the same real Fuji bursts: decode → crop → `alignMergeSuperres` → linear
DNG + developed PNG preview, checking finite output and that the LK-refined
per-tile flows (in level-0 px) track the same independently measured
inter-frame shifts (× the mosaic width) — the real-data end-to-end check
behind the T19 synthetic guarantees.

## PoC simplifications (vs Burst Photo / the SR paper)

1. Generic `compute_tile_differences` remains as the reference/fallback path;
   every pipeline search now runs the 25-candidate fast path
   (`compute_tile_differences25`, ported 2025 — one workgroup per tile with
   shared union-window loads, ~an order of magnitude less memory traffic at
   the finest pyramid level).
2. No hot-pixel suppression, no exposure correction, no bracketing.
3. Out-of-bounds reads clamp to edge (Metal returns 0) — border pixels only.
   Unlike Metal's exact `dispatchThreads`, WebGPU always launches whole
   workgroups, so every kernel guards its invocations against the intended
   grid (without the guards, extra invocations corrupt neighboring rows' —
   discovered by the inspector's tile-cost readbacks).
4. Output DNG is a minimal phone-style Bayer DNG (X-Trans mosaics get
   `CFARepeatPatternDim [6,6]` with the 36-entry pattern and per-position
   black levels; see "X-Trans support"), or, for super-resolution, a
   minimal linear DNG): IFD0 carries a ≤256 px
   uncompressed RGB thumbnail developed through the same flashraw chain as the
   in-app views (demosaic, as-shot WB, color matrix, sRGB — so the icon matches
   Quick Look; macOS Finder uses it for file icons, and without it the icons
   come out black). The full-resolution raw lives in a SubIFD with resolution,
   bit-depth, CFA (or LinearRaw photometric), black/white level, color matrix,
   AsShotNeutral, orientation,
   and IFD0 also points to an EXIF sub-IFD
   with burst-adjusted capture parameters (ExposureTime = total integration time
   over the burst; ISO = reference ISO / shot count — the Google HDR+
   convention) plus Make/Model/Software/DateTime. Not copied: lens-correction
   opcodes, lens profiles, full EXIF/maker notes.
5. Super-resolution specifics: the paper's merge-kernel/robustness parameters
   are taken from its supplemental material as verified by the public reference
   implementations (the paper itself misstates the anisotropy measure — λ1/λ2
   is never in [0,1] — and is ambiguous about whether merge tensors come from
   every frame or the reference; we use reference-only tensors, sampled at the
   resampling grid position, as the CUDA reference argues). The robustness
   noise model is auto-fitted from the burst instead of per-camera calibration
   (the paper/Monte-Carlo curves assume a calibrated sensor). The GAT must be
   applied per raw sample (with the per-sample model = 4× the guide fit)
   BEFORE the 2×2 quad average — the reverse order doubles the post-GAT guide
   noise, which pushes the kernel law's noise parameter D into the anisotropic
   detail regime in pure-noise areas and smears noise into topo-map contours
   (see sr_guide_gat; deviation: the reference scales a calibrated per-channel
   DNG NoiseProfile, we scale our single global fit by 4). Because a global fit
   cannot separate noise from micro-texture (over-estimating noise in textured
   areas) and mis-estimates deep shadow, the transform is then self-calibrated
   against its own design target: per brightness bin, the stabilized guide's
   high-pass residual is driven to σ = 0.5 by a gain LUT (sr_gat_check +
   calibrateGatGains; texture can only inflate the residual, so the calibration
   errs toward more smoothing, never toward banding). The Burst Photo
   "Noise reduction" select scales all merge-kernel widths by 2^((NR−13)/10)
   (NR 13 = the paper's values; NR 0 ≈ nearest-sample rendering; NR 23 ≈ 2×
   widths), floored at σ = 0.25 px on both axes (KERNEL_SIGMA_MIN). The
   floor is not cosmetic: the nearest Bayer site of every CFA color lies within
   √2 px of any scene point, so a kernel narrower than ~0.1 px (which the law
   reaches on coherent edges at low NR: 0.5·k_detail = 0.05 px) underflows
   exp(−d²/2σ²) to 0 for every other-color sample, and a channel is left with
   zero support wherever the frames' nearest sites share a color — den = 0,
   that channel renders 0, and the pixel shows its complement in a per-tile
   lattice (an exact 1×1 kernel does this everywhere; it covered 12.9% of a
   real 2× merge). At the floor the center sample keeps ≥ 99.97% of its
   channel's weight at 1×, the other channels come from their nearest
   same-color samples (a nearest-neighbor demosaic), and the paper's law is
   untouched at NR 13 except on the very sharpest coherent edges. The inspector's
   alignment view still shows the integer block-matching field; the SR
   pipeline's Lucas-Kanade refinement happens at merge time (per-frame medians
   are logged).

## Next steps

- OPFS caching of input files between visits, and per-request decode
  cancellation (both already supported by the `flashraw/worker` pool
  `src/raw.js` uses; cancellation additionally needs COOP/COEP for the
  SharedArrayBuffer cancel flag). Threads need COOP/COEP headers; without
  them the single-threaded build is used and "nothing else changes".
- Exposure bracketing + exposure correction
- Hot-pixel suppression
- Super-resolution polish: surface the sub-pixel LK flow in the inspector
  (difference views currently use the integer grid), spatial denoising for
  regions rejected by the robustness mask (paper §7.4), and an optional
  tripod-mode synthetic motion (§7.3).
- LK-Reloaded polish: port the guide-confidence weight path (guide_stats/
  weight_guide) and the deep-shadow wide temporal window; deepen the one-tile
  solve pipeline (the tile loop already overlaps tile N+1's host prep and
  tile N's finish with the GPU drain — a deeper pipeline would need two
  tiles' scratch resident), and a progress surface for the per-tile solves
  (currently per-tile counts only), and an inspector view of the solver's
  final robustness/temporal weights.
- Note on a tempting optimization: flashraw can decode straight to GPU-resident
  buffers (`output: 'gpu-raw-u16'`, `init({ gpu: true })`), but those buffers live
  on **flashraw's own GPUDevice** ("passing in an application-created GPUDevice is
  not supported") — integrating that with this pipeline's device would mean
  restructuring around `getGpuDevice()`. CPU decode + our own upload is fine for now
  (upload is ~50ms per 24MP frame over PCIe).

## License & credits

Burst Photo Web is distributed under the **GNU GPL v3** — it is a derivative
work of [Burst Photo](https://github.com/martin-marek/hdr-plus-swift)
(GPL-3.0), whose align/merge pipeline and alignment inspector it ports. See
the [`LICENSE`](LICENSE) file. The LK-Reloaded kernels are ported from
[LK-Reloaded Super-Resolution](https://github.com/matthew777777/LK-Reloaded-Super-Resolution)
by The RawLens Authors (Apache-2.0); the super-resolution kernels are written
from the Wronski et al. 2019 paper, cross-checked against
[kunzmi/ImageStackAlignator](https://github.com/kunzmi/ImageStackAlignator)
(GPL-3.0, reference only).

Third-party components (each with its own license, reproduced in
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)):

- [Burst Photo](https://github.com/martin-marek/hdr-plus-swift) — GPL-3.0
- [LK-Reloaded Super-Resolution](https://github.com/matthew777777/LK-Reloaded-Super-Resolution)
  — Apache-2.0 (© 2026 The RawLens Authors)
- [flashraw](https://github.com/ybouane/flashraw) — MIT OR Apache-2.0 (© 2026
  Yassine Bouanane and FlashRaw contributors)
- [ExifTool](https://exiftool.org) (© 2003–2026 Phil Harvey, Perl terms) run
  via [zeroperl](https://github.com/6over3/zeroperl) and wrapped by
  [@uswriting/exiftool](https://github.com/6over3/exiftool) — Apache-2.0
- [SlimSAM-77](https://huggingface.co/Xenova/slimsam-77-uniform) subject
  segmentation (weights fetched on first use) via
  [@huggingface/transformers](https://github.com/huggingface/transformers.js)
  + ONNX Runtime — Apache-2.0 / MIT
- **Lucas-Kanade Reloaded: End-to-End Super-Resolution from Raw Image
  Bursts** (Lecouat, Ponce & Mairal, ICCV 2021) — the algorithm behind the
  LK-Reloaded merge
- **Handheld Multi-Frame Super-Resolution** (Wronski et al., SIGGRAPH 2019) —
  the algorithm behind the super-res merge
- reference implementations consulted for the Wronski port (no code used):
  [kunzmi/ImageStackAlignator](https://github.com/kunzmi/ImageStackAlignator)
  (GPL-3.0) and
  [Jamy-L/Handheld-Multi-Frame-Super-Resolution](https://github.com/Jamy-L/Handheld-Multi-Frame-Super-Resolution)
  (MIT)
- puppeteer-core (dev-only test harness; not distributed with the app)

The build (`npm run build`) copies `LICENSE` and `THIRD-PARTY-NOTICES.md` into
`dist/` so the deployed site ships them alongside the source it serves.
