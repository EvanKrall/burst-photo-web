# Merge comparison page (DSC_0331 crop)

A local comparison page for the DSC_0331 burst crop: the single
reference frame, the HDR+ spatial/frequency merges (NR 0 / 13 / 23), LK-Reloaded
2× and Wronski super-res 2× — each with and without an additional neural
denoise (SCUNet / NAFNet / Restormer). The crop shows the whole owl plus a
little margin (1461×2403 @1×).
Assets are generated from the burst end-to-end (see *Regenerating* below);
the original darktable exports in
`~/Downloads/lkr vs wronski comparison/darktable_exported` were the starting
point and remain the fallback source for `prepare`.

## Quick start

```bash
# from the repo root
npm start      # static server for the whole repo
# → http://localhost:8080/compare/
```

The page first looks for the generated 16-bit images in `compare/img/`
(gitignored, see *Regenerating* below); if that directory is absent — a
fresh clone, or deleted to save space — it automatically falls back to the
committed lightweight AVIF set in `compare/web/` (lossy 8-bit, q72; fine
for viewing, but regenerate `img/` for pixel-peeping noise at high zoom).
Serve over HTTP as above rather than opening the file directly:
`fetch()` of the manifest is blocked on `file://`.

**Hosted version:** `make_assets.py web` generates a lightweight AVIF set
in `compare/web/` (mirroring `img/`, q72), and `npm run build` copies the
page + those assets into `dist/compare/` so
https://www.evankrall.com/burst-photo-web/compare/index.html works. The
hosted set is lossy 8-bit (local 16-bit PNGs remain the pixel-peeping
reference); regenerate it after any re-prepare/denoise run and commit it.

**Input-frame videos:** `make_assets.py video` develops every input NEF
through the clean template full-frame (no denoise), then extracts the
dataset crop window from each frame at its medoid alignment shift within
the crop (geometric medoid of per-tile phase-correlation shifts vs the
reference frame, coarse-to-fine at 4× downscale — the same medoid
definition as `medoidShift` in `src/viz.js`; integer offset, no
resampling), and encodes `<dataset>-input.mp4` (H.264 via
VideoToolbox at 60M — measured equal noise retention to libx264 CRF 12
at ~40% of the size and a fraction of the encode time; `--video-encoder
libx264` falls back to CRF 12 slow — 10 fps, looping; a 1-px border is
dropped for even yuv420p dims). The
per-dataset `video` manifest entry records the shift + extraction offset
per frame. On the page, the
sidebar's *Input frames · video* row plays it in Single view; `web`
copies the MP4 across unchanged.

Regenerate the images (one-time, or after re-exporting from darktable):

```bash
PY="$HOME/Library/Application Support/chaiNNer/python/python/bin/python3.11"
$PY compare/make_assets.py prepare   # TIFFs -> 16-bit sRGB PNGs + thumbs + manifest
$PY compare/make_assets.py denoise   # SCUNet+NAFNet+Restormer -> <id>-<model>.png/.tif (+ stats)
```

`make_assets.py` uses the chaiNNer-bundled Python because it already has
torch + spandrel + OpenCV + Pillow; the source dir, model and output dir are
flags (`--src`, `--model`, `--out`) with the paths above as defaults. Outputs
land in `compare/img/` (gitignored): `prepare` writes `<id>.png` (16-bit sRGB,
lossless — this is what lets you pixel-peep noise at high zoom) and
`thumb/<id>.jpg`; `scunet` writes `<id>-scunet.png` and `<id>-scunet.tif`.

## The `_01` vs plain TIFFs: sRGB vs PQ P3 (confirmed)

Your recollection was right. Embedded ICC says it directly:

| files | ICC profile | encoding |
|---|---|---|
| `*_01.tif` | `sRGB` | sRGB OETF, Rec.709 primaries |
| `*.tif` | `PQ P3 RGB` | PQ (ST 2084) transfer, Display-P3 primaries |

They are the **same display-referred image** dressed in two output profiles:
PQ-decoding the plain files (linear 1.0 = 10000 nits — fit from neutral pixels:
PQ-decode ÷ sRGB-linear ratio = **1.00000**, p10–p90 within ±0.2%), converting
P3 → sRGB primaries and applying the sRGB OETF reproduces the `_01` files to a
median of **~0.7 codes (of 65535)**; p99 is a few codes for most variants
except at gamut-clipped/saturated pixels (sr2x: median 7 codes, 3.8% of
channel values differ by >256 codes, concentrated in saturated foliage).
`make_assets.py prepare` therefore uses the `_01` sRGB exports as the display
source and records the PQ-conversion check per variant in
`compare/img/manifest.json`. If an `_01` file is missing it converts the PQ
file itself (ICC sniffed from the file, not the filename). Beware the failure
mode this creates for naive tools: feeding the PQ codes to anything that
assumes sRGB makes the image look washed-out bright (median code 0.71 instead
of 0.28) — see the SCUNet notes.

## Why sr2x looked darker/warmer — and the colour matching

The Wronski export's sidecar XMP (`DSC_0331.NEF_superres2x_web 1.dng.xmp`) has
a stacked/corrupted history: **29 entries** with filmicrgb ×3, exposure ×5
(EV 0, 0, 0.7, 0.7, 1.40), channelmixerrgb ×3 (identity matrices — no-ops),
colorin ×3, demosaic ×2, vs the clean 10-entry histories of every other
variant (single exposure ≈1.42 EV, no filmic). Verified by re-rendering the
sr DNG with `darktable-cli` (same darktable 5.6.2):

- with its own XMP → reproduces your exported TIFF almost exactly
  (median |diff| 0.001 in code values);
- with LK-Reloaded's clean XMP transplanted → medians [0.286, 0.310, 0.345],
  matching the spatial/lkr exports (your export: [0.285, 0.299, 0.312]).

So the merge/DNG content is fine; the export chain applied filmic three
times with interleaved exposures (linear-light ratios vs the anchor:
B 0.46–0.71 in shadows, 0.85–0.89 in mids/highlights = darker + warmer;
R boosted ~1.10 in mids). If you re-export, fix the history in darktable
(copy the history from the `lkreloaded2x_web 1` image onto the sr image, or
delete the duplicate filmicrgb/exposure instances) and both exports will
agree natively.

Since the page should compare detail/noise only, `make_assets.py` now
colour-matches **every** variant to the spatial-nr23 anchor with a
per-channel monotonic LUT in linear-light sRGB, estimated from corresponding
pixels (binned medians by anchor value on smoothed copies, clipped pixels
excluded, (0,0)/(1,1) pinned; anchor itself is the identity). Typical
max deviations: frequency-nr23 ≤0.001 (identity), reference/spatial-nr0/
frequency-nr0/lkr2x 0.004–0.018 (deep shadows), sr2x 0.25–0.30 (the filmic
undo). After matching, sr2x code medians are [0.281, 0.308, 0.345] vs the
independent clean re-render's [0.286, 0.310, 0.345], and per-luminance ratios
to the anchor are 0.99–1.02 outside the deepest shadows. SCUNet runs on the
matched images. The as-exported sr2x rendering is kept at
`img/sr2x-unmatched.png` for audit; LUT nodes and before/after ratios are in
the manifest (`color_match`).

## Regenerating everything from the burst

```bash
PY="$HOME/Library/Application Support/chaiNNer/python/python/bin/python3.11"
$PY compare/make_assets.py regenerate           # merges + develop + prepare + scunet
$PY compare/make_assets.py regenerate --skip-sr-lkr   # spatial/frequency only
```

`regenerate` (defaults: burst `~/Downloads/DSC_033*.NEF`, reference
`DSC_0331.NEF` first, tile 32 / search 64 — the app defaults):

1. **Merge** — `compare/regen_merge.mjs` drives headless Chrome with the
   app's own `mergeBurst`/`writeDNG` (same code paths as the UI): spatial and
   frequency merges at NR 0, 13, 23, plus Wronski sr2x and lkr2x at NR 0, 13,
   23 → DNGs in `compare/regen/dng/` (full-frame measured: spatial ~1.5 s,
   frequency ~9 s, sr2x ~8 s, lkr2x ~40 s per merge on Apple Metal).
   Caveat: the three lkr2x variants are byte-identical (verified by MD5) —
   without the sliding-DCT prior (the UI default), LK-Reloaded's output is
   independent of the NR setting because `noiseReduction` only scales the
   prior (`lkrPriorScale` in `src/merge_lkreloaded.js`). They are kept as
   separate rows because they were requested; enable the DCT prior in the
   app if you want NR to visibly affect LK-Reloaded. Wronski's NR does
   affect kernel widths, so its three NRs genuinely differ.
2. **Develop** — every DNG (and the reference NEF) goes through
   `darktable-cli` with a single clean history template
   (`compare/templates/bayer_clean.xmp` for Bayer inputs,
   `linear_clean.xmp` for linear DNGs; both carry this scene's crop and are
   copies of the spatial-nr23 / lkr2x sidecars). Export is EXR (float
   display-referred codes — the CLI's TIFF/PNG exports are 8-bit only),
   clipped to [0,1] and staged as 16-bit TIFFs in `compare/regen/staged/`.
   This is also the permanent fix for the sr2x stacked-history problem: it
   now renders through the clean linear template like lkr2x.
3. **prepare + scunet** run on the staged renders as before (colour matching
   is still applied; it should now come out near-identity — check
   `color_match.max_deviation_linear` in the manifest).

### Are spatial-NR23 and frequency-NR23 the same merge mislabeled?

No — checked before regenerating: the DNGs and TIFFs have different MD5s
(same byte length, as expected for uncompressed Bayer), and pixelwise the
NR23 pair differs by median 69–119 codes (16-bit) with only 2–5% of pixels
exactly equal; the NR0 pair differs ~3× more. They *look* near-identical
because at NR 23 both algorithms heavily denoise the same well-aligned,
static burst and converge (NR0-vs-NR23 within one algorithm differs by
median ~2000–3700 codes — denoise strength dominates algorithm choice here).
The regenerated pair (`compare/regen/`) is produced by construction from
separate merges, so the labels are certain regardless. (Regenerated
spatial/frequency merges differ from the Dec 13 originals at median
~620–660 codes (16-bit) — the develop path was verified identical to
~0.2 codes by re-rendering an original DNG, so the difference is merge-side:
reference-frame/settings/version. The regenerated set is internally
consistent, which is what the comparison needs.)

## Page features

- **Single / Split A-B / Grid** views. Split is a draggable wipe; Grid shows
  all seven variants at once. Every view shares one **scene-locked
  zoom/scroll viewport** — switching variant or mode keeps the same framing
  (2× variants occupy the same scene extent; the zoom badge counts scene
  pixels, the info bar shows the per-source-pixel magnification).
- **Zoom/scroll copied from the main app's alignment inspector**
  (`src/inspector.js`): cursor-anchored wheel zoom with the CSS-transform
  preview + 150 ms settle commit, ctrl+wheel / trackpad pinch, Safari
  `gesture*` pinch, two-finger touch pinch, drag pan, scroll-wheel-pans
  fallback when *Scroll wheel zooms* is off, double-click reset, zoom badge
  (100% = 1 scene px per device px), and nearest-neighbour (`pixelated`)
  rendering past 2 CSS px per source px, as in the inspector. Grid panes are
  viewport-synced: zooming/panning any pane moves them all.
- **Additional neural denoise**: the toolbar seg control
  (*Additional neural denoise:* Off / SCUNet / NAFNet / Restormer) applies to
  every variant; holding **Space** (or the *Hold: invert* button)
  momentarily inverts on/off at the slider intensity (on → off, off → on
  at slider %, per-side in Split). Keys: `←/→` toggle NN,
  `+/-` zoom, `0` fit, `1/2/3` modes, `n` toggles the denoise on/off
  (remembering the last model), `Shift+click` a row sets split-B. View state
  persists in `localStorage`.
- The info bar shows each variant's source file/profile and, for the NN
  version, device, runtime and the guard statistics from the manifest.

## Neural denoise: what works, and the yellow-highlight investigation

`make_assets.py denoise` (alias `scunet` for SCUNet only) runs three models
on the **colour-matched sRGB codes as float [0, 1], RGB order, fp32**:
SCUNet (`~/Downloads/scunet_color_real_psnr.pth`, spandrel arch as in
chaiNNer), NAFNet-SIDD-width64 (`~/Downloads/NAFNet-SIDD-width64.pth`,
spandrel arch with config inferred from the state dict; mirror:
https://huggingface.co/nyanko7/nafnet-models — upstream is the GDrive link
in megvii-research/NAFNet), and Restormer real-denoising
(`~/Downloads/real_denoising.pth`, official GitHub release asset
swz30/Restormer v1.0; architecture vendored in `compare/restormer_arch.py`
because the chaiNNer-bundled spandrel has no Restormer). Inputs are
reflect-padded to a multiple of 64; modest frames run whole-image, large
ones in 512 px tiles with 64 px context. (The Gaussian-σ15 Restormer weights were
tested as a gentler option for the already-denoised NR23 merges and
rejected: they shift colour green/warm and warp micro-texture on clean
inputs. The blind real-denoising model has no strength parameter; the
page's intensity slider — opacity of the Restormer layer over the base —
is the strength control, and double-denoising NR23 merges will smooth
fine feather texture at 100%.) Outputs are clamped to [0, 1] and
written as 16-bit sRGB PNG+TIFF per model (`<id>-<model>.png/.tif`, mirrored
into `~/Downloads/lkr vs wronski comparison/scunet/`). Identical inputs
(the three lkr2x NR variants) are denoised once and copied. Per-model
runtimes/overshoot/guard stats are in the manifest. Restormer always runs
tiled: its whole-image MPS forward both OOMs at these sizes and, on one
frame under memory pressure, transiently diverged into a strong blue cast
(R ×0.4, B ×3); a per-channel median-shift sanity check now rejects any
implausible output and retries tiled (and refuses to write if still bad).

On the yellow highlights: with the correct sRGB feeding, **no yellowing
occurs** on any of the seven variants (0 pixels by a yellow metric:
R,G > 0.75/0.65 with B deficient by >0.10; the owl's genuinely yellow eye is
preserved). To find what your chaiNNer runs were doing, I ran the network on
crops (eye / blown throat / feathers, reference + merged variants) under every
plausible mis-feeding:

| hypothesis | result |
|---|---|
| sRGB codes (correct) | clean; eye stays yellow, clipped whites stay white |
| PQ-P3 codes fed as-is | badly washed-out/desaturated (eye (0.54,0.46,0.21) → (0.82,0.81,0.79)); near-white chroma still ≈ neutral |
| linear values fed, output gamma-displayed | nearly identical to correct |
| BGR channel swap in/out (chaiNNer flip behaviour) | negligible difference (denoiser is near channel-symmetric) |
| proper PQ-decode of PQ-fed output | back to ≈correct brightness; still no yellow |

So none of the colour-encoding mistakes reproduces a *yellow* cast on these
files — the PQ one is conspicuously wrong in brightness/saturation, which
makes it the likely culprit for a general "the output looks off" in earlier
chaiNNer runs on other exports, but a strong yellow-on-white needs one more ingredient.
The ingredient that exists in every pipeline is **per-channel clamping**:
the raw network output overshoots 1.0 on 1.7–4.8% of pixels per channel
(mostly B, the brightest channel here), and channels clamp independently, so
at clipped highlights the output hue is whatever the overshoot ordering says.
That is a real (if small, here) hue-shift mechanism at exactly the pixels you
described — all channels clipped in the input, output slightly yellow-white.

**Fix applied (belt and braces):** after clamping, pixels whose *input* is
clipped in all channels (min channel ≥ 0.96, ramping to full strength at 1.0)
are desaturated toward neutral grey at their output luminance. Those pixels
contain no colour information in the input, so neutral is the honest
reconstruction; genuinely coloured yellows are untouched by construction —
the eye's iris sits at input min-channel ≈ 0.2 (strength 0). On these images
the guard touches ~2% of pixels (the clipped background/throat), max change
0.03–0.12 code units, and — measured — changes no pixel's classification:
yellow count is 0 before and after, because the sRGB feeding already avoided
the problem. If you re-run via your old chaiNNer graph, feed it the `_01`
sRGB TIFFs (or the PNGs in `compare/img/`), not the PQ ones, and the washed
look (and any re-decode chroma amplification) goes away.

Runtime stats, overshoot fractions and guard counts per variant are recorded
in `compare/img/manifest.json` (`scunet_stats`) and shown in the page's info
bar.

## Files

```
compare/
  index.html       the page (inline CSS/JS, no build step; served by the repo server)
  make_assets.py   prepare / scunet / regenerate subcommands (see above)
  regen_merge.mjs  headless-Chrome merge harness used by `regenerate`
  restormer_arch.py vendored upstream Restormer architecture (see its header)
  templates/       clean darktable histories (bayer_clean.xmp, linear_clean.xmp;
                   crop = whole owl + margin, [0.322, 0.295, 0.563, 0.890])
  README.md        this file
  img/             generated PNGs/TIFFs/thumbs/manifest (gitignored)
  regen/           regeneration workdir: dng/, exr/, staged/ (gitignored)
```
