# HANDOFF: Super-res merge diagnostics (Contribution / Weights / Σ Weights tabs)

## State: feature COMPLETE, ALL suites verified (e2e ×2, smoke incl. T15k/T15l, CPU), COMMITTED

The last open item — the inspector overlay rework for high zoom (position: fixed,
viewport-glued) — was e2e-verified: drag = subject area and click = anchor both pass at
the formerly-dead stale-scroll state, and the OVERLAY DEBUG instrumentation was removed
from test/e2e.inspector.mjs afterwards (a final e2e rerun confirms the cleaned file).
Manual UI sanity at 64× (pixel crispness, overlay tracking, zoom-back-out) is the only
item never machine-checked; e2e covers zoom 6×, ROI/anchor geometry, tab wiring and the
zoomed full-res recompute.

Built for the user's Wronski-super-resolution X-Trans investigation: their burst
`~/Downloads/Fuji RAWs/ISO500 round 2/DSCF3972.RAF … DSCF3983.RAF` (6032×4028, mosaic 6),
merged in the app as `Super-res 2× (RGB)`, NR 0, tile medium, search medium, reference =
DSCF3977 (inspection default = center frame). Output DNG `DSCF3977.RAF_superres2x_web.dng`;
the user reported RGB stripes/dots in some regions (example crop in
`~/Downloads/Fuji RAWs/comparison/converted/`).

Everything is UNCOMMITTED in the working tree on top of `582d4ad` ("X-Trans: the Wronski
super-resolution merge generalizes to the 6x6 CFA").

## What was built

Per-frame merge accumulators, collected by `alignMergeSuperres` (all three views share them):

- **Contribution** (per frame) = merge numerator `Σ w·v` per channel — the user's
  `Σ weight(distance)·brightness` over that frame's gathered same-color samples.
- **Weights** (per frame) = merge denominator `Σ w` per channel (robustness folded in —
  that is the merge's actual weight).
- **Σ Weights** (frame-independent, like Merged/Reference) = the output's total
  denominator `Σ_frames w`. R/G/B imbalance here is the per-channel-weight-error signal
  behind RGB stripes/dots.

Two render paths:

1. **Overview planes** (fit zoom + thumbnails): the strip accumulators box-downsampled by
   `D` (target ≈1024 px wide, `SR_DIAG_TARGET_W` in merge_superres.js) via the new
   `sr_diag` WGSL kernel, read back after every frame's merge dispatches and differenced
   on the CPU into per-frame planes (`srDiagnostics.frames[slot].num/.den`), plus
   `totalDen` (= final cumulative den) and shared display whites (99.5th pct, per view
   kind, in `srDiagnostics.white`). At full-frame 2× D=12 ≈ one X-Trans cell per texel —
   same coarseness as the robustness guide (this blockiness is inherent to overview).
2. **Full-resolution recompute** (zoomed views): `sr_merge` gained an output window
   (`MgParams.x0/x1` — the main merge passes 0/outW, bit-identical). The inspector
   rebuilds the merge's reference prelude (`buildSrReferenceDiagnostics` in
   merge_superres.js — guide → noise fit → calibrated GAT ×2 → Ω tensor; same kernels +
   retained `kernelParams`, so Ω matches bit-exactly), reuses the merge's retained refined
   LK flows (`srDiagnostics.flows`), rebuilds motion prior → robustness → erosion, and
   merges only the visible band at output resolution (`InspectionSession.srDiagHiRes` /
   `srDiagMergeBand` / `srDiagMergeState` in inspect.js). Cap `SR_DIAG_HIRES_MAX_PX` =
   4e6 output px per window (readback bound); past the cap or when unavailable it falls
   back to the overview window and the info line names the reason
   (`_srDiagNote` → "overview plane at ÷D — recompute unavailable (…)"). Σ Weights
   recomputes all frames (slowest); single-entry band cache (`_srBandCache`) makes
   Contribution↔Weights flips free.

Payload plumbing (main.js `computeMergedPayload`): `srDiagnostics`, and **`kernelParams`
(now retained — it was missing and broke the recompute)**. Tonemap: `srDiagRGBBitmap` in
viz.js (per-channel linear / shared white → γ 1/2.2, LUT).

## CRITICAL fix that shipped with this: mergeContext.frameIndices is now MERGE ORDER

`computeMergedPayload` used to record the **capture-order** list while the merge itself
runs **reference-first** (`ordered`). With the inspector's center-frame default reference
(frameIndices[0] = first capture frame ≠ reference) this silently broke every
`frameIndices.indexOf(idx)` slot translation — the LK-Reloaded inspector views were wrong
for such bursts all along (tests never caught it: the e2e designates frame 0). Now
`mergeContext.frameIndices: ordered` (reference first, matching lkrDiagnostics/
srDiagnostics slot order). Consumers are order-free or slot-translating, so nothing else
needed changes; the region-update path re-feeds the list into computeMergedPayload which
re-orders internally. The sr recompute anchors at the merge's actual reference
(`frameIndices[0]`), NOT the session's — correct even when the user excluded the
inspection reference from the merge (old payloads can't be mis-anchored: they lack
flows/kernelParams and are caught by guards with a clean note).

## LAST CHANGE — UNVERIFIED (do this first)

User asked: raise max zoom for all inspector tabs + nearest-neighbor once pixels are
visible. Implemented in src/inspector.js:

1. Wheel zoom cap 16 → 64 (`clamp(…, 1, 64)` in the wheel handler).
2. `pixelated` holder class: mask always (as before) + any full-frame-rendered view when
   `displayScale() > 2` (CSS px per bitmap px). Crop-rendered views (photo tabs +
   diagnostics when zoomed) are already nearest: `downsampleRGBAWindow` samples exactly
   one source px per output px once the window is smaller than the render target.
3. **Overlay rework** (needed at zoom 64: a whole-image-extent overlay backing would
   exceed browser canvas limits — it was already past them at zoom ~15):
   `positionOverlay()` makes #inspOverlay **`position: fixed`**, viewport-sized, backing =
   viewport × dpr, glued to the wrap's `getBoundingClientRect()`. `drawOverlay` draws
   viewport-local (`rect = fittedRect() − scroll`). `overlayPos` returns CONTENT coords
   (client − overlayRect + wrap.scroll) — pointer handlers + setZoom share that space.
   Scroll listeners: wrap scroll → positionOverlay + drawOverlay (+ re-render when
   crop-rendered); window scroll → positionOverlay only.

**Why the first attempt failed (diagnosed, fixed, fix NOT yet tested):** the overlay was
absolutely positioned inside the holder at `left = scrollLeft` — which extends the
holder's scrollable overflow by its own offset, keeping stale scroll offsets reachable
after the content shrinks (e2e evidence: scroll [1422, 1598.5] persisted with a 544 px
holder; overlayPos then produced out-of-image coords → drag/click dead). The `position:
fixed` version cannot contribute to ancestor overflow, so stale scroll self-clamps.

The temporary debug instrumentation is STILL IN test/e2e.inspector.mjs — remove the
`OVERLAY DEBUG` evaluate block (search "OVERLAY DEBUG") once the checks below pass.

## Next steps — ALL DONE

1. ✅ `npm run e2e` — all green incl. "drag sets the subject area", "click sets the anchor
   point" (the previous run's crash was indeed a cascade of the dead click) and "no page
   errors during e2e run". Debug dump confirmed the fixed overlay: backing = wrap client
   size, styleLeft = wrap rect left.
2. ✅ Removed the OVERLAY DEBUG block from test/e2e.inspector.mjs (syntax-checked).
3. ✅ `npm run smoke` — SMOKE TEST PASSED incl. T15k (denResidual=0, halfErr=0) and T15l
   (maxDiff=0).
4. ✅ `npm test` — all CPU suites green.
5. ✅ Final e2e rerun after the debug-block removal (the only edit to the test file since
   the passing run was observational).
   ⚠️ Manual 64× UI sanity remains human-only (crisp pixels, ROI/anchor tracking at 64×,
   zoom back out, diagnostics info line) — e2e covers this at ~6× only.
6. ✅ Committed.

## Verification status of everything BEFORE the zoom/overlay change (all green)

- `npm test` — CPU suites green.
- `npm run smoke` — incl. **T15k** (per-frame planes re-sum to totals exactly:
  denResidual=0; Σnum/Σden reproduces the output within finalize rounding 0.5; identical
  frames split weights 50/50, halfErr=0) and **T15l** (fit overview vs zoomed recompute
  renders byte-identical, maxDiff=0 — proves the recompute chain: Ω rebuild + retained
  flows + rebuilt robustness + windowed sr_merge is EXACT).
- `npm run e2e` — incl. SR tabs appearing for the sr algorithm, per-frame views rendering,
  and the zoomed full-resolution recompute check (this caught the missing
  payload.kernelParams).
- Real-data runs (user's burst, Chrome+WebGPU): `node test/tools/sr_raf_bench.mjs --dir
  '~/Downloads/Fuji RAWs/ISO500 round 2' --first 3972 --count 12 --crop 1536x1024 --zoom
  2 --nr 0 --diag --out /tmp/sr-diag-3972` (÷4 planes, 25 PNGs) and the stripe-region
  variant `--crop 504x504 --cropxy 1932,756` (÷1 full-res planes; user's rotated crop
  left 1515/top 7463 maps to raw ≈ x 2038–2301, y 758–1162). PNGs in /tmp/sr-diag-3972 and
  /tmp/sr-diag-stripes. The bench's flow-canary check FAILS on this burst — its global
  green-plane SAD locks onto the periodic texture (claims impossible 288 px inter-frame
  jumps, alternating 0/288 per frame); the LK flows themselves are smooth/plausible. Not
  caused by this work (diag collection happens after each frame's merge; merge kernels
  untouched apart from the no-op window params).

## What the diagnostics already showed on the user's burst

Reference contribution crisp (macro insect shot); several comparison frames (3973, 3977,
3980 sampled) show tile-shaped moiré/concentric-ring interference in Contribution (LK flow
oscillating per tile) plus black robustness-rejected holes; Σ Weights shows tile-grid
discontinuities, dark robustness-collapse patches (matching offset blocks in the merge),
and a per-channel weight-imbalance dot texture (green cast from X-Trans's 2× green-site
density at NR 0's nearest-sample kernels) — i.e. per-tile affine disagreement →
spatially oscillating per-channel weight sums → RGB stripes/dots after per-channel
normalization.

## Key invariants / gotchas for whoever picks this up

- `srDiagnostics` shape: `{ w, h, D, outW, outH, zoom, frames: [{num, den}] (vec4 f32,
  slot order = merge order, slot 0 = reference), totalDen, white: {contribution, weights,
  sumWeights}, flows: [{texels, w, h}] }`. Planes are ÷D box averages.
- mergeContext.frameIndices = MERGE order (reference first). slot = indexOf(captureIdx);
  slot 0 = reference; −1 = excluded from the merge.
- The recompute requires: non-crop merge, srDiagnostics.flows present, payload
  kernelParams present, per-frame flow grid dims == session tile grid (checked per band).
  Region-updated (patched) results keep their object identity → the cached recompute
  state stays valid (patch only touches pixels; flows/accumulators are the original
  merge's).
- Uniform packing: sr_merge's MgParams = 16 i32 + cfa[36] + radius + x0 + x1 (220 B,
  tight 4-byte packing — verified pattern from the X-Trans LKR work).
- WGSL kernels added/changed: `sr_diag` (new), `sr_merge` (x0/x1 window + band indexing
  `oi = (oy−strip_y0)·(x1−x0) + (ox−x0)`; `ox = gid.x + x0`). Main merge passes x0=0,
  x1=outW → bit-identical (T15b determinism + T15f reuse-identity + Bayer-identity all
  re-verified green after the change).
- Inspector overlay contract: viewport-glued `position: fixed`, backing = viewport × dpr,
  `drawOverlay` viewport-local, `overlayPos` content-space, stale-scroll self-clamps
  (fixed elements don't create scrollable overflow).
- Bench tool: `--diag` dumps per-frame diagnostic PNGs; `--cropxy=x,y` sets the crop
  origin (default centers); boolean-flag parsing fixed (a flag followed by another
  `--token` no longer swallows it).
