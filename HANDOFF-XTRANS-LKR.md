# HANDOFF: X-Trans support in LK-Reloaded (LK superres)

## State: feature COMPLETE and committed; one bench-tool crash remains

Committed on `main` as `6079ccf` "X-Trans: LK-Reloaded generalizes to the 6x6 CFA".
All test suites green: `npm test` (304 headless checks incl. new X-Trans cases),
`npm run smoke` (T1–T18 incl. the new T18 X-Trans LKR section, SMOKE TEST PASSED),
`npm run test:lkr` (Bayer regression, bit-identical behavior).

## What was done (see commit message for full detail)

1. **kernels.js**: `LkSolverParams` gains `mosaic` + `cfa36: array<i32,36>`;
   `lkChanOf(P, i, j)` switches Bayer/X-Trans (5 kernels); `LkLoadParams` gains
   `mosaic` + 36-entry black/ws tables; `lk_load` indexes `(y%m)*m+(x%m)`.
   **CRITICAL**: WGSL uniform arrays are packed TIGHTLY (4-byte stride) in
   Chrome — NOT std140 16-byte stride. Packers in merge_lkreloaded.js use
   `packPadded()` (16-byte total rounding). Verified by test/tools/probe_lkr_cfa.mjs.
2. **merge_lkreloaded.js**: per-channel-mean black pedestal (`loadBlack`) in the
   tile load (host+GPU) — the linear-RGB output inverts exactly this convention;
   noise fit/binnedGrey mosaic-aware; alignment at pyramid base 6; seed helpers
   use `gridNodes()` (warp_xtrans node centers on a normalized span, pitch ≈
   halfTile/2 — seeding at the Bayer pitch gave garbage affine seeds);
   start-image demosaic = green-based normalized convolution with the tile's
   ABSOLUTE mosaic phase `(gx, gy)`; FinishLook's notch section (cleanInit +
   chroma/luma notches) gated to Bayer — on X-Trans it removed real signal
   (each color's solved plane legitimately carries carrier-frequency structure);
   `LkBatcher` and `lkrIterations` now exported/plumbed.
3. **lkr_host.js**: `colorSites()` generalizes noiseSigma/noiseAB (green site
   planes at stride m); `demosaicBilinear(raw, h, w, cfa, mosaic, x0, y0)` —
   Bayer 3×3 kept bit-identical, m>2 green-based (exact at sites), phase args;
   `binnedGrey` mosaic param.
4. **pipeline.js**: `alignmentGridGeometry` now also returns `paddedW/paddedH`.
5. **main.js**: LKR un-greyed on X-Trans (SR stays Bayer-only); `srBlack3`
   generalized to mosaic².
6. **Tests**: test/lkr.mjs X-Trans cases; smoke T18 (scene-matched vs Bayer
   baseline; per-channel-offset scene pins the cfa36 table; motion-field check
   at consensus tiles — this check caught the real bugs, do not weaken it);
   test/tools/lkr_raf_bench.mjs (real-RAF end-to-end).
7. **README.md**: X-Trans section updated (LK-Reloaded generalization +
   deviations; DCT prior over-smooths noisy X-Trans — known gap, prior=off
   recommended).

## REMAINING WORK (the only blocker for "done")

`node test/tools/lkr_raf_bench.mjs --dir '~/Downloads/Fuji RAWs/ISO500' --first
3940 --count 4 --crop 1536x1024 --zoom 1 --out /tmp/lkr-xtrans`

The merge itself succeeds (decode → align → solve → linear DNG write begins),
then crashes: `RangeError: Offset is outside the bounds of the DataView`
at `DataView.setUint16` inside the DNG write/develop chain
(stack: evaluate:67 ← developBayer raw.js:245 ← writeDNG dng_writer.js:126 ←
buildDng dng_writer.js:392 ← evaluate:92). This is the **embedded-thumbnail /
temp-DNG recursion in src/dng_writer.js** for a LINEAR RGB 1536×1024 real-noise
image — `developThumbnail()` builds a temp DNG (poolRgb, 256×170) and
`developBayer()` (raw.js:245) re-encodes via `writeDNG` — a `setUint16` offset
overruns `fileLength` (dng_writer.js:387-390). Likely a size/offset accounting
bug in the temp thumbnail DNG path at these dims (linear + 3-component + odd
height 170). This looks PRE-EXISTING (the LJPEG linear path was only exercised
on small synthetic images in test/roundtrip.mjs; SR at real sizes would hit it
too) — NOT X-Trans-specific. Fix = correct the offset/length accounting (or
guard developThumbnail's temp-DNG dims), then re-run the bench; it should PASS
(checks: mosaic==6 decoded, finite output, |motion| < 2px, DNG written,
preview PNG saved to /tmp/lkr-xtrans).

Also noted (cosmetic): the bench server logs harmless flashraw worker-source
404 fallback warnings (same as lkr_nef_bench).

After the bench passes: update README if needed, then create the PR
(base: current main; the working branch IS main here — check
`git status`; commit 6079ccf is the feature commit). Suggested PR title:
"LK-Reloaded: X-Trans (6x6 CFA) support". Describe: forward-model
generalization, the four real bugs found & fixed (uniform stride, per-channel
black convention, tile-phase start demosaic, fin-notch gating, node-center
geometry), tests, known gap (DCT prior tuning).

## Debug tips that worked

- GPU probes: test/tools/probe_lkr_cfa.mjs (kernel-level, kept);
  probe_lkr_diag.mjs was deleted (spaghetti) — recreate from git history
  (commit 6079ccf has no probe_lkr_diag; an earlier working variant exists in
  the stash/history only if needed — easier to rewrite).
- The T18 motion-field check (median affine tx at consensus tiles ≈ −12 for a
  (12,12) shift) is the canary: a garbage seed affine ⇒ check `gridNodes`
  geometry (paddedW/H must be SENSOR dims — merge_lkreloaded.js passes
  `paddedW: W + 2*padX` explicitly after alignmentGridGeometry).
