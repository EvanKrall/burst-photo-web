# Refactoring the four merges into composable stages

**Status:** proposal only — no code was changed for this report.
**Scope:** `src/pipeline.js` (spatial), `src/merge_frequency.js` (frequency),
`src/merge_superres.js` (Wronski SR), `src/merge_lkreloaded.js` + `src/lkr_host.js`
(LK-Reloaded), plus the parts of `src/inspect.js` / `src/main.js` that re-implement
or dispatch them. Line references are to the tree at the time of writing.

---

## 1. Executive summary

Your three-step decomposition is the right instinct, and the codebase is closer to it
than it looks: all four algorithms already share **one** coarse alignment engine
(the HDR+ pyramid block matcher in `pipeline.js`), one plane/buffer infrastructure,
and one inspection-grid reuse mechanism. But the steps do not currently exist as
swappable units, and three facts keep them from being swappable *as stated*:

1. **"Align → displacement field" and "apply the field" are different operations with
   different representations.** The pyramid matcher produces an integer grid;
   the spatial/frequency merges *materialize* warped frames from it, Wronski SR
   never warps at all (it gathers raw samples per output pixel), and LK-Reloaded
   consumes the grid only as a *seed* for a per-tile affine + local field that its
   solver then refines against its own running estimate. A composable design needs
   **two** interfaces here — `MotionField` producers and `WarpOperator`s — plus
   converters between motion representations, because not every field can drive
   every warp (see §5; the CFA-phase constraint is the sharpest one).

2. **"Trustworthy" is not one weight map.** Spatial produces a per-mosaic-cell
   weight; frequency produces a per-tile *mismatch statistic* that its merge kernel
   consumes in three different roles (Wiener denominator scale, sharpness-boost
   gate, deconvolution gate); SR produces a monochrome guide-resolution weight
   folded into a per-channel Σw·v/Σw accumulation; LK-Reloaded produces
   *iterative, residual-dependent* per-sample weights that are recomputed inside
   its solver loop and exist only transiently. So trust needs an interface that
   returns a typed `TrustField` (grid, resolution, semantics) — and for two of the
   four algorithms, trust is inseparable from the merge loop without changing
   the algorithm.

3. **The merge operators differ in kind, not just in weights.** Spatial and
   frequency are *pairwise sequential* blends against the reference
   (`out += w·comp + (1−w)·ref`, normalized by frame count). SR is a *global*
   normalized weighted sum with an anisotropic reference-derived kernel Ω.
   LK-Reloaded is an *iterative reconstruction* (half-quadratic splitting on the
   RAW forward model `U = D·B·W`) whose "merge" is a fixed-point iteration, not a
   combination rule. These can share an interface
   (`merge(frames, fields, trusts) → output plane`), but presets must reproduce
   each one's accumulation math exactly or the current bit-identical guarantees
   (inspection-grid reuse, determinism) are lost.

**Recommendation:** refactor in stages around explicit stage contracts
(§4), keep the four algorithms as *presets* of a composable plan, extract the
already-duplicated trust/alignment chains out of `inspect.js` first (the safest,
highest-value step), and add hybrid combinations incrementally behind a
compatibility matrix (§5). Do **not** rewrite the LKR solver loop or the
frequency merge kernel as "pipeline stages" — expose them as opaque merge
operators with well-defined seed/trust injection ports (§6.4).

Estimated outcome: ~15–20% of the merge code moves or is de-duplicated in
phases 1–3 with zero numeric change; genuinely new hybrid capability
(weighted-average merge, float-field warp, trust resampling) is phases 4–5.

---

## 2. What the four algorithms actually do today

### 2.1 Shared substrate (already factored)

| Piece | Where | Notes |
|---|---|---|
| Frame prep (raw u16 → padded f32 mosaic plane) | `pipeline.js:prepareFrame` | Black level **not** subtracted here; CFA-agnostic |
| Pyramid construction | `pipeline.js:buildPyramid`, `avgPool`, `blurPlane` | Base = frame ÷ mosaic width |
| Pyramid block matching | `pipeline.js:alignTextureEx` (`alignTextureEx`, line 316) | Coarse-to-fine, ±2 candidates/level, L2 coarse / L1 finest, `correct_upsampling_error` boundary fix; returns integer `vec2<i32>` grid in level-0 px **and** a warped frame |
| Grid geometry | `pipeline.js:deriveAlignmentSetup`, `alignmentGridGeometry` | Tile pitch, node centers differ Bayer vs X-Trans (see §7) |
| Warp (materialized) | `pipeline.js:warpPlane` → `warp_bayer` / `warp_xtrans` | Integer-node bilinear blend (Bayer) / diamond weights (X-Trans) |
| Inspection reuse | `main.js` → `options.prealigned` | `{texels: Int32Array, w, h}` per frame, threaded through all four merges |
| Reductions / misc | `pipeline.js:sumToScalar`, `crop`, `cropRectFn`; `gpu.js` | `Plane {buf, w, h}` is the universal currency (byte size is *implicit*: callers multiply by 4/8/16 by convention — a latent hazard, §7) |

So alignment *estimation* is already one shared function; what is not shared is
everything downstream of the grid, because each merge consumes the grid in a
different representation and at a different point in its loop.

### 2.2 Spatial (`alignMergeSpatial`, `pipeline.js:75`)

1. **Align:** pyramid search per comparison frame (or reuse inspection grid) →
   integer grid → `warpWithGrid` materializes the aligned mosaic plane.
2. **Trust:** both frames blurred (16-tap separable binomial at mosaic stride,
   `blurPlane(…, 16, mosaic)`); `color_difference` sums |Δ| per CFA cell;
   `compute_merge_weight` → `w = clamp(1 − Δ/(noiseSd/robustness))` at cell
   resolution, bilinearly upsampled. `noiseSd` is a *scalar* measured on the
   reference (ref vs ref-blurred mean difference). The Noise-reduction slider
   maps to `robustness = 0.12·1.3^(0.5·(36−NR)) − 0.453`.
3. **Merge:** pairwise — `merged_f = w·aligned_f + (1−w)·ref`, accumulated
   `+= merged_f/N`, reference added last with coefficient `1/N`. Note this
   counts the reference once per comparison frame (partially weighted), which
   is **not** the same math as a global `Σwᵢxᵢ/Σwᵢ`.
4. **Output:** mosaic f32 → `convert_to_u16` with per-position black levels →
   Bayer/X-Trans DNG.

Trust requires the *warped* frame (it compares blurred aligned vs blurred ref),
so trust and warp are already ordered warp→trust here.

### 2.3 Frequency (`alignMergeFrequencyDomain`, `merge_frequency.js:249`)

1. **Align:** same pyramid grid, computed **once** per frame on the shared
   alignment padding (a deliberate deviation from Swift's 4× alignment), then
   the warped padded plane is *re-placed* (`place_f32`) into four displaced
   merge canvases (8 px shifts, `ITERATION_SHIFTS`) and packed 2×2 → RGBA vec4
   planes. On X-Trans each packed channel carries a fixed color mix — tolerated
   because all geometry is translation-only by even multiples.
2. **Trust:** per 8×8-RGBA-tile (16 sensor px): `calculate_rms_rgba` (reference
   shot-noise proxy) → `calculate_abs_diff_rgba` (ref vs warped comp) →
   `calculate_mismatch_rgba` (raised-cosine-windowed |Δ| over 2× support ÷
   √(noise+1)) → interior-mean normalization to 0.12, clamped. The NR slider
   maps to `{robustnessNorm, readNoise, maxMotionNorm}` (`frequencyMergeParams`).
3. **Merge:** sequential pairwise *in the frequency domain*. Per canvas
   iteration: FFT both planes, then `merge_frequency_domain` per tile searches
   49 sub-pixel shifts (±0.5 RGBA px) via the Fourier shift theorem, picks the
   best, and applies a Wiener weight
   `|Ref−Comp|² / (|Ref−Comp|² + magnitudeNorm·motionNorm·noiseNorm)`
   (trimmed channel mean). Crucially, the mismatch map is consumed **three
   ways** inside/behind that kernel: `motionNorm` (ramp 1…maxMotionNorm),
   gating of the sharpness magnitude boost, and — accumulated over frames —
   gating of `deconvolute_frequency_domain`. Backward FFT divides by
   `nImages·tile²`; the four displaced iterations are summed (their raised-
   cosine windows are complementary), cropped, unpacked to mosaic.
4. **Output:** same `convert_to_u16` mosaic path as spatial.

So frequency has a *hidden fifth stage*: per-tile phase-shift refinement fused
into the merge kernel, whose result is never exported as a field.

### 2.4 Wronski SR (`alignMergeSuperres`, `merge_superres.js:359`)

1. **Align:** pyramid integer grid (fresh or `prealigned`, converted i32→f32),
   then **3 Lucas–Kanade iterations per tile** (`sr_lk`, reference gradients +
   per-tile Hessian precomputed once) on guideBlock-pooled planes → float flow
   grid. This is the paper's §3.2 recipe, reusing the shared matcher as the
   coarse stage.
2. **Trust:** reference-only guide state built once — guide image (per-color
   block means), 3×3 local means/variances (`sr_stats`), and a noise fit
   `σ² = α·μ+β` by least squares over moments of the guide's high-frequency
   residual (`sr_noise_moments`); SNR from the fit selects kernel-law widths.
   Per comparison frame: flow-span motion prior `s ∈ {12, 2}` (`sr_motion_s`,
   eq. 7–8), then monochrome robustness `R̂ = clamp(s·exp(−d̃²/σ²) − t)` where
   `d²` is the channel-summed squared distance between reference local means
   and comparison means sampled at +flow, Wiener-shrunk by measured vs modeled
   variance (`sr_robust`, eq. 5–6), then 5×5 min erosion (`sr_erode`, eq. 9).
   One scalar weight per guide texel, broadcast to all channels.
3. **Merge:** *no warped plane is ever materialized.* `sr_merge` gathers, per
   output pixel (zoom 1×/2×/3×, strip-tiled), the 3×3 nearest raw samples of
   each frame around `scenePoint + flow(scenePoint)`, routes each sample to
   its CFA channel, weights by `exp(−½dᵀΩ⁻¹d)·R̂·areaJacobian`, and accumulates
   global per-channel `num += w·v`, `den += w`. Ω (anisotropic Gaussian
   covariance from the reference's structure tensor, on a variance-stabilized
   GAT guide with empirically calibrated gains) is reference state, computed
   once — it belongs to the merge stage, not trust.
4. **Output:** `num/den` per channel → interleaved linear RGB u16 → linear DNG.

### 2.5 LK-Reloaded (`alignMergeLkr`, `merge_lkreloaded.js:1102`)

1. **Coarse align:** shared pyramid grid → read back to CPU → 3×3 median →
   sub-pixel Gauss–Newton refinement on level-0 planes (`lk_grid_refine`,
   Huber loss; `refineGrid` closure). Then two *conversions* (CPU):
   `gridAffineSeed` (RANSAC + LS comp→ref affine per frame) and
   `localFieldSeed` (per-16px-block residual field, clamped to ±
   `localSeedMax`). Sign convention inverts: solver motion `total = −d`.
2. **Trust/noise (host):** `lkr_host.noiseSigma` (MAD Laplacian) and
   `noiseAB` (binned Poisson–Gaussian NNLS `σ²=ay+b`) on the normalized
   reference; a "look" level (day↔night) blends robustness/prior endpoints;
   per-frame exposure gains from binned greys.
3. **Iterative core (`solveTile`, per 512 px tile):** HQS loop (8 outer ×
   3 image steps) alternating:
   - *image steps* — residual `r = Uₖz − yₖ` through the RAW forward model
     `U = D·B·W` (per-frame affine + local field, s×s box integration,
     per-sample CFA sampling from its own-color HR plane), exact adjoint via
     fixed-point int32 atomics, gradient step;
   - *trust, recomputed each outer iteration from the current residual* —
     `lk_weight_e` (normalized e = r²/(ay+b+(τ∇)²+range²)) → `lk_weight`
     (3×3-mean Cauchy/steep `w = 1/(1+(e/k²)ᵖ)`) → 3 px min-filter spread
     `min(w_raw, w_temporal)`; plus a *temporal test* against the
     reference-only start image (`lk_tdet/wth/wtemp`, 5×5 mean+energy);
   - *motion step* — Gauss–Newton refinement of the tile affine (`lk_jac/solve`)
     and the 16 px local field (`lk_jacblk/solveblk`, Jacobi-smoothed) against
     the **current estimate z**, not against the reference frame;
   - *optional prior* — sliding-DCT shrinkage (off by default), with
     noise-equalization map from the weighted coverage ratio.
   Start image: coherent MHC demosaic of the reference tile (Bayer) or
   normalized-convolution demosaic (X-Trans), upsampled.
4. **Output:** feather-blended linear RGB tiles → CPU "FinishLook" (Bayer notch
   on GPU, grain, shadow chroma, highlight desaturation) → linear DNG.

LKR's alignment and trust are *closed-loop*: both read the running estimate.
Any refactor that treats them as a pre-pass changes the algorithm (usually for
the worse — the temporal test exists precisely because the running average is
the wrong thing to test against).

### 2.6 The inspector is a fifth, duplicated implementation

`inspect.js` does not call the merges' trust stages; it **re-implements** them:
`_maskSpatial` (lines 810–829, including a copy of the robustness-revision
formula), `_maskFrequency` (863–893, iteration 0 only), `_maskSuperres` +
`_superresRefState` (907–1068, a second copy of the guide/noise/LK/robustness
chain), and `buildSrReferenceDiagnostics` in `merge_superres.js` (line 260) is a
third copy of SR's reference prelude, kept bit-exact by hand. LKR has no
pre-merge mask at all — its tab shows *post-solve* diagnostics
(`lkrDiagnostics`) because the weights don't exist before a merge.

This duplication is the strongest argument that the trust stages want to be
named, owned functions: today "the Robustness view mirrors the merge" is
maintained by copying kernel dispatch sequences.

---

## 3. Where the seams actually are

| Stage (proposed) | Spatial | Frequency | SR | LKR |
|---|---|---|---|---|
| Reference state (noise, stats) | scalar `noiseSd` | per-tile RMS + NR params | guide stats, α/β, Ω, grad/Hessian | a/b/σ, look, start image (per tile) |
| Alignment estimate | int grid | int grid (+ hidden phase shifts) | int grid → LK float grid | int grid → GN float grid → affine+local seed |
| Field application | materialize warp | materialize warp → canvas → FFT | implicit gather | forward model U + adjoint |
| Trust | post-warp blur-diff (cell res) | post-warp mismatch (tile res), multi-role | guide distance at +flow (guide res) + erosion | temporal (vs start) + iterative residual Cauchy + min-spread (LR-sample res) |
| Combination | pairwise vs ref | pairwise vs ref, in freq domain, ×4 canvases | global Σwv/Σw per channel | HQS fixed-point iteration |
| Output domain | mosaic | mosaic | linear RGB ×1–3 | linear RGB ×1–2 |

Two structural conclusions:

- **Reference state is a first-class citizen.** Every algorithm builds
  reference-derived intermediates once and reuses them per frame (and the
  inspector rebuilds them again). In a composable design these become lazily
  built, cached objects on a shared `BurstContext`, with explicit ownership.
- **Stages are ordered differently per algorithm.** Spatial/frequency:
  warp → trust. SR: trust computed *from the field* without warping
  (guide means sampled at +flow). LKR: trust and motion both inside the loop.
  So the orchestrator cannot be a rigid linear pipeline; it is a *plan* whose
  stages declare what they need (field, warped planes, reference state,
  running estimate) and the merge operator pulls them.

---

## 4. Proposed target architecture

### 4.1 Core types

```js
// BurstSetup — everything derivable from (frames, options), computed once.
//   { W, H, mosaic, cfa[mosaic²], blackLevel[], black3, whiteLevel,
//     alignment: deriveAlignmentSetup(...), padX, padY,
//     gridGeometry: alignmentGridGeometry(...), guideBlock,
//     tileSensor, blackMean(frame) }
```

**`MotionField`** — discriminated union, always carrying its geometry
(node pitch/centers, units, sign convention) and provenance:

```js
{ kind:'gridInt',   texels:Int32Array, w, h, unit:'level0px', geometry }   // pyramid matcher output; inspector/manual-refine native
{ kind:'gridFloat', plane,            w, h, unit:'lkPx'|'sensorPx', geometry, seed?: gridInt }
{ kind:'affineLocal', affine:Float32Array /*per frame, comp→ref*/, localForTile(jobs)→Float32Array }
```

Canonical convention: **grid-style** — `warped(x) = comp(x + F(x))`, `F` in
sensor px, float. `gridInt` is a gridFloat with integer level-0 texels
(`seq → sensor × downscale`). LKR's affine form is the odd one out (it maps
comp→ref); converting *to* canonical requires inversion, converting *from*
canonical grid to affine+local already exists (`gridAffineSeed` +
`localFieldSeed`). Keep both directions as tested converters, mirroring the
CPU mirrors in `viz.js`/`lkrMotionAt`.

**`TrustField`** — because semantics differ, the type carries them:

```js
{ plane, w, h,
  space:'sensor'|'mosaicCell'|'guide'|'freqTile'|'lrSample'|'solveBlock',
  mode:'compWeight'|'rgbBroadcast'|'perSample'|'mismatch'|'multi',
  frameIdx }
```

`mismatch` (frequency) is deliberately *not* called a weight: converting it
to `compWeight` is `clamp(1−10(m−0.2))`, but the merge also needs the raw
statistic. Providers that only produce weights for display (inspector) must
not be confused with the merge's internal inputs.

**`OutputPlane`** — `{ kind:'mosaicF32'|'linearRGB', plane(s), w, h, zoom }`.
The merge operator determines the output domain; the DNG encoder
(`convert_to_u16` vs per-channel finalize) follows from it. Crossing domains
(spatial merge on RGB, SR gather onto a mosaic) needs an explicit
demosaic/remosaic adapter and is out of scope for the first hybrids (§5).

### 4.2 Stage providers

```js
// Alignment: estimate only. Warping is a separate choice.
aligners = {
  'pyramid':        (ctx, frame, seed?)        -> gridInt        // alignTextureEx, skipWarp
  'pyramid+srLK':   (ctx, frame, seed?)        -> gridFloat      // + 3× sr_lk on LK planes
  'pyramid+gnRefine':(ctx, frame, seed?)       -> gridFloat      // median + lk_grid_refine (LKR's current seed refine)
  'seed-affineLocal':(ctx, frame, gridFloat)   -> affineLocal    // gridAffineSeed + localFieldSeed (CPU, per-tile on demand)
}
// plus: motionRefiners — stateful, estimate-relative; NOT pre-pass providers:
  'solverGN': (state, z) -> state   // LKR lk_jac/lk_jacblk inside its loop
```

```js
// Warp/application operators:
warps = {
  'materialize-int':   (field:gridInt, plane) -> plane        // warp_bayer/warp_xtrans (existing)
  'materialize-float-packed': (field:gridFloat, packedRGBA) -> packedRGBA  // NEW kernel, §5.2
  'gather':            intrinsic to sr-gather merge           // no materialized plane
  'forwardModel':      intrinsic to lkr-hqs merge             // U and Uᵀ
}
```

```js
// Trust: consumes whatever the chosen warp/merge can supply.
trusts = {
  'spatial':  (ctx, refState, frame, warpedPlane) -> TrustField   // blur→color_difference→compute_merge_weight
  'freqMismatch': (ctx, refState, frame, warpedPlane, canvas) -> TrustField // RMS/absdiff/mismatch/normalize
  'srRhat':   (ctx, refState, frame, field) -> TrustField         // motion prior + robust + erode (post-filters composable)
  'lkrIterative': intrinsic to solver; externally: 'lkrSnapshot' from a completed solve's pooled weights
  'none':     weight 1
}
// Reference states, lazily built & cached on ctx (also used by inspector):
  spatialRefState {refBlurred, noiseSd}          // today: pipeline.js inline + inspect.js _spatialRefState
  freqRefState    {refRGBA per iteration, rms}   // today: merge_frequency inline + inspect.js _frequencyRefState
  srRefState      {guide, means, vars, α/β, grad, hess, omega} // today: merge_superres inline ×2 copies (merge + buildSrReferenceDiagnostics + inspect._superresRefState)
  lkrNoiseModel   {σ, a, b, look}                // today: lkr_host, called once in alignMergeLkr
```

Noise fits stay per-provider (scalar SD vs guide α/β vs raw a/b vs tile RMS
are different estimators in different units); what unifies is the *interface*
and the caching, not the math. The NR slider likewise stays an input to each
provider's own parameter derivation (`robustnessRev`, `frequencyMergeParams`,
`superresNoiseScale`, `lkrPriorScale` — four different curves today).

```js
// Merge operators:
merges = {
  'spatial-pairwise': (ctx, frames, fields, trusts) -> mosaicF32   // existing math, bit-identical
  'freq-wiener':      (ctx, frames, fields, trusts) -> mosaicF32   // existing, incl. internal phase search
  'sr-gather':        (ctx, frames, fields, trusts, {omega from srRefState}) -> linearRGB
  'lkr-hqs':          (ctx, frames, seeds, {trust injection?, motionRefine:true}) -> linearRGB
  'weighted-average': (ctx, frames, fields, trusts) -> mosaicF32   // NEW, §5.2 — the generic combiner
}
```

### 4.3 Orchestrator and presets

```js
export async function mergeBurst(gpu, frames, plan, onProgress) { …validates plan against §5 matrix… }

export const PRESETS = {
  fast: { align:'pyramid',          trust:'spatial',      merge:'spatial-pairwise', output:'mosaic' },
  hq:   { align:'pyramid',          trust:'freqMismatch', merge:'freq-wiener',      output:'mosaic' },
  sr:   { align:'pyramid+srLK',     trust:'srRhat',       merge:'sr-gather',        output:'linearRGB' },
  lkr:  { align:'pyramid+gnRefine', trust:'lkrIterative', merge:'lkr-hqs',          output:'linearRGB', seed:'affineLocal' },
};
```

Each current entry point (`alignMergeSpatial`, …) becomes a thin preset
wrapper for one migration phase, then is deleted once tests import presets.
`main.js` replaces the algorithm `switch` (line 572) with
`mergeBurst(gpu, frames, planFromUI, …)`; `mergeContext` records the whole
plan descriptor instead of a single `algorithm` enum, which also fixes the
region-update path (it re-runs "the same merge" — now literally a plan).

UI consequence: the single *Merge algorithm* select becomes a **preset**
select on top, with optional advanced *Alignment / Trust / Merge* selects
underneath (presets set them). Inspector tabs become capability-driven:
grid views iff the plan's aligner produces a `gridInt` seed; solver views iff
merge is `lkr-hqs`; Contribution/Weights iff merge accumulates `num/den`.
Manual refinement edits `gridInt` texels — so it stays meaningful exactly for
plans whose aligner starts from the pyramid grid (all of today's), and the
orchestrator must accept a refined-grid seed and skip the search, as
`prealigned` does today.

### 4.4 File layout (target)

```
src/burst/
  setup.js        BurstSetup, deriveAlignmentSetup, alignmentGridGeometry,
                  deriveFrequencySetup, srGuideBlock   (moved, re-exported from old homes during migration)
  planes.js       Plane(+typed metadata §7), prepareFrame, crop/cropRect, placeF32,
                  blurPlane, avgPool, upsample*         (from pipeline.js / merge_frequency.js)
  align.js        buildPyramid, alignTextureEx, srLK chain (sr_grad/hessian/lk),
                  lk_grid_refine+median, gridAffineSeed, localFieldSeed,
                  gridNodes                             (extracted from pipeline/merge_superres/merge_lkreloaded)
  warp.js         warpPlane dispatch, materialize-int, (later) materialize-float-packed,
                  CPU field samplers for viz/diag
  noise.js        spatialNoiseSd, guideAlphaBeta (sr_noise_moments chain), tileRms,
                  lkrNoiseAB/lkrNoiseSigma re-exports from lkr_host
  trust.js        spatial / freqMismatch / srRhat providers + reference-state builders;
                  resampling adapters (toSensor/toGuide/toFreqTile/toLRSample)
  mergeSpatial.js pairwise spatial (preset fast)
  mergeWeightedAverage.js   NEW generic combiner
  mergeFrequency.js         preset hq (slimmed to orchestrating its wrappers)
  mergeSr.js                preset sr (gather; omega from srRefState)
  mergeLkr.js               preset lkr (solveTile etc. moved largely verbatim)
  orchestrator.js           mergeBurst + PRESETS + compatibility validation
src/inspect.js    keeps session/rendering; maskFor() calls trust.js (deletes ~330 duplicated lines)
src/main.js       planFromUI, capability-based tabs, mergeContext = plan
src/kernels.js    unchanged initially; optional later split of the WGSL string by stage (§6.4)
```

---

## 5. Compatibility: what can actually be combined

### 5.1 Alignment × merge matrix

`✓` works today (possibly via existing conversion), `~` works with the named
adapter/new kernel, `✗` only as a two-pass hybrid or not meaningfully.

| Field ↓ \ Merge → | spatial-pairwise | freq-wiener | sr-gather | lkr-hqs |
|---|---|---|---|---|
| `gridInt` (pyramid) | ✓ today | ✓ today (+ internal phase search) | ✓ today (via srLK) | ✓ today (seed + solver GN) |
| `gridFloat` (srLK / gnRefine) | ~ float warp problem¹ | ~ float warp problem¹ | ✓ today | ✓ seed converters accept float grids |
| `affineLocal` seed | ~ needs inverse warp² | ~ needs inverse warp² | ~ needs sampler² | ✓ today |
| solver-refined `affineLocal` | ✗ two-pass³ | ✗ two-pass³ | ✗ two-pass³ | ✓ today |
| freq phase shifts | ✗ (never exported) | ✓ internal | ✗ | ✗ |

¹ **The CFA-phase constraint.** `warp_bayer/warp_xtrans` blend *integer* node
shifts — multiples of the mosaic width — so blending only ever mixes
same-phase samples and the mosaic stays a mosaic. Bilinearly sampling a
*mosaic* plane at fractional sensor positions mixes different colors into
every sample: the result is no longer a valid mosaic, and downstream
mosaic-domain merges (spatial weights, freq packing) silently degrade.
Float fields therefore cannot drive materialized mosaic warps directly.
Options, in order of preference: (a) warp **packed-channel planes**
(2×2-grouped RGBA; fractional sensor shift = fractional packed shift,
interpolating only within each phase plane — legitimate, and exactly the
representation the freq merge already uses internally); (b) a gather-style
spatial merge (sample-level, CFA-routed — a new `sr-gather` variant with
isotropic kernels and mosaic output); (c) round the field to the integer
grid (loses the sub-pixel benefit that justified the float field).

² **Affine+local materialization.** LKR's field maps comp→ref (forward);
materializing `warped(x)=comp(x+F(x))` needs its inverse. The affine part
inverts trivially per tile; the piecewise-constant 16 px local part does
not (forward splatting à la the LKR adjoint would be needed, with hole
handling). For `sr-gather` the inverse problem is softer: the gather
already evaluates the field at output points, so replacing its bilinear
grid lookup with "affine + nearest local block" is a moderate kernel change
(no inversion — evaluate the same comp→ref map… note the gather needs
ref→comp; the composition still needs care with signs). LKR's own
`lkrMotionAt` CPU mirror shows the intended sampling semantics.

³ **Solver fields are post-hoc.** `lkrDiagnostics` already retains final
affines + local fields (and pooled weights). A two-pass hybrid — run the
solver, extract the field, re-merge with another operator — is therefore
*mechanically* possible today, at 2× cost, with tile-boundary artifacts to
stitch (512 px tiles, Voronoi assignment in `lkrMotionAt`). Only worth it
for diagnostics/experiments.

### 5.2 Trust × merge matrix

| Trust ↓ \ Merge → | spatial-pairwise | freq-wiener | sr-gather | lkr-hqs |
|---|---|---|---|---|
| spatial (cell weight) | ✓ | ~ substitute as mismatch¹ | ~ resample to guide² | ~ as initial temporal weight³ |
| freq mismatch | ~ derive weight, upsample | ✓ | ~ resample to guide | ~ as initial temporal weight³ |
| sr R̂ (guide, monochrome) | ~ upsample to sensor | ~ convert to mismatch¹ | ✓ | ~ as initial temporal weight³ |
| lkr iterative | ✗ static snapshot only (pooled block weights from a finished solve) | ✗ | ~ snapshot resampled | ✓ intrinsic |

¹ Freq's mismatch is **multi-role** (motionNorm scale, boost gate, deconv
gate). Feeding an external weight in means kernel surgery in
`merge_frequency_domain`/`deconvolute_frequency_domain` to accept a
substitute plane, plus a semantics conversion (weight→mismatch via the
inverse ramp is defined but fragile). Conversely, freq's *internal* ±0.5 px
phase refinement is not a trust output at all.

² SR's gather wants a guide-resolution scalar; any sensor/cell weight map
downsamples to that trivially (`area_pool` exists). The cost is computing
the other algorithm's trust chain (e.g. spatial's post-warp blurred planes)
purely to feed the gather — wasted warps, but correct.

³ LKR has a natural injection port: `wtr` (temporal weights) starts at 1 and
is min-combined with residual weights. An external static trust map,
resampled to LR-sample resolution, can seed `wtr` — one new parameter on
`solveTile`, no loop restructure. Freezing it (skipping the temporal test)
is a flag.

### 5.3 Kernel/adapter inventory for the hybrids

Tier 1 — *adapters only, no new WGSL* (all resampling between existing
grids; expected small effort, low risk):
- SR R̂ → spatial-pairwise (upsample guide→sensor, use as comp weight).
- Freq mismatch → spatial-pairwise (weight derivation + upsample) and → sr-gather.
- Spatial trust → sr-gather (downsample to guide).
- SR-LK float grid → LKR seed (converters already accept float texels).

Tier 2 — *one new kernel each* (the composability unlockers):
- **`weighted-average` merge** (materialized): `num += w·warped`, `den += w`,
  finalize `num/den` — a few lines mirroring `accumulate`/`sr_finalize`.
  This is the generic combiner that makes *any* Tier-1 trust × materialized
  warp combination meaningful, and differs from spatial-pairwise exactly in
  the normalization math. Highest leverage-per-line in this report.
- **`materialize-float-packed` warp**: float-grid bilinear warp on packed
  RGBA planes (per-phase interpolation). Unlocks float fields (srLK, GN
  refine, later solver fields sampled onto a grid) × spatial/frequency merges.
  For X-Trans the packed channels are color-mixed (same caveat the freq
  merge already accepts; document it).
- **SR-gather with affineLocal sampler** (kernel variant of `sr_merge`
  replacing grid lookup): unlocks LKR-seeded fields × SR gather without the
  solver loop.

Tier 3 — *restructuring, only if a concrete hybrid justifies it*:
- Freq merge accepting external field (compose phase ramp with grid flow
  inside the kernel) or external mismatch plane.
- LKR accepting external static trust / frozen motion (small; see ³ above —
  arguably Tier 2).
- Solver-field extraction as a reusable `gridFloat` (sample `lkrMotionAt`
  onto the alignment grid) for two-pass hybrids and for the inspector's
  Warped view pre-merge.

Explicitly **not** recommended: SR gather → mosaic output or LKR HQS →
mosaic (remosaicing throws away the reconstruction), and materialized
float warp on the raw mosaic plane (§5.1¹) under any circumstances.

---

## 6. Migration plan (incremental, gated)

Every phase must keep `npm test`, `npm run smoke` (T1–T19, including the
bit-identical reuse checks T8/T14/T15f/T17–T19 and determinism checks), and
`npm run e2e` green. Phases 1–4 are pure moves: **zero numeric change** is
the acceptance criterion (reuse-identity checks are already bit-exact).

**Phase 0 — Pin behavior.** The smoke suite already pins the four presets
(identical-frame exactness, shift tracking, determinism, reuse identity,
X-Trans variants). Add small golden-output hashes for synthetic bursts only
if a phase shows drift the existing checks miss; prefer the existing
threshold checks (GPU float accumulation order makes hashes brittle across
drivers for `sr_merge`/`accumulate`, though current checks assert exactness
for reuse/determinism paths).

**Phase 1 — Setup & planes extraction.** Move `deriveAlignmentSetup`,
`alignmentGridGeometry`, `deriveFrequencySetup`, `srGuideBlock`, and the
plane wrappers into `burst/setup.js`/`planes.js`; old modules re-export.
Introduce `BurstSetup` construction in `main.js`/`inspect.js` and thread it
through. No behavior change. *Also:* give `Plane` an explicit `bytes`/
format tag (§7) — mechanical, assert-equal byte counts.

**Phase 2 — Alignment providers.** Extract `alignTextureEx` (already shared)
plus the two refinement chains that are currently duplicated:
`srLK` chain (from `merge_superres.js` + `inspect.js._maskSuperres` +
`buildSrReferenceDiagnostics`) and `lk_grid_refine` chain (from
`merge_lkreloaded.js:refineGrid` + `gridNodes`/`gridAffineSeed`/
`localFieldSeed`). Inspector masks switch to these. Gate: T15f/T15l
(SR recompute must stay bit-exact), T18 seed checks.

**Phase 3 — Trust providers + reference states.** Extract the three trust
chains with their reference-state builders (§4.2); `inspect.js` mask cache
becomes "build reference state once, call provider per frame" — deleting
`_spatialRefState/_frequencyRefState/_superresRefState` and the ~330 lines
of duplicated dispatch sequences. LKR trust stays internal (documented as
`lkrIterative`), with its noise fit extracted to `noise.js` (already
host-side in `lkr_host.js`). Gate: T6b mask checks (identical-frame weights
≈1, subject rejection) for all three grid algorithms.

**Phase 4 — Orchestrator + presets.** `mergeBurst` + `PRESETS`; the four
merge files slim to their operators; `main.js` dispatches on plan;
`mergeContext` stores the plan; inspector tabs key off plan capabilities.
Old entry points deleted once tests import presets. Gate: full smoke + e2e.

**Phase 5 — Tier-1/2 hybrids.** `weighted-average` merge, trust resampling
adapters, `materialize-float-packed`, plan validation with the §5 matrix,
UI advanced selects. Each hybrid gets smoke-style tests (§8).

**Phase 6 (optional) — Tier-3 injections.** LKR `wtr` seeding; freq
external-input ports; solver-field sampling. Only behind a demonstrated use.

### 6.4 What stays monolithic, deliberately

- `solveTile` (LKR): the HQS loop interleaves residual, trust, motion and
  prior steps by design. It becomes the `lkr-hqs` operator behind
  `merge({seeds, trustSeed?, refineMotion, prior})`. Splitting its loop
  into provider calls would re-implement its synchronization/batch
  structure (`LkBatcher`) for no reuse win.
- `merge_frequency_domain` + FFT pair: the±0.5 px phase search and Wiener
  combine are one kernel; the displaced-canvas iteration is its driver.
  Keep as the `freq-wiener` operator; its ports are (frames, int-grid +
  trust=input mismatch computed by the *same driver* — the trust provider
  for freq is thus partially inside the operator; document this exception
  rather than forcing the shape).
- `kernels.js` (4455 lines, one WGSL string): splitting per stage is a
  nice-to-have (shared prelude + per-stage strings concatenated) but calls
  like `sr_grid_lookup` are copy-pasted variants, not shared text; a split
  that deduplicates them risks silent numeric drift. Defer; revisit if
  kernel count grows.

---

## 7. Hazards the refactor must respect

- **Grid geometry is subtle and already bug-prone.** Bayer node centers are
  at `(g+1)·halfTile − 0.5` with pitch `halfTile`; X-Trans centers sit on a
  normalized span with pitch ≈ `halfTile/2` (`gridNodes`,
  `merge_lkreloaded.js:249`). Past bugs: a half-pitch offset doubled
  rotation/scale seeds; a sign flip started the solve at 2× motion.
  `MotionField` must carry geometry + converters must be unit-tested
  (`test/lkr.mjs` seed cases are the template).
- **Sign/unit conventions.** Grid: `comp(x+d)=ref(x)`, texels in level-0 px.
  SR flow: same sign, LK-plane px. LKR affine: comp→ref, `total = −d`.
  Canonical sensor-px float (§4.1) + tested converters; never pass raw
  texels across a stage boundary without a `.unit` conversion.
- **Pairwise vs global normalization** (§2.2/2.3 vs 2.4) changes results
  even with identical weights. Presets must preserve each operator's math;
  `weighted-average` is a *new* algorithm choice, not a refactor of spatial.
- **Buffer ownership.** Today every stage manually `destroy()`s planes in
  careful order (ping-pong flows, retained pyramids, scratch). An
  orchestrator that materializes intermediates for multiple consumers must
  define ownership (provider returns owned planes; orchestrator destroys;
  reference states owned by `ctx`/session, destroyed at session end) or it
  will leak GPU memory on 24 MP bursts — the freq FT plane alone is ~200 MB.
- **`Plane` byte-size ambiguity.** `size` assumes f32; vec4/vec2/i32 planes
  are allocated with magic multipliers at call sites. Add explicit format +
  `bytes` in Phase 1 and assert at allocation sites during the move.
- **Warp edge semantics differ by mosaic.** `warp_bayer` clamps +
  renormalizes; `warp_xtrans` zero-fills out-of-bounds (Metal behavior,
  replicated). A generic float warp must not silently unify these.
- **NR slider semantics** differ per provider (§4.2); a plan must not
  translate NR once globally. Keep per-provider derivation, as today.
- **Inspector coupling.** Manual refinement writes `Int32Array` grid
  texels; region-update re-merges assume re-running the same algorithm with
  refined grids reproduces pixels outside the region bit-identically.
  Plans support this iff their aligner accepts a `gridInt` seed — assert
  in plan validation, and gate the Refine UI on it.
- **Determinism.** LKR relies on fixed-point atomics; SR/freq reuse checks
  assert bit-identity. Any reordering of accumulation (e.g. computing trust
  for all frames before merging any) must preserve per-frame dispatch order
  into accumulators.

---

## 8. Testing strategy for the refactored world

Reuse the existing synthetic scenes (they already separate the variables):
identical frames (exactness), (2,1)-shifted comp (tracking vs unaligned
baseline), 0.5 px sub-pixel scene, moved-subject burst (mask rejection),
per-channel-offset scene (CFA table pinning), X-Trans variants.

- **Phases 1–4:** acceptance = existing suites unchanged and green
  (`npm test`, `npm run smoke` T1–T19, `npm run test:lkr`, `npm run e2e`),
  with particular attention to the bit-identity checks (T8, T14, T15f,
  T15k/l, T17–T19 reuse) and mask checks (T6b) — these are exactly the
  properties a pure-move refactor can accidentally break.
- **Each Tier-1/2 hybrid:** identical-frame exactness (within the operator's
  existing tolerance), shift tracking below the unaligned baseline,
  moved-subject mean-weight drop, double-run determinism (delta 0 where the
  operator claims it), Bayer + X-Trans, and an e2e pass through the real UI
  plan selects. Hybrids that consume inspector grids must additionally pass
  reuse-identity.
- **Converters:** CPU unit tests in the style of `test/lkr.mjs` (seed sign,
  node pitch, affine fit recovery on synthetic grids, X-Trans centers).

---

## 9. Bottom line

The codebase already *is* a composable alignment engine with four
hand-wired downstream pipelines. The refactor worth doing is:

1. **Name the stages that are already shared** (setup, planes, pyramid
   aligner, refinement chains, trust chains + reference states) and delete
   the inspector's duplicated copies — zero numeric risk, immediate
   maintainability win.
2. **Wrap the four merges as preset plans** behind one validated
   orchestrator, preserving each accumulation math bit-for-bit.
3. **Add the two generic unlockers** — a global weighted-average merge and
   a packed-channel float warp — plus trust resampling adapters. With
   those, most matrix cells in §5 become configuration, not code:
   e.g. *SR-LK float alignment + freq-mismatch trust + frequency Wiener*
   (via packed warp), or *pyramid alignment + SR R̂ trust + spatial merge*
   (adapter only).
4. **Leave the two closed-loop kernels alone** (LKR HQS loop, freq Wiener
   kernel) behind clean operator ports; treat their internal trust/motion
   refinement as intrinsic, with narrow injection points (`wtr` seeding,
   seed fields) rather than pretending they decompose.

What you get: the current four algorithms as presets (bit-identical), a
validated space of hybrids for experimentation, one implementation of each
trust chain serving both merging and inspection, and a UI that exposes
presets first and stages second.

---

## Implementation status

Implemented incrementally after this report (each step gated on
`npm test`, `npm run smoke`, and — from phase 4 — `npm run e2e`):

- **Phase 1** — `src/burst/setup.js` (alignment/frequency geometry, CFA/black
  helpers, `makeBurstSetup`) and `src/burst/planes.js` (`Plane` with
  format/`bytes`, prepare/blur/pool/crop/reductions). Old modules re-export.
- **Phase 2** — `src/burst/align.js`: pyramid search + materialized warps,
  SR Lucas–Kanade providers (`buildLKGradHess`, `intGridPlaneToFloatFlow`,
  `texelsToFloatFlow`, `refineFlowLK`), LKR grid refinement
  (`refineGridSubpixel`), and grid→affine/local seed converters.
- **Phase 3** — `src/burst/trust.js`: spatial/frequency/SR trust providers
  with cached reference states; `inspect.js` mask chains (and the SR
  diagnostics band) now call the same providers as the merges.
- **Phase 4** — `src/burst/orchestrator.js`: `mergeBurst` + `PRESETS`
  (`fast`/`hq`/`sr1-3`/`lk1-2`) reproducing the four algorithms
  bit-identically; `validatePlan` encodes the §5 matrix; `main.js` merges
  through plans and records `mergeContext.plan`; inspector tab gating is
  capability-derived from `plan.merge`.
- **Phase 5** — Tier-1/2 hybrids: the `weighted-average` operator
  (`src/burst/mergeWeightedAverage.js`; global Σw·x/Σw over materialized
  warps) with `wa_accumulate`/`wa_divide`/`wa_extract_x`/
  `wa_mismatch_weight` kernels, trust resampling for all three foreign
  trusts, and `warp_float_packed` (float srLK fields warped per packed
  phase plane). Combinations such as *srLK alignment + frequency trust +
  weighted-average merge* run from the new **Custom (advanced)** UI option
  (Alignment/Trust/Merge/Zoom selects). Verified by smoke T20 and an e2e
  custom-plan merge; `test/plan.mjs` pins the validation matrix.

- **Rounding adapter (follow-up):** float aligners (`pyramid+srLK`,
  `pyramid+gnRefine`) now also feed `spatial-pairwise`/`freq-wiener`: the
  float field is rounded to the nearest integer level-0 grid
  (`computeRoundedRefinedGrids` in `burst/align.js`; CFA-phase safe, the
  frequency kernel re-finds the residual per tile). Accepted trade-off:
  the discarded residual is ≤ mosaic/2 sensor px — negligible on Bayer,
  coarse (≤3 px) on X-Trans, where the matcher's own quantization already
  behaves this way; use weighted-average/SR/LKR there for true sub-pixel.

**Deferred (report §6.4/phase 6):** foreign-trust injection ports into
`freq-wiener` (multi-role mismatch) and `sr-gather`; LKR `wtr` seeding /
frozen motion; solver-field (`affineLocal`) samplers for gather/materialized
merges; splitting the monolithic `kernels.js` WGSL string. These need a
concrete hybrid requirement to justify their risk; the plan validation
rejects them with reasons until then.
