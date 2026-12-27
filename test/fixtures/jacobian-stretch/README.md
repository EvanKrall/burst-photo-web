# Jacobian-stretch test case (SR 2×)

Two tiny uniform frames + a Load State file encoding an artificial alignment
field with one ~5× stretched tile column, for exercising the SR gather's
Jacobian (area) correction (`clamp(det(I+∇flow), 0.05, 1)`).

## Files

| File | What |
|---|---|
| `jacobian_ref.dng` | 160×160 RGGB, every photosite = 625 (develops to neutral middle grey ~128 at the file's neutral white balance [1,1,1,1] — a realistic WB like [2.1,1,1.9] on raw-uniform photosites would render magenta) |
| `jacobian_comp.dng` | same, but every photosite = 600 (develops to ~123 grey; the 25-count difference from the ref makes the weighting visible in the merged values too) |
| `jacobian-stretch-state.json` | Load State file: settings + artificial field |
| `make_fixture.mjs` | regenerates all of the above (`node test/fixtures/jacobian-stretch/make_fixture.mjs`) |
| `verify_fixture.mjs` | headless end-to-end check of this fixture via the real Load State flow (`node test/fixtures/jacobian-stretch/verify_fixture.mjs`); asserts the restored field/settings, the SR 2× merge, the weights stripe with the correction on, and its disappearance with it off |

## Loading

1. Click **Load state** (intro screen or inspector bottom bar), pick
   `jacobian-stretch-state.json`.
2. When prompted for the RAW files, pick both DNGs (any order — matched by
   filename; picking this folder works).
3. The state restores: reference = `jacobian_ref.dng`, merge = **Super-res
   2×**, tile size 32, search 128, NR 13, paper kernel widths, Jacobian
   correction **on**, inspect-first on. You land in the inspector — the
   Alignment/Warped views show the artificial field on the comparison frame.
4. Click **Merge** (bottom-right). To compare, tick **Disable SR Jacobian
   (area) correction** in Settings — the button flips to *Re-process burst* —
   and merge again.

## The artificial field

160×160 with tile 32 / search 128 gives a **5×5** tile grid (padding rounds
to an even multiple of the pitch, so grids here are always odd×odd — 4×4 is
unattainable; 5×5 is closest). Pitch = 16 level-0 px = 32 sensor px, pad 16.

The field is encoded as state `refinements` (absolute level-0 texels per
tile on frame 1, the comparison frame): separable ramps in **both** axes, so
the middle tile stretches diagonally:

| tile column / row | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| dx by column (level-0 px) | 0 | 0 | −15 | −15 | −15 |
| dy by row (level-0 px) | 0 | 0 | −15 | −15 | −15 |

Between columns 1–2: `∂Fx/∂x = −15/16 = −0.9375`; between rows 1–2:
`∂Fy/∂y = −0.9375`; cross terms zero. Jacobian `det(I+∇flow)` by region
(output x/y ≈ 95–159 at 2× for the ramp intervals):

| region | det | linear stretch |
|---|---|---|
| neither ramp | 1 | — |
| x-ramp arm only | 0.0625 | 16× in x |
| y-ramp arm only | 0.0625 | 16× in y |
| corner cell (both ramps) | 0.0039 → area factor clamped to 0.05 | 16× in both axes |

So the downweighted region is a cross/plus shape with the
diagonally-stretched corner cell at its centre. On uniform frames the LK
refinement can't move it (zero gradients/residuals), so the merge consumes
the field as-is.

## What to look at

The merged interior pixels lie between the comp's 600 and the ref's 625
(closer to 625 in the stretched cross where the comp is downweighted; the
outermost output column has a zero-support channel at 2× zoom, unrelated
to this fixture) — the Jacobian signal is purely in the **weights**. Enable
*debug views* in Settings, merge at SR 2×, and open **Σ Weights** (and the
comparison frame's **Weights**): the cross arms (output x ≈ 95–159 or
y ≈ 95–159) show the comparison frame contributing ~0.06× its normal
weight, and the diagonal corner cell (x,y ≈ 95–159) the clamped 0.05×, so
the total denominator dips there. Merge again with **Disable SR Jacobian
(area) correction** checked: the cross disappears and Σ Weights is flat.

To move/strengthen the ramps, edit `DX_BY_COLUMN` / `DY_BY_ROW` in
`make_fixture.mjs` (e.g. a −16 step folds, det → 0 clamped at 0.05; a `+64`
step gives det = 5 in the "stretch" direction) and rerun it.
