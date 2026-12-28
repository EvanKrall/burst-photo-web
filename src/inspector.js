// Alignment inspector UI: interactive pre-merge visualization of the alignment fields and
// difference images of a burst (see src/inspect.js for the underlying InspectionSession).
// Port of the Swift visualize branch's AlignmentInspectorView.swift, restructured for the DOM:
//
// - The "stage" pane switches to this view after decoding when "Inspect alignment first" is on;
//   the Merge button runs the full pipeline on the frames still checked in the frame list.
// - All heavy rendering (warp, difference, tonemap) happens on demand for the selected frame
//   only, asynchronously on the GPU; requests are queued and coalesced, and stale requests are
//   dropped when control parameters change (scheduleRender/pump, port of the Swift render queue).
// - The alignment color scale and the difference white point are SHARED ACROSS ALL FRAMES of a
//   burst (median-based, computed in the session's calibration pass), so images are comparable
//   between frames. Until calibration completes, difference renders fall back to per-frame scale.
// - The alignment visualization (main view and thumbnails) is RELATIVE to the SUBJECT
//   MEDOID: each frame's medoid tile shift inside the current subject (mask or box) is
//   subtracted, so the subject's representative motion reads zero and the field shows
//   deformation around it. The Original view registers by the same medoid shift, and the
//   Difference mode fits its brightness match robustly on the pixels inside the subject.
// - Dragging on the image marks the SUBJECT AREA (region of interest). Both scores in the frame
//   list — mean brightness-matched difference and alignment-field variation — are computed inside
//   it; the list can be sorted by either. The default subject area comes from the reference
//   frame's autofocus-area metadata when available (src/af_area.js, WASM exiftool — the Swift
//   app reads the same maker-note tags natively), otherwise it is the centered half of the frame;
//   the toolbar's "Set subject from autofocus point" re-applies the detected area at any time.
// - The frame list supports checking/unchecking images (excluded from the merge), and multi-
//   selection with cmd-click (toggle one) and shift-click (toggle a range).
// - "Make reference" (merge-bar button or the r key) designates the selected frame as the
//   reference: the callback hands control back to the app, which re-aligns the whole burst
//   against it and rebuilds this view with the user's selections carried over.
// - Arrow keys scrub through frames IN LOCKSTEP with the preview: while a render is in flight,
//   repeated steps coalesce into one pending move that is applied when the render finishes.

import { renderAlignmentField, renderLkrMotionField, renderLkrWeights, lkrFieldScale, grayBitmapFromValues, roiIsDegenerate, normalizeRoi, downsampleRGBA, srDiagRGBBitmap, srFlowBitmap, lumaEdgeBitmap, referenceHfBitmap, burstStateKey } from './viz.js';
import { developBayer } from './raw.js';
import { prepareSegmentation, decodeSegmentation } from './segment.js';
import { gridGeomFrom, subjectCoverageGrid, priorAlphaGrid, tileWindowFractions, edgeMapData, relaxRegion } from './segment_prior.js';
import { meshAlphaGrid, optimizePinShifts, tileNodeSourceFractions } from './mesh_warp.js';
import { RelaxPool } from './relax-pool.js';
import { edgeMapForFrame } from './edge_prior.js';
import { fixedAfBox } from './af_area.js';
import { createRobustnessOverride, robustnessPlaneDims, stampRobustnessDab, applyRobustnessCoverage, sampleFloatPlane } from './robustness.js';
import { computeAffineSeededPyramidGrids } from './burst/align.js';
import { diffusionInfluence, PROB_DEBUG_TRAJ, PROB_DEBUG_HALVES, PROB_DEBUG_GAINBIAS } from './burst/probLK.js';
import { analyzeReferenceSharpness, MIN_INFORMATIVE_PATCHES } from './reference_frame.js';

const MODES = ['alignment', 'difference', 'mask', 'original', 'warped', 'reference'];
// Tabs showing the SELECTED frame in frame coordinates — robustness edits
// apply there (the Reference tab shows a different frame; Merged is
// burst-level/cropped; SR-diagnostic and LKR tabs are solver planes).
const ROBUST_EDIT_MODES = ['alignment', 'difference', 'mask', 'original', 'warped'];
// Tabs showing the effective robustness mask as OPACITY: low-weight areas
// go transparent over a backdrop chosen in the toolbar (Alignment/
// Difference/Original/Warped). The Robustness tab itself is excluded: there
// the mask is shown as brightness, opaque.
const OPACITY_MODES = ['alignment', 'difference', 'original', 'warped'];
// Minimum dwell for held ↑/↓ scrubbing: a scrubbed frame is not drawn until
// this long after the previous frame finished displaying (its render
// completed), so a slow cold frame is followed by a normal pause instead
// of an immediate burst of fast warm frames. The next render still starts
// immediately (pipelined) — only the draw waits — so the display interval
// is max(dwell, render time): 33 ms ≈ 30 fps when renders keep up.
const SCRUB_DWELL_MS = 33;
// What shows through discarded (low-robustness) areas in the opacity tabs:
// composited over the reference frame's own render ("reference"), over the
// holder background ("white"/"black"/"grid" — the checkerboard, the default
// and historical look), or not at all ("ignore" — fully opaque, robustness
// opacity suppressed). Persisted across inspections/sessions.
const TRANSPARENCY_BACKDROPS = ['reference', 'white', 'black', 'grid', 'ignore'];
// Tabs carrying the toolbar view OVERLAY (a reference-derived layer blended
// over the image at the slider strength): the frame/photo tabs. LKR/SR/
// debug planes and Reference/Merged are excluded.
const OVERLAY_MODES = ['alignment', 'difference', 'mask', 'original', 'warped'];
// View modes that visualize the block-matching alignment grids (the alignment
// field) or the selected merge algorithm's per-frame robustness weights.
// LK-Reloaded computes its own affine alignment and robust weights inside the
// solver (the block grids only seed it), so these views would not describe
// its merge — they are removed while an LK-Reloaded algorithm is selected.
const LKR_HIDDEN_MODES = ['alignment', 'mask'];
const MODE_IS_ALIGNMENT = (m) => m === 'alignment' || m === 'lkr-alignment';
// LK-Reloaded's own views: the solver's refined motion and its robustness
// weights (shown instead of the grid-based Alignment/Robustness tabs — the
// solver computes its own alignment and weights during the reconstruction,
// so its views exist only after a merge, from the result's diagnostics).
const LKR_MODES = ['lkr-alignment', 'lkr-weights'];
// Super-resolution merge diagnostics: the per-frame numerator (Σ w·v) and
// denominator (Σ w) planes the merge collected, plus the frame-independent
// total denominator. They describe only the SR merge, so like the LKR views
// they are hidden for every other algorithm (and read "no merge result yet"
// until an SR merge exists).
const SR_MODES = ['contribution', 'weights', 'sumweights', 'srflow'];
// Edge-prior debug view: the dense SlimSAM/depth edge map the motion prior
// consumes. Algorithm-independent (it feeds the pyramid seed of every
// merge), so unlike the SR diagnostics it is not tied to one algorithm —
// but still a debug view, gated the same way.
const EDGE_PRIOR_MODES = ['edgeprior'];
// Mesh-warp pin interaction per tab (pins anchor at a reference-space
// position {u,v} with a per-frame absolute target shift (perFrame[idx]);
// WHAT a drag moves depends on the coordinate space the tab displays):
//  - puppet (Warped/Difference — the comparison frame warped onto the
//    reference): the pin's comparison-frame material point stays fixed and
//    its reference end follows the hand (the pictured content follows).
//  - ref-move (Alignment/Reference/Merged — all displayed in reference
//    space: Alignment answers "for this output pixel, which input pixel?"):
//    dragging moves only the reference-space anchor; the shift is unchanged.
//  - original (Original — the input frame in its own coordinates, registered
//    by the subject medoid shift): the inverse of puppet — the reference
//    anchor stays fixed and dragging sets the shift from the input-space
//    position (a reference point dragged to its corresponding input point).
// Every other tab (Robustness 'mask', SR diagnostics, Edge prior, LKR
// views) shows the pins greyed out and inert.
const MESH_PUPPET_MODES = ['warped', 'difference'];
const MESH_REF_MOVE_MODES = ['alignment', 'reference', 'merged'];
const MESH_ORIGINAL_MODES = ['original'];
const MESH_EDIT_MODES = [...MESH_PUPPET_MODES, ...MESH_REF_MOVE_MODES, ...MESH_ORIGINAL_MODES];
// The per-frame accumulator planes + total denominator are debug views: gated
// behind the "Enable debug views" settings checkbox (state.debugViews), unlike
// srflow, which stays available for SR merges like the other algorithm views.
const DEBUG_MODES = ['contribution', 'weights', 'sumweights', ...EDGE_PRIOR_MODES];
const MODE_KEEP_THUMBS = (m) => m === 'original' || m === 'reference' || m === 'merged' || m === 'sumweights' || m === 'edgeprior'; // thumbnails keep previous mode

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

// Subject-mask tint colors (toolbar "mask" menu; 'hide' and 'dots' are state
// values, not colors: no tint, and no tint + animated dashed boundary outline)
const MASK_TINTS = {
  white: [255, 255, 255], black: [0, 0, 0], red: [255, 64, 54], green: [46, 214, 100],
  blue: [64, 144, 255], cyan: [0, 204, 255], magenta: [255, 64, 214], yellow: [255, 214, 40],
};

/** Union of two sensor-px rects (either may be null/absent). */
function unionSensorRect(a, b) {
  if (!a) return b;
  if (!b) return a;
  return { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) };
}

/** Robustness-mask entry → aspect-preserving thumbnail bitmap (long side 44 px). */
function maskThumbBitmap(entry) {
  const long = Math.max(entry.width, entry.height);
  const tw = Math.max(1, Math.round(entry.width * 44 / long));
  const th = Math.max(1, Math.round(entry.height * 44 / long));
  return downsampleRGBA(entry.rgba, entry.width, entry.height, tw, th);
}

export class InspectorUI {
  /**
   * @param {InspectionSession} session from performInspection()
   * @param {{ onMergeStateChange?: () => void,
   *           onReferenceChange?: (frameIdx: number) => void,
   *           onRemerge?: (rect: {x0:number,y0:number,x1:number,y1:number}) => boolean,
   *           debugViews?: boolean,
   *           scrollToZoom?: boolean,
   *           initialRoi?: {x0:number,y0:number,x1:number,y1:number}|null }} opts
   *   initialRoi: subject area detected from the reference frame's AF metadata; when
   *   omitted (or arriving late via applyAfAreaRoi), the centered half is used.
   *   onReferenceChange: designate the given frame as the new reference (re-inspects).
   *   onRemerge: background region update of the Merged view for a refined sensor-px
   *   rect; returns false when there is no merged result to update.
   *   onMergeStateChange: merge-relevant state changed (frame inclusion, crop toggle,
   *   subject area, new merged result) — main.js refreshes the single action button
   *   (Merge / Re-process burst / Download DNG) from it. Merging itself is main.js's
   *   job now (the bottom-right action button), not this view's.
   *   debugViews: show the gated diagnostic tabs (Contribution/Weights/Σ Weights, Edge prior).
   *   scrollToZoom: plain mouse wheel over the image zooms (vs scrolls naturally);
   *   trackpad pinch (ctrl+wheel / gesture events) always zooms.
   *   initialMode / initialZoom / initialViewCenter: carried-over view from a
   *   previous inspection (re-inspection) — applied from the FIRST render so
   *   the view neither flashes the default Alignment tab nor loses the zoom.
   */
  constructor(session, { onMergeStateChange = null, onReferenceChange = null, onRemerge = null, debugViews = false, scrollToZoom = true, initialRoi = null, initialMode = null, initialZoom = 1, initialViewCenter = null, initialSelectedIdx = null }) {
    this.onReferenceChange = onReferenceChange;
    this.onRemerge = onRemerge;
    this.onMergeStateChange = onMergeStateChange;
    this.session = session;
    // Auto-segmented subject masks (produced at the model's ~1024px encode
    // size) are adopted at input-frame resolution like every other mask.
    if (session.subjectMask) {
      session.subjectMask = this._upscaleSegNearest(session.subjectMask, session.width, session.height);
    }

    const $ = (id) => document.getElementById(id);
    this.el = {
      pane: $('inspectorPane'),
      modes: $('inspModes'),
      alignControls: $('inspAlignControls'),
      stageCtl: $('inspStageCtl'),
      stageSlider: $('inspStage'),
      stageLabel: $('inspStageLabel'),
      alignShared: $('inspAlignShared'),
      alignScaleCtl: $('inspAlignScaleCtl'),
      alignScaleLabel: $('inspAlignScaleLabel'),
      alignScale: $('inspAlignScale'),
      diffControls: $('inspDiffControls'),
      matchExposure: $('inspMatchExposure'),
      diffShared: $('inspDiffShared'),
      diffGainLabel: $('inspDiffGainLabel'),
      diffGain: $('inspDiffGain'),
      srControls: $('inspSrControls'),
      srGamma: $('inspSrGamma'),
      backdropCtl: $('inspBackdropCtl'),
      backdrop: $('inspBackdrop'),
      hfDisplayCtl: $('inspHfDisplayCtl'),
      hfDisplay: $('inspHfDisplay'),
      viewOverlayCtl: $('inspOverlayCtl'),
      viewOverlayKind: $('inspOverlayKind'),
      viewOverlayStrengthCtl: $('inspOverlayStrengthCtl'),
      viewOverlayStrength: $('inspOverlayStrength'),
      viewOverlayStrengthVal: $('inspOverlayStrengthVal'),
      setAfRoi: $('inspSetAfRoi'),
      clearRoi: $('inspClearRoi'),
      roiColor: $('inspRoiColor'),
      colorSettings: $('inspColorSettings'),
      colorPopover: $('inspColorPopover'),
      viewSettingsBtn: $('inspViewSettingsBtn'),
      viewSettingsPopover: $('inspViewSettingsPopover'),
      colHead: $('inspColHead'),
      frameList: $('inspFrameList'),
      imageWrap: $('inspImageWrap'),
      holder: $('inspCanvasHolder'),
      canvas: $('inspCanvas'),
      previewCanvas: $('inspPreviewCanvas'),
      overlay: $('inspOverlay'),
      overlayClip: $('inspOverlayClip'),
      zoomBadge: $('inspZoomBadge'),
      shiftBadge: $('inspShiftBadge'),
      spinner: $('inspSpinner'),
      mergeText: $('inspMergeText'),
      makeRef: $('inspMakeRef'),
      mergedMode: $('inspMergedMode'),
      refinePanel: $('inspRefinePanel'),
      refinePanelHead: $('inspRefinePanelHead'),
      refinePanelToggle: $('inspRefinePanelToggle'),
      meshPanel: $('inspMeshPanel'),
      meshPanelHead: $('inspMeshPanelHead'),
      meshPanelToggle: $('inspMeshPanelToggle'),
      meshWarpList: $('inspMeshWarpList'),
      meshNew: $('inspMeshNew'),
      meshDelete: $('inspMeshDelete'),
      meshTools: $('inspMeshTools'),
      meshBrushWrap: $('inspMeshBrushWrap'),
      meshBrushSize: $('inspMeshBrushSize'),
      meshBrushSizeLabel: $('inspMeshBrushSizeLabel'),
      meshFeather: $('inspMeshFeather'),
      meshFeatherLabel: $('inspMeshFeatherLabel'),
      meshSmooth: $('inspMeshSmooth'),
      meshSmoothLabel: $('inspMeshSmoothLabel'),
      meshClear: $('inspMeshClear'),
      meshFineTune: $('inspMeshFineTune'),
      meshSaveState: $('inspMeshSaveState'),
      histUndo: $('inspUndo'),
      histRedo: $('inspRedo'),
      meshOptimize: $('inspMeshOptimize'),
      meshInfo: $('inspMeshInfo'),
      robustPanel: $('inspRobustPanel'),
      robustPanelHead: $('inspRobustPanelHead'),
      robustPanelToggle: $('inspRobustPanelToggle'),
      selectPanel: $('inspSelectPanel'),
      selectPanelHead: $('inspSelectPanelHead'),
      selectPanelToggle: $('inspSelectPanelToggle'),
      refineAllWrap: $('inspRefineAllWrap'),
      refineAll: $('inspRefineAll'),
      segRefineWrap: $('inspSegRefineWrap'),
      segStrength: $('inspSegStrength'),
      segStrengthLabel: $('inspSegStrengthLabel'),
      segRadius: $('inspSegRadius'),
      segRadiusLabel: $('inspSegRadiusLabel'),
      segBand: $('inspSegBand'),
      segBandLabel: $('inspSegBandLabel'),
      segSigma: $('inspSegSigma'),
      segSigmaLabel: $('inspSegSigmaLabel'),
      segShowBand: $('inspSegShowBand'),
      segRun: $('inspSegRun'),
      subjectTools: $('inspSubjectTools'),
      refineTools: $('inspRefineTools'),
      refineBrushWrap: $('inspRefineBrushWrap'),
      refineBrushSize: $('inspRefineBrushSize'),
      refineBrushSizeLabel: $('inspRefineBrushSizeLabel'),
      robustBrushWrap: $('inspRobustBrushWrap'),
      robustBrushSize: $('inspRobustBrushSize'),
      robustBrushSizeLabel: $('inspRobustBrushSizeLabel'),
      robustTools: $('inspRobustTools'),
      robustIncludeSeg: $('inspRobustIncludeSeg'),
      robustScopeSeg: $('inspRobustScopeSeg'),
      refineScopeSeg: $('inspRefineScopeSeg'),
      brushWrap: $('inspBrushWrap'),
      brushSize: $('inspBrushSize'),
      brushSizeLabel: $('inspBrushSizeLabel'),
      brushHardWrap: $('inspBrushHardWrap'),
      brushHard: $('inspBrushHard'),
      brushHardLabel: $('inspBrushHardLabel'),
      maskColor: $('inspMaskColor'),
    };
    // fresh view: no merged result yet (the Merged tab is revealed by setMerged; the DOM
    // elements persist across inspections, so re-hide it here)
    this.mergedResult = null;
    this.el.mergedMode.hidden = true;

    // ---- UI state (port of InspectorContentView's @State vars) ----
    this.state = {
      selectedIdx: (initialSelectedIdx != null && session.byIdx.has(initialSelectedIdx))
        ? initialSelectedIdx
        : (session.comparisonFrames()[0]?.idx ?? session.refIdx),
      selection: new Set(),
      lastClicked: 0,
      excluded: new Set(),
      mode: (initialMode && (MODES.includes(initialMode) || SR_MODES.includes(initialMode) || EDGE_PRIOR_MODES.includes(initialMode))) ? initialMode : 'alignment', // bilinearly interpolated shift field (the warp's actual deformation): hue = direction, brightness = magnitude
      algorithm: 'fast',   // merge algorithm the Robustness (mask) view mirrors — set by main.js
      noiseReduction: 13, // noise-reduction setting the spatial/frequency masks depend on
      alignShared: true,
      alignManualScale: 32,
      alignStage: null, // Alignment stage slider: null = final displayed alignment; n = intermediate phase n (see session.stageListFor)
      diffShared: true,
      diffGain: 4.0,
      srDiagGamma: false, // SR diagnostic planes render linear by default; γ lifts holes but flattens magnitudes
      transparencyBackdrop: (() => {
        try {
          const v = localStorage.getItem('bpw.transparencyBackdrop');
          return TRANSPARENCY_BACKDROPS.includes(v) ? v : 'grid';
        } catch { return 'grid'; }
      })(), // opacity-tab backdrop for discarded areas (toolbar menu; persisted)
      overlayKind: (() => {
        try {
          const v = localStorage.getItem('bpw.overlayKind');
          return ['none', 'reference', 'refEdges', 'refHF', 'semanticEdges', 'wireframe'].includes(v) ? v : 'none';
        } catch { return 'none'; }
      })(), // toolbar view overlay layer (persisted)
      overlayStrength: (() => {
        try {
          const v = Number(localStorage.getItem('bpw.overlayStrength'));
          return Number.isFinite(v) ? clamp(v, 0, 1) : 0.5;
        } catch { return 0.5; }
      })(), // view overlay blend strength 0..1 (persisted)
      hfDisplayMode: (() => {
        try {
          const v = localStorage.getItem('bpw.hfDisplayMode');
          return ['normal', 'hf-grey', 'hf-reflf', 'lf'].includes(v) ? v : 'normal';
        } catch { return 'normal'; }
      })(), // Warped/Reference HF display mode (shared by both tabs; persisted)
      debugViews: !!debugViews, // gate the Contribution/Weights/Σ Weights tabs (settings checkbox)
      scrollToZoom: !!scrollToZoom, // plain wheel zooms the image (settings checkbox); pinch always does
      matchExposure: true,
      // Subject source, most-recent-wins: 'mask' (SlimSAM subject mask — the
      // auto-segmentation at load, or the user's click-to-segment) scores
      // inside the mask; 'box' (dragged rect, AF box, or the centered-half
      // default) scores inside state.roi; 'none' after clearing. state.roi
      // always mirrors the effective box (mask bbox in mask mode) so crop
      // merge and the AF button keep working unchanged.
      subjectSource: session.subjectMask ? 'mask' : 'box',
      roi: (session.subjectMask?.bbox ? { ...session.subjectMask.bbox } : null) || initialRoi || { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 }, // default subject area: centered half
      roiTouched: false, // set once the user edits the area themselves (blocks late AF-area results)
      sortMode: 0,
      zoom: Number.isFinite(initialZoom) ? clamp(initialZoom, 1, 64) : 1,
      renderedInfo: '',
      refineInfo: null, // manual refinement progress/result (survives re-renders)
      // Refinement panel expanded (persisted, default closed): panel-open IS
      // refinement mode — a Box click inside the refine area seeds a run,
      // finishing a drawn refine area runs refinement, and the panel's own
      // tools edit the REFINE AREA (see refineSel below), never the subject
      // selection. Slider/scope/frame changes never run refinement.
      refineSel: null, // the Refinement panel's own refine area: {kind:'box', roi} | {kind:'mask', seg} | null — deliberately separate from the subject selection (session.subjectMask/state.roi), which refine tools must not modify
      refinePanelOpen: (() => {
        try { return localStorage.getItem('bpw.refinePanelOpen') === '1'; } catch { return false; }
      })(),
      // Mesh warp panel expanded (persisted, default closed): expanded =
      // pin editing active (click drops a control point, drag warps) in
      // MESH_EDIT_MODES. Mutually exclusive with the other tool panels.
      meshPanelOpen: (() => {
        try { return localStorage.getItem('bpw.meshPanelOpen') === '1'; } catch { return false; }
      })(),
      // Mesh warp pins are shared by every frame (one list per warp, same
      // reference-space anchors + absolute targets on all comparison
      // frames — see _newMeshWarpObject). Feather/smoothness are PER-WARP
      // (stored on the warp objects in this.meshWarps).
      // Mesh warp pointer tool: 'pins' (control points) or a mask-editing
      // tool for the ACTIVE warp ('box'|'lasso'|'slimsam'|'paint'|'erase').
      meshTool: 'pins',
      meshActiveId: null, // id of the active warp in this.meshWarps
      // Fine-tune pin drags (persisted): the effective cursor travel is
      // scaled to 1/10 of the actual drag in every pin-drag kind.
      meshFineTune: (() => {
        try { return localStorage.getItem('bpw.meshFineTune') === '1'; } catch { return false; }
      })(),
      // Robustness panel expanded (persisted, default closed): expanded =
      // robustness editing active in frame tabs (the pointer paints the
      // selected frame's robustness override instead of the subject).
      robustPanelOpen: (() => {
        try { return localStorage.getItem('bpw.robustPanelOpen') === '1'; } catch { return false; }
      })(),
      // Select panel expanded (persisted, default closed): expanded =
      // subject-selection tools own the pointer (box/lasso/SlimSAM/paint/
      // erase + AF/clear/colors in the panel); collapsed disables them
      // entirely (no subject edits, no hover previews). Mutually exclusive
      // with Refinement/Robustness (exactly one panel's tools own the
      // pointer); collapsing/closing it never clears the subject selection
      // itself, which stays active for scoring/refinement/crop.
      selectPanelOpen: (() => {
        try { return localStorage.getItem('bpw.selectPanelOpen') === '1'; } catch { return false; }
      })(),
      // Subject selection tool (Select panel): 'box' (drag rect; plain click seeds
      // a refinement while the panel is open), 'lasso' (freehand outline →
      // mask), 'slimsam' (click-to-segment point), 'paint'/'erase'
      // (brush-edit the subject mask). Non-box tools own the pointer, so
      // click-to-seed only applies to Box.
      subjectTool: 'box',
      // Robustness editing (Robustness tab only): tool + include/exclude
      // target for the currently displayed comparison frame. Overrides are
      // stored on the frame records (src/robustness.js), not in this state.
      robustTool: 'paint',
      robustInclude: true, // true = paint white (force weight 1), false = black (force 0)
      // Apply-to scope per panel (persisted, default 'everywhere' = current
      // behavior): 'inside'/'outside' constrain the tool's effect to
      // inside/outside the current SUBJECT selection (greyed out in the UI
      // while no subject is set; effective scope is 'everywhere' then).
      robustScope: (() => {
        try { const v = localStorage.getItem('bpw.robustScope'); return ['inside', 'outside'].includes(v) ? v : 'everywhere'; } catch { return 'everywhere'; }
      })(),
      refineScope: (() => {
        try { const v = localStorage.getItem('bpw.refineScope'); return ['inside', 'outside'].includes(v) ? v : 'everywhere'; } catch { return 'everywhere'; }
      })(),
      // Brush parameters (persisted): size = diameter as a fraction of the
      // frame width. Subject-mask dabs are hard-edged (the mask is binary);
      // hardness (inner full-strength radius fraction) applies only to
      // robustness painting, where the override is a float blend.
      brush: (() => {
        const dflt = { size: 0.03, hardness: 0.8 };
        try {
          const saved = JSON.parse(localStorage.getItem('bpw.brush') ?? 'null');
          if (!saved || typeof saved !== 'object') return dflt;
          const num = (v, lo, hi, d) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d);
          return {
            size: num(saved.size, 0.004, 0.16, dflt.size),
            hardness: num(saved.hardness, 0, 1, dflt.hardness),
          };
        } catch { return dflt; }
      })(),
      // mask tint color (or 'hide'/'dots'); visibility only — mask scoring unaffected.
      // Migrates the old bpw.maskOverlay toggle ('0' → 'hide')
      maskColor: (() => {
        try {
          const saved = localStorage.getItem('bpw.maskColor');
          if (saved && (saved === 'hide' || saved === 'dots' || MASK_TINTS[saved])) return saved;
          return localStorage.getItem('bpw.maskOverlay') === '0' ? 'hide' : 'red';
        } catch { return 'red'; }
      })(),
      // Segment-aware refinement parameters (inspector sliders, persisted):
      // strength = prior scale (0 = data-only), radius = candidate search
      // radius in l0 px, band = edge-band half-width in tiles, sigma =
      // gradient allowance in l0 px, showBand = highlight bimodal tiles
      segRefine: (() => {
        const dflt = { strength: 1, radius: 3, band: 1, sigma: 1, showBand: false };
        try {
          const saved = JSON.parse(localStorage.getItem('bpw.segRefine') ?? 'null');
          if (!saved || typeof saved !== 'object') return dflt;
          const num = (v, lo, hi, d) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d);
          return {
            strength: num(saved.strength, 0, 12, dflt.strength),
            radius: num(saved.radius, 2, 10, dflt.radius),
            band: num(saved.band, 0, 4, dflt.band),
            sigma: num(saved.sigma, 0.25, 3, dflt.sigma),
            showBand: !!saved.showBand,
          };
        } catch { return dflt; }
      })(),
    };
    this.refining = false; // a segment refinement is running (button disabled meanwhile)
    // Mesh warps (session-scoped): [{id, name, mask {kind:'mask',seg}|
    // {kind:'box',roi}|null, maskVersion, featherTiles, smoothness,
    // points: [{u,v,perFrame:{idx:{dx,dy}}}] — one shared reference-space
    // anchor per pin, but ABSOLUTE target shifts stored PER FRAME, each
    // seeded from that frame's own original alignment at creation (local
    // deformation differs per frame); drags change only the drag frame's
    // target — the anchor location is shared, shifts are not. Shown
    // whichever frame is selected (including the reference)}]
    // applied in list order. Deliberately separate from the subject
    // selection: warping one object must not disturb scoring/other tools.
    this.meshWarps = [];
    this._meshWarpSeq = 0;
    this._meshSelPin = { idx: -1, index: -1 }; // highlighted pin (Delete key target)
    this._meshHoverPin = { idx: -1, index: -1 }; // pin under the cursor (Original-tab reference patch)
    this._meshDraggingPin = { idx: -1, index: -1 }; // pin being dragged right now (same patch)
    this._meshDragMedoid = null; // [mx,my] sensor px medoid frozen at drag start (Original tab)
    this._meshAlphaCache = new Map(); // warpId -> {key, alpha} feathered mask grids
    this._meshTimer = null; // debounce for drag-recalibration
    this._meshParamTimer = null; // debounce for slider re-applies
    // Comprehensive undo/redo history (see _captureDocumentState): entries
    // {label, before, after, beforeSig, afterSig} over the same document
    // model as the saved state (exclusions, subject/refine selections,
    // mesh warps, robustness paint, refinement tile overrides). Snapshots
    // share unchanged mask/plane clones via version-keyed caches.
    this._history = [];
    this._historyPos = 0; // entries[0..pos) are applied; [pos..] is the redo tail
    this._historySuspend = 0; // >0: checkpoints suppressed (state applies, previews)
    this._historyBusy = false; // an undo/redo restore is in flight
    this._lastHistorySnap = null;
    this._historySig = null;
    this._segCloneCache = new WeakMap(); // live seg -> {ver, clone} snapshot sharing
    this._robustCloneCache = new WeakMap(); // override -> {version, snap}
    this._segPngCache = new WeakMap(); // live seg -> {ver, png} (saved-state encodes)
    this._robustPngCache = new WeakMap(); // override -> {version, strengthPng, valuePng}
    // Original (pre-refinement, pre-mesh) alignment grids at construction:
    // refinement history/saved-state deltas are sparse overrides vs these.
    this._baselineGrids = new Map();
    for (const f of session.comparisonFrames()) {
      if (f.texels) this._baselineGrids.set(f.idx, f.texels instanceof Float32Array ? Float32Array.from(f.texels) : Int32Array.from(f.texels));
    }
    this._segHandle = null; // cached SlimSAM encode of the reference frame (click-to-segment)
    this._segHandleKey = null;
    this._segHandlePromise = null; // in-flight encode (dedupe concurrent prepare calls)
    this._segDecodeChain = null; // promise mutex serializing SlimSAM decodes (preview vs click)
    this._segPreviewSeg = null; // hover-preview mask from the SlimSAM tool (not yet applied)
    this._segPreviewPos = null; // frame fractions the preview was queried at
    this._segPreviewWant = null; // latest hover position awaiting decode
    this._segPreviewToken = 0; // bumped to invalidate in-flight preview results
    this._segPreviewBusy = false; // the preview loop is running
    this._tintCache = new WeakMap(); // seg object -> {color, canvas} tint renders
    this._maskOutlineCache = new WeakMap(); // seg object -> {path} mask boundary Path2D (dot crawl)
    this._maskCrawlRaf = null; // rAF id of the dot-crawl animation loop (null when stopped)
    this._maskCrawlLast = 0; // last crawl frame timestamp (throttled to ~30 fps)
    this._alphaCache = null; // cached subject-α grid for the band overlay
    this._refBackdropCache = null; // {key, bitmap} reference render for the transparency backdrop
    this._viewOverlayCache = new Map(); // key -> canvas|null view-overlay layers (per-key, capped; null = load failed)
    this._meshRefPatchCache = null; // {key, canvas|null} mesh-patch reference canvas (own slot — see _meshReferencePatchCanvas)
    this._meshRefPatchLoad = null; // in-flight patch canvas load promise (single-flight)
    this._meshRefPatchPending = false; // a newer patch size was wanted mid-load
    this._viewOverlayLoad = null; // {key, promise} the ONE in-flight overlay load (single-flight)
    this._viewOverlayPending = null; // {kind, key} latest overlay load wanted while one is in flight
    this._semanticEdgeCache = null; // {key, data|null} on-demand semantic edge map (session map preferred)
    this._semanticEdgeLoad = null; // {key, promise} in-flight semantic edge computation
    this._cursor = null; // last pointer position over the image {u,v} fractions (brush cursor)
    this._mouseClient = null; // last known pointer position in client px (brush-preview circle follows it while sliding)
    this._brushCursorEl = null; // fixed screen-space canvas showing the brush circle at the mouse while a brush slider is adjusted
    this._brushSliding = false; // brush-size/hardness slider being dragged (or keyboard-adjusted): show the mouse-centered circle
    this._brushPointerDown = false; // pointer currently down on a brush slider (suppresses the keyboard idle-hide timer)
    this._brushSlideTimer = null;
    this._cursorMod = null; // selection modifier at the cursor: 'add' (Shift) | 'subtract' (Alt) | null
    this._robustAlt = false; // Alt currently held: inverts the robustness include/exclude target (see _robustCtl)
    this._brushStroke = null; // in-progress paint/erase stroke {erase, alpha, mw, mh, seg, points, lastU, lastV}
    this._robustStroke = null; // in-progress robustness paint stroke {idx, target, ov (working copy), points, lastU, lastV}
    this._lastPaintPoint = null; // last stroke END {u,v} (or last point painted to while a drag is in progress) — Ctrl+click paints a straight line from here
    this._ctrlStroke = null; // Ctrl+click straight-line stroke in progress {u0,v0,u1,v1}
    this._lassoPoints = null; // in-progress lasso outline [{u,v}...]
    this._refineFollowUp = false; // a refine-area edit finished mid-run: run once more when it settles
    this._refineRun = 0;   // run token: in-flight refinements see themselves superseded
    this._relaxPool = undefined; // lazy RelaxPool for parallel all-frames refinement (null = unavailable)
    this.pendingRemerge = null; // refined sensor-px rect awaiting a Merged-tab region update
    this._meshDirtyRect = null; // union of mesh-edit changed-tile rects since the last final apply (live drag moves apply texels immediately, so the final apply's own diff is usually empty — the accumulated union is what the Merged region update needs)
    this._meshOptimizing = false; // LK pin optimization running (button disabled)
    this._applyingState = false; // applyStateJson in flight (autosave suppressed)
    this._stateSaving = false;
    this._stateAutosavePending = false;
    const first = this.state.selectedIdx;
    this.state.selection = new Set([first]);
    this.state.lastClicked = first;
    this._subjectVersion = 0; // bumped on every subject mutation; part of render/thumb keys (mask data is never serialized)

    // render queue (port of the Swift render_queue/pump_renders lockstep machinery)
    this.renderQueue = [];
    this.renderBusy = false;
    this.pendingMoves = 0;
    this._scrubHeldDir = 0; // ±1 while ArrowUp/ArrowDown is held (incl. auto-repeat)
    this._lastScrubDir = 0; // last scrub direction (prefetch priority)
    this._lastDisplayedAt = 0; // performance.now() when the last render completed on screen
    this.lastQueuedKey = null;
    this.lastThumbKey = null;
    this._renderedMode = null;   // mode of the last completed render
    this._renderedCrop = null;   // normalized crop of the last render (null = full frame)
    this._lastFullDims = null;   // bitmap dims of the last full (non-crop) render
    // carried-over viewport center to restore after the first render (re-inspection)
    this._restoreView = (initialViewCenter && Number.isFinite(initialViewCenter.x) && Number.isFinite(initialViewCenter.y))
      ? { x: clamp(initialViewCenter.x, 0, 1), y: clamp(initialViewCenter.y, 0, 1) } : null;
    // pre-seed the fit scale from the pane target so zoomed-crop geometry is
    // valid before the first bitmap lands (recomputed on dims change anyway).
    // NOTE: renderTargetSize() returns {outWidth,outHeight} while
    // baseScaleFor reads a bitmap-like {width,height} — pass the right shape
    // (the wrong one silently seeded NaN until the first render landed).
    const paneTarget = this.renderTargetSize();
    this.baseScale = this.baseScaleFor({ width: paneTarget.outWidth, height: paneTarget.outHeight });

    this.rows = new Map(); // idx -> row element
    this._sharpKey = null; // subject render key the cached sharpScores were computed for (see _refreshSharpnessScores)
    this._sharpInfo = null; // {mode:'mask'|'box'|'global'|'fallback', usable, hasSubject} of the last sharpness pass
    this.thumbs = new Map(); // idx -> ImageBitmap-ish {rgba, width, height}
    this.afRoi = null; // AF-area-derived subject area from the reference frame (via main.js)

    // tool panels are mutually exclusive: if several were persisted open,
    // Refinement wins over Robustness wins over Select
    {
      const closePersisted = (key, lsKey) => {
        this.state[key] = false;
        try { localStorage.setItem(lsKey, '0'); } catch { /* ignore */ }
      };
      if (this.state.meshPanelOpen) {
        if (this.state.refinePanelOpen) closePersisted('refinePanelOpen', 'bpw.refinePanelOpen');
        if (this.state.robustPanelOpen) closePersisted('robustPanelOpen', 'bpw.robustPanelOpen');
        if (this.state.selectPanelOpen) closePersisted('selectPanelOpen', 'bpw.selectPanelOpen');
      } else if (this.state.refinePanelOpen) {
        if (this.state.robustPanelOpen) closePersisted('robustPanelOpen', 'bpw.robustPanelOpen');
        if (this.state.selectPanelOpen) closePersisted('selectPanelOpen', 'bpw.selectPanelOpen');
      } else if (this.state.robustPanelOpen && this.state.selectPanelOpen) {
        closePersisted('selectPanelOpen', 'bpw.selectPanelOpen');
      }
    }
    this.buildFrameList();
    this.bindEvents();
    this._rebaselineHistory(); // initial document state = history baseline (not undoable)
    this.refreshToolbar();
    this.refreshScores();
    this.updateMergeBar();
    this.scheduleRender();

    // background calibration pass (thumbnails, brightness matches, shared scales)
    this.startCalibration();
  }

  // ------------------------------------------------------------- session helpers

  /** Lightweight render-key fragment for a subject (never serializes mask data). */
  _subjectRenderKey(subject) {
    if (!subject) return 'none';
    if (subject.kind === 'mask') return `mask#${this._subjectVersion ?? 0}:${subject.mask.width}x${subject.mask.height}`;
    if (subject.kind === 'box') {
      const r = subject.roi;
      return `box:${r.x0},${r.y0},${r.x1},${r.y1}`;
    }
    return 'none';
  }

  /** Map frame fractions to the alignment tile under them (refinement seed clicks). */
  sceneTile(u, v) {
    const ti = this.session.tileInfo;
    const downscale = ti.downscale;
    const halfTile = ti.tileSize / 2;
    const gx = ((u * this.session.width + this.session.padX) / downscale + 0.5) / halfTile - 1;
    const gy = ((v * this.session.height + this.session.padY) / downscale + 0.5) / halfTile - 1;
    return { tileX: clamp(Math.round(gx), 0, ti.w - 1), tileY: clamp(Math.round(gy), 0, ti.h - 1) };
  }

  /** Frame indices in current display order (capture order, or score-sorted, ref pinned top). */
  displayIndices() {
    // sortMode: 0 capture, 1 diff (asc), 2 align (asc), 3 sharp (desc — higher logScore = sharper)
    const scores = this.state.sortMode === 3 ? this.sharpScores
      : this.state.sortMode === 2 ? this.alignScores : this.diffScores;
    if (this.state.sortMode === 0 || !scores || !scores.size) {
      return this.session.frameList.map((f) => f.idx);
    }
    const descending = this.state.sortMode === 3;
    const rank = (f) => (f.isRef ? 0 : scores.has(f.idx) ? 1 : 2);
    return [...this.session.frameList]
      .sort((a, b) => {
        const ra = rank(a), rb = rank(b);
        if (ra !== rb) return ra - rb;
        if (ra === 1 && scores.get(a.idx) !== scores.get(b.idx)) {
          const d = scores.get(a.idx) - scores.get(b.idx);
          return descending ? -d : d;
        }
        return a.idx - b.idx;
      })
      .map((f) => f.idx);
  }

  includedFrames() {
    return this.session.frameList.filter((f) => !this.state.excluded.has(f.idx));
  }

  // ---------------------------------------------------------------- frame list

  buildFrameList() {
    const list = this.el.frameList;
    list.textContent = '';
    this.rows.clear();
    this.sharpScores = new Map(); // idx -> logScore (recomputed per subject in refreshScores; seeded below from the load-time ranking until the first refresh — refreshScores runs right after buildFrameList in the constructor)
    this._sharpKey = null; // force the first refreshScores to recompute sharpness for the rows just built
    this._sharpInfo = null;
    // sharpest frame by the reference-selection metric (√λmin vs burst median,
    // attached to the frame records at load; absent for synthetic/test frames).
    // framesIn is in capture order: its position IS the capture idx. The badge
    // requires a meaningful margin over the median (the ranking fallback for
    // tiny/flat bursts leaves every ratio at exactly 1.00 — no badge then).
    // This is only the initial placement: _refreshSharpBadge moves the badge
    // with the subject-local scores on every selection change.
    let sharpestIdx = -1, sharpestRatio = 1.005;
    (this.session.framesIn ?? []).forEach((f, i) => {
      const r = f?.sharpness?.ratio;
      if (Number.isFinite(r) && r > sharpestRatio) { sharpestRatio = r; sharpestIdx = i; }
    });
    for (const f of this.session.frameList) {
      const row = document.createElement('div');
      row.className = 'insp-row';
      row.dataset.idx = f.idx;

      const check = document.createElement('div');
      check.className = 'insp-check';
      check.title = 'Included in the merge (click to exclude)';

      const thumb = document.createElement('canvas');
      thumb.className = 'insp-thumb';
      thumb.width = 44;
      thumb.height = 30;

      const meta = document.createElement('div');
      meta.className = 'insp-meta';
      const name = document.createElement('div');
      name.className = 'insp-name';
      name.textContent = `frame ${String(f.idx).padStart(2, '0')}`;
      let sharpBadge = null; // moved by _refreshSharpBadge as the subject-local sharpest frame changes
      if (f.isRef) {
        const badge = document.createElement('span');
        badge.className = 'insp-refbadge';
        badge.textContent = 'REF';
        name.appendChild(document.createTextNode(' '));
        name.appendChild(badge);
      } else if (f.idx === sharpestIdx) {
        const badge = document.createElement('span');
        badge.className = 'insp-sharpbadge';
        badge.textContent = 'sharpest';
        badge.title = 'Sharpest frame in the current subject area by the structure-tensor metric (√λmin vs burst median) — “Make reference” adopts it';
        name.appendChild(document.createTextNode(' '));
        name.appendChild(badge);
        sharpBadge = badge;
      }
      const file = document.createElement('div');
      file.className = 'insp-file';
      file.textContent = f.name;
      file.title = f.name;
      meta.append(name, file);

      // sharpness column: seeded here from the load-time ranking records
      // (shown only when that ranking actually scored this burst — logScore
      // exactly 0 = fallback/identical frames, nothing to report); the
      // constructor's refreshScores immediately replaces these with the
      // subject-local scores for the current selection (see
      // _refreshSharpnessScores), which then follow every selection change.
      const sharpRec = this.session.framesIn?.[f.idx];
      const sharp = sharpRec?.sharpness;
      const showSharp = sharp && Number.isFinite(sharp.ratio) && sharp.logScore !== 0;
      const sharpScore = document.createElement('div');
      sharpScore.className = 'insp-score insp-sharp none';
      sharpScore.textContent = '–';
      if (showSharp) {
        sharpScore.textContent = `×${sharp.ratio.toFixed(2)}`;
        sharpScore.classList.remove('none');
        sharpScore.title = `Sharpness ×${sharp.ratio.toFixed(2)} (√λmin gradient amplitude vs ${sharpRec.sharpnessRoi ? 'burst median in the subject area' : 'burst median'} = 1.00; higher = sharper)`;
        this.sharpScores.set(f.idx, sharp.logScore);
      } else {
        sharpScore.title = 'Sharpness ranking unavailable for this burst';
      }

      const diffScore = document.createElement('div');
      diffScore.className = 'insp-score insp-diff none';
      diffScore.title = 'Mean difference to the reference inside the subject area (lower = more similar)';
      const alignScore = document.createElement('div');
      alignScore.className = 'insp-score insp-align none';
      alignScore.title = 'Variation of the alignment field inside the subject area, in level-0 pixels (lower = cleaner mapping)';

      row.append(check, thumb, meta, sharpScore, diffScore, alignScore);
      list.appendChild(row);
      this.rows.set(f.idx, { row, check, thumb, sharpScore, diffScore, alignScore, sharpBadge });
    }
    this.refreshSelection();
    this.refreshIncluded();
  }

  refreshSelection() {
    for (const [idx, row] of this.rows) {
      row.row.classList.toggle('selected', this.state.selection.has(idx));
    }
    const el = this.rows.get(this.state.selectedIdx);
    el?.row.scrollIntoView({ block: 'nearest' });
    // Warm the ±10 neighbours' develops (worker pool, fire-and-forget) so
    // stepping with ↑/↓ or clicking rows hits the cache in photo views.
    this.session?.prefetchPhotoNeighbors?.(this.state.selectedIdx, this.state.mode, this.currentSubject(), this._lastScrubDir, this._currentCropRectPx(), this.state.transparencyBackdrop === 'ignore' ? null : { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction }, this.state.zoom <= 1 ? this.currentRenderParams().outWidth : 0);
  }

  refreshIncluded() {
    for (const [idx, row] of this.rows) {
      row.check.classList.toggle('included', !this.state.excluded.has(idx));
    }
    this.updateMergeBar();
  }

  /** True when scores should be computed inside the subject mask (most-recent source wins). */
  subjectIsMask() {
    return this.state.subjectSource === 'mask' && !!this.session.subjectMask;
  }

  refreshScores() {
    this.diffScores = new Map();
    this.alignScores = new Map();
    const useMask = this.subjectIsMask();
    const hasSubject = useMask || this.state.roi;
    for (const f of this.session.comparisonFrames()) {
      if (hasSubject) {
        const d = useMask ? this.session.roiDiffScoreMask(f.idx) : this.session.roiDiffScore(f.idx, this.state.roi);
        if (d != null) this.diffScores.set(f.idx, d);
        const a = useMask ? this.session.alignmentVariationMask(f.idx) : this.session.alignmentVariation(f.idx, this.state.roi);
        if (a != null) this.alignScores.set(f.idx, a);
      }
    }
    // sharpness follows the same subject (mask patches / box patches /
    // whole frame when cleared) — recomputed here, cached by subject key
    // so subject-preserving refreshes (calibration progress, refinement)
    // don't resample (see _refreshSharpnessScores)
    this._refreshSharpnessScores();
    const sharpInfo = this._sharpInfo;
    for (const [idx, row] of this.rows) {
      const d = this.diffScores.get(idx);
      const a = this.alignScores.get(idx);
      row.diffScore.textContent = d != null ? d.toFixed(1) : '–';
      row.diffScore.classList.toggle('none', d == null);
      row.diffScore.title = useMask
        ? 'Mean difference to the reference inside the subject mask (lower = more similar)'
        : 'Mean difference to the reference inside the subject area (lower = more similar)';
      row.alignScore.textContent = a != null ? a.toFixed(2) : '–';
      row.alignScore.classList.toggle('none', a == null);
      row.alignScore.title = useMask
        ? 'Variation of the alignment field inside the subject mask, in level-0 pixels (lower = cleaner mapping)'
        : 'Variation of the alignment field inside the subject area, in level-0 pixels (lower = cleaner mapping)';
      const slog = this.sharpScores.get(idx);
      const showSharp = !!sharpInfo?.usable && slog != null;
      if (showSharp) {
        const ratio = Math.exp(slog / 2);
        row.sharpScore.textContent = `×${ratio.toFixed(2)}`;
        row.sharpScore.classList.remove('none');
        row.sharpScore.title = sharpInfo.mode === 'mask'
          ? `Sharpness ×${ratio.toFixed(2)} (√λmin gradient amplitude vs burst median inside the subject mask = 1.00; higher = sharper; follows the current selection)`
          : sharpInfo.mode === 'box'
            ? `Sharpness ×${ratio.toFixed(2)} (√λmin gradient amplitude vs burst median inside the subject area = 1.00; higher = sharper; follows the current selection)`
            : sharpInfo.mode === 'global'
              ? `Sharpness ×${ratio.toFixed(2)} (√λmin gradient amplitude vs burst median over the whole frame = 1.00; higher = sharper; select a subject to score inside it)`
              : `Sharpness ×${ratio.toFixed(2)} (√λmin gradient amplitude vs burst median = 1.00; load-time ranking; higher = sharper)`;
      } else {
        row.sharpScore.textContent = '–';
        row.sharpScore.classList.add('none');
        row.sharpScore.title = sharpInfo?.hasSubject
          ? 'Sharpness unavailable inside the current selection (too few textured patches to rank)'
          : 'Sharpness ranking unavailable for this burst';
      }
    }
    this.rebuildOrder();
  }

  /**
   * (Re)compute the sharpness column for the CURRENT subject selection,
   * like diff/align: mask subject → coverage-filtered patches inside the
   * mask; box subject → dense patches inside the box; no subject → the
   * whole-frame global grid. Cached by subject render key (mask version /
   * box coords / 'none'), so refreshes that don't change the subject are
   * free; sampling itself is cached per rect/bbox in reference_frame.js.
   * An unscoreable selection (too few textured patches) leaves the column
   * blank ('–') like diff/align — never silently whole-frame numbers.
   * Falls back to the load-time ranking records (framesIn[].sharpness)
   * only when the frame data cannot be sampled at all (fake/test sessions
   * without raw pixels).
   */
  _refreshSharpnessScores() {
    const subj = this.currentSubject();
    const key = this._subjectRenderKey(subj);
    if (key === this._sharpKey && this._sharpInfo) return; // subject unchanged: cached scores still current
    this._sharpKey = key;
    const frames = this.session.framesIn ?? [];
    const mode = subj?.kind === 'mask' ? 'mask' : subj ? 'box' : 'global';
    let analysis = null;
    try {
      if (frames.length >= 2 && frames.every((f) => f?.data && f.width > 0 && f.height > 0)) {
        analysis = subj?.kind === 'mask'
          ? analyzeReferenceSharpness(frames, { mask: subj.mask })
          : subj
            ? analyzeReferenceSharpness(frames, { roi: subj.roi })
            : analyzeReferenceSharpness(frames);
      }
    } catch (err) {
      console.warn('subject sharpness recompute failed — keeping the load-time ranking', err);
      analysis = null;
    }
    this.sharpScores = new Map();
    if (analysis) {
      const usable = mode === 'mask' ? analysis.maskUsed
        : mode === 'box' ? analysis.roiUsed
        : analysis.informativePatchCount >= MIN_INFORMATIVE_PATCHES;
      if (usable) {
        for (const s of analysis.scores) this.sharpScores.set(s.idx, s.logScore);
      }
      this._sharpInfo = { mode, usable, hasSubject: !!subj };
    } else {
      let any = false;
      frames.forEach((f, i) => {
        const s = f?.sharpness;
        if (s && Number.isFinite(s.logScore) && s.logScore !== 0) {
          this.sharpScores.set(i, s.logScore);
          any = true;
        }
      });
      this._sharpInfo = { mode: 'fallback', usable: any, hasSubject: !!subj };
    }
    this._refreshSharpBadge();
  }

  /** Move the 'sharpest' badge to the frame with the highest CURRENT sharpness ratio (reference excluded — it shows REF). */
  _refreshSharpBadge() {
    let sharpestIdx = -1, sharpestRatio = 1.005;
    for (const [idx, logScore] of this.sharpScores ?? []) {
      const r = Math.exp(logScore / 2);
      if (r > sharpestRatio) { sharpestRatio = r; sharpestIdx = idx; }
    }
    for (const f of this.session.frameList) {
      const row = this.rows.get(f.idx);
      if (!row) continue;
      const want = !f.isRef && f.idx === sharpestIdx;
      if (want && !row.sharpBadge) {
        const badge = document.createElement('span');
        badge.className = 'insp-sharpbadge';
        badge.textContent = 'sharpest';
        badge.title = 'Sharpest frame in the current subject area by the structure-tensor metric (√λmin vs burst median) — “Make reference” adopts it';
        row.row.querySelector('.insp-name')?.append(document.createTextNode(' '), badge);
        row.sharpBadge = badge;
      }
      if (!want && row.sharpBadge) {
        row.sharpBadge.remove();
        row.sharpBadge = null;
      }
    }
  }

  rebuildOrder() {
    const order = this.displayIndices();
    for (const idx of order) {
      const row = this.rows.get(idx);
      this.el.frameList.appendChild(row.row);
    }
  }

  updateMergeBar() {
    const included = this.includedFrames().length;
    const total = this.session.frameList.length;
    this.el.mergeText.textContent = included === total
      ? ''
      : 'Unchecked images are excluded from the merge; the inspection reference stays the reference and its alignment is reused.';
    // the single bottom-right action button (main.js) tracks inclusion/subject changes
    this.onMergeStateChange?.();
  }

  /** Normalized subject-area rect (else null) — main.js offers it as the
   *  region for the action menu's one-shot "Download cropped DNG". */
  get subjectRoi() {
    return this.state.roi ? { ...this.state.roi } : null;
  }

  // ------------------------------------------------------------------ events

  bindEvents() {
    const el = this.el;
    // All DOM listeners live on one AbortSignal: the UI is rebuilt on re-inspection
    // against a fresh session, and the persistent toolbar/button elements would
    // otherwise accumulate listeners firing with stale closures (the merge button once
    // re-merged a previous burst with a previous session's alignment grids).
    this.listeners = new AbortController();
    const signal = this.listeners.signal;

    // the render target size is measured from the pane's live box, so a pane size change
    // (hidden → shown, window resize, column drag) needs a re-render at the new size;
    // wrap is flex-sized (not content-sized), so canvas resizes can't feed back into this
    this._lastPaneSize = null;
    this.paneObserver = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      const size = `${Math.round(r.width)}x${Math.round(r.height)}`;
      if (size === this._lastPaneSize) return;
      this._lastPaneSize = size;
      if (!(r.width > 0 && r.height > 0) || this._paneResizeQueued) return;
      // Defer out of the observer callback: re-rendering (and resizing the
      // canvas/holder) synchronously inside it re-triggers this observer in the
      // same frame, which Chrome reports as a "ResizeObserver loop completed
      // with undelivered notifications" error. rAF moves the work past delivery.
      this._paneResizeQueued = true;
      requestAnimationFrame(() => {
        this._paneResizeQueued = false;
        if (!this.aborted) this.scheduleRender();
      });
    });
    this.paneObserver.observe(el.imageWrap);

    // toolbar: mode tabs; the per-mode display controls live in the gear
    // popover (wired below) so the toolbar is identical in every tab
    el.modes.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-mode]');
      if (btn) this.setMode(btn.dataset.mode);
    }, { signal });
    el.alignShared.addEventListener('change', () => {
      this.state.alignShared = el.alignShared.checked;
      this.refreshToolbar();
      this.scheduleRender();
    }, { signal });
    el.alignScale.addEventListener('input', () => {
      this.state.alignManualScale = Number(el.alignScale.value);
      this.refreshToolbar();
      this.scheduleRender();
    }, { signal });
    el.stageSlider?.addEventListener('input', () => {
      const max = Number(el.stageSlider.max);
      const v = Number(el.stageSlider.value);
      this.state.alignStage = v >= max ? null : v; // last stop = final displayed alignment
      this._syncStageSlider();
      this.scheduleRender();
    }, { signal });
    el.matchExposure.addEventListener('change', () => {
      this.state.matchExposure = el.matchExposure.checked;
      el.diffShared.disabled = !this.state.matchExposure;
      this.scheduleRender();
    }, { signal });
    el.diffShared.addEventListener('change', () => {
      this.state.diffShared = el.diffShared.checked;
      this.scheduleRender();
    }, { signal });
    el.diffGain.addEventListener('input', () => {
      this.state.diffGain = Number(el.diffGain.value);
      el.diffGainLabel.textContent = `gain ${this.state.diffGain.toFixed(1)}`;
      this.scheduleRender();
    }, { signal });
    el.srGamma.addEventListener('change', () => {
      this.state.srDiagGamma = el.srGamma.checked;
      this.scheduleRender(); // main view + thumbnails both re-render via the param/key change
    }, { signal });
    el.backdrop?.addEventListener('change', () => {
      this.state.transparencyBackdrop = el.backdrop.value;
      try { localStorage.setItem('bpw.transparencyBackdrop', el.backdrop.value); } catch { /* ignore */ }
      this.refreshToolbar(); // holder backdrop class + menu visibility follow immediately
      this.scheduleRender(); // reference/ignore change the pixels, not just the CSS
      // Leaving 'ignore' re-enables mask warming for neighbour scrubs.
      if (el.backdrop.value !== 'ignore') {
        this.session?.prefetchPhotoNeighbors?.(this.state.selectedIdx, this.state.mode, this.currentSubject(), this._lastScrubDir, this._currentCropRectPx(), { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction }, this.state.zoom <= 1 ? this.currentRenderParams().outWidth : 0);
      }
    }, { signal });
    el.hfDisplay?.addEventListener('change', () => {
      this.state.hfDisplayMode = el.hfDisplay.value;
      try { localStorage.setItem('bpw.hfDisplayMode', el.hfDisplay.value); } catch { /* ignore */ }
      this.scheduleRender();
    }, { signal });
    el.viewOverlayKind?.addEventListener('change', () => {
      this.state.overlayKind = el.viewOverlayKind.value;
      try { localStorage.setItem('bpw.overlayKind', el.viewOverlayKind.value); } catch { /* ignore */ }
      this.refreshToolbar();
      this.drawOverlay(); // kicks the async bitmap load; redraws when it lands
    }, { signal });
    el.viewOverlayStrength?.addEventListener('input', () => {
      this.state.overlayStrength = Number(el.viewOverlayStrength.value) / 100;
      if (el.viewOverlayStrengthVal) el.viewOverlayStrengthVal.textContent = `${el.viewOverlayStrength.value}%`;
      try { localStorage.setItem('bpw.overlayStrength', String(this.state.overlayStrength)); } catch { /* ignore */ }
      this.drawOverlay(); // strength is just the overlay canvas's globalAlpha — no re-render
    }, { signal });
    // subject box color: the select is the source of truth; restore the persisted choice
    try {
      const saved = localStorage.getItem('bpw.subjectBoxColor');
      if (saved) el.roiColor.value = saved;
    } catch { /* storage unavailable (file:// etc.) */ }
    if (!el.roiColor.value) el.roiColor.value = 'white'; // saved value wasn't one of the options
    el.roiColor.addEventListener('change', () => {
      try { localStorage.setItem('bpw.subjectBoxColor', el.roiColor.value); } catch { /* ignore */ }
      this.drawOverlay();
    }, { signal });
    // box/mask color menus live in the settings popover (gear button);
    // outside-click or Escape closes it
    const setColorPopoverOpen = (open) => {
      if (!el.colorPopover) return;
      el.colorPopover.hidden = !open;
      el.colorSettings?.setAttribute('aria-expanded', String(open));
    };
    el.colorSettings?.addEventListener('click', () => {
      setColorPopoverOpen(el.colorPopover?.hidden === true);
    }, { signal });
    document.addEventListener('pointerdown', (e) => {
      if (el.colorPopover && !el.colorPopover.hidden
        && !el.colorPopover.contains(e.target) && !el.colorSettings?.contains(e.target)) {
        setColorPopoverOpen(false);
      }
    }, { signal });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && el.colorPopover && !el.colorPopover.hidden) {
        setColorPopoverOpen(false);
        e.stopImmediatePropagation(); // don't also clear the subject (main key handler below)
      }
    }, { signal });
    // per-tab display controls + transparency/overlay settings live in the
    // gear popover (constant toolbar across tabs — no image shift when
    // switching modes); each row's visibility follows the current tab
    // same toggle/outside-click/Escape pattern as the color popover above
    const setViewSettingsOpen = (open) => {
      if (!el.viewSettingsPopover) return;
      el.viewSettingsPopover.hidden = !open;
      el.viewSettingsBtn?.setAttribute('aria-expanded', String(open));
    };
    el.viewSettingsBtn?.addEventListener('click', () => {
      setViewSettingsOpen(el.viewSettingsPopover?.hidden === true);
    }, { signal });
    document.addEventListener('pointerdown', (e) => {
      if (el.viewSettingsPopover && !el.viewSettingsPopover.hidden
        && !el.viewSettingsPopover.contains(e.target) && !el.viewSettingsBtn?.contains(e.target)) {
        setViewSettingsOpen(false);
      }
    }, { signal });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && el.viewSettingsPopover && !el.viewSettingsPopover.hidden) {
        setViewSettingsOpen(false);
        e.stopImmediatePropagation();
      }
    }, { signal });

    // refinement panel expand/collapse (persisted): expanded = refinement
    // mode on (Box-tool click-to-seed + finished-area runs); collapsed
    // disables click-to-seed
    el.refinePanelHead?.addEventListener('click', () => {
      this.setRefinePanelOpen(!this.state.refinePanelOpen);
    }, { signal });
    el.meshPanelHead?.addEventListener('click', () => {
      this.setMeshPanelOpen(!this.state.meshPanelOpen);
    }, { signal });
    // mesh warp controls: warp list/new/delete, pointer tools, and
    // the ACTIVE warp's feather/smoothness sliders (debounced re-apply)
    el.meshWarpList?.addEventListener('change', () => {
      const warp = this.meshWarps.find((w) => w.id === Number(el.meshWarpList.value));
      if (!warp) return;
      this.state.meshActiveId = warp.id;
      this._meshSelPin = { idx: -1, index: -1 };
      this._syncMeshControls();
      this.drawOverlay();
    }, { signal });
    el.meshNew?.addEventListener('click', () => this._addMeshWarp(), { signal });
    el.meshDelete?.addEventListener('click', () => this._deleteMeshWarp(), { signal });
    el.meshTools?.querySelectorAll('button[data-mtool]').forEach((b) => {
      b.addEventListener('click', () => this.setMeshTool(b.dataset.mtool), { signal });
    });
    el.meshFeather?.addEventListener('input', () => {
      const warp = this._activeMeshWarp();
      if (warp) warp.featherTiles = Math.round(Number(el.meshFeather.value));
      this._meshParamsChanged();
    }, { signal });
    el.meshSmooth?.addEventListener('input', () => {
      const warp = this._activeMeshWarp();
      if (warp) warp.smoothness = Number(el.meshSmooth.value);
      this._meshParamsChanged();
    }, { signal });
    el.meshClear?.addEventListener('click', () => this.clearMeshWarp(), { signal });
    el.meshSaveState?.addEventListener('click', () => this.saveStateJson(), { signal });
    el.histUndo?.addEventListener('click', () => { void this.undo(); }, { signal });
    el.histRedo?.addEventListener('click', () => { void this.redo(); }, { signal });
    el.meshOptimize?.addEventListener('click', () => { void this._optimizeMeshPins(); }, { signal });
    el.meshFineTune?.addEventListener('change', () => {
      this.state.meshFineTune = !!el.meshFineTune.checked;
      try { localStorage.setItem('bpw.meshFineTune', this.state.meshFineTune ? '1' : '0'); } catch { /* ignore */ }
    }, { signal });
    this._syncMeshControls();
    el.robustPanelHead?.addEventListener('click', () => {
      this.setRobustPanelOpen(!this.state.robustPanelOpen);
    }, { signal });
    el.selectPanelHead?.addEventListener('click', () => {
      this.setSelectPanelOpen(!this.state.selectPanelOpen);
    }, { signal });
    // segment-refinement sliders (persisted; band changes redraw the overlay)
    const segInput = (elm, apply) => elm?.addEventListener('input', () => {
      apply(Number(elm.value));
      this._segRefineChanged();
    }, { signal });
    segInput(el.segStrength, (v) => { this.state.segRefine.strength = v; });
    segInput(el.segRadius, (v) => { this.state.segRefine.radius = Math.round(v); });
    segInput(el.segBand, (v) => { this.state.segRefine.band = Math.round(v); });
    segInput(el.segSigma, (v) => { this.state.segRefine.sigma = v; });
    el.segShowBand?.addEventListener('change', () => {
      this.state.segRefine.showBand = el.segShowBand.checked;
      this._segRefineChanged();
      this.drawOverlay();
    }, { signal });
    // panel Run button: discrete auto-seeded run on the current refine
    // area (only reachable while the panel is expanded)
    el.segRun?.addEventListener('click', () => {
      if (!this.refining) this._runRefinement(null);
    }, { signal });
    // subject selection tools (Select panel AND Refinement panel clones —
    // shared subjectTool state, synced by refreshToolbar): Box / Lasso /
    // SlimSAM / Paint / Erase for the one shared subject selection.
    el.subjectTools?.querySelectorAll('button[data-tool]').forEach((b) => {
      b.addEventListener('click', () => this.setSubjectTool(b.dataset.tool), { signal });
    });
    el.refineTools?.querySelectorAll('button[data-tool]').forEach((b) => {
      b.addEventListener('click', () => this.setSubjectTool(b.dataset.tool), { signal });
    });
    // brush size sliders (one per panel, all linked to state.brush.size,
    // persisted; cursor redraws live) + robustness hardness. While a slider
    // is being dragged the pointer is over the panel, not the image, so
    // _cursor is null (pointerleave cleared it) and the image canvas cannot
    // draw at the mouse (it is outside that canvas's box) — _brushSliding
    // instead shows a screen-space circle centered on the actual mouse
    // (_showBrushCursorPreview), resized live; released on pointerup, or
    // after a short idle delay for keyboard/programmatic input.
    const brushSlideEnd = () => {
      this._brushPointerDown = false;
      if (this._brushSlideTimer) { clearTimeout(this._brushSlideTimer); this._brushSlideTimer = null; }
      if (!this._brushSliding) return;
      this._brushSliding = false;
      this._hideBrushCursorPreview();
      this.drawOverlay();
    };
    window.addEventListener('pointerup', brushSlideEnd, { signal });
    window.addEventListener('pointercancel', brushSlideEnd, { signal });
    window.addEventListener('blur', brushSlideEnd, { signal });
    window.addEventListener('pointermove', (e) => {
      this._mouseClient = { x: e.clientX, y: e.clientY };
      if (this._brushSliding) this._showBrushCursorPreview();
    }, { signal });
    const brushInput = (elm, apply) => {
      if (!elm) return;
      elm.addEventListener('pointerdown', (e) => {
        this._brushPointerDown = true;
        this._brushSliding = true;
        if (e.clientX || e.clientY) this._mouseClient = { x: e.clientX, y: e.clientY };
        if (this._brushSlideTimer) { clearTimeout(this._brushSlideTimer); this._brushSlideTimer = null; }
        this._showBrushCursorPreview();
      }, { signal });
      elm.addEventListener('input', () => {
        apply(Number(elm.value));
        this._brushSliding = true;
        this._brushChanged();
        this._showBrushCursorPreview();
        if (!this._brushPointerDown) {
          if (this._brushSlideTimer) clearTimeout(this._brushSlideTimer);
          this._brushSlideTimer = setTimeout(() => {
            this._brushSlideTimer = null;
            this._brushSliding = false;
            this._hideBrushCursorPreview();
            if (!this.aborted) this.drawOverlay();
          }, 1200);
        }
      }, { signal });
    };
    brushInput(el.brushSize, (v) => { this.state.brush.size = v / 100; });
    brushInput(el.refineBrushSize, (v) => { this.state.brush.size = v / 100; });
    brushInput(el.robustBrushSize, (v) => { this.state.brush.size = v / 100; });
    brushInput(el.meshBrushSize, (v) => { this.state.brush.size = v / 100; });
    brushInput(el.brushHard, (v) => { this.state.brush.hardness = v / 100; });
    this._syncBrushControls();
    // robustness editing tools (only visible in the Robustness tab)
    el.robustTools?.querySelectorAll('button[data-rtool]').forEach((b) => {
      b.addEventListener('click', () => this.setRobustTool(b.dataset.rtool), { signal });
    });
    el.robustIncludeSeg?.querySelectorAll('button[data-rinclude]').forEach((b) => {
      b.addEventListener('click', () => this.setRobustInclude(b.dataset.rinclude === '1'), { signal });
    });
    // apply-to scope segmented controls (per panel, persisted)
    el.robustScopeSeg?.querySelectorAll('button[data-rscope]').forEach((b) => {
      b.addEventListener('click', () => this.setRobustScope(b.dataset.rscope), { signal });
    });
    el.refineScopeSeg?.querySelectorAll('button[data-fscope]').forEach((b) => {
      b.addEventListener('click', () => this.setRefineScope(b.dataset.fscope), { signal });
    });
    // mask tint color ('hide' hides only the tint; scoring keeps using the mask)
    if (el.maskColor) el.maskColor.value = this.state.maskColor;
    el.maskColor?.addEventListener('change', () => {
      const c = el.maskColor.value;
      this.state.maskColor = (MASK_TINTS[c] || c === 'hide' || c === 'dots') ? c : 'red';
      try { localStorage.setItem('bpw.maskColor', this.state.maskColor); } catch { /* ignore */ }
      this.drawOverlay();
    }, { signal });
    el.colHead.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-sort]');
      if (!btn) return;
      this.state.sortMode = Number(btn.dataset.sort);
      for (const b of el.colHead.querySelectorAll('button')) b.classList.toggle('active', b === btn);
      this.rebuildOrder();
    }, { signal });
    el.clearRoi.addEventListener('click', () => this.clearSubject(), { signal });
    // re-apply the AF-area-derived subject area (hidden until detection reports one)
    el.setAfRoi.addEventListener('click', () => {
      if (!this.afRoi) return;
      this.setRoi(this.afRoi);
    }, { signal });

    // frame list rows: click = select, cmd-click = toggle in selection, shift-click = range,
    // checkbox = include/exclude (multi-selection follows)
    el.frameList.addEventListener('click', (e) => {
      const rowEl = e.target.closest('.insp-row');
      if (!rowEl) return;
      const idx = Number(rowEl.dataset.idx);
      if (e.target.closest('.insp-check')) {
        this.toggleIncluded(idx);
        return;
      }
      this.rowClicked(idx, e.metaKey || e.ctrlKey, e.shiftKey);
    }, { signal });

    // image area: drag = mark subject area, plain click = nothing (Box tool), double-click = reset zoom
    let drag = null; // {startX, startY, isRoi, liveRect, clickCount}
    let lastClickTime = 0;
    // Generation counter for async fresh-pin creation (the refined-aligner
    // seed may resolve after pointerup): bumped on every pointerdown/up/
    // cancel so a late seed knows whether its pointer is still down.
    let meshPinGen = 0;
    const overlay = el.overlay;
    // Browser context menu: macOS delivers Ctrl+click as a right click, so
    // without this the menu opens over the Ctrl+click straight-line stroke.
    // Suppress it while a brush tool owns the pointer (right-click has no
    // canvas function there); elsewhere the menu stays available.
    overlay.addEventListener('contextmenu', (e) => {
      const robustPaint = this.state.robustTool === 'paint' && !!this._robustCtl();
      const sel = this._selectionEditCtl();
      const selPaint = !this._robustCtl() && (sel?.tool === 'paint' || sel?.tool === 'erase');
      if (robustPaint || selPaint) e.preventDefault();
    }, { signal });
    overlay.addEventListener('pointerdown', async (e) => {
      // macOS Ctrl+click arrives as button=2; treat Ctrl+right-button as the
      // primary button so the straight-line gesture works there too.
      if (e.button !== 0 && !(e.button === 2 && e.ctrlKey)) return;
      try { overlay.setPointerCapture(e.pointerId); } catch { /* synthetic/inactive pointer */ }
      const rect = this.fittedRect();
      const pos = this.overlayPos(e);
      const inside = pos.x >= rect.x && pos.x <= rect.x + rect.w && pos.y >= rect.y && pos.y <= rect.y + rect.h;
      const u = (pos.x - rect.x) / rect.w, v = (pos.y - rect.y) / rect.h;
      // Robustness tab: the pointer edits the displayed frame's robustness
      // override instead of the subject (box/lasso/SlimSAM/paint; target =
      // Include/Exclude toggle, inverted while Alt is held — sync the flag
      // from this event so synthetic/stale key state can't diverge)
      this._robustAlt = e.altKey;
      const robust = inside ? this._robustCtl() : null;
      // No warp by default — but the first explicit pin click / mask stroke
      // IS the user creating one: auto-create here (pointerdown only, never
      // on hover) instead of silently swallowing the gesture.
      if (inside && this.state.meshPanelOpen && !this._activeMeshWarp()) {
        const selIdx = this.state.selectedIdx;
        const pinsOk = this.state.meshTool === 'pins'
          && MESH_EDIT_MODES.includes(this.state.mode)
          && !(this.state.mode === 'merged' && !this.mergedResult)
          && selIdx !== this.session.refIdx && !!this.session.frame(selIdx);
        if (pinsOk || this.state.meshTool !== 'pins') this._addMeshWarp();
      }
      const select = inside ? this._selectionEditCtl() : null;
      const mesh = inside ? this._meshCtl() : null; // pins tool only (mask tools ride `select`)
      // Effective selection tool (mesh mask tools report their own tool via
      // the selection context; subject/refine share state.subjectTool).
      const tool = select?.tool ?? this.state.subjectTool;
      // selection modifier (captured at drag start): Shift = add to the
      // selection, Alt/Option = subtract; defaults per tool (Paint adds,
      // Erase subtracts, Box/Lasso/SlimSAM replace)
      const modOp = e.altKey ? 'subtract' : e.shiftKey ? 'add'
        : tool === 'paint' ? 'add' : tool === 'erase' ? 'subtract' : 'replace';
      if (mesh) {
        // Pin editing owns the pointer: Alt+click on a pin deletes it;
        // clicking elsewhere drops a new pin. What the drag then moves
        // depends on the tab's coordinate space (mesh.kind):
        //  - 'puppet' (Warped/Difference): the pin's comparison-frame
        //    material point (compX/compY = ref + absolute target shift)
        //    stays fixed; its reference end follows the hand.
        //  - 'ref' (Alignment/Reference/Merged, all reference-space):
        //    only the reference anchor follows the hand; the shift is
        //    left exactly as it was.
        //  - 'original' (input space): the reference anchor stays fixed
        //    and the hand sets the shift (material point = cursor input
        //    position, medoid registration included) — the inverse of
        //    puppet. A fresh pin seeds its anchor by inverting the
        //    ORIGINAL alignment field (selected aligner, pre-mesh) at the
        //    clicked material point — and its shift from that same field
        //    for the other kinds — so dropping a pin starts exactly on the
        //    original alignment (no visible change until dragged, modulo
        //    the TPS-through-targets approximation elsewhere in the mask).
        const W = this.session.width, H = this.session.height;
        this.session.ensureMeshBase(mesh.idx);
        const pins = this._meshWarpPins(mesh.warp);
        const hit = this._meshHitPin(pos, rect);
        if (e.altKey && hit >= 0) {
          pins.splice(hit, 1);
          this._meshSelPin = { idx: mesh.idx, index: -1 };
          drag = { meshHandled: true };
          this._meshApplyScope({ final: true, historyLabel: 'delete pin' });
        } else {
          let pinIdx = hit, compX, compY;
          // dragMed is the starting frame's original-alignment medoid
          // (sensor px): Original-tab drags freeze the medoid registration
          // at this value (live, it would chase the pin's own field and
          // amplify the hand motion), and Original-tab creation converts
          // through it. Pin targets themselves are per-frame absolutes.
          const dragMed = this._meshOriginalMedoidSensor(mesh.idx);
          if (mesh.kind === 'original') {
            // Freeze the medoid registration for the whole drag (session-
            // level, so the Original RENDER stops re-registering as the
            // pin's field moves the live medoid — see freezeMedoidShift).
            const ds = this.session.tileInfo.downscale;
            this.session.freezeMedoidShift(mesh.idx, dragMed[0] / ds, dragMed[1] / ds);
          }
          if (hit >= 0) {
            const p = pins[hit];
            // the material point from THIS frame's absolute target
            const t = this._meshEnsurePinTarget(p, mesh.idx);
            compX = p.u * W + t.dx;
            compY = p.v * H + t.dy;
          } else {
            // Fresh pin: anchor from the click (inverting the ORIGINAL
            // field in the Original tab), then seed EVERY frame's target
            // from that frame's own original alignment of the selected
            // aligner at the anchor (pyramid grid, or the refined display
            // grid computed off the pre-mesh base — session.meshOriginal-
            // AlignTexels). The local deformation differs per frame, so
            // each frame seeds from its own shift, not the click frame's.
            // The generation guard tells us whether the pointer is still
            // down when the seed lands: a quick click (down+up inside the
            // await) still drops the pin, just without starting a drag.
            const gen = ++meshPinGen;
            const seedTexels = await this.session.meshOriginalAlignTexels(mesh.idx);
            if (!this.aborted) {
              let au, av;
              if (mesh.kind === 'original') {
                const [mx, my] = dragMed;
                const matX = clamp(u, 0, 1) * W + mx, matY = clamp(v, 0, 1) * H + my;
                // invert the original field: ref ≈ material − origShift(ref)
                let gu = clamp(matX / W, 0, 1), gv = clamp(matY / H, 0, 1);
                for (let k = 0; k < 4; k++) {
                  const b = this.session.meshOriginalShiftAt(mesh.idx, gu, gv, seedTexels);
                  gu = clamp((matX - b[0]) / W, 0, 1);
                  gv = clamp((matY - b[1]) / H, 0, 1);
                }
                au = gu; av = gv;
                compX = matX; compY = matY;
              } else {
                const rf = this._meshRefFracFromDisplay(clamp(u, 0, 1), clamp(v, 0, 1));
                au = clamp(rf.u, 0, 1); av = clamp(rf.v, 0, 1);
              }
              const perFrame = {};
              for (const fidx of this._meshAllIdxs()) {
                const tx = fidx === mesh.idx
                  ? seedTexels : await this.session.meshOriginalAlignTexels(fidx);
                const b = this.session.meshOriginalShiftAt(fidx, au, av, tx);
                perFrame[fidx] = { dx: b[0], dy: b[1] };
              }
              pinIdx = pins.length;
              pins.push({ u: au, v: av, perFrame });
              if (mesh.kind !== 'original') {
                compX = au * W + perFrame[mesh.idx].dx;
                compY = av * H + perFrame[mesh.idx].dy;
              }
              this._meshSelPin = { idx: mesh.idx, index: pinIdx };
              if (gen === meshPinGen) {
                this._meshDraggingPin = { idx: mesh.idx, index: pinIdx };
                this._meshDragMedoid = mesh.kind === 'original' ? dragMed : null;
                drag = { meshPin: true, idx: mesh.idx, pinIdx, kind: mesh.kind, compX, compY, medX: dragMed[0], medY: dragMed[1], startU: clamp(u, 0, 1), startV: clamp(v, 0, 1), fine: !!this.state.meshFineTune };
              } else {
                this.session.clearFrozenMedoid(mesh.idx); // drag already ended (quick click)
                this._meshApplyScope({ final: true, historyLabel: 'add pin' }); // click already ended: stationary pin
              }
            }
          }
          if (hit >= 0) {
            this._meshSelPin = { idx: mesh.idx, index: pinIdx };
            this._meshDraggingPin = { idx: mesh.idx, index: pinIdx };
            this._meshDragMedoid = mesh.kind === 'original' ? dragMed : null;
            drag = { meshPin: true, idx: mesh.idx, pinIdx, kind: mesh.kind, compX, compY, medX: dragMed[0], medY: dragMed[1], startU: clamp(u, 0, 1), startV: clamp(v, 0, 1), fine: !!this.state.meshFineTune };
          }
        }
        this.drawOverlay();
      } else if (robust && robust.tool === 'paint') {
        const started = e.ctrlKey
          ? this._beginStraightLineStroke('robust', u, v)
          : this._beginRobustStroke(u, v);
        drag = { startX: pos.x, startY: pos.y, inside, robustBrush: started, modOp };
      } else if (robust && robust.tool === 'lasso') {
        drag = { startX: pos.x, startY: pos.y, inside: true, robustLasso: true, modOp };
        this._lassoPoints = [{ u, v }];
      } else if (robust) {
        drag = { startX: pos.x, startY: pos.y, isRoi: false, liveRect: null, inside, modOp, robustBox: robust.tool === 'box' };
      } else if (select && (tool === 'paint' || tool === 'erase')) {
        const started = e.ctrlKey
          ? this._beginStraightLineStroke('brush', u, v, modOp === 'subtract', select.target, select.warpId ?? null)
          : this._beginBrushStroke(u, v, modOp === 'subtract', select.target, select.warpId ?? null);
        drag = { startX: pos.x, startY: pos.y, inside, brush: started, modOp };
      } else if (select && tool === 'lasso') {
        drag = { startX: pos.x, startY: pos.y, inside: true, lasso: true, target: select.target, warpId: select.warpId ?? null, modOp };
        this._lassoPoints = [{ u, v }];
      } else if (e.pointerType === 'touch' && this.state.zoom > 1) {
        // Touch pan: with no panel owning the pointer, one finger pans the
        // zoomed image (the overlay has touch-action:none, so native
        // panning never runs; the wrap's scroll handler re-renders around
        // the new area, same as wheel panning). At fit zoom there is
        // nothing to scroll, so the gesture is left to the browser.
        drag = {
          panTouch: true,
          startX: e.clientX, startY: e.clientY,
          sl: el.imageWrap.scrollLeft, st: el.imageWrap.scrollTop,
        };
      } else {
        // Generic press: a subject Box/SlimSAM drag while a subject-editing
        // panel (Select or Refinement) is open — in Refinement a plain Box
        // CLICK additionally seeds a run (see pointerup); otherwise
        // ('none') clicks/drags do nothing at all.
        drag = {
          startX: pos.x, startY: pos.y, isRoi: false, liveRect: null, inside, modOp,
          toolMode: select ? 'subject' : 'none',
        };
      }
      e.preventDefault();
    }, { signal });
    overlay.addEventListener('pointermove', (e) => {
      if (drag?.panTouch) {
        el.imageWrap.scrollLeft = drag.sl - (e.clientX - drag.startX);
        el.imageWrap.scrollTop = drag.st - (e.clientY - drag.startY);
        return;
      }
      const rect = this.fittedRect();
      const pos = this.overlayPos(e);
      const u = (pos.x - rect.x) / rect.w, v = (pos.y - rect.y) / rect.h;
      this._cursor = (u >= 0 && u <= 1 && v >= 0 && v <= 1) ? { u, v } : null;
      if (this.state.overlayKind === 'probInfluence' && this._cursor && !drag) {
        const dbg = this.session.probDebugFor?.(this.state.selectedIdx);
        if (dbg?.conf) {
          const tx = Math.min(dbg.w - 1, Math.floor(u * dbg.w));
          const ty = Math.min(dbg.h - 1, Math.floor(v * dbg.h));
          if (this._probHover?.tx !== tx || this._probHover?.ty !== ty) {
            this._probHover = { tx, ty };
            this.drawOverlay();
          }
        }
      }
      this._updateShiftBadge();
      this._ctrlStroke = (e.ctrlKey && this._cursor) ? { ...this._ctrlStroke } : null; // live Ctrl line-preview flag (endpoints from the hover anchor)
      this._cursorMod = e.altKey ? 'subtract' : e.shiftKey ? 'add' : null;
      this._robustAlt = e.altKey; // Alt inverts the robustness target (see _robustCtl)
      const tool = this.state.subjectTool;
      if (drag?.robustBrush) {
        this._moveRobustStroke(u, v);
        this.drawOverlay();
        return;
      }
      if (drag?.brush) {
        this._moveBrushStroke(u, v);
        this.drawOverlay();
        return;
      }
      if (drag?.meshPin) {
        const warp = this._activeMeshWarp();
        const pins = this._meshWarpPins(warp);
        const p = pins[drag.pinIdx];
        if (p) {
          const cu0 = clamp(u, 0, 1), cv0 = clamp(v, 0, 1);
          // Fine tune (captured at drag start): the effective cursor
          // travels 1/10 of the actual drag from its start point, in
          // every drag kind (puppet/ref/original all consume cu/cv).
          const FINE = 0.1;
          const cu = (drag.fine && drag.startU != null)
            ? clamp(drag.startU + (cu0 - drag.startU) * FINE, 0, 1) : cu0;
          const cv = (drag.fine && drag.startV != null)
            ? clamp(drag.startV + (cv0 - drag.startV) * FINE, 0, 1) : cv0;
          const kind = drag.kind ?? this._meshPinKind();
          if (kind === 'original') {
            // reference anchor fixed; the cursor's input-space material
            // point (display + medoid registration) sets the shift:
            // shift = material − ref (the inverse of the Warped drag).
            // The medoid is the one frozen at drag start (drag.medX/medY):
            // the live value chases this pin's own field (see pointerdown).
            const [mx, my] = (drag.medX != null && drag.medY != null)
              ? [drag.medX, drag.medY] : this._meshOriginalMedoidSensor(drag.idx);
            // drag frame's target only (material − ref, through the
            // medoid frozen at drag start — the registration froze at the
            // same value, so the handle tracks the hand); other frames'
            // targets are untouched
            const t = this._meshEnsurePinTarget(p, drag.idx);
            t.dx = cu * this.session.width + mx - p.u * this.session.width;
            t.dy = cv * this.session.height + my - p.v * this.session.height;
          } else if (kind === 'ref') {
            // reference-space anchor follows the hand (Merged crop mapped
            // back to full-frame fractions); the shift is untouched
            const rf = this._meshRefFracFromDisplay(cu, cv);
            p.u = clamp(rf.u, 0, 1);
            p.v = clamp(rf.v, 0, 1);
          } else {
            // puppet: comp material point fixed (on the drag frame), ref
            // end follows the hand; only the drag frame's target changes —
            // the anchor moves for every frame, other frames' shifts don't
            p.u = cu; p.v = cv;
            const t = this._meshEnsurePinTarget(p, drag.idx);
            t.dx = drag.compX - cu * this.session.width;
            t.dy = drag.compY - cv * this.session.height;
          }
          this._meshApplyScope({});
        }
        this.drawOverlay();
        return;
      }
      if (drag?.lasso || drag?.robustLasso) {
        const pts = this._lassoPoints;
        if (pts && this._cursor) {
          const last = pts[pts.length - 1];
          if (Math.hypot(u - last.u, v - last.v) > 0.002) pts.push({ u, v });
        }
        this.drawOverlay();
        return;
      }
      if (!drag) {
        const robust = this._robustCtl();
        const selCtl = this._selectionEditCtl();
        if (robust) {
          if (robust.tool === 'slimsam' && this._cursor) this._previewSegmentAt(u, v);
          else this.drawOverlay(); // robust brush cursor / +/- badge follows
        } else if (selCtl && (selCtl.tool === 'paint' || selCtl.tool === 'erase')) this.drawOverlay(); // brush cursor follows (subject/refine/mesh-mask)
        else if (selCtl?.tool === 'slimsam' && this._cursor) this._previewSegmentAt(u, v); // hover preview (all selection targets)
        else if (this.state.meshPanelOpen && this.state.meshTool === 'pins' && this._meshPinKind() === 'original' && this._cursor) {
          // Original-tab pin hover: draws the reference patch circle at the
          // hovered pin (see drawOverlay) — track only changes to avoid
          // redrawing on every motion event
          const hit = this._meshHitPin(pos, rect);
          const hov = hit >= 0 ? { idx: this.state.selectedIdx, index: hit } : { idx: -1, index: -1 };
          if (hov.index !== this._meshHoverPin.index || hov.idx !== this._meshHoverPin.idx) {
            this._meshHoverPin = hov;
            this.drawOverlay();
          }
        } else if (this.state.mode === 'warped' && this._cursor) {
          this.drawOverlay(); // warp cursor line follows the hover
        }
        return;
      }
      if (drag.toolMode === 'none') return; // no panel owns the pointer: drags do nothing
      if (!drag.isRoi) {
        if (Math.hypot(pos.x - drag.startX, pos.y - drag.startY) < 4) return;
        drag.isRoi = true;
      }
      drag.liveRect = this.clampToRect(rect, drag.startX, drag.startY, pos.x, pos.y);
      this.drawOverlay(drag.liveRect);
    }, { signal });
    // modifier press/release redraws the +/- cursor badge even without motion;
    // Alt also flips the robustness target live (badge + stats text follow)
    const modKey = (e) => {
      if (e.key !== 'Shift' && e.key !== 'Alt') return;
      this._cursorMod = e.altKey ? 'subtract' : e.shiftKey ? 'add' : null;
      if (e.key === 'Alt') {
        this._robustAlt = e.altKey;
        this.refreshStatsText();
      }
      this.drawOverlay();
    };
    window.addEventListener('keydown', modKey, { signal });
    window.addEventListener('keyup', modKey, { signal });
    window.addEventListener('blur', () => {
      this._robustAlt = false;
      this._cursorMod = null;
      this.drawOverlay();
    }, { signal });
    overlay.addEventListener('pointerleave', () => {
      this._cursor = null;
      this._updateShiftBadge();
      this._cursorMod = null;
      if (this._meshHoverPin.index >= 0) { this._meshHoverPin = { idx: -1, index: -1 }; this.drawOverlay(); }
      if (this._segPreviewActive() || this.state.subjectTool === 'slimsam' || this.state.meshTool === 'slimsam') { this._clearSegPreview(); this.drawOverlay(); }
      else if (this.state.robustTool === 'paint' || this.state.subjectTool === 'paint' || this.state.subjectTool === 'erase'
        || this.state.meshTool === 'paint' || this.state.meshTool === 'erase'
        || this.state.mode === 'warped') this.drawOverlay(); // warped: clears the cursor line
    }, { signal });
    overlay.addEventListener('pointerup', (e) => {
      meshPinGen++; // a still-pending fresh-pin seed lands without a drag
      if (!drag) return;
      if (drag.panTouch) { drag = null; return; } // touch pan: no click/selection semantics
      if (drag.meshPin) {
        this.session.clearFrozenMedoid(drag.idx);
        drag = null;
        this._meshDraggingPin = { idx: -1, index: -1 };
        this._meshDragMedoid = null;
        this._meshApplyScope({ final: true, historyLabel: 'move pin' });
        this.drawOverlay();
        return;
      }
      if (drag.meshHandled) { drag = null; return; } // Alt+click pin delete already applied
      if (drag.toolMode === 'none') { drag = null; return; } // all panels collapsed: clicks do nothing
      if (drag.robustBrush) {
        drag = null;
        this._endRobustStroke(true);
        this.drawOverlay();
        return;
      }
      if (drag.brush) {
        drag = null;
        this._endBrushStroke(true);
        this.drawOverlay();
        return;
      }
      if (drag.lasso || drag.robustLasso) {
        const pts = this._lassoPoints;
        const lassoOp = drag.modOp ?? 'replace';
        const robustLasso = !!drag.robustLasso;
        this._lassoPoints = null;
        if (pts && pts.length > 2) {
          const lassoTarget = drag.target ?? 'subject';
          const lassoWarpId = drag.warpId ?? null;
          drag = null;
          if (robustLasso) this._finishRobustLasso(pts);
          else this._finishLasso(pts, lassoOp, lassoTarget, lassoWarpId);
          this.drawOverlay();
          return;
        }
        drag = { inside: drag.inside }; // plain click: fall through to click actions (double-click zoom reset / refine / SlimSAM)
      }
      const wasDrag = drag.isRoi;
      const live = drag.liveRect;
      const inside = drag.inside;
      const modOp = drag.modOp ?? 'replace';
      const robustBox = drag.robustBox;
      drag = null;
      this.drawOverlay();
      if (wasDrag) {
        if (robustBox) {
          if (live && !roiIsDegenerate(live)) this._applyRobustRect(live);
          return;
        }
        const ctl = this._selectionEditCtl();
        if (!ctl) return; // drags edit a selection only via a selection panel's tools
        // finished a selection-area drag; ignore degenerate rects (>4 px but still tiny).
        // Shift/Alt at drag start made it an add/subtract edit instead of a new box.
        // The edit lands on the panel's target (subject / refine area / mesh mask).
        if (live && !roiIsDegenerate(live)) {
          if (modOp === 'add' || modOp === 'subtract') {
            this._applySelectionBoxOp(live, modOp, ctl.target, ctl.warpId ?? null);
          } else if (ctl.target === 'refine') {
            this._setRefineBox(live);
          } else if (ctl.target === 'mesh') {
            const warp = this.meshWarps.find((w) => w.id === ctl.warpId) ?? this._activeMeshWarp();
            if (warp) this._setMeshMask(warp, { kind: 'box', roi: { ...live } });
          } else {
            this.setRoi(live);
          }
        }
        return;
      }
      if (!inside) return;
      const now = performance.now();
      const isDoubleClick = now - lastClickTime < 400;
      lastClickTime = now;
      if (isDoubleClick) {
        // with click-to-seed active (panel open + Box tool) the double-click is
        // just a second refinement on the same spot (either still running —
        // the refining guard swallows it — or a harmless no-op); zoom reset
        // stays available by collapsing the panel / switching tool
        if (!this._refineClickActive() && !this._robustCtl() && this._selectionEditCtl()) this.setZoom(1);
        return;
      }
      const rect = this.fittedRect();
      const pos = this.overlayPos(e);
      const u = (pos.x - rect.x) / rect.w, v = (pos.y - rect.y) / rect.h;
      const robust = this._robustCtl();
      if (robust && robust.tool === 'slimsam') {
        // apply the fresh hover preview instantly when it matches the click
        if (this._segPreviewSeg && this._segPreviewPos
          && Math.hypot(u - this._segPreviewPos.u, v - this._segPreviewPos.v) < 0.01) {
          const seg = this._segPreviewSeg;
          this._clearSegPreview();
          this._applyRobustCoverage(robust.idx, seg.mask ?? seg.data, seg.width, seg.height, 'SlimSAM segment painted', robust.target);
        } else {
          this._segmentAtRobust(u, v);
        }
        return;
      }
      const editCtl = this._selectionEditCtl();
      if (editCtl?.tool === 'slimsam') {
        // apply the fresh hover preview instantly when it matches the click (replace only;
        // add/subtract go through segmentAt's combine path). The segment lands
        // on the panel's target (subject mask / refine area / mesh warp mask).
        if (modOp === 'replace' && this._segPreviewSeg && this._segPreviewPos
          && Math.hypot(u - this._segPreviewPos.u, v - this._segPreviewPos.v) < 0.01) {
          const seg = this._segPreviewSeg;
          this._clearSegPreview();
          if (editCtl.target === 'refine') {
            this._setRefineMask(seg);
          } else if (editCtl.target === 'mesh') {
            const warp = this.meshWarps.find((w) => w.id === editCtl.warpId) ?? this._activeMeshWarp();
            if (warp) this._setMeshMask(warp, { kind: 'mask', seg });
          } else {
            this.applySubjectMask(seg);
          }
          this.state.refineInfo = `${this._selectionTargetName(editCtl.target)}: coverage ${(seg.coverage * 100).toFixed(1)}%${seg.score != null ? `, score ${seg.score.toFixed(2)}` : ''}`;
          this.refreshStatsText();
          return;
        }
        this.segmentAt(u, v, modOp, editCtl.target, editCtl.warpId ?? null);
        return;
      }
      if (this._refineClickActive()) {
        this.refineAt(u, v);
        return;
      }
      // plain click with the Box tool: nothing (alignment views are subject-medoid-relative)
    }, { signal });
    overlay.addEventListener('pointercancel', () => {
      meshPinGen++;
      const wasMeshPin = !!drag?.meshPin;
      if (wasMeshPin) this.session.clearFrozenMedoid(drag.idx);
      drag = null;
      this._meshDraggingPin = { idx: -1, index: -1 };
      this._meshDragMedoid = null;
      if (wasMeshPin) this._meshApplyScope({ final: true, historyLabel: 'move pin' });
      this._endRobustStroke(false); // discard in-progress robustness stroke
      this._endBrushStroke(false); // discard the in-progress stroke
      this._lassoPoints = null;
      this._cursor = null;
      this._updateShiftBadge();
      this.drawOverlay();
    }, { signal });

    // Wheel-zoom over the image, centered on the cursor. Trackpad pinch arrives
    // as ctrl+wheel events in Chrome/Firefox (and as gesture* events in Safari,
    // handled below) — pinch always zooms (preventDefault also stops the browser
    // page-zoom it would otherwise trigger). A plain wheel zooms only with the
    // "Scroll wheel zooms" option on (mouse compatibility); off, it is left to
    // the browser: the wrap pans a zoomed image, the page scrolls at fit.
    // Registered on the overlay too: it covers the wrap as a sibling (not a
    // child), so wheel events over the viewer land on it, not the wrap.
    // Safari's pinch wheel deltas are fractional and far smaller than Chrome's —
    // if its gesture events ever don't fire, the ctrl+wheel fallback needs a
    // much larger gain there to reach the same zoom speed.
    const isSafari = /Safari\/\d/.test(navigator.userAgent) && !/Chrome|Chromium|CriOS|Edg\//.test(navigator.userAgent);
    let gestureActive = false; // a Safari gesture* pinch is in flight (see below)
    let previewAnchor = null; // {vx, vy} viewport-px pinch/cursor point of the active preview
    let zoomPreviewGen = 0; // bumped per preview start/clear; invalidates pending async preview upgrades
    // ---- shared zoom preview (gesture pinch + wheel zoom) ----
    // Both preview via a compositor CSS transform of the holder about the
    // cursor/pinch point (no layout, no renders start), and commit the real
    // zoom once: at gestureend for gestures, after a 150ms settle for wheel.
    // Per-event setZoom renders (JS box-average of the visible window) are
    // what made wheel zoom laggy in Chrome; the transform is ~free per event.
    // The overlay strokes are NOT transformed (a transform can only scale the
    // already-clipped viewport snapshot — box edges outside at preview start
    // would stay invisible until commit); instead drawOverlay redraws them
    // each change at the prospective geometry, so edges leaving/entering the
    // viewport appear/disappear live.
    const clearZoomPreview = () => {
      zoomPreviewGen++;
      previewAnchor = null;
      el.holder.style.transform = '';
      el.holder.style.backgroundSize = '';
      el.holder.style.backgroundPosition = '';
      el.overlay.style.transform = '';
      el.previewCanvas.style.display = 'none';
      el.canvas.style.visibility = '';
      // release the (potentially large) preview backing store
      if (el.previewCanvas.width > 1) { el.previewCanvas.width = 1; el.previewCanvas.height = 1; }
    };
    // `mid` = current pinch/cursor client point ({x, y} or null): when it
    // has translated since the preview started, the transform also carries
    // that translation (translate() scale() about the start anchor), so
    // the content point caught at preview start stays under the moving
    // point throughout — otherwise the commit (pinchTo) lands it there
    // with a visible snap at gestureend/settle.
    const applyZoomPreview = (prospective, baseZoom, suffix = '', mid = null) => {
      if (baseZoom == null || prospective == null) return;
      const ratio = prospective / baseZoom;
      let dx = 0, dy = 0;
      if (previewAnchor && mid && Number.isFinite(mid.x) && Number.isFinite(mid.y)) {
        const r = el.imageWrap.getBoundingClientRect();
        dx = (mid.x - r.left) - previewAnchor.vx;
        dy = (mid.y - r.top) - previewAnchor.vy;
      }
      el.holder.style.transform = (dx || dy)
        ? `translate(${dx}px, ${dy}px) scale(${ratio})` : `scale(${ratio})`;
      // The holder transform defeats background-attachment:fixed window-
      // locking (the pattern re-anchors to the holder box and scales with
      // it). Counter-scale the checker tile (48/ratio) and shift its phase
      // so a tile origin lands on a viewport multiple of 48: the grid the
      // transparent preview pixels reveal stays window-fixed throughout
      // the gesture and doesn't jump at commit. (Fractional tiles AA their
      // boundaries slightly — verified in Chrome.) The anchor's viewport
      // position includes the preview translation (dx, dy).
      if (previewAnchor && el.imageWrap.classList.contains('checkerboard')) {
        const { cx, cy, hx, hy } = previewAnchor;
        const ax = hx + cx + dx, ay = hy + cy + dy;
        const kx = Math.round(ax / 48), ky = Math.round(ay / 48);
        el.holder.style.backgroundSize = `${48 / ratio}px ${48 / ratio}px`;
        el.holder.style.backgroundPosition =
          `${cx + (kx * 48 - ax) / ratio}px ${cy + (ky * 48 - ay) / ratio}px`;
      }
      // overlay: redraw strokes at the prospective geometry (see above)
      if (previewAnchor) {
        const wrap = el.imageWrap;
        const full = this.fittedRect();
        const rect = { x: full.x - wrap.scrollLeft, y: full.y - wrap.scrollTop, w: full.w, h: full.h };
        this.drawOverlay(null, {
          x: previewAnchor.vx + (rect.x - previewAnchor.vx) * ratio + dx,
          y: previewAnchor.vy + (rect.y - previewAnchor.vy) * ratio + dy,
          w: rect.w * ratio,
          h: rect.h * ratio,
        });
      }
      // the prospective-zoom readout is a debug affordance: only churn the
      // badge during previews when debug views are enabled (otherwise it
      // keeps showing the last committed zoom)
      if (this.state.debugViews) {
        el.zoomBadge.hidden = false;
        el.zoomBadge.textContent = `${this.formatZoomPercent(prospective)}${suffix}`;
      }
    };
    // Set transform origins for a preview anchored at (clientX, clientY), and
    // at cropped zoom swap in the cached fit-size bitmap (synchronously, a
    // few-MP putImageData) so scaling down doesn't reveal black holder area
    // beyond the crop window. On a cache miss the crop canvas previews as-is.
    const startZoomPreview = (e) => {
      const gen = ++zoomPreviewGen;
      const r = el.imageWrap.getBoundingClientRect();
      const vx = e.clientX - r.left, vy = e.clientY - r.top;
      const cx = vx + el.imageWrap.scrollLeft - el.holder.offsetLeft;
      const cy = vy + el.imageWrap.scrollTop - el.holder.offsetTop;
      el.holder.style.transformOrigin = `${cx}px ${cy}px`;
      // cx/cy = anchor in holder-local px; hx/hy = holder's untransformed
      // top-left in browser-viewport px (anchor viewport px = hx+cx) — the
      // counter-scaled checker phase in applyZoomPreview needs both.
      previewAnchor = {
        vx, vy, cx, cy,
        hx: r.left + el.holder.offsetLeft - el.imageWrap.scrollLeft,
        hy: r.top + el.holder.offsetTop - el.imageWrap.scrollTop,
      };
      if (this._renderedCrop) {
        const subject = this.currentRenderParams().subject;
        const bitmap = this.session.cachedFitBitmap(this.state.mode, this.state.selectedIdx, subject,
          this.state.mode === 'warped' ? this.state.alignStage : null);
        if (bitmap) {
          const pc = el.previewCanvas;
          const full = this.fullCssSize();
          pc.width = bitmap.width;
          pc.height = bitmap.height;
          const pctx = pc.getContext('2d');
          const putPreview = (rgba) => pctx.putImageData(new ImageData(rgba, bitmap.width, bitmap.height), 0, 0);
          // Opacity tabs (Original/Warped are the modes with a cached fit
          // bitmap): modulate the low-res preview's alpha like the committed
          // render, or the transparency holes vanish for the whole preview.
          // Sync via the session's mask peek (the just-shown render populated
          // it); on a cache miss show opaque now and upgrade in place when
          // the mask arrives, if this preview is still the active one.
          const backdrop = this.state.transparencyBackdrop;
          const wantsOpacity = OPACITY_MODES.includes(this.state.mode) && this.state.algorithm !== 'lkr'
            && backdrop !== 'ignore';
          let peeked = null;
          if (wantsOpacity) {
            try {
              peeked = this.session.peekMask?.(this.state.selectedIdx,
                this.state.algorithm, this.state.noiseReduction) ?? null;
            } catch { peeked = null; }
          }
          let initial = peeked ? this._opacityRgbaWithMask(bitmap, null, peeked) : bitmap.rgba;
          let composited = false;
          if (peeked && backdrop === 'reference') {
            // sync composite over the reference fit bitmap when it is cached;
            // otherwise the async upgrade below renders it (fit params)
            let refFit = null;
            try { refFit = this.session.cachedFitBitmap(this.state.mode, this.session.refIdx, subject); } catch { refFit = null; }
            if (refFit && refFit.width === bitmap.width && refFit.height === bitmap.height) {
              initial = this._compositeOverBitmap(initial, refFit);
              composited = true;
            }
          }
          putPreview(initial);
          pc.style.width = `${Math.round(full.w)}px`;
          pc.style.height = `${Math.round(full.h)}px`;
          pc.style.display = 'block';
          el.canvas.style.visibility = 'hidden';
          if (wantsOpacity && (!peeked || (backdrop === 'reference' && !composited))) {
            const fitParams = { ...this.currentRenderParams(), crop: null, outWidth: bitmap.width, outHeight: bitmap.height };
            this._applyRobustnessOpacity(bitmap, null, this.state.selectedIdx, fitParams)
              .then((upgraded) => {
                if (upgraded !== bitmap.rgba && zoomPreviewGen === gen
                  && pc.style.display === 'block' && !this.aborted) putPreview(upgraded);
              })
              .catch(() => {});
          }
        }
      }
    };
    // Wheel-zoom burst state: target zoom accumulates per tick into the
    // preview; the real setZoom commits after the wheel settles.
    let wheelPreview = null; // {targetZoom, anchor:{clientX,clientY}, frac, timer}
    const commitWheelPreview = () => {
      if (!wheelPreview) return;
      const { targetZoom, anchor, baseZoom, frac } = wheelPreview;
      wheelPreview = null;
      clearZoomPreview();
      // a programmatic setZoom meanwhile (double-click reset, buttons) supersedes the burst
      if (!this.aborted && this.state.zoom === baseZoom && targetZoom !== this.state.zoom) {
        // pinchTo from the burst-start fractions: lands exactly where the
        // (translated) preview showed, even if the cursor moved mid-burst
        if (frac) this.pinchTo(frac, targetZoom, anchor.clientX, anchor.clientY);
        else this.setZoom(targetZoom, anchor);
      }
    };
    const applyWheelZoom = (e, factor) => {
      if (wheelPreview && this.state.zoom !== wheelPreview.baseZoom) {
        clearTimeout(wheelPreview.timer);
        wheelPreview = null;
        clearZoomPreview();
      }
      if (!wheelPreview) {
        startZoomPreview(e);
        wheelPreview = {
          baseZoom: this.state.zoom, targetZoom: this.state.zoom,
          anchor: { clientX: e.clientX, clientY: e.clientY },
          frac: this.contentFractionsAt(e.clientX, e.clientY), timer: null,
        };
      }
      wheelPreview.targetZoom = clamp(wheelPreview.targetZoom * factor, 1, 64);
      wheelPreview.anchor = { clientX: e.clientX, clientY: e.clientY };
      applyZoomPreview(wheelPreview.targetZoom, this.state.zoom, '', { x: e.clientX, y: e.clientY });
      clearTimeout(wheelPreview.timer);
      wheelPreview.timer = setTimeout(commitWheelPreview, 150);
    };
    const onWheel = (e) => {
      // Normalize to px first (Firefox mouse wheels report deltaMode=1
      // lines, ~3/notch — unnormalized, the zoom gains below made a notch
      // worth ~0.5%). Same normalization as the scroll-to-scroll branch.
      const dyPx = e.deltaMode === 1 ? e.deltaY * 16
        : e.deltaMode === 2 ? e.deltaY * el.imageWrap.clientHeight : e.deltaY;
      if (e.ctrlKey) {
        e.preventDefault();
        // During a Safari gesture, the gesture stream (below) drives the zoom
        // absolutely; concurrent ctrl+wheel events must not fight it (their
        // increments would be wiped by the next gesturechange — and with
        // Safari's tiny deltas that made pinch feel far too slow).
        if (gestureActive) return;
        // pinch deltas are small and frequent; gentler gain than notch steps,
        // clamped per event so a coarse delta can't jump the zoom
        const factor = clamp(Math.exp(-dyPx * (isSafari ? 0.015 : 0.010)), 1 / 1.4, 1.4);
        applyWheelZoom(e, factor);
      } else if (this.state.scrollToZoom) {
        e.preventDefault();
        const factor = Math.exp(-dyPx * 0.0015);
        applyWheelZoom(e, factor);
      } else {
        // Scroll-to-scroll: pan the wrap ourselves. The overlay covers the wrap
        // as a sibling outside the scroller, so a native wheel's nearest
        // scrollable ancestor is the PAGE — the default would scroll the page,
        // not the image. Apply the delta to the wrap (deltaMode-normalized);
        // preventDefault only if the wrap actually moved — at its edge in that
        // direction, or when the image fits, fall through to page scroll.
        let dx = e.deltaX, dy = e.deltaY;
        if (e.shiftKey && !dx) { dx = dy; dy = 0; }
        if (e.deltaMode === 1) { dx *= 16; dy *= 16; } // lines → px
        else if (e.deltaMode === 2) { dx *= el.imageWrap.clientWidth; dy *= el.imageWrap.clientHeight; } // pages
        const beforeX = el.imageWrap.scrollLeft, beforeY = el.imageWrap.scrollTop;
        el.imageWrap.scrollLeft += dx;
        el.imageWrap.scrollTop += dy;
        if (el.imageWrap.scrollLeft !== beforeX || el.imageWrap.scrollTop !== beforeY) e.preventDefault();
      }
    };
    el.imageWrap.addEventListener('wheel', onWheel, { passive: false, signal });
    el.overlay.addEventListener('wheel', onWheel, { passive: false, signal });
    // Safari trackpad pinch: proprietary gesture events with a cumulative scale
    // (1 at gesturestart) — the authoritative path there. preventDefault stops
    // page zoom. Listened for at DOCUMENT CAPTURE, filtered to the viewer rect:
    // recorded real Safari pinches are document-targeted (~120 gesturechange/
    // sec, scale sweeping 1→4+ in ~300ms on a fast pinch), so element-targeted
    // bubble listeners on the overlay/wrap miss them entirely.
    //
    // Crucially, gesturechange never calls setZoom (layout/scroll/render work
    // ~120×/sec either cancels Safari's gesture recognition mid-pinch or
    // saturates the main thread past event delivery — measured result was
    // ~10% zoom per pinch). Instead it RECORDS the latest scale and shows a
    // live preview via CSS transform only (compositor scale of the holder +
    // overlay about the pinch point — no layout, no renders start), and the
    // real zoom is applied once at gestureend, where the preview is removed
    // and setZoom lands on the same visual geometry. The zoom badge shows the
    // prospective zoom meanwhile. gestureActive suppresses the concurrent
    // ctrl+wheel stream in onWheel.
    //
    // Driver arbitration: iOS Safari fires BOTH touch/pointer events AND
    // gesture* for ONE two-finger pinch. Running both drivers at once
    // (gesture preview transform on top of touch-driven pinchTo layout)
    // double-applies scale/translation — zoom centred off the fingers,
    // worse at high zoom — then snaps at gestureend. So whichever driver
    // starts first owns the gesture: if touch pinch is already live when
    // gesturestart arrives, the gesture stream only preventDefaults
    // (blocks page zoom; the touch driver does the rest, like OSD) while
    // still tracking scale/midpoint for a handover if the touch driver
    // dies mid-gesture (iOS pointercancel). Trackpad pinch produces no
    // touch pointers, so it always takes the gesture path unchanged.
    let gestureStartZoom = null;
    let gestureLatestScale = null;
    let gestureStartFrac = null; // content point under the pinch point at gesturestart (pinchTo commit)
    let gestureLatestMid = null; // latest gesture client point (gestureend coords may be missing/zero)
    let gestureScaleBase = 1; // gesture scale corresponding to gestureStartZoom (recaptured at handover)
    let gestureSuppressed = false; // touch pinch owns this gesture; gesture stream only preventDefaults + tracks
    // Touch-pinch state (declared here, before the gesture handlers that
    // arbitrate against it; handlers below)
    const touchPinch = new Map(); // pointerId -> {x, y} client coords
    let touchPinchStart = null; // {zoom, dist, frac} at the second finger (frac = content point under the midpoint)
    // per-gesture timing diagnostics, appended to the zoom badge at gestureend
    // (first-change latency / first painted frame / worst handler cost) — the
    // evidence for where any pinch start delay lives (delivery vs handler vs paint)
    let gestureStats = null;
    const inViewer = (e) => {
      const r = el.imageWrap.getBoundingClientRect();
      return e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
    };
    const applyGesturePreview = () => {
      if (gestureStartZoom == null || gestureLatestScale == null) return;
      applyZoomPreview(clamp(gestureStartZoom * gestureLatestScale / gestureScaleBase, 1, 64), gestureStartZoom, ' (pinch)', gestureLatestMid);
    };
    const onGestureStart = (e) => {
      if (!inViewer(e)) return;
      e.preventDefault(); // always: blocks the browser's own page zoom
      gestureActive = true;
      gestureLatestScale = Number.isFinite(e.scale) && e.scale > 0 ? e.scale : 1;
      if (Number.isFinite(e.clientX) && Number.isFinite(e.clientY)) gestureLatestMid = { x: e.clientX, y: e.clientY };
      if (touchPinchStart) { gestureSuppressed = true; gestureStats = null; return; } // touch driver owns it (iOS)
      gestureSuppressed = false;
      gestureStats = { t0: performance.now(), firstChange: null, firstFrame: null, changes: 0, rejected: 0, maxHandlerMs: 0 };
      gestureStartZoom = this.state.zoom;
      gestureScaleBase = 1;
      gestureStartFrac = this.contentFractionsAt(e.clientX, e.clientY);
      startZoomPreview(e);
    };
    const onGestureChange = (e) => {
      const h0 = performance.now();
      try {
        if (!inViewer(e)) {
          if (gestureStats) gestureStats.rejected++;
          return;
        }
        if (gestureStartZoom == null && !gestureSuppressed) {
          if (gestureStats) gestureStats.rejected++;
          return;
        }
        e.preventDefault();
        gestureActive = true;
        if (Number.isFinite(e.clientX) && Number.isFinite(e.clientY)) gestureLatestMid = { x: e.clientX, y: e.clientY };
        if (Number.isFinite(e.scale) && e.scale > 0) {
          gestureLatestScale = e.scale;
          if (gestureSuppressed) return; // touch driver owns it; tracked above for handover
          if (gestureStats) {
            gestureStats.changes++;
            if (gestureStats.firstChange == null) {
              gestureStats.firstChange = performance.now() - gestureStats.t0;
              const st = gestureStats;
              requestAnimationFrame(() => { st.firstFrame = performance.now() - st.t0; });
            }
          }
          applyGesturePreview();
        }
      } finally {
        if (gestureStats) {
          gestureStats.maxHandlerMs = Math.max(gestureStats.maxHandlerMs, performance.now() - h0);
        }
      }
    };
    const onGestureEnd = (e) => {
      e.preventDefault();
      gestureActive = false;
      const wasSuppressed = gestureSuppressed;
      gestureSuppressed = false;
      const startZoom = gestureStartZoom;
      const scale = gestureLatestScale;
      const scaleBase = gestureScaleBase;
      const stats = gestureStats;
      const startFrac = gestureStartFrac;
      const latestMid = gestureLatestMid;
      gestureStartZoom = null;
      gestureLatestScale = null;
      gestureStartFrac = null;
      gestureLatestMid = null;
      gestureScaleBase = 1;
      gestureStats = null;
      if (wasSuppressed) return; // touch driver already applied everything live; no preview, no commit
      clearZoomPreview();
      if (startZoom != null && scale != null) {
        // Commit via pinchTo: the content point caught at gesturestart ends
        // under the final pinch point (trackpad: the two coincide; a
        // translated touch pinch keeps its start pixel between the
        // fingers). Prefer the end event's point only when inside the
        // viewer; gestureend coords may be missing/zero in some engines.
        const endMid = (Number.isFinite(e.clientX) && Number.isFinite(e.clientY) && inViewer(e))
          ? { x: e.clientX, y: e.clientY } : latestMid;
        const targetZoom = clamp(startZoom * scale / scaleBase, 1, 64);
        if (startFrac && endMid) this.pinchTo(startFrac, targetZoom, endMid.x, endMid.y);
        else this.setZoom(targetZoom, e);
        if (stats && this.state.debugViews) {
          const fmt = (v) => (v == null ? '–' : Math.round(v));
          el.zoomBadge.textContent += ` g${stats.changes} rej${stats.rejected} first@${fmt(stats.firstChange)}ms frame@${fmt(stats.firstFrame)}ms max${stats.maxHandlerMs.toFixed(1)}ms`;
        }
      }
    };
    document.addEventListener('gesturestart', onGestureStart, { capture: true, passive: false, signal });
    document.addEventListener('gesturechange', onGestureChange, { capture: true, passive: false, signal });
    document.addEventListener('gestureend', onGestureEnd, { capture: true, passive: false, signal });

    // Touchscreen pinch (Pointer Events, touch pointers only): zoom =
    // zoomAtStart × currentFingerDistance / initialFingerDistance, keeping
    // the content point caught between the fingers at pinch start between
    // them as they spread and translate together (pinchTo) — applied live
    // (touch pointer streams are not cancelled by
    // layout changes the way Safari's gesture recognition is). Trackpad
    // pinch never produces these (it is the gesture path above — a recorded
    // Safari trackpad pinch contained zero touch/pointer events), so this is
    // purely additive for touch devices — except on iOS, where touch
    // pinch ALSO produces the gesture* stream above: there the two
    // drivers must arbitrate (see gestureSuppressed). A second finger
    // cancels any ROI drag in progress. (#inspOverlay has touch-action:none in CSS.)
    // (touchPinch/touchPinchStart are declared with the gesture state above.)
    el.overlay.addEventListener('pointerdown', (e) => {
      if (e.pointerType !== 'touch') return;
      touchPinch.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touchPinch.size === 2) {
        const [a, b] = [...touchPinch.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (dist > 0) {
          const cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2;
          // If the gesture driver started first it owns this pinch (the
          // move handler below stays out of its way)
          if (!(gestureActive && !gestureSuppressed)) {
            touchPinchStart = { zoom: this.state.zoom, dist, frac: this.contentFractionsAt(cx, cy) };
          }
          if (drag?.meshPin) this.session.clearFrozenMedoid(drag.idx);
          drag = null; // cancel any single-finger ROI drag
          meshPinGen++;
          this._meshDraggingPin = { idx: -1, index: -1 };
          this._meshDragMedoid = null;
          this.drawOverlay();
        }
      }
    }, { signal });
    el.overlay.addEventListener('pointermove', (e) => {
      if (!touchPinch.has(e.pointerId)) return;
      touchPinch.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touchPinchStart && touchPinch.size >= 2) {
        if (gestureActive && !gestureSuppressed) return; // gesture driver owns it
        const [a, b] = [...touchPinch.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d > 0) {
          // pinchTo (not setZoom about the frozen start midpoint): the
          // content point caught between the fingers at pinch start stays
          // between them as they spread AND translate together
          this.pinchTo(touchPinchStart.frac,
            clamp(touchPinchStart.zoom * d / touchPinchStart.dist, 1, 64),
            (a.x + b.x) / 2, (a.y + b.y) / 2);
        }
      }
    }, { signal });
    const endTouchPinch = (e) => {
      touchPinch.delete(e.pointerId);
      if (touchPinch.size < 2) touchPinchStart = null;
      // Handover: the touch driver died (e.g. iOS pointercancel when
      // Safari recognised the gesture) while a suppressed gesture stream
      // is still live — recapture baselines at the latest gesture
      // point/scale and let the gesture driver take over seamlessly
      // (preview ratio starts at 1, so nothing jumps at the switch).
      if (gestureSuppressed && gestureActive && gestureLatestMid && gestureLatestScale != null) {
        gestureSuppressed = false;
        gestureStats = null;
        gestureStartZoom = this.state.zoom;
        gestureScaleBase = gestureLatestScale;
        gestureStartFrac = this.contentFractionsAt(gestureLatestMid.x, gestureLatestMid.y);
        startZoomPreview({ clientX: gestureLatestMid.x, clientY: gestureLatestMid.y });
      }
    };
    el.overlay.addEventListener('pointerup', endTouchPinch, { signal });
    el.overlay.addEventListener('pointercancel', endTouchPinch, { signal });

    // when zoomed, the canvas covers only the visible crop — pan must re-render around
    // the new area (cheap: pane-sized box-average of the cached full-res develop)
    el.imageWrap.addEventListener('scroll', () => {
      this.positionOverlay();
      this.drawOverlay();   // overlay geometry is viewport-local — redraw at the new offset
      if (this._renderedCrop) this.scheduleRender();
    }, { passive: true, signal });
    // no window-scroll listener needed: the overlay is an in-flow sibling of the
    // wrap (positionOverlay), so page scroll/overscroll moves them together;
    // wrap RESIZES re-render, which repositions through drawOverlay

    // merge / download live on the single bottom-right action button in the merge
    // bar, owned by main.js (its label tracks settings/selection vs the last merge)
    // designate the selected frame as the reference (button + r key)
    el.makeRef.addEventListener('click', () => this.requestReferenceChange(), { signal });
    el.mergedMode.addEventListener('click', () => this.setMode('merged'), { signal });

    // keyboard navigation (only while the inspector is visible and no text input has focus)
    this.keyHandler = (e) => {
      if (this.el.pane.hidden) return;
      const activeEl = document.activeElement;
      const tag = activeEl?.tagName;
      const textEntry = tag === 'TEXTAREA'
        || (tag === 'INPUT' && !['range', 'checkbox', 'radio', 'button', 'submit', 'file'].includes((activeEl.type || '').toLowerCase()));
      // Comprehensive undo/redo (Ctrl/Cmd+Z, Ctrl/Cmd+Shift+Z, Ctrl+Y) — before
      // the modifier early-return below; text fields keep their own undo.
      if (!textEntry && !e.altKey && (e.metaKey || e.ctrlKey)) {
        const k = e.key.toLowerCase();
        if (k === 'z') {
          e.preventDefault();
          void (e.shiftKey ? this.redo() : this.undo());
          return;
        }
        if (k === 'y' && e.ctrlKey) {
          e.preventDefault();
          void this.redo();
          return;
        }
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return; // browser/OS shortcuts: Cmd-R reload, Cmd-W, …
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'Escape') {
        if (this.state.roi) { this.setRoi(null); e.preventDefault(); }
        return;
      }
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const dir = e.key === 'ArrowDown' ? 1 : -1;
        this._scrubHeldDir = dir;
        this.requestSelectionMove(dir);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        this.moveMode(e.key === 'ArrowRight' ? 1 : -1);
      } else if (/^[1-9]$/.test(e.key)) {
        // number keys jump to the nth visible tab (1 = Alignment, 4 = Original, …)
        const tabs = [...this.el.modes.querySelectorAll('button[data-mode]')].filter((b) => !b.hidden);
        const btn = tabs[Number(e.key) - 1];
        if (btn) {
          e.preventDefault();
          this.setMode(btn.dataset.mode);
        }
      } else if (e.key === 'b' || e.key === 'l' || e.key === 's' || e.key === 'p' || e.key === 'e') {
        if (this.state.robustPanelOpen && ROBUST_EDIT_MODES.includes(this.state.mode)) {
          // robustness tools: Box / Lasso / SlimSAM / Paint (no eraser — the
          // include/exclude toggle is the sign; 'e' is a no-op here)
          const t = { b: 'box', l: 'lasso', s: 'slimsam', p: 'paint' }[e.key];
          if (t) this.setRobustTool(t);
        } else if (this.state.meshPanelOpen) {
          // mesh tools: Box / Lasso / SlimSAM / Paint / Erase for the active
          // warp's mask (the Pins tool has no letter shortcut)
          this.setMeshTool({ b: 'box', l: 'lasso', s: 'slimsam', p: 'paint', e: 'erase' }[e.key]);
        } else if (this.state.selectPanelOpen || this.state.refinePanelOpen) {
          // subject tools (Select or Refinement panel expanded — shared
          // tool state): Box / Lasso / SlimSAM / Paint / Erase
          this.setSubjectTool({ b: 'box', l: 'lasso', s: 'slimsam', p: 'paint', e: 'erase' }[e.key]);
        }
        // all panels those shortcuts belong to are collapsed: keys do nothing
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && this.state.meshPanelOpen && this._meshPinKind()) {
        const sel = this._meshSelPin;
        const warp = this._activeMeshWarp();
        const pins = warp ? this._meshWarpPins(warp) : [];
        if (sel.index >= 0 && sel.index < pins.length) {
          e.preventDefault();
          pins.splice(sel.index, 1);
          this._meshSelPin = { idx: sel.idx, index: -1 };
          this._meshApplyScope({ final: true, historyLabel: 'delete pin' });
          this.drawOverlay();
        }
      } else if (e.key === ' ') {
        e.preventDefault();
        this.toggleIncluded(this.state.selectedIdx);
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        this.requestReferenceChange();
      }
    };
    window.addEventListener('keydown', this.keyHandler, { signal });
    // Releasing ↑/↓ cancels any queued scrub step, so the view settles on
    // the last displayed frame instead of stepping once more.
    window.addEventListener('keyup', (e) => {
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      const dir = e.key === 'ArrowDown' ? 1 : -1;
      if (this._scrubHeldDir === dir) this._scrubHeldDir = 0;
      if (this.pendingMoves === dir) this.pendingMoves = 0;
    }, { signal });
    window.addEventListener('blur', () => {
      this._scrubHeldDir = 0;
      this.pendingMoves = 0;
    }, { signal });
  }

  destroy() {
    if (this.paneObserver) this.paneObserver.disconnect();
    this.listeners?.abort(); // removes every DOM listener bound in bindEvents
    // clear any in-flight gesture preview (the DOM elements outlive this view)
    if (this.el.holder) {
      this.el.holder.style.transform = '';
      this.el.holder.style.backgroundSize = '';
      this.el.holder.style.backgroundPosition = '';
    }
    if (this.el.overlay) this.el.overlay.style.transform = '';
    if (this.el.previewCanvas) {
      this.el.previewCanvas.style.display = 'none';
      if (this.el.previewCanvas.width > 1) { this.el.previewCanvas.width = 1; this.el.previewCanvas.height = 1; }
    }
    if (this.el.canvas) this.el.canvas.style.visibility = '';
    window.removeEventListener('keydown', this.keyHandler); // legacy no-op, kept for safety
    if (this._maskCrawlRaf != null) { cancelAnimationFrame(this._maskCrawlRaf); this._maskCrawlRaf = null; }
    if (this._meshTimer) { clearTimeout(this._meshTimer); this._meshTimer = null; }
    if (this._meshParamTimer) { clearTimeout(this._meshParamTimer); this._meshParamTimer = null; }
    if (this._brushSlideTimer) { clearTimeout(this._brushSlideTimer); this._brushSlideTimer = null; }
    if (this._brushCursorEl) { this._brushCursorEl.remove(); this._brushCursorEl = null; }
    this._relaxPool?.dispose(); this._relaxPool = null; // worker pool ends with the view
    this.aborted = true;
  }

  // ------------------------------------------------------------- state mutations

  /** Designate the selected frame as the reference (no-op for the current reference). */
  requestReferenceChange() {
    if (!this.onReferenceChange || this.aborted) return;
    if (this.state.selectedIdx === this.session.refIdx) return;
    this.onReferenceChange(this.state.selectedIdx);
  }

  /**
   * Carry user decisions over from a previous inspection view (used when the burst is
   * re-aligned against a newly designated reference): frame exclusions, subject area,
   * mode and control settings. The viewed frame is preserved when the reference is
   * unchanged (aligner/depth toggles); on an actual reference change selection
   * resets to the new reference's first comparison frame, as before.
   */
  restoreState(carried) {
    if (!carried) return;
    this._historySuspend++;
    try { this._restoreStateInner(carried); } finally {
      this._historySuspend--;
      this._rebaselineHistory(); // carried-over state is the new baseline, not an edit
    }
  }

  _restoreStateInner(carried) {
    const s = this.state;
    if (carried.excluded) s.excluded = new Set(carried.excluded);
    if (carried.roi !== undefined) {
      s.roi = carried.roi;
      s.roiTouched = !!carried.roiTouched;
      // the new session has no mask of its own (explicit re-reference skips
      // auto-segmentation), so a carried 'mask' source falls back to scoring
      // the carried bbox as a box (subjectIsMask guards on the mask existing)
      s.subjectSource = carried.subjectSource ?? (s.roi ? 'box' : 'none');
      this.el.clearRoi.hidden = !s.roi;
    }
    if (carried.alignShared !== undefined) {
      s.alignShared = carried.alignShared;
      s.alignManualScale = carried.alignManualScale;
      this.el.alignShared.checked = s.alignShared;
      this.el.alignScale.value = s.alignManualScale;
    }
    if (carried.diffShared !== undefined) {
      s.diffShared = carried.diffShared;
      s.diffGain = carried.diffGain;
      s.matchExposure = carried.matchExposure;
      this.el.diffShared.checked = s.diffShared;
      this.el.diffGain.value = s.diffGain;
      this.el.diffGainLabel.textContent = `gain ${s.diffGain.toFixed(1)}`;
      this.el.matchExposure.checked = s.matchExposure;
      this.el.diffShared.disabled = !s.matchExposure;
    }
    if (carried.zoom !== undefined || carried.viewCenter) {
      const z = clamp(Number(carried.zoom) || 1, 1, 64);
      const center = (carried.viewCenter && Number.isFinite(carried.viewCenter.x) && Number.isFinite(carried.viewCenter.y))
        ? { x: clamp(carried.viewCenter.x, 0, 1), y: clamp(carried.viewCenter.y, 0, 1) } : null;
      const alreadyRestoring = !!this._restoreView && !!center
        && Math.abs(this._restoreView.x - center.x) < 1e-9 && Math.abs(this._restoreView.y - center.y) < 1e-9;
      if (!alreadyRestoring && (z !== s.zoom || center)) {
        s.zoom = z;
        if (this.currentBitmap) {
          this.setZoom(z);
          if (center) this._centerViewAt(center);
          this._restoreView = null;
        } else if (center) {
          this._restoreView = center; // applied by the first render (see pumpRenders)
        }
        this.updateZoomBadge();
      }
    }
    if (carried.selectedIdx !== undefined && carried.refIdx === this.session.refIdx
      && this.session.byIdx.has(carried.selectedIdx)) {
      s.selectedIdx = carried.selectedIdx;
      const selArr = carried.selection instanceof Set ? [...carried.selection]
        : (Array.isArray(carried.selection) ? carried.selection : []);
      s.selection = new Set(selArr.filter((i) => this.session.byIdx.has(i)));
      if (!s.selection.has(s.selectedIdx)) s.selection.add(s.selectedIdx);
      s.lastClicked = this.session.byIdx.has(carried.lastClicked) ? carried.lastClicked : carried.selectedIdx;
      this.refreshSelection();
    }
    if (carried.mode && (MODES.includes(carried.mode) || SR_MODES.includes(carried.mode) || EDGE_PRIOR_MODES.includes(carried.mode) || carried.mode === 'merged')) {
      const known = this.modesForAlgorithm();
      s.mode = known.includes(carried.mode) ? carried.mode : known[0];
    }
    this.refreshScores(); // the carried subject area drives all three scores (incl. sharpness)
    this.refreshToolbar();
    this.refreshIncluded();
    this.drawOverlay();
    this.scheduleRender();
  }

  setMode(mode) {
    const known = this.modesForAlgorithm();
    if (!known.includes(mode) || mode === this.state.mode) return;
    this.state.mode = mode;
    this.refreshToolbar();
    this._updateShiftBadge();
    this.scheduleRender();
    // Entering a photo view: warm the neighbours' develops for that mode.
    this.session?.prefetchPhotoNeighbors?.(this.state.selectedIdx, mode, this.currentSubject(), this._lastScrubDir, this._currentCropRectPx(), this.state.transparencyBackdrop === 'ignore' ? null : { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction }, this.state.zoom <= 1 ? this.currentRenderParams().outWidth : 0);
    // keep the active tab in view when the tab strip scrolls (narrow screens)
    this.el.modes.querySelector('button.active')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    // entering the Merged tab flushes a deferred region update: the refinement that
    // queued it happened while another view was up. Runs in the background — the view
    // keeps showing the old merge until the patched image is ready (no blanking).
    if (mode === 'merged' && this.pendingRemerge && this.onRemerge) {
      const rect = this.pendingRemerge;
      this.pendingRemerge = null;
      this.onRemerge(rect);
    }
  }

  /**
   * Merge settings the Robustness (mask) view mirrors — called by main.js when the
   * inspector is created and whenever the algorithm / noise-reduction selects change.
   * Changing either re-renders the mask view and its thumbnails (the render and
   * thumbnail keys include them), so the view always shows the current merge's weights.
   */
  setMergeContext({ algorithm, noiseReduction, plan, srOptions }) {
    if (srOptions !== undefined) this.session?.setSrOptions?.(srOptions);
    this.refreshToolbar(); // HF-display row visibility follows srHfMerge
    if (noiseReduction !== undefined) this.state.noiseReduction = noiseReduction;
    // plan === null means the current UI selection is an invalid combination
    // (planForCurrentSelectionOrNull): keep the last valid algorithm/plan —
    // and with it the display alignment — instead of resetting the views to
    // the seed grids. The merge itself will surface the validation error.
    if (plan) {
      if (algorithm !== undefined) this.state.algorithm = algorithm;
      this.state.plan = plan;
      // Custom plans have no preset enum: the mask view follows the trust
      // provider (its algorithm's mask chain), tabs follow plan.merge.
      if (plan.algorithm === 'custom' && plan.trust) {
        this.state.algorithm = { spatial: 'fast', freqMismatch: 'hq', srRhat: 'sr', lkrIterative: 'lkr', none: 'fast' }[plan.trust] ?? this.state.algorithm;
      }
      // Warped/Alignment views follow the plan's aligner (integer-rounded
      // for float aligners); refresh warped-derived calibration data.
      if (this.session?.setDisplayPlan) {
        const changed = this.session.setDisplayPlan(plan);
        if (changed) {
          this.session.recalibrateAllForDisplayPlan?.()
            .then(() => this.scheduleRender())
            .catch((err) => console.warn('display-plan recalibration failed', err));
        }
      }
    } else if (plan === undefined && algorithm !== undefined) {
      this.state.algorithm = algorithm;
    }
    this.applyAlgorithmModes();
    this.lastThumbKey = null;
    this.scheduleRender();
    this._scheduleStateAutosave();
  }

  /** View modes currently offered: the merged result adds the last tab, and
   *  LK-Reloaded drops the grid-dependent ones while Super-res adds its
   *  per-frame accumulator views (hidden for every other algorithm). */
  modesForAlgorithm(algorithm = this.state.algorithm) {
    // Capability-driven (phase 4): the plan's merge operator decides when a
    // plan is present; presets keep this identical to the algorithm enum.
    const planMerge = this.state.plan?.merge;
    if (planMerge === 'lkr-hqs') algorithm = 'lkr';
    else if (planMerge === 'sr-gather') algorithm = 'sr';
    else if (planMerge) algorithm = 'fast'; // e.g. weighted-average: grid views, no solver/SR tabs
    const known = this.mergedResult ? [...MODES, ...EDGE_PRIOR_MODES, ...LKR_MODES, ...SR_MODES, 'merged'] : [...MODES, ...EDGE_PRIOR_MODES, ...LKR_MODES, ...SR_MODES];
    let modes;
    if (algorithm === 'lkr') {
      // the LK-Reloaded views take the Alignment/Robustness positions: keep
      // the visible tab order (Alignment, Difference, Robustness, Original…)
      // so ←/→ cycling agrees with the tab bar (and the number keys)
      const rest = known.filter((m) => !LKR_HIDDEN_MODES.includes(m) && !LKR_MODES.includes(m) && !SR_MODES.includes(m) && m !== 'merged');
      const diffIdx = rest.indexOf('difference');
      modes = diffIdx >= 0
        ? ['lkr-alignment', ...rest.slice(0, diffIdx + 1), 'lkr-weights', ...rest.slice(diffIdx + 1),
           ...known.filter((m) => m === 'merged')]
        : ['lkr-alignment', 'lkr-weights', ...rest,
           ...known.filter((m) => m === 'merged')];
    } else if (algorithm === 'sr') {
      modes = known.filter((m) => !LKR_MODES.includes(m));
    } else {
      modes = known.filter((m) => !LKR_MODES.includes(m) && !SR_MODES.includes(m));
    }
    // Contribution/Weights/Σ Weights are debug views (settings checkbox)
    return this.state.debugViews ? modes : modes.filter((m) => !DEBUG_MODES.includes(m));
  }

  /** Enable/disable the gated SR diagnostic tabs (settings checkbox, live). */
  setDebugViews(enabled) {
    this.state.debugViews = !!enabled;
    this.applyAlgorithmModes(); // hides/shows the tabs and moves off a gated mode
  }

  /** Plain wheel zooms vs scrolls (settings checkbox, live); pinch always zooms. */
  setScrollToZoom(enabled) {
    this.state.scrollToZoom = !!enabled;
  }

  /** Show/hide the algorithm-specific tabs + manual refinement for the algorithm. */
  applyAlgorithmModes() {
    const planMerge = this.state.plan?.merge;
    const lkr = planMerge ? planMerge === 'lkr-hqs' : this.state.algorithm === 'lkr';
    const sr = planMerge ? planMerge === 'sr-gather' : this.state.algorithm === 'sr';
    for (const b of this.el.modes.querySelectorAll('button')) {
      if (LKR_HIDDEN_MODES.includes(b.dataset.mode)) b.hidden = lkr;
      if (LKR_MODES.includes(b.dataset.mode)) b.hidden = !lkr;
      if (SR_MODES.includes(b.dataset.mode)) {
        b.hidden = !sr || (DEBUG_MODES.includes(b.dataset.mode) && !this.state.debugViews);
      }
      if (EDGE_PRIOR_MODES.includes(b.dataset.mode)) {
        b.hidden = !this.state.debugViews;
      }
    }
    if (lkr && this.state.refinePanelOpen) this.setRefinePanelOpen(false); // manual refinement edits the block grids LKR does not use
    if (lkr && this.state.meshPanelOpen) this.setMeshPanelOpen(false); // mesh warp edits the block grids LKR does not use
    if (lkr && this.state.robustPanelOpen) this.setRobustPanelOpen(false); // robustness overrides are ignored by the closed-loop LKR solver
    if (lkr) {
      if (!this.modesForAlgorithm('lkr').includes(this.state.mode)) this.setMode('lkr-alignment');
      // the solver views describe the LAST merge's frames: if the selected frame
      // was excluded from it, move the selection to a frame that participated
      const merged = this.mergedResult;
      const idxs = merged?.mergeContext?.frameIndices;
      if (idxs && !idxs.includes(this.state.selectedIdx)) {
        const first = this.session.frameList.find((f) => idxs.includes(f.idx) && !f.isRef);
        if (first) {
          this.state.selectedIdx = first.idx;
          this.state.selection = new Set([first.idx]);
          this.state.lastClicked = first.idx;
          this.refreshIncluded();
        }
      }
    } else if (LKR_MODES.includes(this.state.mode)) {
      this.setMode('alignment');
    }
    // leaving the SR algorithm moves off its diagnostics views (like the LKR views above)
    if (!sr && SR_MODES.includes(this.state.mode)) {
      this.setMode(this.mergedResult ? 'merged' : 'alignment');
    }
    // disabling debug views moves off Contribution/Weights/Σ Weights (srflow stays)
    if (!this.state.debugViews && DEBUG_MODES.includes(this.state.mode)) {
      this.setMode(this.mergedResult ? 'merged' : 'alignment');
    }
  }

  moveMode(delta) {
    const known = this.modesForAlgorithm();
    const next = clamp(known.indexOf(this.state.mode) + delta, 0, known.length - 1);
    this.setMode(known[next]);
  }

  /**
   * Hand a finished merge to the inspection view: the burst-level result becomes an
   * extra "Merged" mode (like the Reference view) and the mode is selected (main.js
   * flips the bottom-right action button to "Download DNG" via onMergeStateChange).
   * Re-merging replaces the result.
   */
  setMerged(merged) {
    this.session.mergedResult = merged;
    this.session._mergedCache = null; // invalidate the rendered overview
    // the full-res developed RGB cache is keyed only by 'merged' — without this a
    // re-merge keeps displaying (and re-caching) the PREVIOUS merge's develop, so
    // changed settings / frame selection appeared to have no effect on the tab
    // (the same pair applyMergedPatch invalidates)
    this.session._developCache.delete('merged');
    this.mergedResult = merged;
    this.pendingRemerge = null; // a fresh merge already used the refined grids
    this._meshDirtyRect = null; // (same reason — any unflushed mesh edits are in this merge)
    this.el.mergedMode.hidden = false;
    this.onMergeStateChange?.(); // the action button now offers the DNG download
    if (this.state.mode === 'merged') {
      // setMode() no-ops for the already-active tab, but the data under it changed:
      // force the re-render (nulling the queued key drops any stale queued request,
      // the same pattern applyMergedPatch/refineAt use for in-place data changes)
      this.lastQueuedKey = null;
      this.scheduleRender();
    } else {
      this.setMode('merged');
    }
  }

  /**
   * Apply an AF-area-derived subject area (arrives asynchronously — WASM exiftool run on
   * the reference frame). Ignored when the user has already edited the area themselves
   * or the view is disposed. The detected area is remembered either way, so the
   * "Set subject from autofocus point" button can (re-)apply it later.
   */
  applyAfAreaRoi(roi) {
    this._historySuspend++;
    try { return this._applyAfAreaRoiInner(roi); } finally {
      this._historySuspend--;
      this._rebaselineHistory(); // auto-applied area: baseline, not a user edit
    }
  }

  _applyAfAreaRoiInner(roi) {
    this.afRoi = roi;
    this.el.setAfRoi.hidden = !roi;
    if (!roi || this.aborted) return false;
    if (this.state.roiTouched) return false;
    if (this.subjectIsMask()) {
      // The auto-segmented subject mask (derived from this same AF area) is
      // the most recent subject — keep it (and its bbox as state.roi); scores
      // stay mask-based.
      this.refreshScores();
      this.drawOverlay();
      this.scheduleRender();
      this.updateMergeBar();
      return true;
    }
    this.state.roi = roi;
    this.state.subjectSource = 'box';
    // programmatic update: the user still has not touched the area
    this.el.clearRoi.hidden = false;
    this._subjectVersion++;
    this.refreshScores();
    this.drawOverlay();
    this.scheduleRender();
    this.updateMergeBar();
    return true;
  }

  /**
   * Make a subject mask the effective subject (most-recent-wins): scores and
   * the overlay switch to the mask; state.roi becomes its bbox (crop merge
   * and the box outline follow the bbox). Counts as a user edit unless
   * `fromUser` is false (the auto-segmentation at load goes through the
   * constructor instead, so this is only called for click-to-segment).
   */
  applySubjectMask(seg) {
    if (!seg || this.aborted) return false;
    // Model-produced masks (SlimSAM ~1024px) are lifted to input-frame
    // resolution on adoption: every later mask edit is full-res.
    seg = this._upscaleSegNearest(seg, this.session.width, this.session.height);
    this._bumpSegStateVer(seg); // adopted/edited mask: new committed content
    this.session.subjectMask = seg;
    this.state.subjectSource = 'mask';
    this.state.roiTouched = true; // user edit: block late AF-area results
    this._tintCache.delete(seg);  // rebuild the overlay tint lazily (seg may have been mutated in place)
    this._tintSourceCache?.delete(seg);
    this._maskOutlineCache.delete(seg); // same for the dot-crawl boundary
    this._alphaCache = null;  // subject changed: rebuild the band α grid lazily
    // NOTE: no auto-refine on subject change — refinement runs manually
    // (Refinement panel tools + Refine selection button / Box click-seed).
    if (seg.bbox) this.state.roi = { ...seg.bbox };
    this.el.clearRoi.hidden = !this.state.roi;
    this._subjectVersion++; // mask identity/content changed (paint edits mutate in place)
    this.refreshScores();
    this.drawOverlay();
    this.scheduleRender();
    this.updateMergeBar();
    this.refreshStatsText();
    this._historyCheckpoint('subject mask');
    this._scheduleStateAutosave();
    return true;
  }

  /** Click-to-seed refinement: Refinement panel open with its Box tool —
   *  a plain click inside the subject seeds a biased run (drags draw a new
   *  subject box instead, like the Select panel's Box). */
  _refineClickActive() {
    return this.state.refinePanelOpen && this.state.subjectTool === 'box';
  }

  /** The Refinement panel's refine area as a subject-shaped object for
   *  refineSegmented ({kind:'mask',mask}|{kind:'box',roi}), or null. */
  _refineAreaSubject() {
    const r = this.state.refineSel;
    if (!r) return null;
    return r.kind === 'mask'
      ? { kind: 'mask', mask: r.seg, label: 'refine area' }
      : { kind: 'box', roi: { ...r.roi }, label: 'refine area' };
  }

  /** "Refine selection" button state: greyed out while a refinement is
   *  running or when there is no refine area to run on. */
  _syncRunButton() {
    if (this.el.segRun) this.el.segRun.disabled = this.refining || !this._refineAreaSubject();
  }

  /** Reflect state.refinePanelOpen in the panel DOM (class + toggle glyph/aria). */
  _syncRefinePanel() {
    const open = !!this.state.refinePanelOpen;
    if (this.el.refinePanel) this.el.refinePanel.classList.toggle('collapsed', !open);
    if (this.el.refinePanelHead) this.el.refinePanelHead.setAttribute('aria-expanded', String(open));
    if (this.el.refinePanelToggle) this.el.refinePanelToggle.textContent = open ? '▾' : '▸';
  }

  /**
   * Expand/collapse the refinement panel (persisted). Expanded = refinement
   * mode: the panel's tools draw the refine area; runs happen only on the
   * Refine selection button, a Box click-seed, or when a refine-area edit
   * finishes — opening the panel, moving sliders, switching scope or
   * selecting a frame never runs refinement by itself. Collapsing disables
   * click-to-seed. Neither the subject selection nor the refine area is
   * touched by panel switches.
   */
  setRefinePanelOpen(open) {
    open = !!open;
    if (open === this.state.refinePanelOpen) { this._syncRefinePanel(); return; }
    this.state.refinePanelOpen = open;
    try { localStorage.setItem('bpw.refinePanelOpen', open ? '1' : '0'); } catch { /* ignore */ }
    this._syncRefinePanel();
    if (open && this.state.robustPanelOpen) this.setRobustPanelOpen(false); // mutually exclusive tool panels
    if (open && this.state.selectPanelOpen) this.setSelectPanelOpen(false);
    if (open && this.state.meshPanelOpen) this.setMeshPanelOpen(false);
    if (!open) this._refineFollowUp = false;
    this.refreshStatsText();
  }

  // ----------------------------------------------------------- mesh warp
  // Multiple control-point warps (this.meshWarps), each with its OWN mask
  // (edited by the panel's mask tools — never the subject selection), its
  // own feather/smoothness, and pins [{u, v, perFrame}] sharing one
  // reference-space anchor across frames but carrying PER-FRAME absolute
  // target shifts, each seeded from that frame's own original alignment
  // (local deformation differs per frame); drags change only the drag
  // frame's target (the anchor location is shared). session.applyMeshWarps
  // composes them in list order over the original grid: inside a warp's
  // mask its TPS field overrides the pyramid field; outside, the incoming
  // grid stands.

  /** Reflect state.meshPanelOpen in the panel DOM (class + toggle glyph/aria). */
  _syncMeshPanel() {
    const open = !!this.state.meshPanelOpen;
    if (this.el.meshPanel) this.el.meshPanel.classList.toggle('collapsed', !open);
    if (this.el.meshPanelHead) this.el.meshPanelHead.setAttribute('aria-expanded', String(open));
    if (this.el.meshPanelToggle) this.el.meshPanelToggle.textContent = open ? '▾' : '▸';
  }

  /** Expand/collapse the mesh warp panel (persisted; expanded = pin editing). */
  setMeshPanelOpen(open) {
    open = !!open;
    if (open === this.state.meshPanelOpen) { this._syncMeshPanel(); return; }
    this.state.meshPanelOpen = open;
    try { localStorage.setItem('bpw.meshPanelOpen', open ? '1' : '0'); } catch { /* ignore */ }
    this._syncMeshPanel();
    if (open) {
      if (this.state.robustPanelOpen) this.setRobustPanelOpen(false);
      if (this.state.refinePanelOpen) this.setRefinePanelOpen(false);
      if (this.state.selectPanelOpen) this.setSelectPanelOpen(false);
    }
    if (!open && this._meshTimer) { clearTimeout(this._meshTimer); this._meshTimer = null; }
    if (open) {
      this._syncMeshControls(); // no warp exists until the user presses New / drops a pin
      // Pre-warm the original-alignment seed cache (refined display
      // aligners compute it burst-wide, async) so the first pin click
      // seeds instantly; pin creation awaits it either way.
      void this.session?.meshOriginalAlignTexels(this.state.selectedIdx)?.catch(() => {});
    }
    this._syncMeshInfo();
    this.refreshStatsText();
    this.drawOverlay();
  }

  /** The active warp object, or null when the list is empty. */
  _activeMeshWarp() {
    return this.meshWarps.find((w) => w.id === this.state.meshActiveId) ?? null;
  }

  _newMeshWarpObject() {
    const id = ++this._meshWarpSeq;
    return {
      id, name: `Warp ${id}`,
      mask: null, maskVersion: 0,
      featherTiles: 2, smoothness: 5,
      points: [], // shared across all frames: [{u,v,dx,dy}] ref-space anchor + absolute sensor-px target shift
    };
  }

  _addMeshWarp() {
    const warp = this._newMeshWarpObject();
    this.meshWarps.push(warp);
    this.state.meshActiveId = warp.id;
    this._meshSelPin = { idx: -1, index: -1 };
    this._syncMeshControls();
    this._syncMeshInfo();
    this.drawOverlay();
    return warp;
  }

  _deleteMeshWarp() {
    const active = this._activeMeshWarp();
    if (!active) return;
    this.meshWarps = this.meshWarps.filter((w) => w.id !== active.id);
    this._meshAlphaCache.delete(active.id);
    this.state.meshActiveId = this.meshWarps[0]?.id ?? null;
    this._meshSelPin = { idx: -1, index: -1 };
    this._syncMeshControls();
    // region falls back to earlier warps/base on EVERY frame
    this._meshApplyScope({ final: true, historyLabel: 'delete mesh warp' });
    this.drawOverlay();
  }

  setMeshTool(tool) {
    if (!['pins', 'box', 'lasso', 'slimsam', 'paint', 'erase'].includes(tool)) return;
    this.state.meshTool = tool;
    this._meshHoverPin = { idx: -1, index: -1 };
    if (tool !== 'slimsam') this._clearSegPreview();
    this._syncMeshControls();
    this.refreshStatsText();
    this.drawOverlay();
  }

  /** Commit a new mask for a warp and re-apply (mask edits are final). */
  _setMeshMask(warp, mask) {
    if (!warp) return;
    // same full-res adoption as the subject mask (see applySubjectMask)
    if (mask?.kind === 'mask' && mask.seg) {
      mask.seg = this._upscaleSegNearest(mask.seg, this.session.width, this.session.height);
    }
    warp.mask = mask;
    warp.maskVersion++;
    if (mask?.kind === 'mask') this._bumpSegStateVer(mask.seg); // committed mask content
    // Paint/erase/lasso/combine edits mutate the seg's data IN PLACE (same
    // object): the cached overlay tint (keyed by seg identity) would keep
    // showing the pre-stroke mask — the stroke appears to vanish on release.
    // Invalidate it like applySubjectMask does for the subject seg.
    if (mask?.kind === 'mask') {
      this._tintCache.delete(mask.seg);
      this._tintSourceCache?.delete(mask.seg);
      this._maskOutlineCache.delete(mask.seg);
    }
    this._meshAlphaCache.delete(warp.id);
    this._syncMeshInfo();
    this.drawOverlay();
    // a mask change affects every frame's grid, whichever frame is showing
    this._meshApplyScope({ final: true, historyLabel: 'mesh mask edit', idxs: this.session.comparisonFrames().map((f) => f.idx) });
  }

  _syncMeshControls() {
    const el = this.el;
    const warp = this._activeMeshWarp();
    // warp list (rebuilt when membership/active changed)
    if (el.meshWarpList) {
      const want = this.meshWarps.map((w) => w.id).join(',');
      if (el.meshWarpList.dataset.ids !== want) {
        el.meshWarpList.dataset.ids = want;
        el.meshWarpList.textContent = '';
        for (const w of this.meshWarps) {
          const opt = document.createElement('option');
          opt.value = String(w.id);
          opt.textContent = w.name;
          el.meshWarpList.appendChild(opt);
        }
      }
      if (warp && el.meshWarpList.value !== String(warp.id)) el.meshWarpList.value = String(warp.id);
    }
    if (el.meshDelete) el.meshDelete.disabled = !warp;
    // No warp yet (the default): sliders inert until one exists (the first
    // pin click / mask stroke auto-creates one — see pointerdown — so the
    // tool buttons stay enabled).
    if (el.meshFeather) el.meshFeather.disabled = !warp;
    if (el.meshSmooth) el.meshSmooth.disabled = !warp;
    const feather = warp?.featherTiles ?? 2;
    const smooth = warp?.smoothness ?? 5;
    if (el.meshFeather && Math.round(Number(el.meshFeather.value)) !== feather) el.meshFeather.value = feather;
    if (el.meshFeatherLabel) el.meshFeatherLabel.textContent = `${feather} tiles`;
    if (el.meshSmooth && Math.round(Number(el.meshSmooth.value)) !== Math.round(smooth)) el.meshSmooth.value = Math.round(smooth);
    if (el.meshSmoothLabel) el.meshSmoothLabel.textContent = `${Math.round(smooth)}%`;
    if (el.meshFineTune) el.meshFineTune.checked = !!this.state.meshFineTune;
    el.meshTools?.querySelectorAll('button[data-mtool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.mtool === this.state.meshTool);
    });
    const brushTool = this.state.meshTool === 'paint' || this.state.meshTool === 'erase';
    if (el.meshBrushWrap) el.meshBrushWrap.hidden = !brushTool;
    this._syncMeshInfo();
  }

  _syncMeshInfo() {
    if (!this.el.meshInfo) return;
    const warp = this._activeMeshWarp();
    if (!warp) {
      this.el.meshInfo.textContent = 'no warp — press New';
      if (this.el.meshClear) this.el.meshClear.disabled = true;
      if (this.el.meshOptimize) this.el.meshOptimize.disabled = true;
      return;
    }
    const n = warp.points?.length ?? 0;
    const mask = !warp.mask ? 'no mask — whole frame'
      : warp.mask.kind === 'mask' ? 'mask' : 'box';
    this.el.meshInfo.textContent = `${warp.name}: ${n} pin${n === 1 ? '' : 's'} (all frames) · ${mask}`;
    if (this.el.meshClear) this.el.meshClear.disabled = n === 0;
    if (this.el.meshOptimize) this.el.meshOptimize.disabled = n === 0 || this._meshOptimizing;
  }

  /** The shared pins array of a warp (same list on every frame). */
  _meshWarpPins(warp) {
    if (!warp) return [];
    warp.points ??= [];
    return warp.points;
  }

  /** Every comparison frame: pins are frame-global, so every mesh edit
   *  re-applies to all of them (the reference frame has no grid). */
  _meshAllIdxs() {
    return this.session.comparisonFrames().map((f) => f.idx);
  }

  /** Cached feathered alpha for one warp's mask (null mask = whole frame). */
  _meshAlphaFor(warp) {
    if (!warp?.mask) return null;
    const ti = this.session.tileInfo;
    const maskKey = warp.mask.kind === 'mask'
      ? 'mask'
      : `box:${JSON.stringify(warp.mask.roi)}`;
    const key = `${warp.id}|v${warp.maskVersion}|${maskKey}|f${warp.featherTiles}|${ti.w}x${ti.h}`;
    const hit = this._meshAlphaCache.get(warp.id);
    if (hit?.key === key) return hit.alpha;
    const geom = gridGeomFrom({
      gridW: ti.w, gridH: ti.h, tileSize: ti.tileSize, downscale: ti.downscale,
      frameW: this.session.width, frameH: this.session.height,
      padX: this.session.padX, padY: this.session.padY,
    });
    // subjectCoverageGrid expects {kind:'mask', mask: seg}; warp masks store
    // the seg under `seg` (mirroring refineSel), so wrap it here — passing
    // warp.maskthrough unresolved would yield an all-zero coverage grid.
    const subjLike = warp.mask.kind === 'mask' ? { kind: 'mask', mask: warp.mask.seg } : warp.mask;
    const alpha = meshAlphaGrid(subjectCoverageGrid(subjLike, geom), ti.w, ti.h, warp.featherTiles);
    this._meshAlphaCache.set(warp.id, { key, alpha });
    return alpha;
  }

  /** Debounced recalibration after live drags (scores/thumbs catch up). */
  _meshScheduleRecalibrate(idxs, delay = 250) {
    if (this._meshTimer) clearTimeout(this._meshTimer);
    this._meshTimer = setTimeout(() => {
      this._meshTimer = null;
      this._meshFlushRecalibrate(idxs);
    }, delay);
  }

  async _meshFlushRecalibrate(idxs) {
    for (const idx of idxs) {
      if (this.aborted || this.session.destroyed) return;
      await this.session.recalibrateFrame(idx);
    }
    if (this.aborted) return;
    this.lastThumbKey = null;
    this.refreshScores();
    this.scheduleRender();
    this.onMergeStateChange?.(); // the grids changed: any Merged result is stale
  }

  /**
   * Recompute every comparison frame's grid under ALL warps (in list
   * order; synchronous texel write, recalibration debounced or flushed).
   * Pins share one anchor but carry per-frame absolute targets, picked
   * per frame here (see _meshPointsForFrame). Returns the union rect.
   */
  _meshApplyScope({ final = false, idxs: idxsOverride = null, historyLabel = 'mesh warp edit' } = {}) {
    const idxs = idxsOverride ?? this._meshAllIdxs();
    if (!idxs.length || this.aborted) return null;
    const warps = this.meshWarps.map((w) => ({
      points: null, // filled per frame below (that frame's own targets)
      alphaGrid: this._meshAlphaFor(w),
      lambdaRel: (w.smoothness / 100) * 0.05,
      warp: w,
    }));
    let union = null;
    for (const idx of idxs) {
      const perFrame = warps.map((w) => ({ ...w, points: this._meshPointsForFrame(w.warp, idx) }));
      const r = this.session.applyMeshWarps(idx, perFrame);
      if (r.rect) union = unionSensorRect(union, r.rect);
    }
    if (union) this._meshDirtyRect = unionSensorRect(this._meshDirtyRect, union);
    this.lastThumbKey = null;
    this.lastQueuedKey = null;
    this.scheduleRender();
    this._syncMeshInfo();
    if (final) {
      if (this._meshTimer) { clearTimeout(this._meshTimer); this._meshTimer = null; }
      void this._meshFlushRecalibrate(idxs);
      // Flush the ACCUMULATED union (this apply's own rect is often empty
      // after a live drag — see _meshDirtyRect): queue the Merged region
      // update now, or defer it until the Merged tab is opened.
      const rect = this._meshDirtyRect;
      this._meshDirtyRect = null;
      if (rect && this.mergedResult && this.onRemerge) {
        if (this.state.mode === 'merged') this.onRemerge(rect);
        else this.pendingRemerge = unionSensorRect(this.pendingRemerge, rect);
      }
      if (historyLabel) this._historyCheckpoint(historyLabel);
      this._scheduleStateAutosave();
    } else {
      this._meshScheduleRecalibrate(idxs);
    }
    return union;
  }

  /** Refresh labels after a slider change (debounced re-apply). */
  _meshParamsChanged(reapply = true) {
    const warp = this._activeMeshWarp();
    if (warp) this._meshAlphaCache.delete(warp.id); // feather may have changed
    this._syncMeshControls();
    this.drawOverlay();
    if (!reapply || this.aborted) return;
    if (this._meshParamTimer) clearTimeout(this._meshParamTimer);
    this._meshParamTimer = setTimeout(() => {
      this._meshParamTimer = null;
      if (!this.state.meshPanelOpen || this.aborted) return;
      this._meshApplyScope({ final: true, historyLabel: 'mesh parameters' });
    }, 200);
  }

  /** Remove ALL of the ACTIVE warp's pins (shared list; warp + mask stay)
   *  and re-apply on every frame. */
  clearMeshWarp() {
    const warp = this._activeMeshWarp();
    if (!warp || !warp.points?.length || this.aborted) return;
    warp.points = [];
    this._meshSelPin = { idx: -1, index: -1 };
    this._meshApplyScope({ final: true, historyLabel: 'clear pins' });
  }

  /** Grayscale PNG data URL of a seg mask ({mask|data, width, height};
   *  values >0 inside, normalized 0..255) for the state save. */
  _segPngDataUrl(seg) {
    const data = seg?.mask ?? seg?.data;
    if (!data || !seg.width || !seg.height) return null;
    const n = seg.width * seg.height;
    let max = 0;
    for (let i = 0; i < n; i++) if (data[i] > max) max = data[i];
    const scale = max > 0 && max <= 1 ? 255 : 1;
    const cv = document.createElement('canvas');
    cv.width = seg.width; cv.height = seg.height;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(seg.width, seg.height);
    for (let i = 0; i < n; i++) {
      const g = Math.max(0, Math.min(255, Math.round((data[i] || 0) * scale)));
      const o = i * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = g; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return cv.toDataURL('image/png');
  }

  /** Bump a seg's state version (called at every commit point that mutates
   *  or adopts it): history clone/PNG caches key on it, so unchanged masks
   *  are shared/reused instead of re-cloned/re-encoded per checkpoint. */
  _bumpSegStateVer(seg) {
    if (seg) seg._stateVer = (seg._stateVer || 0) + 1;
  }

  _segPngDataUrlCached(seg) {
    if (!seg) return null;
    const ver = seg._stateVer || 0;
    const hit = this._segPngCache.get(seg);
    if (hit && hit.ver === ver) return hit.png;
    const png = this._segPngDataUrl(seg);
    this._segPngCache.set(seg, { ver, png });
    return png;
  }

  /** Grayscale PNG data URL of a float [0,1] plane (robustness planes). */
  _floatPlanePngDataUrl(data, w, h) {
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < data.length; i++) {
      const g = Math.round(Math.min(1, Math.max(0, data[i] || 0)) * 255);
      const o = i * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = g; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return cv.toDataURL('image/png');
  }

  /** Cached {strengthPng, valuePng} for a robustness override (keyed by its
   *  edit version, bumped at every commit). */
  _robustPlanePngs(ov) {
    const hit = this._robustPngCache.get(ov);
    if (hit && hit.version === ov.version) return hit;
    const out = {
      version: ov.version,
      strengthPng: this._floatPlanePngDataUrl(ov.strength, ov.width, ov.height),
      valuePng: this._floatPlanePngDataUrl(ov.value, ov.width, ov.height),
    };
    this._robustPngCache.set(ov, out);
    return out;
  }

  /** Fresh deep copy of a seg's raster + metadata (snapshot clones and
   *  installs both go through here; the copy keeps whichever data property
   *  the source used, `mask` or `data`). */
  _cloneSegData(seg) {
    if (!seg) return null;
    const src = seg.mask ?? seg.data;
    if (!src || !seg.width || !seg.height) return null;
    const clone = {
      width: seg.width, height: seg.height,
      bbox: seg.bbox ? { ...seg.bbox } : null,
      coverage: seg.coverage ?? null,
      score: seg.score ?? null,
      device: seg.device ?? null,
      chosenIndex: seg.chosenIndex ?? 0,
      candidates: null,
      _stateVer: seg._stateVer || 0,
    };
    if (seg.mask != null && seg.mask === src) clone.mask = Uint8ClampedArray.from(src);
    else clone.data = Uint8ClampedArray.from(src);
    return clone;
  }

  /** Snapshot clone of a live seg, shared across history snapshots while
   *  the seg's state version is unchanged (commits bump it). */
  _cloneSegCached(seg) {
    if (!seg) return null;
    const ver = seg._stateVer || 0;
    const hit = this._segCloneCache.get(seg);
    if (hit && hit.ver === ver) return hit.clone;
    const clone = this._cloneSegData(seg);
    if (clone) this._segCloneCache.set(seg, { ver, clone });
    return clone;
  }

  /** Fresh copy of a snapshot seg for installing live (primed in the clone
   *  cache so an unmutated install is shared by later captures). */
  _cloneSegLive(seg) {
    const clone = this._cloneSegData(seg);
    if (clone) this._segCloneCache.set(clone, { ver: clone._stateVer || 0, clone });
    return clone;
  }

  /** Snapshot of a robustness override (shared while its version holds). */
  _cloneRobustCached(ov) {
    const hit = this._robustCloneCache.get(ov);
    if (hit && hit.version === ov.version) return hit.snap;
    const snap = {
      strength: Float32Array.from(ov.strength), value: Float32Array.from(ov.value),
      width: ov.width, height: ov.height, painted: ov.painted,
      rect: ov.rect ? { ...ov.rect } : null, version: ov.version,
    };
    this._robustCloneCache.set(ov, { version: ov.version, snap });
    return snap;
  }

  /**
   * Sparse refinement overrides of one frame vs its construction-time
   * baseline grid: {indices, values} typed arrays of the tiles whose
   * PRE-MESH base grid (meshBaseTexels ?? texels) differs from the original
   * alignment. This is both the undo-history and the saved-state (v2)
   * representation of segment refinements — absolute texel values, so a
   * fresh inspection + these overrides + the mesh warps reproduces the
   * refined grids. (Refinements made while mesh warps were active modify
   * the mesh-warped grid directly; their delta rides on the meshBase
   * fallback — the common refine-then-warp order is exact.)
   */
  _refinedDelta(idx) {
    const f = this.session.frame?.(idx);
    const base0 = this._baselineGrids.get(idx);
    if (!f || f.isRef || !base0) return null;
    const cur = f.meshBaseTexels ?? f.texels;
    if (!cur || cur.length !== base0.length) return null;
    const indices = [], values = [];
    for (let t = 0; t < base0.length / 2; t++) {
      const dx = cur[2 * t], dy = cur[2 * t + 1];
      if (dx !== base0[2 * t] || dy !== base0[2 * t + 1]) {
        indices.push(t); values.push(dx, dy);
      }
    }
    return { indices: Int32Array.from(indices), values: Float32Array.from(values) };
  }

  /**
   * Capture the full inspector document (the same model buildStateJson
   * serializes): frame inclusion, subject + refine-area selections, mesh
   * warps, robustness paint planes, and refinement overrides. Snapshots
   * are immutable (clones), so history entries can share them freely.
   */
  _captureDocumentState() {
    const s = this.session;
    const robustness = new Map();
    const refinements = new Map();
    for (const f of s.comparisonFrames()) {
      const ov = s.framesIn?.[f.idx]?.robustnessOverride;
      if (ov?.painted) robustness.set(f.idx, this._cloneRobustCached(ov));
      const d = this._refinedDelta(f.idx);
      if (d && d.indices.length) refinements.set(f.idx, d);
    }
    return {
      excluded: [...this.state.excluded],
      subjectSource: this.state.subjectSource,
      roi: this.state.roi ? { ...this.state.roi } : null,
      roiTouched: !!this.state.roiTouched,
      subjectMask: this._cloneSegCached(s.subjectMask),
      refineSel: !this.state.refineSel ? null
        : this.state.refineSel.kind === 'box'
          ? { kind: 'box', roi: { ...this.state.refineSel.roi } }
          : { kind: 'mask', seg: this._cloneSegCached(this.state.refineSel.seg) },
      meshActiveId: this.state.meshActiveId,
      meshWarps: this.meshWarps.map((w) => ({
        id: w.id, name: w.name, featherTiles: w.featherTiles, smoothness: w.smoothness,
        maskVersion: w.maskVersion,
        mask: !w.mask ? null
          : w.mask.kind === 'box' ? { kind: 'box', roi: { ...w.mask.roi } }
          : { kind: 'mask', seg: this._cloneSegCached(w.mask.seg) },
        points: (w.points ?? []).map((p) => ({
          u: p.u, v: p.v,
          perFrame: Object.fromEntries(Object.entries(p.perFrame ?? {})
            .map(([k, t]) => [k, { dx: t.dx, dy: t.dy }])),
        })),
      })),
      robustness,
      refinements,
    };
  }

  /** Cheap content signature of a document snapshot (checkpoint no-op
   *  detection): versions/dims/hashes only, never raster bytes. */
  _documentSignature(snap) {
    if (!snap) return null;
    const segSig = (seg) => seg
      ? `m${seg.width}x${seg.height}@${seg._stateVer || 0}#${seg.coverage ?? ''}:${seg.bbox ? `${seg.bbox.x0},${seg.bbox.y0},${seg.bbox.x1},${seg.bbox.y1}` : ''}:${seg.score ?? ''}`
      : null;
    const deltaSig = (d) => {
      if (!d) return null;
      let h = 5381;
      for (let k = 0; k < d.indices.length; k++) {
        h = (((h * 33) ^ d.indices[k]) >>> 0);
        h = (((h * 33) ^ Math.round(d.values[2 * k] * 1000)) >>> 0);
        h = (((h * 33) ^ Math.round(d.values[2 * k + 1] * 1000)) >>> 0);
      }
      return `${d.indices.length}:${h >>> 0}`;
    };
    return JSON.stringify([
      [...snap.excluded].sort((a, b) => a - b),
      snap.subjectSource, snap.roi, snap.roiTouched, segSig(snap.subjectMask),
      snap.refineSel?.kind ?? null,
      snap.refineSel?.kind === 'box' ? snap.refineSel.roi : segSig(snap.refineSel?.seg),
      snap.meshActiveId,
      snap.meshWarps.map((w) => [w.id, w.name, w.featherTiles, w.smoothness, w.maskVersion,
        !w.mask ? null : w.mask.kind === 'box' ? w.mask.roi : segSig(w.mask.seg), w.points]),
      [...snap.robustness.entries()].map(([idx, ov]) => [idx, ov.version, ov.width, ov.height, ov.painted]),
      [...snap.refinements.entries()].map(([idx, d]) => [idx, deltaSig(d)]),
    ]);
  }

  _syncHistoryButtons() {
    if (this.el.histUndo) this.el.histUndo.disabled = this.aborted || this._historyBusy || this._historyPos <= 0;
    if (this.el.histRedo) this.el.histRedo.disabled = this.aborted || this._historyBusy || this._historyPos >= this._history.length;
  }

  /** Reset history with the current document as the (non-undoable) baseline. */
  _rebaselineHistory() {
    this._history = [];
    this._historyPos = 0;
    try {
      this._lastHistorySnap = this._captureDocumentState();
      this._historySig = this._documentSignature(this._lastHistorySnap);
    } catch (err) {
      console.warn('history baseline capture failed', err);
      this._lastHistorySnap = null; this._historySig = null;
    }
    this._syncHistoryButtons();
  }

  /**
   * Record a history entry at a discrete edit commit point: captures the
   * current document and, when it differs from the last recorded state,
   * pushes {label, before, after} (truncating any redo tail). Called at
   * the tail of every document mutator (inclusion toggle, subject/refine
   * edits, mesh final applies, robustness commits, refinement runs).
   */
  _historyCheckpoint(label) {
    if (this.aborted || this._historySuspend > 0 || this._applyingState || this._historyBusy) return false;
    let snap, sig;
    try {
      snap = this._captureDocumentState();
      sig = this._documentSignature(snap);
    } catch (err) {
      console.warn('history capture failed', err);
      return false;
    }
    if (!snap) return false;
    if (sig === this._historySig) { this._lastHistorySnap = snap; return false; } // no-op commit
    if (!this._lastHistorySnap) { this._lastHistorySnap = snap; this._historySig = sig; return false; }
    this._history.length = this._historyPos; // a new edit forks: drop the redo tail
    this._history.push({ label: label || 'edit', before: this._lastHistorySnap, after: snap, beforeSig: this._historySig, afterSig: sig });
    while (this._history.length > 50) this._history.shift();
    this._historyPos = this._history.length;
    this._lastHistorySnap = snap;
    this._historySig = sig;
    this._syncHistoryButtons();
    return true;
  }

  /**
   * Install a document snapshot (undo/redo): refinements first (pre-mesh
   * base grids), then robustness planes, selections, exclusions, and mesh
   * warps (re-applied over the bases). Everything is cloned out of the
   * snapshot so it stays immutable for the opposite direction.
   */
  async _restoreDocumentState(snap) {
    if (!snap || this.aborted) return false;
    this._applyingState = true; // suppress autosave/checkpoints from the applies below
    this._historySuspend++;
    this._clearSegPreview();
    try {
      const s = this.session;
      // 1. refinement base grids (baseline + sparse overrides)
      for (const f of s.comparisonFrames()) {
        const base0 = this._baselineGrids.get(f.idx);
        if (!base0) continue;
        let grid = base0 instanceof Float32Array ? Float32Array.from(base0) : Int32Array.from(base0);
        const d = snap.refinements.get(f.idx);
        if (d) {
          for (let k = 0; k < d.indices.length; k++) {
            const t = d.indices[k];
            if (t < 0 || 2 * t + 1 >= grid.length) continue;
            grid[2 * t] = d.values[2 * k]; grid[2 * t + 1] = d.values[2 * k + 1];
          }
          if (!(grid instanceof Float32Array)) {
            let allInt = true;
            for (const v of grid) if (!Number.isInteger(v)) { allInt = false; break; }
            if (!allInt) grid = Float32Array.from(grid);
          }
        }
        const curBase = f.meshBaseTexels ?? f.texels;
        let same = !!curBase && curBase.length === grid.length;
        if (same) for (let i = 0; i < grid.length; i++) if (curBase[i] !== grid[i]) { same = false; break; }
        if (!same) { f.texels = grid; s._afterRefinement(f.idx); }
      }
      // 2. robustness overrides
      const robIdxs = new Set(snap.robustness.keys());
      for (const f of s.comparisonFrames()) robIdxs.add(f.idx);
      for (const idx of robIdxs) {
        const rec = s.framesIn?.[idx];
        if (!rec) continue;
        const prev = rec.robustnessOverride;
        const snapOv = snap.robustness.get(idx);
        if (snapOv) {
          rec.robustnessOverride = {
            strength: Float32Array.from(snapOv.strength), value: Float32Array.from(snapOv.value),
            width: snapOv.width, height: snapOv.height, painted: snapOv.painted,
            rect: snapOv.rect ? { ...snapOv.rect } : null,
            version: Math.max(snapOv.version || 0, prev?.version || 0) + 1,
          };
        } else rec.robustnessOverride = null;
        if (prev || snapOv) s.invalidateRobustness?.(idx);
      }
      // 3. subject selection
      s.subjectMask = this._cloneSegLive(snap.subjectMask);
      this.state.subjectSource = snap.subjectSource;
      this.state.roi = snap.roi ? { ...snap.roi } : null;
      this.state.roiTouched = !!snap.roiTouched;
      if (s.subjectMask) {
        this._tintCache.delete(s.subjectMask);
        this._tintSourceCache?.delete(s.subjectMask);
        this._maskOutlineCache.delete(s.subjectMask);
      }
      this._alphaCache = null;
      if (this.el.clearRoi) this.el.clearRoi.hidden = !this.state.roi;
      this._subjectVersion++;
      // 4. refine area (installed directly — no auto-refine run)
      this.state.refineSel = !snap.refineSel ? null
        : snap.refineSel.kind === 'box' ? { kind: 'box', roi: { ...snap.refineSel.roi } }
        : { kind: 'mask', seg: this._cloneSegLive(snap.refineSel.seg) };
      this._alphaCache = null;
      this._syncRunButton();
      // 5. frame inclusion
      this.state.excluded = new Set(snap.excluded);
      this.refreshIncluded();
      // 6. mesh warps (fresh clones; re-applied over the restored bases)
      this.meshWarps = snap.meshWarps.map((w) => {
        this._meshWarpSeq = Math.max(this._meshWarpSeq, w.id);
        return {
          id: w.id, name: w.name, featherTiles: w.featherTiles, smoothness: w.smoothness,
          maskVersion: w.maskVersion || 0,
          mask: !w.mask ? null
            : w.mask.kind === 'box' ? { kind: 'box', roi: { ...w.mask.roi } }
            : { kind: 'mask', seg: this._cloneSegLive(w.mask.seg) },
          points: (w.points ?? []).map((p) => ({
            u: p.u, v: p.v,
            perFrame: Object.fromEntries(Object.entries(p.perFrame ?? {})
              .map(([k, t]) => [k, { dx: t.dx, dy: t.dy }])),
          })),
        };
      });
      this.state.meshActiveId = this.meshWarps.some((w) => w.id === snap.meshActiveId)
        ? snap.meshActiveId : (this.meshWarps[0]?.id ?? null);
      this._meshSelPin = { idx: -1, index: -1 };
      this._meshHoverPin = { idx: -1, index: -1 };
      this._meshAlphaCache.clear();
      this._syncMeshControls();
      this._meshApplyScope({ final: true, historyLabel: null });
      this.lastThumbKey = null;
      this.lastQueuedKey = null;
      this.refreshScores();
      this.refreshToolbar();
      this.drawOverlay();
      this.scheduleRender();
      this.updateMergeBar();
      this.onMergeStateChange?.();
      // the restored grids/planes may differ anywhere: patch the whole
      // Merged view (immediately when shown, deferred otherwise)
      if (this.mergedResult) this.queueMergedRegionUpdate({ x0: 0, y0: 0, x1: s.width, y1: s.height });
      return true;
    } finally {
      this._historySuspend--;
      this._applyingState = false;
    }
  }

  /** Undo the most recent document edit (any inspector mutator). */
  async undo() {
    if (this.aborted || this._historyBusy || this.refining || this._applyingState) return false;
    if (this._historyPos <= 0) return false;
    const entry = this._history[this._historyPos - 1];
    this._historyBusy = true;
    this._syncHistoryButtons();
    try {
      if (!await this._restoreDocumentState(entry.before)) return false;
      this._historyPos--;
      this._lastHistorySnap = entry.before;
      this._historySig = entry.beforeSig;
      this.state.refineInfo = `undid ${entry.label}`;
      this.refreshStatsText();
      this.drawOverlay();
      this._scheduleStateAutosave(); // the autosave follows the undone state
      return true;
    } catch (err) {
      console.warn('undo failed', err);
      return false;
    } finally {
      this._historyBusy = false;
      this._syncHistoryButtons();
    }
  }

  /** Redo the most recently undone document edit. */
  async redo() {
    if (this.aborted || this._historyBusy || this.refining || this._applyingState) return false;
    if (this._historyPos >= this._history.length) return false;
    const entry = this._history[this._historyPos];
    this._historyBusy = true;
    this._syncHistoryButtons();
    try {
      if (!await this._restoreDocumentState(entry.after)) return false;
      this._historyPos++;
      this._lastHistorySnap = entry.after;
      this._historySig = entry.afterSig;
      this.state.refineInfo = `redid ${entry.label}`;
      this.refreshStatsText();
      this.drawOverlay();
      this._scheduleStateAutosave();
      return true;
    } catch (err) {
      console.warn('redo failed', err);
      return false;
    } finally {
      this._historyBusy = false;
      this._syncHistoryButtons();
    }
  }

  /** Serialized seg for the saved state (PNG + scoring metadata). */
  _serializeSeg(seg) {
    if (!seg) return null;
    return {
      width: seg.width, height: seg.height,
      png: this._segPngDataUrlCached(seg),
      score: seg.score ?? null, device: seg.device ?? null, chosenIndex: seg.chosenIndex ?? 0,
    };
  }

  /** Decode a PNG data URL to its red-channel bytes {data, width, height}. */
  async _pngLumaBytes(png) {
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('PNG decode failed'));
      im.src = png;
    });
    const w = img.naturalWidth, h = img.naturalHeight;
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const data = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) data[i] = rgba[i * 4];
    return { data, width: w, height: h };
  }

  /** Rebuild a runtime seg from _serializeSeg output (stats recomputed). */
  async _segFromSerialized(m) {
    if (!m?.png) return null;
    const { data, width, height } = await this._pngLumaBytes(m.png);
    const seg = {
      data, width, height,
      score: m.score ?? null, device: m.device ?? null, chosenIndex: m.chosenIndex ?? 0,
      candidates: null, bbox: null, coverage: null, _stateVer: 1,
    };
    this._recomputeMaskStats(seg);
    return seg;
  }

  /** Float [0,1] plane from a _floatPlanePngDataUrl PNG (nearest if resized). */
  async _floatPlaneFromPng(png, w, h) {
    const { data, width: sw, height: sh } = await this._pngLumaBytes(png);
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const sy = Math.min(sh - 1, Math.floor(((y + 0.5) / h) * sh));
      for (let x = 0; x < w; x++) {
        const sx = Math.min(sw - 1, Math.floor(((x + 0.5) / w) * sw));
        out[y * w + x] = data[sy * sw + sx] / 255;
      }
    }
    return out;
  }

  /**
   * Serializable burst state sufficient to recalculate the pixel data
   * later: input filenames + which frames are checked, the reference
   * frame, merge algorithm + settings (raw select values and the decoded
   * plan), frame dims, every mesh warp (mask as embedded PNG, box ROI,
   * feather/smoothness, pins with per-frame absolute shifts keyed by input
   * index), segment-refinement tile overrides (sparse absolute texels vs
   * the inspection's original alignment grids), per-frame robustness paint
   * planes (8-bit PNGs), and the subject + refine-area selections. NO
   * pixel data, and not included: view state (mode/zoom/panels). v2 adds
   * refinements/robustness/subject/refineArea over v1 (which applyStateJson
   * still reads).
   */
  buildStateJson() {
    const s = this.session;
    const frames = [...s.frameList].sort((a, b) => a.idx - b.idx);
    const inputs = frames.map((f) => {
      const src = s.framesIn?.[f.idx];
      return {
        index: f.idx,
        name: f.name ?? src?.name ?? null,
        included: !this.state.excluded.has(f.idx),
        isReference: !!f.isRef,
        width: src?.width ?? s.width,
        height: src?.height ?? s.height,
      };
    });
    const ref = frames.find((f) => f.isRef);
    const settings = {};
    // Every merge-affecting control (applyStateMergeSettings restores them by
    // id, and runInspection seeds the action button's baseline from them):
    // the SR kernel/DCT/depth toggles and compression included — a state
    // saved without them could not recalculate the same merge later.
    for (const id of ['mergeAlgorithm', 'planAlign', 'planAffineFirst', 'planTrust', 'planMerge', 'planZoom',
                      'noiseReduction', 'tileSize', 'searchDistance', 'refMode', 'srKernelSize', 'lkrPrior',
                      'depthEdgePrior', 'srSlopeRobustness', 'srSlopeK', 'srDisableJacobian', 'srHfMerge', 'srHfBlur', 'srHfKernel', 'srHfWhen', 'srHfRecombine', 'pyramidNcc', 'dngCompression', 'jxlQuality']) {
      const el = document.getElementById(id);
      if (el) settings[id] = el.type === 'checkbox' ? el.checked : el.value;
    }
    const compIdxs = this._meshAllIdxs();
    // Segment-refinement overrides (sparse absolute texels vs the original
    // inspection grids) and robustness paint planes, per comparison frame.
    const refinements = {};
    const robustness = {};
    for (const f of frames) {
      if (f.isRef) continue;
      const d = this._refinedDelta(f.idx);
      if (d && d.indices.length) {
        const tiles = [];
        for (let k = 0; k < d.indices.length; k++) {
          tiles.push(d.indices[k],
            Math.round(d.values[2 * k] * 10000) / 10000,
            Math.round(d.values[2 * k + 1] * 10000) / 10000);
        }
        refinements[String(f.idx)] = { w: s.tileInfo.w, h: s.tileInfo.h, tiles };
      }
      const ov = s.framesIn?.[f.idx]?.robustnessOverride;
      if (ov?.painted) {
        const p = this._robustPlanePngs(ov);
        robustness[String(f.idx)] = {
          width: ov.width, height: ov.height,
          rect: ov.rect ? { ...ov.rect } : null,
          strengthPng: p.strengthPng, valuePng: p.valuePng,
        };
      }
    }
    return {
      format: 'burst-photo-web/state',
      version: 2,
      savedAt: new Date().toISOString(),
      frame: { width: s.width, height: s.height },
      inputs,
      reference: ref ? { index: ref.idx, name: ref.name ?? null } : null,
      merge: {
        algorithm: this.state.algorithm ?? settings.mergeAlgorithm ?? null,
        plan: this.state.plan ?? null,
        settings,
      },
      displayAlign: s.displayPlan?.align ?? null,
      subject: {
        source: this.state.subjectSource,
        roi: this.state.roi ? { ...this.state.roi } : null,
        roiTouched: !!this.state.roiTouched,
        mask: s.subjectMask ? this._serializeSeg(s.subjectMask) : null,
      },
      refineArea: !this.state.refineSel ? null
        : this.state.refineSel.kind === 'box' ? { kind: 'box', roi: { ...this.state.refineSel.roi } }
        : { kind: 'mask', ...this._serializeSeg(this.state.refineSel.seg) },
      refinements,
      // Baseline kind the refinement absolutes are recorded against
      // ('pyramid' for legacy saves without the marker): a seeded session's
      // baseline grids differ from pyramid grids, so cross-kind restores
      // translate by the per-tile delta (see _applyStateJsonInner).
      refinementBaseline: s.seededSessionAlign ?? 'pyramid',
      robustness,
      meshWarps: this.meshWarps.map((w) => ({
        name: w.name,
        featherTiles: w.featherTiles,
        smoothness: w.smoothness,
        mask: !w.mask ? null
          : w.mask.kind === 'box' ? { kind: 'box', roi: { ...w.mask.roi } }
          : { kind: 'mask', width: w.mask.seg.width, height: w.mask.seg.height, png: this._segPngDataUrlCached(w.mask.seg) },
        points: (w.points ?? []).map((p) => {
          const perFrame = {};
          for (const idx of compIdxs) {
            const t = this._meshPinTarget(p, idx);
            perFrame[String(idx)] = { dx: t.dx, dy: t.dy };
          }
          return { u: p.u, v: p.v, perFrame };
        }),
      })),
    };
  }

  /** Per-burst state autosave (IndexedDB, so a Recently-opened burst click
   *  can restore the most recent state — settings, exclusions, warps —
   *  without the user exporting a state file). Triggered from the mesh
   *  final-apply, exclusion toggles and merge-context changes; flushed on
   *  visibilitychange/pagehide. Saves run immediately: measured cost is
   *  dominated by buildStateJson's PNG encode (~2 ms per 0.1 MP mask,
   *  ~200 ms at 24 MP) while the IDB put itself is single-digit ms, and
   *  merge-context triggers are discrete select `change` events, so a
   *  debounce coalesced almost nothing — it only postponed the same encode
   *  into the user's next interaction (and could lose the edit to a fast
   *  navigation). Rapid successive requests still coalesce via the
   *  in-flight guard in _saveBurstState. */
  _scheduleStateAutosave() {
    if (this.aborted || this._applyingState) return;
    if (!this._stateFlushBound) {
      this._stateFlushBound = true;
      const flush = () => { void this._saveBurstState(); };
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') flush();
      });
      window.addEventListener('pagehide', flush);
    }
    void this._saveBurstState();
  }

  _burstStateDb() {
    this._burstStateDbP ??= new Promise((res, rej) => {
      const r = indexedDB.open('bpw-state-load', 1);
      r.onupgradeneeded = () => r.result.createObjectStore('kv');
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    return this._burstStateDbP;
  }

  async _saveBurstState() {
    if (this.aborted || this._applyingState) return;
    if (this._stateSaving) { this._stateAutosavePending = true; return; }
    this._stateSaving = true;
    try {
      const names = [...this.session.frameList].sort((a, b) => a.idx - b.idx)
        .map((f) => f.name).filter(Boolean);
      if (names.length >= 2) {
        const obj = this.buildStateJson();
        const db = await this._burstStateDb();
        await new Promise((res, rej) => {
          const tx = db.transaction('kv', 'readwrite');
          tx.objectStore('kv').put(obj, burstStateKey(names));
          tx.oncomplete = () => res();
          tx.onerror = () => rej(tx.error);
        });
      }
    } catch { /* autosave is best-effort */ } finally {
      this._stateSaving = false;
      if (this._stateAutosavePending) {
        this._stateAutosavePending = false;
        // A save was requested while this put was in flight: run it now —
        // re-debouncing loses it to a fast navigation (stale state in IDB).
        void this._saveBurstState();
      }
    }
  }

  /** Download buildStateJson() as a .json file; returns the object. */
  saveStateJson() {
    const obj = this.buildStateJson();
    const refName = obj.reference?.name;
    const base = refName ? refName.replace(/\.[^.]+$/, '') : 'burst';
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${base}-state.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return obj;
  }

  /** Decode a saved warp mask ({kind:'box',roi} | {kind:'mask',png}) back
   *  to the runtime mask shape (seg from the embedded PNG's luma). */
  async _stateMaskFromJson(mask) {
    if (!mask) return null;
    if (mask.kind === 'box') return { kind: 'box', roi: { ...mask.roi } };
    if (mask.kind === 'mask' && mask.png) {
      const img = await new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error('warp mask PNG decode failed'));
        im.src = mask.png;
      });
      const w = img.naturalWidth, h = img.naturalHeight;
      const cv = document.createElement('canvas');
      cv.width = w; cv.height = h;
      const ctx = cv.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const data = new Uint8ClampedArray(w * h);
      let x0 = w, y0 = h, x1 = -1, y1 = -1;
      for (let i = 0; i < w * h; i++) {
        const v = rgba[i * 4];
        data[i] = v;
        if (v > 0) {
          const x = i % w, y = (i / w) | 0;
          if (x < x0) x0 = x; if (x > x1) x1 = x;
          if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
      }
      const bbox = x1 >= 0
        ? { x0: x0 / w, y0: y0 / h, x1: (x1 + 1) / w, y1: (y1 + 1) / h }
        : { x0: 0, y0: 0, x1: 0, y1: 0 };
      return { kind: 'mask', seg: { data, width: w, height: h, bbox } };
    }
    return null;
  }

  /**
   * Restore a saved state (see buildStateJson) into this fresh inspection:
   * checked frames (exclusions), refinement tile overrides (on the original
   * grids, before any mesh warp), robustness paint planes, subject +
   * refine-area selections, display aligner, and all mesh warps (masks
   * decoded, pins with their per-frame shifts), then re-apply. Merge
   * settings + reference are applied by main.js before/during the
   * inspection itself. v1 states (no refinements/robustness/subject keys)
   * restore those components as absent. The restored document becomes the
   * undo-history baseline (a state load is not itself undoable).
   */
  async applyStateJson(obj) {
    if (!obj || this.aborted) return;
    this._applyingState = true;
    this._historySuspend++;
    try { await this._applyStateJsonInner(obj); } finally {
      this._historySuspend--;
      this._applyingState = false;
      this._rebaselineHistory();
      // The restored state is now the current state: persist it immediately
      // (saves requested during the apply are dropped by the _applyingState
      // guard, and the pagehide flush alone races unload).
      this._scheduleStateAutosave();
    }
  }

  async _applyStateJsonInner(obj) {
    const s = this.session;
    if (Array.isArray(obj.inputs)) {
      this.state.excluded = new Set(obj.inputs.filter((i) => !i.included).map((i) => i.index));
      this.buildFrameList();
      this.onMergeStateChange?.();
    }
    // Segment-refinement overrides on the original grids (before mesh).
    // Overrides are ABSOLUTE texel values against the saving session's
    // baseline kind ('pyramid', or the seeded grids for affineSeed sessions;
    // legacy saves have no marker = pyramid). When the kinds mismatch,
    // translate by the per-tile delta against the saved baseline (recomputed
    // lazily) so the refinement intent lands on this session's baseline
    // instead of mixing two alignments tile-by-tile.
    const refinedChanged = [];
    const savedKind = obj.refinementBaseline ?? 'pyramid';
    const currentKind = s.seededSessionAlign ?? 'pyramid';
    let savedBaseMap = null;
    if (savedKind !== currentKind && obj.refinements && Object.keys(obj.refinements).length) {
      if (savedKind === 'pyramid') {
        savedBaseMap = await s._pyramidSessionTexelsMap();
      } else {
        const orderedIdx = [s.refIdx, ...s.framesIn.map((_, i) => i).filter((i) => i !== s.refIdx)];
        const grids = await computeAffineSeededPyramidGrids(s.gpu, orderedIdx.map((i) => s.framesIn[i]), {
          tileSize: s.tileInfo.tileSize, searchDistance: s.searchDistance,
          gpuAffine: savedKind === 'pyramid+affineSeedGPU',
        });
        savedBaseMap = new Map();
        orderedIdx.forEach((idx, k) => { if (grids[k]) savedBaseMap.set(idx, grids[k].texels); });
      }
    }
    if (obj.refinements && typeof obj.refinements === 'object') {
      for (const [ks, entry] of Object.entries(obj.refinements)) {
        const idx = Number(ks);
        const f = s.frame(idx);
        const base0 = this._baselineGrids.get(idx);
        if (!f || f.isRef || !base0 || !Array.isArray(entry?.tiles)) continue;
        if (entry.w !== s.tileInfo.w || entry.h !== s.tileInfo.h) continue;
        let floatGrid = false;
        for (let k = 0; k + 2 < entry.tiles.length; k += 3) {
          if (!Number.isInteger(entry.tiles[k + 1]) || !Number.isInteger(entry.tiles[k + 2])) { floatGrid = true; break; }
        }
        const grid = (floatGrid || base0 instanceof Float32Array) ? Float32Array.from(base0) : Int32Array.from(base0);
        const savedBase = savedBaseMap?.get(idx) ?? null;
        for (let k = 0; k + 2 < entry.tiles.length; k += 3) {
          const t = entry.tiles[k] | 0;
          if (t < 0 || 2 * t + 1 >= grid.length) continue;
          if (savedBase) {
            grid[2 * t] = base0[2 * t] + (entry.tiles[k + 1] - savedBase[2 * t]);
            grid[2 * t + 1] = base0[2 * t + 1] + (entry.tiles[k + 2] - savedBase[2 * t + 1]);
          } else {
            grid[2 * t] = entry.tiles[k + 1];
            grid[2 * t + 1] = entry.tiles[k + 2];
          }
        }
        f.texels = grid;
        s._afterRefinement(idx);
        refinedChanged.push(idx);
      }
    }
    // Robustness paint planes.
    if (obj.robustness && typeof obj.robustness === 'object') {
      for (const [ks, entry] of Object.entries(obj.robustness)) {
        const idx = Number(ks);
        const rec = s.framesIn?.[idx];
        if (!rec || !entry?.strengthPng || !entry?.valuePng) continue;
        const w = entry.width | 0, h = entry.height | 0;
        if (!w || !h) continue;
        const strength = await this._floatPlaneFromPng(entry.strengthPng, w, h);
        const value = await this._floatPlaneFromPng(entry.valuePng, w, h);
        const prev = rec.robustnessOverride;
        rec.robustnessOverride = {
          strength, value, width: w, height: h, painted: true,
          rect: entry.rect ? { ...entry.rect } : null,
          version: (prev?.version || 0) + 1,
        };
        s.invalidateRobustness?.(idx);
      }
    }
    // Subject selection (installed directly — no auto-refine, no AF override).
    if (obj.subject && typeof obj.subject === 'object') {
      const subj = obj.subject;
      s.subjectMask = subj.mask ? await this._segFromSerialized(subj.mask) : null;
      this.state.subjectSource = subj.source ?? (s.subjectMask ? 'mask' : subj.roi ? 'box' : 'none');
      this.state.roi = subj.roi ? { ...subj.roi } : null;
      this.state.roiTouched = subj.roiTouched !== undefined ? !!subj.roiTouched : true;
      if (s.subjectMask) {
        this._tintCache.delete(s.subjectMask);
        this._tintSourceCache?.delete(s.subjectMask);
        this._maskOutlineCache.delete(s.subjectMask);
      }
      this._alphaCache = null;
      this._subjectVersion++;
      if (this.el.clearRoi) this.el.clearRoi.hidden = !this.state.roi;
    }
    // Refine area (installed directly — restoring it must not auto-run).
    if (obj.refineArea !== undefined) {
      const ra = obj.refineArea;
      if (!ra) this.state.refineSel = null;
      else if (ra.kind === 'box' && ra.roi) this.state.refineSel = { kind: 'box', roi: { ...ra.roi } };
      else if (ra.kind === 'mask') {
        const seg = await this._segFromSerialized(ra);
        this.state.refineSel = seg ? { kind: 'mask', seg } : null;
      }
      this._alphaCache = null;
      this._syncRunButton();
    }
    if (obj.displayAlign && obj.displayAlign !== this.session.displayPlan?.align) {
      this.session.setDisplayPlan({ align: obj.displayAlign });
      try { await this.session.recalibrateAllForDisplayPlan(); } catch { /* scheduleRender still shows seeds */ }
    }
    if (Array.isArray(obj.meshWarps)) {
      this.meshWarps = [];
      for (const w of obj.meshWarps) {
        const warp = this._newMeshWarpObject();
        warp.name = w.name ?? warp.name;
        warp.featherTiles = w.featherTiles ?? warp.featherTiles;
        warp.smoothness = w.smoothness ?? warp.smoothness;
        warp.mask = await this._stateMaskFromJson(w.mask);
        warp.points = (w.points ?? []).map((p) => ({
          u: p.u, v: p.v,
          perFrame: Object.fromEntries(Object.entries(p.perFrame ?? {})
            .map(([k, t]) => [k, { dx: t.dx, dy: t.dy }])),
        }));
        this.meshWarps.push(warp);
      }
      this.state.meshActiveId = this.meshWarps[0]?.id ?? null;
      this._meshSelPin = { idx: -1, index: -1 };
      this._syncMeshControls();
      if (this.meshWarps.length) this._meshApplyScope({ final: true });
    }
    // Refinement overrides changed grids outside any mesh apply: their
    // calibration data must catch up (selected frame awaited).
    if (refinedChanged.length && !obj.meshWarps?.length) {
      const background = [];
      for (const idx of refinedChanged) {
        if (idx === this.state.selectedIdx) await s.recalibrateFrame(idx);
        else background.push(idx);
      }
      if (background.length) this._backgroundRecalibrate(background);
      this.lastThumbKey = null;
      this.lastQueuedKey = null;
    }
    this.refreshScores();
    this.refreshToolbar();
    this.drawOverlay();
    this.scheduleRender();
  }

  /** Rec.709 luma of a developed frame {rgba, width, height} (or null). */
  _devLuma(dev) {
    if (!dev?.rgba || !dev.width || !dev.height) return null;
    const { rgba, width: w, height: h } = dev;
    const out = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      out[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
    }
    return { luma: out, width: w, height: h };
  }

  /**
   * Optimize the active warp's pins by Lucas–Kanade over the whole mask
   * (see optimizePinShifts in mesh_warp.js): per comparison frame, the
   * pins' target shifts are refined so the developed frame warped by the
   * mesh field matches the developed reference across the mask. Anchors
   * stay; the result is re-applied everywhere (and queues the usual
   * Merged region update).
   */
  async _optimizeMeshPins() {
    const warp = this._activeMeshWarp();
    if (!warp?.points?.length || this._meshOptimizing || this.aborted) return;
    this._meshOptimizing = true;
    if (this.el.meshOptimize) this.el.meshOptimize.disabled = true;
    try {
      const ref = this._devLuma((await this.session.photoSource('reference', this.session.refIdx, null))?.dev);
      if (!ref) throw new Error('reference develop unavailable');
      const alpha = this._meshAlphaFor(warp);
      const geom = this.session._meshGeom();
      const ds = this.session.tileInfo.downscale;
      const lambdaRel = ((warp.smoothness ?? 5) / 100) * 0.05;
      for (const idx of this._meshAllIdxs()) {
        if (this.aborted) break;
        const comp = this._devLuma((await this.session.photoSource('original', idx, null))?.dev);
        if (!comp || comp.width !== ref.width || comp.height !== ref.height) continue;
        const ptsL0 = this.session._meshPointsToL0(this._meshPointsForFrame(warp, idx));
        const res = optimizePinShifts({
          refLuma: ref.luma, compLuma: comp.luma, width: comp.width, height: comp.height, geom,
          points: ptsL0, alphaGrid: alpha, baseTexels: this.session.ensureMeshBase(idx), lambdaRel,
        });
        if (!Number.isFinite(res.rmsAfter)) continue;
        res.points.forEach((p, i) => {
          const pin = warp.points[i];
          if (!pin) return;
          const t = this._meshEnsurePinTarget(pin, idx);
          t.dx = p.dx * ds; t.dy = p.dy * ds;
        });
        await new Promise((r) => setTimeout(r, 0)); // yield between frames
      }
      this._meshApplyScope({ final: true, historyLabel: 'optimize pins' });
    } catch (err) {
      console.warn('mesh pin optimization failed', err);
    } finally {
      this._meshOptimizing = false;
      this._syncMeshInfo();
    }
  }

  /**
   * How a pin drag in the current tab moves the pin: 'puppet' | 'ref' |
   * 'original', or null on tabs where pins are shown greyed and inert
   * (Robustness and the diagnostics planes). See the mode lists at the top.
   */
  _meshPinKind(mode = this.state.mode) {
    if (MESH_PUPPET_MODES.includes(mode)) return 'puppet';
    if (MESH_REF_MOVE_MODES.includes(mode)) return 'ref';
    if (MESH_ORIGINAL_MODES.includes(mode)) return 'original';
    return null;
  }

  /** Subject-medoid registration (sensor px) the Original view applies to
   *  `idx`, computed on the ORIGINAL (pre-mesh) alignment — the display-
   *  material offset pin positions in that tab need. */
  _meshOriginalMedoidSensor(idx) {
    const subj = this.currentSubject();
    const f = this.session.frame(idx);
    if (!subj || !f || f.isRef) return [0, 0];
    const tex = this.session.medoidReferenceTexelsCached?.(idx) ?? f.texels;
    const [dx, dy] = this.session.subjectMedoidShift(idx, subj, tex);
    const ds = this.session.tileInfo.downscale;
    return [dx * ds, dy * ds];
  }

  /**
   * A pin's ABSOLUTE target shift for frame `idx` (read-only peek). Pins
   * carry per-frame targets seeded from each frame's OWN original
   * alignment at creation (the local deformation differs per frame, so
   * no single shared shift can seed them all); a drag changes only the
   * drag frame's target — the anchor (u, v) is shared, shifts are not.
   * Legacy/manual pins without perFrame fall back to their shared
   * {dx,dy}.
   */
  _meshPinTarget(p, idx) {
    return p.perFrame?.[idx] ?? { dx: p.dx ?? 0, dy: p.dy ?? 0 };
  }

  /** Ensure `p.perFrame[idx]` exists (mutating) and return it: seeded
   *  from frame idx's own original alignment at the pin via the sync
   *  peek (creation seeds all frames with awaited texels, so this is
   *  only a fallback), or from a legacy shared {dx,dy}. */
  _meshEnsurePinTarget(p, idx) {
    if (!p.perFrame) p.perFrame = {};
    if (!p.perFrame[idx]) {
      if (p.dx != null || p.dy != null) {
        p.perFrame[idx] = { dx: p.dx ?? 0, dy: p.dy ?? 0 };
      } else {
        const [bx, by] = this.session.meshOriginalShiftAt(idx, p.u, p.v);
        p.perFrame[idx] = { dx: bx, dy: by };
      }
    }
    return p.perFrame[idx];
  }

  /** A warp's pins as ABSOLUTE target points for frame `idx` (the
   *  session applyMeshWarps input shape). */
  _meshPointsForFrame(warp, idx) {
    return this._meshWarpPins(warp).map((p) => {
      const t = this._meshEnsurePinTarget(p, idx);
      return { u: p.u, v: p.v, dx: t.dx, dy: t.dy };
    });
  }

  /** Merged-output crop for the tabs whose bitmap is the merged result
   *  (or its SR diagnostics), whose fractions run over the crop only. */
  _meshCrop() {
    if (!['merged', 'contribution', 'weights', 'sumweights', 'srflow', 'lkr-alignment', 'lkr-weights'].includes(this.state.mode)) return null;
    return this.mergedResult?.crop ?? this.session.mergedResult?.crop ?? null;
  }

  /**
   * A pin's on-screen position (overlay CSS px within `rect`, plus its
   * display fractions) in the current tab: reference-space tabs anchor at
   * {u,v} (Merged mapped through the crop); Original anchors at the pin's
   * input-space material point (ref + shift − medoid registration).
   */
  _meshPinDisplayPos(p, rect, idx = this.state.selectedIdx, pinIndex = -1) {
    let fu = p.u, fv = p.v;
    if (this.state.mode === 'original') {
      // the pin being dragged uses the medoid frozen at drag start, so its
      // handle stays under the hand (see pointerdown); all others live.
      // display = this frame's material point − registration medoid
      const frozen = this._meshDragMedoid && this._meshDraggingPin.idx === idx
        && (pinIndex < 0 || pinIndex === this._meshDraggingPin.index);
      const [mx, my] = frozen ? this._meshDragMedoid : this._meshOriginalMedoidSensor(idx);
      const t = this._meshPinTarget(p, idx);
      fu = (p.u * this.session.width + t.dx - mx) / this.session.width;
      fv = (p.v * this.session.height + t.dy - my) / this.session.height;
    } else {
      const crop = this._meshCrop();
      if (crop && crop.x1 > crop.x0 && crop.y1 > crop.y0) {
        fu = (p.u * crop.fullWidth - crop.x0) / (crop.x1 - crop.x0);
        fv = (p.v * crop.fullHeight - crop.y0) / (crop.y1 - crop.y0);
      }
    }
    return { x: rect.x + fu * rect.w, y: rect.y + fv * rect.h, fu, fv };
  }

  /** Display fractions (Merged crop space) -> full-frame reference fractions. */
  _meshRefFracFromDisplay(fu, fv) {
    const crop = this._meshCrop();
    if (crop && crop.x1 > crop.x0 && crop.y1 > crop.y0) {
      return {
        u: (crop.x0 + fu * (crop.x1 - crop.x0)) / crop.fullWidth,
        v: (crop.y0 + fv * (crop.y1 - crop.y0)) / crop.fullHeight,
      };
    }
    return { u: fu, v: fv };
  }

  /** Index of the active warp's pin nearest overlay point (pos), or -1.
   *  Uses the per-tab display positions (input-space in Original). */
  _meshHitPin(pos, rect) {
    const warp = this._activeMeshWarp();
    const pins = warp ? this._meshWarpPins(warp) : [];
    let best = -1, bestD = 14;
    pins.forEach((p, i) => {
      const { x, y } = this._meshPinDisplayPos(p, rect, this.state.selectedIdx, i);
      const d = Math.hypot(x - pos.x, y - pos.y);
      if (d < bestD) { bestD = d; best = i; }
    });
    return best;
  }

  /**
   * Pin-editing context for the pointer, or null: Mesh panel open with the
   * Pins tool, in a tab with an editable pin kind, started from a
   * comparison frame. Pins themselves are shared and drawn on every frame
   * (including the reference — shown there, edited from a comparison
   * frame); grey tabs (Robustness/diagnostics) return null — their pins
   * are drawn but never hit/dragged/deleted. (The mask tools go through
   * _selectionEditCtl like every other selection tool.)
   */
  _meshCtl() {
    if (!this.state.meshPanelOpen || this.state.meshTool !== 'pins') return null;
    const kind = this._meshPinKind();
    if (!kind) return null;
    if (this.state.mode === 'merged' && !this.mergedResult) return null;
    const warp = this._activeMeshWarp();
    if (!warp) return null;
    const idx = this.state.selectedIdx;
    if (!this.session.frame(idx) || idx === this.session.refIdx) return null;
    return { idx, warp, kind };
  }

  /**
   * Reference-image canvas for the Original-tab pin patch (the reference
   * frame rendered as the Warped view at the current size). Returns null
   * until the async load lands (its completion redraws the overlay).
   *
   * This MUST keep its own cache slot, separate from _viewOverlayCache:
   * the shared single slot holds whichever overlay kind loaded last, so
   * borrowing it for 'reference' evicted a 'refEdges' toolbar overlay —
   * whose reload (a full-frame lumaEdgeBitmap) evicted the patch in
   * turn, ping-ponging reloads on every overlay redraw and locking up
   * the main thread while a pin was hovered in Original.
   */
  _meshReferencePatchCanvas() {
    const key = this._viewOverlayKey('reference');
    const hit = this._meshRefPatchCache;
    if (hit?.key === key) return hit.canvas; // canvas, or null while loading/failed
    // Single-flight (mirrors _loadViewOverlay): never queue a second
    // patch render behind the in-flight one — remember the want and let
    // the completion re-check the then-current key.
    if (this._meshRefPatchLoad) { this._meshRefPatchPending = true; return null; }
    const entry = { key, canvas: null };
    this._meshRefPatchCache = entry;
    this._meshRefPatchLoad = (async () => {
      try {
        const { bitmap } = await this.session.renderFrame(this.session.refIdx, this._viewOverlayParams());
        const canvas = this._bitmapToCanvas(bitmap);
        if (!this.aborted && this._meshRefPatchCache === entry) {
          entry.canvas = canvas;
          this.drawOverlay();
        }
      } catch {
        // leave canvas null (failed): drawOverlay simply skips the patch;
        // the entry stays so redraws don't retry in a tight loop. A size
        // change (new key) retries with a fresh entry.
        if (this._meshRefPatchCache === entry) this.drawOverlay();
      } finally {
        this._meshRefPatchLoad = null;
        if (this._meshRefPatchPending && !this.aborted) {
          this._meshRefPatchPending = false;
          this._meshRefPatchCache = null; // force re-evaluation at the current key
          this._meshReferencePatchCanvas();
        }
      }
    })();
    return null;
  }

  /**
   * Circular reference patch for an Original-tab pin: the reference image
   * centered on the pin's reference anchor, drawn (screen-space circle)
   * at the pin's input-space position — when the patch content aligns
   * with the surrounding input image, the pin's offset is correct.
   */
  _drawMeshRefPatch(ctx, rect, p, x, y) {
    const cv = this._meshReferencePatchCanvas();
    if (!cv || !rect.w || !rect.h) return;
    const R = 46; // CSS px radius of the patch circle
    const cx = p.u * cv.width, cy = p.v * cv.height;
    const shx = (R * cv.width) / rect.w, shy = (R * cv.height) / rect.h;
    // source sub-rect clamped to the canvas, destination adjusted in step
    let sx0 = cx - shx, sy0 = cy - shy, sw = 2 * shx, sh = 2 * shy;
    let dx0 = x - R, dy0 = y - R, dw = 2 * R, dh = 2 * R;
    const kx = dw / sw, ky = dh / sh;
    if (sx0 < 0) { const ex = -sx0; sx0 = 0; sw -= ex; dx0 += ex * kx; dw -= ex * kx; }
    if (sx0 + sw > cv.width) { const ex = sx0 + sw - cv.width; sw -= ex; dw -= ex * kx; }
    if (sy0 < 0) { const ey = -sy0; sy0 = 0; sh -= ey; dy0 += ey * ky; dh -= ey * ky; }
    if (sy0 + sh > cv.height) { const ey = sy0 + sh - cv.height; sh -= ey; dh -= ey * ky; }
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, R, 0, 2 * Math.PI);
    ctx.clip();
    ctx.drawImage(cv, sx0, sy0, sw, sh, dx0, dy0, dw, dh);
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, R, 0, 2 * Math.PI);
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();
  }

  /**
   * Persist seg-refine params + refresh labels/cache after a slider change.
   * Display-only: parameter changes never re-run refinement — a run happens
   * only on the Refine selection button, a Box click-seed, or when a
   * refine-area edit finishes (the new params apply to that next run).
   */
  _segRefineChanged() {
    try { localStorage.setItem('bpw.segRefine', JSON.stringify(this.state.segRefine)); } catch { /* ignore */ }
    this._syncSegRefineControls();
    this._alphaCache = null; // band/α depends on these params
    this.drawOverlay();
  }

  /** Push state.segRefine into the slider elements + value labels. */
  _syncSegRefineControls() {
    const el = this.el, s = this.state.segRefine;
    if (el.segStrength && Number(el.segStrength.value) !== s.strength) el.segStrength.value = s.strength;
    if (el.segRadius && Number(el.segRadius.value) !== s.radius) el.segRadius.value = s.radius;
    if (el.segBand && Number(el.segBand.value) !== s.band) el.segBand.value = s.band;
    if (el.segSigma && Number(el.segSigma.value) !== s.sigma) el.segSigma.value = s.sigma;
    if (el.segShowBand) el.segShowBand.checked = s.showBand;
    if (el.segStrengthLabel) el.segStrengthLabel.textContent = `×${s.strength.toFixed(1)}`;
    if (el.segRadiusLabel) el.segRadiusLabel.textContent = `${s.radius}px`;
    if (el.segBandLabel) el.segBandLabel.textContent = `±${s.band}`;
    if (el.segSigmaLabel) el.segSigmaLabel.textContent = `σ${s.sigma}`;
  }

  /** Recalibrate frames in the background (their thumbnails/scores catch up off the critical path). */
  _backgroundRecalibrate(list) {
    (async () => {
      for (const idx of list) {
        if (this.aborted || this.session.destroyed) return;
        await this.session.recalibrateFrame(idx);
      }
      this.refreshScores();
      this.scheduleRender();
    })();
  }

  /**
   * The current subject selection for refinement (most-recent-wins, same
   * precedence as scoring): the SlimSAM mask when it is the effective
   * subject, else the box. Segmentation itself is a separate step (Mask
   * subject mode / dragging a box) — refinement never changes the subject.
   */
  currentSubject() {
    if (this.subjectIsMask()) {
      return { kind: 'mask', mask: this.session.subjectMask, label: 'subject mask' };
    }
    if (this.state.roi && this.state.subjectSource !== 'none') {
      // box subject — also the fallback when a carried 'mask' source has no mask in the
      // new session (scores already fall back to the carried bbox the same way)
      return { kind: 'box', roi: { ...this.state.roi }, label: 'subject box' };
    }
    return null;
  }

  /**
   * Select a subject tool ('box'|'lasso'|'slimsam'|'paint'|'erase'). Non-box
   * tools own the pointer (click-to-seed needs Box) but leave the refinement
   * panel as-is.
   */
  setSubjectTool(tool) {
    if (!['box', 'lasso', 'slimsam', 'paint', 'erase'].includes(tool)) return;
    this.state.subjectTool = tool;
    if (tool !== 'slimsam') this._clearSegPreview(); // hover preview belongs to the SlimSAM tool
    this.refreshToolbar();
    this.refreshStatsText();
    this.drawOverlay();
  }

  /**
   * Active selection-editing context, or null. One shared tool pipeline
   * (box/lasso/SlimSAM/paint/erase with Shift=add / Alt=subtract) serves
   * THREE targets, distinguished by `target`:
   *  - 'subject' (Select panel): the subject mask/box used for scoring/crop
   *  - 'refine' (Refinement panel): the temporary refine area
   *  - 'mesh' (Mesh warp panel mask tools): the ACTIVE warp's own mask
   * Gated by panel mutual exclusivity so exactly one context is ever live.
   * Null while Robustness is open (its include/exclude tools are a separate
   * pipeline), while the Mesh panel's Pins tool is active (pin editing),
   * or while all panels are collapsed.
   */
  _selectionEditCtl() {
    if (this.state.meshPanelOpen && this.state.meshTool !== 'pins') {
      const warp = this._activeMeshWarp();
      return warp ? { tool: this.state.meshTool, target: 'mesh', warpId: warp.id } : null;
    }
    if (this.state.selectPanelOpen) return { tool: this.state.subjectTool, target: 'subject' };
    if (this.state.refinePanelOpen) return { tool: this.state.subjectTool, target: 'refine' };
    return null;
  }

  /** Display name of a selection target for info lines. */
  _selectionTargetName(target) {
    return target === 'refine' ? 'refine area' : target === 'mesh' ? 'mesh warp mask' : 'subject mask';
  }

  /** The mask seg an add/subtract edit mutates for a target (see
   *  _editableMaskBase/_refineMaskBase for the subject/refine rules; the
   *  mesh target mirrors them on the captured warp's mask). */
  _maskBaseFor(op, target, warpId = null) {
    if (target === 'subject') return this._editableMaskBase(op);
    if (target === 'refine') return this._refineMaskBase(op);
    const warp = this.meshWarps.find((w) => w.id === warpId) ?? this._activeMeshWarp();
    if (!warp) return null;
    if (warp.mask?.kind === 'mask') return warp.mask.seg;
    if (warp.mask?.kind === 'box') {
      const seg = this._blankMask();
      this._fillMaskRect(seg, warp.mask.roi, 1);
      this._recomputeMaskStats(seg);
      return seg;
    }
    if (op === 'subtract') {
      this.state.refineInfo = 'nothing to subtract from — draw a mesh warp mask first.';
      this.refreshStatsText();
      return null;
    }
    return this._blankMask();
  }

  /** Shared tail dispatcher: route a finished mask edit to its target. */
  _applySelectionEditResult(seg, label, target, warpId = null, emptyLabel = undefined) {
    if (target === 'refine') return this._applyRefineMaskEditResult(seg, label, emptyLabel);
    if (target === 'mesh') {
      const warp = this.meshWarps.find((w) => w.id === warpId) ?? this._activeMeshWarp();
      if (!warp) return false;
      const covered = this._recomputeMaskStats(seg);
      if (!covered) {
        this._setMeshMask(warp, null);
        this.state.refineInfo = emptyLabel ?? 'mesh warp mask emptied.';
        this.refreshStatsText();
        return false;
      }
      this._setMeshMask(warp, { kind: 'mask', seg });
      this.state.refineInfo = `${label}: coverage ${(seg.coverage * 100).toFixed(1)}%`;
      this.refreshStatsText();
      return true;
    }
    return this._applyMaskEditResult(seg, label, emptyLabel);
  }

  /** Unified box add/subtract edit for any selection target. */
  _applySelectionBoxOp(rect, op, target, warpId = null) {
    const base = this._maskBaseFor(op, target, warpId);
    if (!base) return;
    this._fillMaskRect(base, rect, op === 'subtract' ? 0 : 1);
    base.score = null;
    const what = this._selectionTargetName(target);
    this._applySelectionEditResult(base,
      op === 'subtract' ? `box subtracted from ${what}` : `box added to ${what}`,
      target, warpId);
  }

  /** Reflect state.selectPanelOpen in the panel DOM (class + toggle glyph/aria). */
  _syncSelectPanel() {
    const open = !!this.state.selectPanelOpen;
    if (this.el.selectPanel) this.el.selectPanel.classList.toggle('collapsed', !open);
    if (this.el.selectPanelHead) this.el.selectPanelHead.setAttribute('aria-expanded', String(open));
    if (this.el.selectPanelToggle) this.el.selectPanelToggle.textContent = open ? '▾' : '▸';
  }

  /** Expand/collapse the Select panel (persisted; expanded = subject tools
   *  own the pointer). Mutually exclusive with Refinement/Robustness:
   *  opening it closes them (the subject SELECTION itself is untouched —
   *  it stays active for scoring/refinement/crop while other panels are
   *  open). Collapsing drops any SlimSAM hover preview. */
  setSelectPanelOpen(open) {
    open = !!open;
    if (open === this.state.selectPanelOpen) { this._syncSelectPanel(); return; }
    this.state.selectPanelOpen = open;
    try { localStorage.setItem('bpw.selectPanelOpen', open ? '1' : '0'); } catch { /* ignore */ }
    this._syncSelectPanel();
    if (open) {
      // mutually exclusive with the other tool panels: exactly one panel's
      // tools own the pointer at a time (which tool is active stays unambiguous)
      if (this.state.robustPanelOpen) this.setRobustPanelOpen(false);
      if (this.state.refinePanelOpen) this.setRefinePanelOpen(false);
      if (this.state.meshPanelOpen) this.setMeshPanelOpen(false);
    }
    if (!open) this._clearSegPreview();
    this.refreshToolbar();
    this.refreshStatsText();
    this.drawOverlay();
  }

  /** Persist brush params + refresh labels/cursor after a slider change. */
  _brushChanged() {
    try { localStorage.setItem('bpw.brush', JSON.stringify(this.state.brush)); } catch { /* ignore */ }
    this._syncBrushControls();
    this.drawOverlay();
  }

  /** Hide the screen-space brush-preview circle (see _showBrushCursorPreview). */
  _hideBrushCursorPreview() {
    if (this._brushCursorEl) this._brushCursorEl.style.display = 'none';
  }

  /** While a brush-size/hardness slider is being adjusted, show the brush
   *  circle centered on the actual mouse pointer. The inspector overlay
   *  canvas only covers the image area, so a circle at the mouse (over the
   *  sidebar slider) cannot be drawn there — it would be clipped to that
   *  canvas's box. Instead a fixed, pointer-transparent canvas follows the
   *  mouse, with the radius in screen px computed exactly as the on-image
   *  cursor's (brush size % of the displayed frame width). */
  _showBrushCursorPreview() {
    const robustPaint = this.state.robustTool === 'paint' && !!this._robustCtl();
    const sel = this._selectionEditCtl();
    const selPaint = !robustPaint && !this._robustCtl()
      && (sel?.tool === 'paint' || sel?.tool === 'erase');
    if (!robustPaint && !selPaint) { this._hideBrushCursorPreview(); return; }
    const rect = this.fittedRect();
    const mouse = this._mouseClient;
    if (!rect.w || !mouse) { this._hideBrushCursorPreview(); return; }
    const r = Math.max(0.5, (this.state.brush.size * rect.w) / 2);
    const pad = 4;
    const css = Math.ceil(2 * r + 2 * pad);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let el = this._brushCursorEl;
    if (!el || !el.isConnected) {
      el = document.createElement('canvas');
      el.id = 'inspBrushCursor';
      el.style.cssText = 'position:fixed;z-index:10000;pointer-events:none;transform:translate(-50%,-50%);display:none';
      document.body.append(el);
      this._brushCursorEl = el;
    }
    if (el.width !== Math.round(css * dpr) || el.height !== Math.round(css * dpr)) {
      el.width = Math.round(css * dpr);
      el.height = Math.round(css * dpr);
    }
    el.style.width = `${css}px`;
    el.style.height = `${css}px`;
    el.style.left = `${mouse.x}px`;
    el.style.top = `${mouse.y}px`;
    const ctx = el.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, css, css);
    const c = css / 2;
    const circle = (rr) => { ctx.beginPath(); ctx.arc(c, c, Math.max(0.5, rr), 0, 2 * Math.PI); ctx.stroke(); };
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
    circle(r);
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    circle(r);
    if (robustPaint) {
      const rIn = r * this.state.brush.hardness;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
      if (rIn > 0.5) circle(rIn);
    } else {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
      ctx.beginPath();
      ctx.arc(c, c, 1.2, 0, 2 * Math.PI);
      ctx.fill();
    }
    el.style.display = 'block';
  }

  _syncBrushControls() {
    const el = this.el, b = this.state.brush;
    // brush size is linked across panels: every panel's slider mirrors the
    // one shared state.brush.size (updating any slider updates all)
    for (const [slider, label] of [
      [el.brushSize, el.brushSizeLabel],
      [el.refineBrushSize, el.refineBrushSizeLabel],
      [el.robustBrushSize, el.robustBrushSizeLabel],
      [el.meshBrushSize, el.meshBrushSizeLabel],
    ]) {
      if (slider && Math.abs(Number(slider.value) - b.size * 100) > 1e-9) slider.value = b.size * 100;
      if (label) label.textContent = `${(b.size * 100).toFixed(1)}%`;
    }
    if (el.brushHard && Math.round(Number(el.brushHard.value)) !== Math.round(b.hardness * 100)) el.brushHard.value = Math.round(b.hardness * 100);
    if (el.brushHardLabel) el.brushHardLabel.textContent = `${Math.round(b.hardness * 100)}%`;
  }

  /** Blank manual mask at INPUT FRAME resolution (paint/lasso edits and
   *  SlimSAM-adopted masks are kept at sensor res; the model's 1024px
   *  embedding stays an internal encode size only). */
  _blankMask() {
    const W = this.session.width, H = this.session.height;
    return {
      mask: new Uint8Array(W * H), width: W, height: H,
      score: null, coverage: 0, bbox: { x0: 0, y0: 0, x1: 0, y1: 0 },
      device: 'manual', candidates: null, chosenIndex: 0,
    };
  }

  /** Nearest-neighbor upsample of a seg ({mask|data, width, height}) to
   *  (W, H) — model-produced masks (1024px) are lifted to input-frame
   *  resolution once on adoption; subsequent paint/lasso edits are full-res. */
  _upscaleSegNearest(seg, W, H) {
    if (!seg || (seg.width === W && seg.height === H)) return seg;
    const src = seg.mask ?? seg.data;
    const data = new Uint8ClampedArray(W * H);
    for (let y = 0; y < H; y++) {
      const sy = Math.min(seg.height - 1, Math.floor((y * seg.height) / H));
      for (let x = 0; x < W; x++) {
        const sx = Math.min(seg.width - 1, Math.floor((x * seg.width) / W));
        data[y * W + x] = src[sy * seg.width + sx] || 0;
      }
    }
    return {
      data, width: W, height: H,
      score: null, coverage: seg.coverage, bbox: seg.bbox,
      device: seg.device, candidates: null, chosenIndex: 0,
    };
  }

  /** Canvas a seg tint would draw from: full-frame-resolution masks are
   *  pre-downsampled to pane resolution once (nearest) so the per-frame
   *  overlay drawImage costs ~1M px instead of ~24M+. */
  _tintSourceCanvas(seg) {
    if (!seg) return null;
    if (seg.width <= 2048 && seg.height <= 2048) return null; // native res is already cheap
    const cached = this._tintSourceCache?.get(seg);
    if (cached) return cached;
    const target = Math.max(1, Math.round(this.el.overlay.clientWidth || 1440));
    const ds = Math.max(1, Math.ceil(Math.max(seg.width, seg.height) / target));
    const ow = Math.max(1, Math.round(seg.width / ds)), oh = Math.max(1, Math.round(seg.height / ds));
    const cv = document.createElement('canvas');
    cv.width = ow; cv.height = oh;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(ow, oh);
    const data = seg.mask ?? seg.data;
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const v = data[Math.min(seg.height - 1, Math.floor(y * seg.height / oh)) * seg.width
          + Math.min(seg.width - 1, Math.floor(x * seg.width / ow))];
        if (v) { const o = 4 * (y * ow + x); img.data[o] = img.data[o + 1] = img.data[o + 2] = img.data[o + 3] = 255; }
      }
    }
    ctx.putImageData(img, 0, 0);
    (this._tintSourceCache ??= new WeakMap()).set(seg, cv);
    return cv;
  }

  /** Recompute coverage/bbox of a mask object in place; returns covered count. */
  _recomputeMaskStats(seg) {
    const data = seg.mask ?? seg.data;
    let covered = 0, minX = seg.width, minY = seg.height, maxX = -1, maxY = -1;
    for (let y = 0; y < seg.height; y++) {
      const row = y * seg.width;
      for (let x = 0; x < seg.width; x++) {
        if (!data[row + x]) continue;
        covered++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    seg.coverage = covered / (seg.width * seg.height);
    seg.bbox = covered
      ? { x0: minX / seg.width, y0: minY / seg.height, x1: (maxX + 1) / seg.width, y1: (maxY + 1) / seg.height }
      : { x0: 0, y0: 0, x1: 0, y1: 0 };
    return covered;
  }

  /** One brush dab into a float alpha plane (mask px coords). */
  _stampBrush(alpha, mw, mh, u, v, erase) {
    const rOut = Math.max(0.5, (this.state.brush.size * mw) / 2);
    const cx = u * mw, cy = v * mh;
    const x0 = Math.max(0, Math.floor(cx - rOut)), x1 = Math.min(mw - 1, Math.ceil(cx + rOut));
    const y0 = Math.max(0, Math.floor(cy - rOut)), y1 = Math.min(mh - 1, Math.ceil(cy + rOut));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) >= rOut) continue;
        const i = y * mw + x;
        alpha[i] = erase ? 0 : 1;
      }
    }
  }

  /** Fill a fraction rect into a mask object (values 0/1). */
  _fillMaskRect(seg, roi, value = 1) {
    const data = seg.mask ?? seg.data;
    const mw = seg.width, mh = seg.height;
    const x0 = Math.min(mw, Math.max(0, Math.floor(roi.x0 * mw)));
    const x1 = Math.min(mw, Math.max(0, Math.ceil(roi.x1 * mw)));
    const y0 = Math.min(mh, Math.max(0, Math.floor(roi.y0 * mh)));
    const y1 = Math.min(mh, Math.max(0, Math.ceil(roi.y1 * mh)));
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) data[y * mw + x] = value;
    }
  }

  /**
   * The mask object an add/subtract edit should mutate: the current subject
   * mask, or a mask rasterized from the current box subject, or (for adds)
   * a blank mask. Null (with a hint) for subtracts with nothing to subtract from.
   */
  _editableMaskBase(op) {
    if (this.session.subjectMask) return this.session.subjectMask;
    const subj = this.currentSubject();
    if (subj?.kind === 'box') {
      const seg = this._blankMask();
      this._fillMaskRect(seg, subj.roi, 1);
      this._recomputeMaskStats(seg);
      return seg;
    }
    if (op === 'subtract') {
      this.state.refineInfo = 'nothing to subtract from — set a subject mask/box first.';
      this.refreshStatsText();
      return null;
    }
    return this._blankMask();
  }

  /** Combine other into base in place (nearest-neighbor resample if sizes differ). */
  _combineMaskInto(base, other, op) {
    const bData = base.mask ?? base.data;
    const oData = other.mask ?? other.data;
    for (let y = 0; y < base.height; y++) {
      const sy = Math.min(other.height - 1, Math.floor(((y + 0.5) / base.height) * other.height));
      for (let x = 0; x < base.width; x++) {
        const sx = Math.min(other.width - 1, Math.floor(((x + 0.5) / base.width) * other.width));
        if (!oData[sy * other.width + sx]) continue;
        const i = y * base.width + x;
        bData[i] = op === 'subtract' ? 0 : 1;
      }
    }
  }

  /**
   * Shared tail of manual mask edits: recompute stats, then either apply as
   * the subject mask (with an info line) or clear the subject when empty.
   */
  _applyMaskEditResult(seg, label, emptyLabel = 'selection emptied — subject cleared.') {
    const covered = this._recomputeMaskStats(seg);
    if (!covered) {
      this.session.subjectMask = null;
      this._alphaCache = null;
      this.setRoi(null);
      this.state.refineInfo = emptyLabel;
      this.refreshStatsText();
      return false;
    }
    this.applySubjectMask(seg);
    this.state.refineInfo = `${label}: coverage ${(seg.coverage * 100).toFixed(1)}%`;
    this.refreshStatsText();
    return true;
  }

  // ---- refine area (Refinement panel tools) ----
  // The refine area is deliberately separate from the subject selection:
  // these helpers mirror the subject edit helpers above but read/write
  // state.refineSel ONLY, so painting/selecting in the Refinement panel
  // never modifies the subject (scores/crop keep using the subject).

  _setRefineBox(roi) {
    this.state.refineSel = roi ? { kind: 'box', roi: { ...roi } } : null;
    this._alphaCache = null;
    this._syncRunButton();
    this.drawOverlay();
    this.refreshStatsText();
    this._historyCheckpoint('refine area');
    this._scheduleStateAutosave();
    if (roi) this._refineAreaFinished();
  }

  _setRefineMask(seg) {
    this._bumpSegStateVer(seg);
    this.state.refineSel = { kind: 'mask', seg };
    this._alphaCache = null;
    this._syncRunButton();
    this.drawOverlay();
    this.refreshStatsText();
    this._historyCheckpoint('refine area');
    this._scheduleStateAutosave();
    this._refineAreaFinished();
  }

  /** A refine-area edit just finished (box drag released, lasso closed,
   *  paint stroke ended, SlimSAM applied): run refinement on the whole
   *  refine area automatically. Mid-run finishes queue one follow-up run
   *  via _refineFollowUp (settled at run end). */
  _refineAreaFinished() {
    if (!this.state.refinePanelOpen || this.aborted || !this._refineAreaSubject()) return;
    if (this.refining) { this._refineFollowUp = true; return; }
    void this._runRefinement(null);
  }

  /** Refine-area analogue of _editableMaskBase. */
  _refineMaskBase(op) {
    const r = this.state.refineSel;
    if (r?.kind === 'mask') return r.seg;
    if (r?.kind === 'box') {
      const seg = this._blankMask();
      this._fillMaskRect(seg, r.roi, 1);
      this._recomputeMaskStats(seg);
      return seg;
    }
    if (op === 'subtract') {
      this.state.refineInfo = 'nothing to subtract from — draw a refine area first.';
      this.refreshStatsText();
      return null;
    }
    return this._blankMask();
  }

  /** Refine-area analogue of _applyMaskEditResult. */
  _applyRefineMaskEditResult(seg, label, emptyLabel = 'refine area emptied.') {
    const covered = this._recomputeMaskStats(seg);
    if (!covered) {
      this.state.refineSel = null;
      this._alphaCache = null;
      this.state.refineInfo = emptyLabel;
      this._syncRunButton();
      this.refreshStatsText();
      this.drawOverlay();
      this._historyCheckpoint('refine area');
      this._scheduleStateAutosave();
      return false;
    }
    this._setRefineMask(seg);
    this.state.refineInfo = `${label}: coverage ${(seg.coverage * 100).toFixed(1)}%`;
    this.refreshStatsText();
    return true;
  }

  /** Scanline-fill a lasso outline (frame fractions, auto-closed) into a 0/1 plane. */
  _rasterizePolygon(data, mw, mh, points) {
    const px = points.map((p) => [p.u * mw, p.v * mh]);
    for (let y = 0; y < mh; y++) {
      const py = y + 0.5;
      const xs = [];
      for (let i = 0; i < px.length; i++) {
        const [x1, y1] = px[i];
        const [x2, y2] = px[(i + 1) % px.length];
        if ((y1 > py) !== (y2 > py)) xs.push(x1 + ((py - y1) * (x2 - x1)) / (y2 - y1));
      }
      xs.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        const x0 = Math.max(0, Math.floor(xs[k])), x1 = Math.min(mw - 1, Math.ceil(xs[k + 1]) - 1);
        for (let x = x0; x <= x1; x++) data[y * mw + x] = 1;
      }
    }
  }

  /** Ctrl+click straight-line stroke: a dab at (u,v) plus a thick stroke
   *  from the last paint point (or the previous stroke's end). Returns
   *  true when a stroke applied (including the zero-length single dab);
   *  false with no in-progress paint yet — the caller runs the normal
   *  stroke-begin then, seeding _lastPaintPoint for the next Ctrl+click. */
  _beginStraightLineStroke(kind, u, v, erase = false, target = 'subject', warpId = null) {
    if (!this._lastPaintPoint) return false;
    const { u: u0, v: v0 } = this._lastPaintPoint;
    const du = u - u0, dv = v - v0;
    // Self-contained: begin at the last paint point (covers the no-in-
    // progress-stroke case after a completed stroke AND mid-drag), sweep
    // the straight segment to the clicked point, then apply. The end
    // handlers re-stamp at the same position (harmless overlap) and
    // _lastPaintPoint updates to the clicked point.
    if (kind === 'robust') {
      if (!this._robustStroke) this._beginRobustStroke(u0, v0);
      const w = this._robustStroke?.ov.width ?? this.session.width;
      const h = this._robustStroke?.ov.height ?? this.session.height;
      const dist = Math.hypot(du * w, dv * h);
      const rOut = Math.max(0.5, (this.state.brush.size * w) / 2);
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, rOut * 0.25)));
      for (let i = 1; i <= steps; i++) this._moveRobustStroke(u0 + du * (i / steps), v0 + dv * (i / steps));
      this._endRobustStroke(true);
    } else {
      if (!this._brushStroke) this._beginBrushStroke(u0, v0, erase, target, warpId);
      const w = this._brushStroke?.mw ?? this.session.width;
      const h = this._brushStroke?.mh ?? this.session.height;
      const dist = Math.hypot(du * w, dv * h);
      const rOut = Math.max(0.5, (this.state.brush.size * w) / 2);
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, rOut * 0.25)));
      for (let i = 1; i <= steps; i++) this._moveBrushStroke(u0 + du * (i / steps), v0 + dv * (i / steps));
      this._endBrushStroke(true);
    }
    this._lastPaintPoint = { u, v };
    return true;
  }

  /** Begin a paint/erase stroke at frame fraction (u,v); false when not
   *  applicable. `target` selects whose mask is edited ('subject' |
   *  'refine' | 'mesh', with warpId for the mesh target); the stroke
   *  captures it so a mid-stroke panel switch can't redirect the edit. */
  _beginBrushStroke(u, v, erase, target = 'subject', warpId = null) {
    if (target === true) target = 'refine'; // legacy boolean refine flag
    else if (!target) target = 'subject';
    let seg = null;
    if (target === 'refine') {
      const r = this.state.refineSel;
      seg = r?.kind === 'mask' ? r.seg : null;
    } else if (target === 'mesh') {
      const warp = this.meshWarps.find((w) => w.id === warpId) ?? this._activeMeshWarp();
      seg = warp?.mask?.kind === 'mask' ? warp.mask.seg : null;
    } else {
      seg = this.session.subjectMask;
    }
    if (erase && !seg) {
      const what = this._selectionTargetName(target);
      this.state.refineInfo = target === 'subject'
        ? 'eraser: no subject mask to erase — paint, lasso, or segment one first.'
        : `eraser: no ${what} to erase — paint, lasso, or segment one first.`;
      this.refreshStatsText();
      return false;
    }
    if (!seg) seg = this._blankMask();
    const mw = seg.width, mh = seg.height;
    const src = seg.mask ?? seg.data;
    const alpha = new Float32Array(mw * mh);
    for (let i = 0; i < alpha.length; i++) alpha[i] = src[i] ? 1 : 0;
    this._brushStroke = { erase, alpha, mw, mh, seg, target, warpId, points: [{ u, v }], lastU: u, lastV: v };
    this._stampBrush(alpha, mw, mh, u, v, erase);
    this._lastPaintPoint = { u, v }; // Ctrl+click straight lines anchor here
    return true;
  }

  _moveBrushStroke(u, v) {
    const st = this._brushStroke;
    if (!st) return;
    const rOut = Math.max(0.5, (this.state.brush.size * st.mw) / 2);
    const dist = Math.hypot((u - st.lastU) * st.mw, (v - st.lastV) * st.mh);
    const steps = Math.max(1, Math.ceil(dist / Math.max(1, rOut * 0.25)));
    for (let i = 1; i <= steps; i++) {
      const uu = st.lastU + (u - st.lastU) * (i / steps);
      const vv = st.lastV + (v - st.lastV) * (i / steps);
      this._stampBrush(st.alpha, st.mw, st.mh, uu, vv, st.erase);
      st.points.push({ u: uu, v: vv });
    }
    st.lastU = u; st.lastV = v;
  }

  /** Finish (apply=true) or discard (cancel) the current brush stroke. */
  _endBrushStroke(apply = true) {
    const st = this._brushStroke;
    if (!st) return;
    this._brushStroke = null;
    if (!apply) return;
    const seg = st.seg;
    this._lastPaintPoint = { u: st.lastU, v: st.lastV };
    const data = seg.mask ?? seg.data;
    for (let i = 0; i < data.length; i++) data[i] = st.alpha[i] >= 0.5 ? 1 : 0;
    seg.score = null; // hand-edited: any model score no longer describes it
    const what = this._selectionTargetName(st.target);
    const empty = st.target === 'subject'
      ? 'mask erased completely — subject cleared.'
      : st.target === 'refine'
        ? 'refine area erased completely.'
        : 'mesh warp mask erased completely.';
    this._applySelectionEditResult(seg, `${what} ${st.erase ? 'erased' : 'painted'}`, st.target, st.warpId, empty);
  }

  // ---------------------------------------------------------- robustness editing
  // While the Robustness panel is expanded, the pointer edits the SELECTED
  // comparison frame's robustness override (src/robustness.js, stored on its
  // frame record) in any frame tab: include paints white (force weight 1),
  // exclude paints black (force 0), with the brush hardness falloff blending
  // at soft edges. The override blends into the Robustness view and into
  // every merge (except LK-Reloaded, whose trust is closed-loop in its
  // solver). Collapsing the panel returns the pointer to the Select tools
  // (if that panel is open) — with all three panels collapsed it does nothing.

  /** Effective apply-to scopes: the stored per-panel scope, or
   *  'everywhere' while no subject is set (the Inside/Outside options are
   *  greyed out then; a stored non-default scope resumes when a subject
   *  is set again). */
  _effectiveRobustScope() {
    return this.currentSubject() ? this.state.robustScope : 'everywhere';
  }

  _effectiveRefineScope() {
    return this.currentSubject() ? this.state.refineScope : 'everywhere';
  }

  setRobustScope(scope) {
    if (!['everywhere', 'inside', 'outside'].includes(scope)) return;
    this.state.robustScope = scope;
    try { localStorage.setItem('bpw.robustScope', scope); } catch { /* ignore */ }
    this.refreshToolbar();
    this.refreshStatsText();
    this.drawOverlay();
  }

  setRefineScope(scope) {
    if (!['everywhere', 'inside', 'outside'].includes(scope)) return;
    this.state.refineScope = scope;
    try { localStorage.setItem('bpw.refineScope', scope); } catch { /* ignore */ }
    this.refreshToolbar();
    this.refreshStatsText();
    // scope only gates the next explicit run — never re-runs by itself
  }

  /** 0/1 plane (w×h) of the current subject selection: mask resampled
   *  nearest, or the box rect filled. Null when no subject is set. */
  _subjectGate01(w, h) {
    const subj = this.currentSubject();
    if (!subj) return null;
    const gate = new Uint8Array(w * h);
    if (subj.kind === 'mask') {
      const src = subj.mask.mask ?? subj.mask.data;
      const sw = subj.mask.width, sh = subj.mask.height;
      if (!src || !sw || !sh) return null;
      for (let y = 0; y < h; y++) {
        const sy = Math.min(sh - 1, Math.floor(((y + 0.5) / h) * sh));
        for (let x = 0; x < w; x++) {
          const sx = Math.min(sw - 1, Math.floor(((x + 0.5) / w) * sw));
          gate[y * w + x] = src[sy * sw + sx] ? 1 : 0;
        }
      }
    } else {
      this._fillMaskRect({ mask: gate, width: w, height: h }, subj.roi, 1);
    }
    return gate;
  }

  /** A subject-shaped selection (box roi or mask seg) rasterized to a
   *  fresh manual-mask seg at segmentation resolution (≤1024 long side). */
  _subjectLikeMask(like) {
    const seg = this._blankMask();
    if (like.kind === 'mask') {
      const src = like.mask.mask ?? like.mask.data;
      const sw = like.mask.width, sh = like.mask.height;
      const data = seg.mask;
      for (let y = 0; y < seg.height; y++) {
        const sy = Math.min(sh - 1, Math.floor(((y + 0.5) / seg.height) * sh));
        for (let x = 0; x < seg.width; x++) {
          const sx = Math.min(sw - 1, Math.floor(((x + 0.5) / seg.width) * sw));
          data[y * seg.width + x] = src[sy * sw + sx] ? 1 : 0;
        }
      }
    } else {
      this._fillMaskRect(seg, like.roi, 1);
    }
    this._recomputeMaskStats(seg);
    return seg;
  }

  /** The refine area gated by the refinement Apply-to scope against the
   *  subject selection: inside → area ∩ subject, outside → area − subject,
   *  everywhere → area as drawn. Null when the gated area is empty. */
  _gatedRefineSubject(areaLike = this._refineAreaSubject()) {
    if (!areaLike) return null;
    const scope = this._effectiveRefineScope();
    if (scope === 'everywhere') return areaLike;
    const subj = this.currentSubject();
    if (!subj) return areaLike;
    const areaSeg = this._subjectLikeMask(areaLike);
    const subjSeg = this._subjectLikeMask(subj);
    const data = areaSeg.mask, sdata = subjSeg.mask;
    for (let i = 0; i < data.length; i++) {
      data[i] = scope === 'inside'
        ? (data[i] && sdata[i] ? 1 : 0)
        : (data[i] && !sdata[i] ? 1 : 0);
    }
    areaSeg.score = null;
    if (!this._recomputeMaskStats(areaSeg)) return null;
    return { kind: 'mask', mask: areaSeg, label: `refine area (${scope} subject)` };
  }

  /** Active robustness-editing context, or null (panel closed / non-frame tab / reference frame).
   *  target is the EFFECTIVE include(1)/exclude(0): the Include/Exclude
   *  toggle, inverted while Alt is held (_robustAlt, synced from key and
   *  pointer events). Paint strokes capture it at stroke begin; box/lasso/
   *  SlimSAM read it at commit time. */
  _robustCtl() {
    if (!this.state.robustPanelOpen || !ROBUST_EDIT_MODES.includes(this.state.mode)) return null;
    const f = this.session.frame?.(this.state.selectedIdx);
    if (!f || f.isRef) return null;
    const base = this.state.robustInclude ? 1 : 0;
    return { idx: this.state.selectedIdx, tool: this.state.robustTool, target: this._robustAlt ? 1 - base : base };
  }

  /** SlimSAM hover preview is showing for whichever tool owns it right now. */
  _segPreviewActive() {
    if (this._robustCtl()) return this.state.robustTool === 'slimsam';
    return this._selectionEditCtl()?.tool === 'slimsam';
  }

  /** Reflect state.robustPanelOpen in the panel DOM (class + toggle glyph/aria). */
  _syncRobustPanel() {
    const open = !!this.state.robustPanelOpen;
    if (this.el.robustPanel) this.el.robustPanel.classList.toggle('collapsed', !open);
    if (this.el.robustPanelHead) this.el.robustPanelHead.setAttribute('aria-expanded', String(open));
    if (this.el.robustPanelToggle) this.el.robustPanelToggle.textContent = open ? '▾' : '▸';
  }

  /** Expand/collapse the robustness panel (persisted; expanded = editing active). */
  setRobustPanelOpen(open) {
    open = !!open;
    if (open === this.state.robustPanelOpen) { this._syncRobustPanel(); return; }
    this.state.robustPanelOpen = open;
    try { localStorage.setItem('bpw.robustPanelOpen', open ? '1' : '0'); } catch { /* ignore */ }
    this._syncRobustPanel();
    if (open && this.state.refinePanelOpen) this.setRefinePanelOpen(false); // mutually exclusive tool panels
    if (open && this.state.selectPanelOpen) this.setSelectPanelOpen(false);
    if (open && this.state.meshPanelOpen) this.setMeshPanelOpen(false);
    if (!open) this._clearSegPreview(); // a robustness SlimSAM preview ends with the panel
    this.refreshToolbar();
    this.refreshStatsText();
    this.drawOverlay();
  }

  /** The frame record's robustness override (created + stored when asked). */
  _robustOverrideFor(idx, create = false) {
    const rec = this.session.framesIn?.[idx];
    if (!rec) return null;
    if (!rec.robustnessOverride && create) {
      const d = robustnessPlaneDims(this.session.width, this.session.height);
      rec.robustnessOverride = createRobustnessOverride(d.width, d.height);
    }
    return rec.robustnessOverride ?? null;
  }

  /** Fraction rect -> sensor-px rect (clamped), or null when degenerate. */
  _fracRectToSensor(frac) {
    if (!frac) return null;
    const W = this.session.width, H = this.session.height;
    const x0 = Math.max(0, Math.floor(clamp(frac.x0, 0, 1) * W));
    const y0 = Math.max(0, Math.floor(clamp(frac.y0, 0, 1) * H));
    const x1 = Math.min(W, Math.ceil(clamp(frac.x1, 0, 1) * W));
    const y1 = Math.min(H, Math.ceil(clamp(frac.y1, 0, 1) * H));
    return x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : null;
  }

  /**
   * Commit bookkeeping shared by every robustness edit: bumps the override
   * version (mask cache keys), re-renders the current view, queues a
   * Merged-view region update for the painted rect (applied when the Merged
   * tab is opened, like refinement), and flags the merge dirty (the
   * overrides are part of main's settings snapshot).
   */
  _commitRobustEdit(idx, label, sensorRect = null) {
    const ov = this.session.framesIn?.[idx]?.robustnessOverride;
    if (ov) ov.version++;
    this.session.invalidateRobustness?.(idx);
    this.lastThumbKey = null; // frame-list mask thumbnails re-derive from the cache
    this.state.refineInfo = `${label} on frame ${String(idx).padStart(2, '0')} — applies to the Robustness view and the next merge`;
    if (sensorRect) this.queueMergedRegionUpdate(sensorRect); // appends the deferred note when applicable
    this.refreshStatsText();
    this.scheduleRender();
    this.drawOverlay();
    this.onMergeStateChange?.(); // overrides changed: the last merge is stale (button -> Re-process)
    this._historyCheckpoint(label);
    this._scheduleStateAutosave();
  }

  /** Paint a coverage plane (alpha meaning) into frame idx's override at the include/exclude target. */
  _applyRobustCoverage(idx, coverage, covW, covH, label, target = null) {
    const rec = this.session.framesIn?.[idx];
    if (!rec || !coverage) return false;
    const ov = this._robustOverrideFor(idx, true);
    const effective = target ?? this._robustCtl()?.target ?? (this.state.robustInclude ? 1 : 0);
    // apply-to scope: zero the coverage outside the subject gate (inside
    // subject) or inside it (outside subject); everywhere passes through
    let cov = coverage;
    const scope = this._effectiveRobustScope();
    if (scope !== 'everywhere') {
      const gate = this._subjectGate01(covW, covH);
      if (gate) {
        cov = new Float32Array(covW * covH);
        for (let i = 0; i < cov.length; i++) {
          const pass = scope === 'inside' ? !!gate[i] : !gate[i];
          cov[i] = pass ? coverage[i] : 0;
        }
      }
    }
    applyRobustnessCoverage(ov, cov, covW, covH, effective);
    // painted region (for the Merged-view region update): bounds of coverage > 0
    let bx0 = 1, by0 = 1, bx1 = 0, by1 = 0;
    for (let y = 0; y < covH; y++) {
      for (let x = 0; x < covW; x++) {
        if (!(coverage[y * covW + x] > 0)) continue;
        if (x < bx0 * covW) bx0 = x / covW;
        if (y < by0 * covH) by0 = y / covH;
        if (x + 1 > bx1 * covW) bx1 = (x + 1) / covW;
        if (y + 1 > by1 * covH) by1 = (y + 1) / covH;
      }
    }
    const rect = bx1 >= bx0 && by1 >= by0
      ? this._fracRectToSensor({ x0: bx0, y0: by0, x1: bx1, y1: by1 })
      : null;
    this._commitRobustEdit(idx, label, rect);
    return true;
  }

  _applyRobustRect(rect) {
    const ctl = this._robustCtl();
    if (!ctl) return;
    const ov = this._robustOverrideFor(ctl.idx, true);
    const tmp = { mask: new Uint8Array(ov.width * ov.height), width: ov.width, height: ov.height };
    this._fillMaskRect(tmp, rect, 1);
    this._applyRobustCoverage(ctl.idx, tmp.mask, tmp.width, tmp.height,
      `robustness box ${ctl.target === 1 ? 'include' : 'exclude'}`, ctl.target);
  }

  _finishRobustLasso(points) {
    const ctl = this._robustCtl();
    if (!ctl || !points || points.length < 3) return false;
    const ov = this._robustOverrideFor(ctl.idx, true);
    const tmp = { mask: new Uint8Array(ov.width * ov.height), width: ov.width, height: ov.height };
    this._rasterizePolygon(tmp.mask, ov.width, ov.height, points);
    let covered = 0;
    for (const v of tmp.mask) covered += v;
    if (covered < 4) {
      this.state.refineInfo = 'robustness lasso too small — ignored.';
      this.refreshStatsText();
      return false;
    }
    return this._applyRobustCoverage(ctl.idx, tmp.mask, tmp.width, tmp.height,
      `robustness lasso ${ctl.target === 1 ? 'include' : 'exclude'}`, ctl.target);
  }

  /** Begin a robustness paint stroke (working copy of the frame's planes). */
  _beginRobustStroke(u, v) {
    const ctl = this._robustCtl();
    if (!ctl) return false;
    const existing = this._robustOverrideFor(ctl.idx, true);
    const ov = {
      ...existing,
      strength: Float32Array.from(existing.strength),
      value: Float32Array.from(existing.value),
    };
    this._robustStroke = {
      idx: ctl.idx, target: ctl.target, ov, points: [{ u, v }], lastU: u, lastV: v, bbox: null,
      baseStrength: existing.strength, baseValue: existing.value, // pre-stroke planes (scope gate restores from these)
    };
    this._lastPaintPoint = { u, v };
    this._robustStrokeExpand(u, v);
    stampRobustnessDab(ov, u, v, this.state.brush.size, this.state.brush.hardness, ctl.target);
    return true;
  }

  /** Grow the in-progress stroke's painted bbox (fraction rect, dab radius included). */
  _robustStrokeExpand(u, v) {
    const st = this._robustStroke;
    if (!st) return;
    const rx = this.state.brush.size / 2;
    const ry = rx * (st.ov.width / st.ov.height);
    const b = st.bbox ?? (st.bbox = { x0: 1, y0: 1, x1: 0, y1: 0 });
    b.x0 = Math.min(b.x0, u - rx); b.y0 = Math.min(b.y0, v - ry);
    b.x1 = Math.max(b.x1, u + rx); b.y1 = Math.max(b.y1, v + ry);
  }

  _moveRobustStroke(u, v) {
    const st = this._robustStroke;
    if (!st) return;
    const rOut = Math.max(0.5, (this.state.brush.size * st.ov.width) / 2);
    const dist = Math.hypot((u - st.lastU) * st.ov.width, (v - st.lastV) * st.ov.height);
    const steps = Math.max(1, Math.ceil(dist / Math.max(1, rOut * 0.25)));
    for (let i = 1; i <= steps; i++) {
      const uu = st.lastU + (u - st.lastU) * (i / steps);
      const vv = st.lastV + (v - st.lastV) * (i / steps);
      stampRobustnessDab(st.ov, uu, vv, this.state.brush.size, this.state.brush.hardness, st.target);
      this._robustStrokeExpand(uu, vv);
      st.points.push({ u: uu, v: vv });
    }
    st.lastU = u; st.lastV = v;
  }

  /** Finish (apply=true) or discard (cancel) the robustness paint stroke. */
  _endRobustStroke(apply = true) {
    const st = this._robustStroke;
    if (!st) return;
    this._robustStroke = null;
    if (apply) this._lastPaintPoint = { u: st.lastU, v: st.lastV };
    if (!apply || !st.ov.painted) return;
    const rec = this.session.framesIn?.[st.idx];
    if (!rec) return;
    // apply-to scope: restore pre-stroke values wherever the stroke falls
    // outside the gate (inside subject / outside subject), per-pixel
    const scope = this._effectiveRobustScope();
    if (scope !== 'everywhere' && st.baseStrength && st.baseValue) {
      const gate = this._subjectGate01(st.ov.width, st.ov.height);
      if (gate) {
        for (let i = 0; i < gate.length; i++) {
          const pass = scope === 'inside' ? !!gate[i] : !gate[i];
          if (!pass) {
            st.ov.strength[i] = st.baseStrength[i];
            st.ov.value[i] = st.baseValue[i];
          }
        }
      }
    }
    rec.robustnessOverride = st.ov;
    this._commitRobustEdit(st.idx, `robustness painted ${st.target ? 'include' : 'exclude'}`, this._fracRectToSensor(st.bbox));
  }

  /** Robustness-mode SlimSAM click: segment on the reference frame, paint the segment at the target. */
  async _segmentAtRobust(u, v) {
    if (this._segmenting || this.aborted) return;
    this._clearSegPreview();
    this._segmenting = true;
    const runId = (this._segmentRun = (this._segmentRun ?? 0) + 1);
    this.el.spinner.textContent = 'segmenting for robustness…';
    this.el.spinner.hidden = false;
    try {
      const handle = await this._segmentationHandle();
      const box = fixedAfBox({ x0: u, y0: v, x1: u, y1: v });
      const seg = handle ? await this._decodePromptLocked(handle, { cx: u, cy: v, box }) : null;
      if (this.aborted || runId !== this._segmentRun) return;
      const ctl = this._robustCtl();
      if (!seg || !ctl) {
        this.state.refineInfo = 'segmentation failed — robustness unchanged';
        this.refreshStatsText();
        return;
      }
      this._applyRobustCoverage(ctl.idx, seg.mask ?? seg.data, seg.width, seg.height, 'SlimSAM segment painted', ctl.target);
    } catch (err) {
      console.warn('robustness segmentation failed:', err);
      if (!this.aborted && runId === this._segmentRun) {
        this.state.refineInfo = 'segmentation failed — robustness unchanged';
        this.refreshStatsText();
      }
    } finally {
      if (runId === this._segmentRun) {
        this._segmenting = false;
        this.el.spinner.hidden = true;
        this.el.spinner.textContent = 'rendering…';
      }
    }
  }

  setRobustTool(tool) {
    if (!['box', 'lasso', 'slimsam', 'paint'].includes(tool)) return;
    this.state.robustTool = tool;
    if (tool !== 'slimsam') this._clearSegPreview();
    this.refreshToolbar();
    this.refreshStatsText();
    this.drawOverlay();
  }

  setRobustInclude(include) {
    this.state.robustInclude = !!include;
    this.refreshToolbar();
    this.drawOverlay();
  }

  /**
   * Finish a lasso outline (frame fractions, auto-closed). op: 'replace'
   * makes a new mask subject; 'add' unions the outline into the current
   * subject; 'subtract' cuts it out (Shift/Alt at drag start).
   */
  _finishLasso(points, op = 'replace', target = 'subject', warpId = null) {
    if (target === true) target = 'refine'; // legacy boolean refine flag
    else if (!target) target = 'subject';
    this._lassoPoints = null;
    if (!points || points.length < 3) return false;
    if (op === 'replace') {
      const seg = this._blankMask();
      this._rasterizePolygon(seg.mask, seg.width, seg.height, points);
      seg.device = 'lasso';
      if (this._recomputeMaskStats(seg) < 4) {
        this.state.refineInfo = 'lasso too small — ignored.';
        this.refreshStatsText();
        return false;
      }
      seg.score = null;
      const label = target === 'refine' ? 'refine area lasso'
        : target === 'mesh' ? 'mesh warp mask lasso' : 'lasso mask';
      return this._applySelectionEditResult(seg, label, target, warpId);
    }
    const base = this._maskBaseFor(op, target, warpId);
    if (!base) return false;
    const poly = { mask: new Uint8Array(base.width * base.height), width: base.width, height: base.height };
    this._rasterizePolygon(poly.mask, poly.width, poly.height, points);
    this._combineMaskInto(base, poly, op);
    base.score = null;
    const what = this._selectionTargetName(target);
    return this._applySelectionEditResult(base,
      op === 'subtract' ? `lasso subtracted from ${what}` : `lasso added to ${what}`,
      target, warpId);
  }

  /** Cached SlimSAM image encode of the reference frame (one per session/ref). */
  async _segmentationHandle() {
    const key = `${this.session.refIdx}:${this.session.width}x${this.session.height}`;
    if (this._segHandle && this._segHandleKey === key) return this._segHandle;
    if (this._segHandlePromise?.key === key) return this._segHandlePromise.promise;
    const promise = (async () => {
      const refFrame = this.session.framesIn[this.session.refIdx];
      const dev = await developBayer(refFrame, { demosaic: 'half-size' });
      const segW = 1024;
      const segH = Math.max(1, Math.round(segW * dev.height / dev.width));
      const small = downsampleRGBA(dev.rgba, dev.width, dev.height, segW, segH);
      const handle = await prepareSegmentation({ rgba: small.rgba, width: segW, height: segH });
      this._segHandle = handle;
      this._segHandleKey = key;
      return handle;
    })();
    this._segHandlePromise = { key, promise };
    try {
      return await promise;
    } finally {
      if (this._segHandlePromise?.promise === promise) this._segHandlePromise = null;
    }
  }

  /**
   * Decode one SlimSAM prompt (serialized against preview decodes via a
   * promise-chain mutex — concurrent model runs on one session are avoided).
   * Isolated as a method so tests can stub the decoder.
   */
  _decodePromptLocked(handle, prompt) {
    const run = () => decodeSegmentation(handle, prompt);
    const p = (this._segDecodeChain ?? Promise.resolve()).then(run, run);
    this._segDecodeChain = p.catch(() => {});
    return p;
  }

  /** Drop the hover preview (invalidates any in-flight preview decode). */
  _clearSegPreview() {
    this._segPreviewToken++;
    this._segPreviewSeg = null;
    this._segPreviewPos = null;
    this._segPreviewWant = null;
  }

  /**
   * SlimSAM hover preview loop: decodes at the latest cursor position
   * (~60-80ms per decode with the cached embedding), coalescing moves that
   * arrive mid-decode and discarding results whose position was superseded.
   * The preview is display-only until a click applies it.
   */
  async _previewSegmentAt(u, v) {
    this._segPreviewWant = { u, v };
    if (this._segPreviewBusy || this.aborted) return;
    this._segPreviewBusy = true;
    try {
      while (this._segPreviewWant && this._segPreviewActive() && !this.aborted) {
        const myToken = this._segPreviewToken;
        const want = this._segPreviewWant;
        this._segPreviewWant = null;
        if (this._segPreviewPos && this._segPreviewSeg
          && Math.hypot(want.u - this._segPreviewPos.u, want.v - this._segPreviewPos.v) < 0.004) {
          continue; // same spot as the showing preview
        }
        if (!this._segHandle) {
          this.el.spinner.textContent = 'encoding image for SlimSAM…';
          this.el.spinner.hidden = false;
        }
        const handle = await this._segmentationHandle();
        if (!this._segHandle) { this.el.spinner.hidden = true; this.el.spinner.textContent = 'rendering…'; }
        if (!handle || this.aborted || !this._segPreviewActive()) break;
        if (myToken !== this._segPreviewToken) continue; // cleared/changed while encoding
        const box = fixedAfBox({ x0: want.u, y0: want.v, x1: want.u, y1: want.v });
        const seg = await this._decodePromptLocked(handle, { cx: want.u, cy: want.v, box });
        if (this.aborted || !this._segPreviewActive()) break;
        if (myToken !== this._segPreviewToken) continue; // superseded: loop picks up the newest want (or exits)
        if (seg) {
          this._segPreviewSeg = seg;
          this._segPreviewPos = want;
          this.drawOverlay();
        }
      }
    } catch (err) {
      console.warn('SlimSAM hover preview failed:', err);
    } finally {
      this._segPreviewBusy = false;
      // the loop may exit (tool switched mid-encode) with the spinner still
      // showing the encode text — don't leave it stuck on screen
      const sp = this.el.spinner;
      if (sp && sp.textContent.startsWith('encoding image')) {
        sp.hidden = true;
        sp.textContent = 'rendering…';
      }
    }
  }

  /**
   * Subject-α grid for the band overlay (coverage blurred by the band
   * parameter), cached per subject/params/grid geometry.
   */
  _subjectAlphaGrid() {
    // band around the area actually being refined (the scoped refine area
    // while the Refinement panel is open, else the subject)
    const subject = (this.state.refinePanelOpen ? this._gatedRefineSubject() : null) || this.currentSubject();
    if (!subject) return null;
    const ti = this.session.tileInfo;
    const subjKey = subject.kind === 'mask'
      ? `m${subject.mask.width}x${subject.mask.height}:${JSON.stringify(subject.mask.bbox)}:${subject.mask.coverage}`
      : `b${JSON.stringify(subject.roi)}`;
    const key = [subjKey, this.state.segRefine.band, ti.w, ti.h, ti.tileSize, ti.downscale,
      this.session.width, this.session.height, this.session.padX, this.session.padY].join('|');
    if (this._alphaCache?.key === key) return this._alphaCache;
    const geom = gridGeomFrom({
      gridW: ti.w, gridH: ti.h, tileSize: ti.tileSize, downscale: ti.downscale,
      frameW: this.session.width, frameH: this.session.height,
      padX: this.session.padX, padY: this.session.padY,
    });
    const coverage = subjectCoverageGrid(subject, geom);
    const { alpha } = priorAlphaGrid(coverage, ti.w, ti.h, this.state.segRefine.band);
    this._alphaCache = { key, alpha, w: ti.w, h: ti.h, geom };
    return this._alphaCache;
  }

  /** Queue (or immediately run) the background Merged-view region update. */
  queueMergedRegionUpdate(rect) {
    if (!rect || !this.mergedResult || !this.onRemerge) return;
    if (this.state.mode === 'merged') {
      this.state.refineInfo = 'updating the Merged view in the refined region…';
      this.refreshStatsText();
      this.onRemerge(rect);
    } else {
      this.pendingRemerge = unionSensorRect(this.pendingRemerge, rect);
      if (this.state.refineInfo) this.state.refineInfo += ' · the Merged view will update when you open it';
    }
  }

  /**
   * Click-to-segment (SlimSAM tool): segment the object at (u, v) on the
   * reference frame. op 'replace' (default) makes it the subject; 'add'
   * unions it into the current subject; 'subtract' cuts it out (Shift/Alt).
   */
  async segmentAt(u, v, op = 'replace', target = 'subject', warpId = null) {
    if (target === true) target = 'refine'; // legacy boolean refine flag
    else if (!target) target = 'subject';
    if (this._segmenting || this.aborted) return;
    this._clearSegPreview(); // the click supersedes any hover preview
    this._segmenting = true;
    const runId = (this._segmentRun = (this._segmentRun ?? 0) + 1);
    this.el.spinner.textContent = 'segmenting subject…';
    this.el.spinner.hidden = false;
    try {
      const handle = await this._segmentationHandle(); // encode once per reference frame
      const box = fixedAfBox({ x0: u, y0: v, x1: u, y1: v });
      const seg = handle ? await this._decodePromptLocked(handle, { cx: u, cy: v, box }) : null;
      if (this.aborted || runId !== this._segmentRun) return;
      if (!seg) {
        this.state.refineInfo = target === 'subject'
          ? 'segmentation failed — keeping the current subject'
          : `segmentation failed — keeping the current ${this._selectionTargetName(target)}`;
        this.refreshStatsText();
        return;
      }
      if (op === 'replace') {
        if (target === 'refine') {
          this._setRefineMask(seg);
        } else if (target === 'mesh') {
          const warp = this.meshWarps.find((w) => w.id === warpId) ?? this._activeMeshWarp();
          if (warp) this._setMeshMask(warp, { kind: 'mask', seg });
        } else {
          this.applySubjectMask(seg);
        }
        this.state.refineInfo = `${this._selectionTargetName(target)}: coverage ${(seg.coverage * 100).toFixed(1)}%${seg.score != null ? `, score ${seg.score.toFixed(2)}` : ''}`;
        this.refreshStatsText();
      } else {
        const base = this._maskBaseFor(op, target, warpId);
        if (!base) return;
        this._combineMaskInto(base, seg, op);
        base.score = null;
        const what = this._selectionTargetName(target);
        const label = op === 'subtract' ? `segment subtracted from ${what}` : `segment added to ${what}`;
        this._applySelectionEditResult(base, label, target, warpId);
      }
    } catch (err) {
      console.warn('click-to-segment failed:', err);
      if (!this.aborted && runId === this._segmentRun) {
        this.state.refineInfo = 'segmentation failed — keeping the current subject';
        this.refreshStatsText();
      }
    } finally {
      if (runId === this._segmentRun) {
        this._segmenting = false;
        this.el.spinner.hidden = true;
        this.el.spinner.textContent = 'rendering…';
      }
    }
  }

  /**
   * Clear the subject completely: mask AND box (the Clear subject button,
   * and the tail of an auto-refine-on-selection-change run). setRoi(null)
   * alone would leave session.subjectMask alive behind a 'none' source.
   */
  clearSubject() {
    this.session.subjectMask = null;
    this._clearSegPreview();
    this._alphaCache = null;
    this.setRoi(null);
  }

  setRoi(roi) {
    this.state.roi = roi;
    this.state.subjectSource = roi ? 'box' : 'none'; // a user box (or clearing) is the most recent subject
    this.state.roiTouched = true; // user edit: block late AF-area results
    this.el.clearRoi.hidden = !roi;
    this._subjectVersion++;
    this.refreshScores();
    this.drawOverlay();
    this.scheduleRender();
    this.updateMergeBar();
    this._syncRunButton(); // Refine selection greys out without a selection
    // no auto-refine on subject change (manual Refine selection button)
    this._historyCheckpoint('subject area');
    this._scheduleStateAutosave();
  }

  rowClicked(idx, cmd, shift) {
    const selection = this.state.selection;
    if (cmd) {
      if (selection.has(idx)) selection.delete(idx);
      else selection.add(idx);
    } else if (shift) {
      // the range follows the current display order (capture order or score-sorted), not the
      // raw frame indices — the rows the user sees between the last-clicked and clicked row
      const order = this.displayIndices();
      const a = order.indexOf(this.state.lastClicked);
      const b = order.indexOf(idx);
      const range = new Set(a !== -1 && b !== -1
        ? order.slice(Math.min(a, b), Math.max(a, b) + 1)
        : [idx]);
      if (selection.has(idx)) for (const i of range) selection.delete(i);
      else for (const i of range) selection.add(i);
    } else {
      selection.clear();
      selection.add(idx);
    }
    this.state.selectedIdx = idx;
    this.state.lastClicked = idx;
    this.refreshSelection();
    this.scheduleRender();
  }

  toggleIncluded(idx) {
    const makeExcluded = !this.state.excluded.has(idx);
    if (this.state.selection.has(idx) && this.state.selection.size > 1) {
      // the row belongs to a multi-selection: all selected rows follow
      for (const i of this.state.selection) {
        if (makeExcluded) this.state.excluded.add(i);
        else this.state.excluded.delete(i);
      }
    } else if (makeExcluded) {
      this.state.excluded.add(idx);
    } else {
      this.state.excluded.delete(idx);
    }
    this.refreshIncluded();
    this._historyCheckpoint('frame inclusion');
    this._scheduleStateAutosave();
  }

  /**
   * Scrub-step request from ↑/↓. Steps apply (and renders start) right away
   * — pipelined ahead of the dwell — while repeats during a render coalesce
   * into one pending step applied when it finishes. The *display* of each
   * scrubbed frame is held until SCRUB_DWELL_MS after the previous frame
   * finished displaying (see pumpRenders), so a slow cold frame is followed
   * by a normal pause instead of an immediate burst of fast warm frames.
   */
  requestSelectionMove(delta) {
    if (delta) this._lastScrubDir = delta;
    if (this.renderBusy) {
      this.pendingMoves = delta;
      return;
    }
    this.applySelectionMove(delta);
  }

  applySelectionMove(delta) {
    const order = this.displayIndices();
    const pos = order.indexOf(this.state.selectedIdx);
    if (pos < 0) return false;
    const next = order[clamp(pos + delta, 0, order.length - 1)];
    if (next === this.state.selectedIdx) return false;
    this.state.selectedIdx = next;
    this.state.selection = new Set([next]);
    this.state.lastClicked = next;
    this.refreshSelection();
    this.scheduleRender();
    return true;
  }

  // ------------------------------------------------- manual alignment refinement

  /**
   * Panel-open Box-tool click on the preview (any view mode): segment-refine the
   * CURRENT SUBJECT (mask or box — segmentation is a separate step; the click
   * only seeds the solve inside the subject). The click maps through the image
   * (not the rendered view), so it lands on the same tile in every mode and at
   * any zoom. With the "all frames" checkbox set, every comparison frame
   * refines independently (the reference frame is skipped — its alignment is
   * zero by definition). A click outside the subject (beyond the edge band)
   * is a no-op with a hint. The pre-refine grids are snapshotted for Undo.
   * Afterwards a background region update of the Merged view is requested
   * (immediately when that tab is up, deferred until it is opened otherwise).
   */
  /** Panel-open Box-tool click: seed tile for the shared refinement run. */
  refineAt(u, v) {
    if (this.refining) return; // one refinement at a time
    const scene = this.sceneTile(clamp(u, 0, 1), clamp(v, 0, 1));
    this._runRefinement({ tileX: scene.tileX, tileY: scene.tileY });
  }

  /** Lazy worker pool for parallel all-frames relaxation (null when workers are unavailable). */
  _getRelaxPool() {
    if (this._relaxPool === undefined) {
      try {
        const pool = new RelaxPool();
        this._relaxPool = pool.available ? pool : null;
        if (!this._relaxPool) pool.dispose();
      } catch {
        this._relaxPool = null;
      }
    }
    return this._relaxPool;
  }

  /**
   * Shared refinement run. clickTile = {tileX,tileY} for a manual click (its
   * seed becomes a preferred hypothesis) or null for an auto-seeded run
   * (multi-hypothesis seed; the Refine selection button, or a finished
   * refine-area edit). The selected frame is refined first so the
   * preview updates before the remaining frames follow. Completed runs
   * checkpoint into the global undo history (no refinement-specific stack).
   */
  async _runRefinement(clickTile) {
    if (this.refining) return; // one refinement at a time
    const idx = this.state.selectedIdx;
    const allFrames = this.el.refineAll.checked;
    const comparisonIdx = this.session.comparisonFrames().map((f) => f.idx);
    if (!comparisonIdx.length) return;
    const selectedIsComparison = comparisonIdx.includes(idx);
    if (!allFrames && !selectedIsComparison) {
      if (clickTile) {
        this.state.refineInfo = `frame ${String(idx).padStart(2, '0')} is the reference — its alignment is zero by definition; select a comparison frame.`;
        this.refreshStatsText();
      }
      return;
    }
    // Runs target the Refinement panel's refine area, gated by the
    // Apply-to scope against the subject selection; a click-seed with no
    // refine area falls back to the subject selection (read-only — the
    // subject itself is never modified by refinement).
    const rawArea = this._refineAreaSubject() || (clickTile ? this.currentSubject() : null);
    const subject = rawArea ? this._gatedRefineSubject(rawArea) : null;
    if (!subject) {
      if (clickTile || rawArea) {
        this.state.refineInfo = rawArea
          ? 'nothing to refine in that scope — the drawn area does not overlap the subject there. Adjust the area or the Apply-to scope.'
          : 'no refine area — draw one with the Refinement panel tools (or set a subject in Select and click inside it).';
        this.refreshStatsText();
      }
      return;
    }
    const scene = clickTile;
    // comparison frames only (the reference is unwarped by definition); the selected
    // frame goes first for immediate feedback, the rest follow in capture order
    const targets = !allFrames
      ? [idx]
      : selectedIsComparison
        ? [idx, ...comparisonIdx.filter((i) => i !== idx)]
        : comparisonIdx;
    this.refining = true;
    if (this.el.segRun) this.el.segRun.disabled = true;
    const run = ++this._refineRun;
    // refinement progress/result lives in its own info slot: the render pump owns
    // renderedInfo and would overwrite it as soon as the post-refine re-render lands
    const setInfo = (s) => { this.state.refineInfo = s; this.refreshStatsText(); };
    setInfo(clickTile
      ? (allFrames
        ? `refining ${subject.label} in all ${targets.length} comparison frames from tile (${scene.tileX}, ${scene.tileY})…`
        : `refining ${subject.label} in frame ${String(idx).padStart(2, '0')} from tile (${scene.tileX}, ${scene.tileY})…`)
      : `auto-refining ${subject.label} (${allFrames ? `all ${targets.length} comparison frames` : `frame ${String(idx).padStart(2, '0')}`})…`);
    try {
      let totProcessed = 0, totUpdated = 0, totFailed = 0, frameErrors = 0;
      let union = null;
      let sawOutside = false, sawRejected = false;
      const updatedFrames = new Set();
      const relaxPool = targets.length > 1 ? this._getRelaxPool() : null;
      if (relaxPool) {
        // Parallel all-frames path: prepare every frame on the main thread
        // (GPU surfaces), run the CPU relaxation passes in the worker pool
        // (pipelined across frames — each frame's affine refit happens on
        // the main thread between its passes), and finish on the main
        // thread as each frame lands. Superseded runs discard late results.
        const prepared = [];
        for (let n = 0; n < targets.length; n++) {
          const t = targets[n];
          if (this.aborted || run !== this._refineRun) break;
          let prep;
          try {
            prep = await this.session.prepareRefineSegmented(t, clickTile?.tileX ?? null, clickTile?.tileY ?? null, subject,
              { ...this.state.segRefine }, {
                onProgress: (p) => setInfo(`${allFrames ? `all frames ${n + 1}/${targets.length} — ` : ''}frame ${String(t).padStart(2, '0')}: ${p.phase ?? 'refining'}…`),
                isCancelled: () => this.aborted || run !== this._refineRun,
              });
          } catch (err) {
            frameErrors += 1;
            console.error(`alignment refinement failed for frame ${t}:`, err);
            continue;
          }
          if (prep.terminal) {
            if (prep.terminal.outside) { sawOutside = true; break; }
            if (prep.terminal.cancelled) break;
            continue;
          }
          prepared.push({ prep, n, t });
        }
        const relaxPass = async (opts, onProgress) => {
          try {
            return await relaxPool.run(opts, { onProgress });
          } catch {
            return relaxRegion(opts); // worker died mid-run: finish locally
          }
        };
        const finishOne = async (prep, flows) => {
          if (this.aborted || run !== this._refineRun) return;
          const r = await this.session.finishRefineSegmented(prep, flows);
          if (r.rejected) sawRejected = true;
          totProcessed += r.processed;
          totUpdated += r.updated;
          totFailed += r.failed;
          if (r.updated > 0) updatedFrames.add(prep.idx);
          if (r.rect) union = unionSensorRect(union, r.rect);
          if (r.updated > 0 || prep.idx === targets[0]) {
            this.lastThumbKey = null;
            this.refreshScores();
            this.lastQueuedKey = null;
            this.scheduleRender();
          }
        };
        await Promise.all(prepared.map(async ({ prep, n, t }) => {
          try {
            const base = this.session._refineRelaxBase(prep);
            const pass1 = await relaxPass({ ...base, initFlows: prep.initPred, predIn: prep.predIn, sweeps: 2 }, null);
            if (this.aborted || run !== this._refineRun) return;
            const predIn2 = this.session.refitRefinePredIn(prep, pass1.flows);
            const pass2 = await relaxPass({ ...base, initFlows: pass1.flows, predIn: predIn2, sweeps: 8 },
              () => setInfo(`${allFrames ? `all frames ${n + 1}/${targets.length} — ` : ''}frame ${String(t).padStart(2, '0')}: relax…`));
            await finishOne(prep, pass2.flows);
          } catch (err) {
            frameErrors += 1;
            console.error(`alignment refinement failed for frame ${t}:`, err);
          }
        }));
      } else for (let n = 0; n < targets.length; n++) {
        const t = targets[n];
        if (this.aborted || run !== this._refineRun) break;
        try {
          const r = await this.session.refineSegmented(t, clickTile?.tileX ?? null, clickTile?.tileY ?? null, subject,
            { ...this.state.segRefine }, {
              onProgress: (p) => setInfo(`${allFrames ? `all frames ${n + 1}/${targets.length} — ` : ''}frame ${String(t).padStart(2, '0')}: ${p.phase ?? 'refining'}…`),
              isCancelled: () => this.aborted || run !== this._refineRun,
            });
          if (r.outside) { sawOutside = true; break; }
          if (r.rejected) sawRejected = true;
          totProcessed += r.processed;
          totUpdated += r.updated;
          totFailed += r.failed;
          if (r.updated > 0) updatedFrames.add(t);
          if (r.rect) union = unionSensorRect(union, r.rect);
          // selected frame first: refresh the preview as soon as it lands,
          // before the remaining frames finish
          if (r.updated > 0 || n === 0) {
            this.lastThumbKey = null;
            this.refreshScores();
            this.lastQueuedKey = null;
            this.scheduleRender();
          }
        } catch (err) {
          frameErrors += 1;
          console.error(`alignment refinement failed for frame ${t}:`, err);
        }
      }
      const scope = allFrames ? `all ${targets.length} comparison frames` : `frame ${String(idx).padStart(2, '0')}`;
      if (sawOutside) {
        setInfo(`clicked tile is outside the current ${subject.label} — refine skipped (adjust the subject first; segmentation is a separate step).`);
      } else if (this.aborted || run !== this._refineRun) {
        setInfo(`refinement cancelled — ${totUpdated} tiles realigned before the cancel (kept).`);
      } else {
        setInfo(`refine done (${scope} · ${subject.label})${clickTile ? ` from tile (${scene.tileX}, ${scene.tileY})` : ' (auto-seed)'}: ${totProcessed} tiles visited, ${totUpdated} realigned, ${totFailed} rejected${sawRejected ? ', solve rejected by the data-cost guard' : ''}${frameErrors ? `, ${frameErrors} frame(s) failed` : ''}`
          + (union ? ' — re-merge to apply the fixes' : ''));
      }
      if (updatedFrames.size) {
        this._historyCheckpoint('refinement');
        this._scheduleStateAutosave();
      }
      this.lastThumbKey = null;
      this.refreshScores();
      this.lastQueuedKey = null; // the data changed although the render params did not — force the re-render
      this.scheduleRender();
      if (!sawOutside) this.queueMergedRegionUpdate(union);
    } catch (err) {
      console.error('alignment refinement failed:', err);
      this.state.refineInfo = `refine failed: ${err.message}`;
      this.refreshStatsText();
    } finally {
      this.refining = false;
      this._syncRunButton();
      if (this._refineFollowUp) {
        this._refineFollowUp = false;
        // a refine-area edit finished mid-run: settle with one fresh run
        if (this.state.refinePanelOpen && !this.aborted && this._refineAreaSubject()) void this._runRefinement(null);
      }
    }
  }

  /**
   * Patch the merged result in place with a freshly merged payload, restricted to the
   * sensor-px rect the refinement touched (outside it the new merge is pixel-identical:
   * same frames, algorithm and unchanged alignments). Invalidates the merged-view
   * caches and re-renders ONCE — the canvas keeps the old image until the new one is
   * fully rendered, so the update never blanks the preview.
   *
   * adoptDiagnostics (full re-merge path — operators without block-windowed support,
   * e.g. super-resolution): the fresh payload's diagnostics (SR accumulators/flows,
   * kernel params) describe the refined merge everywhere (outside the rect they are
   * recomputed identically), so adopt them wholesale and drop the SR diag caches —
   * otherwise the Weights/Contributions/Flow tabs keep describing the PRE-refinement
   * merge forever. Block-windowed payloads must NOT be adopted: their diagnostics
   * outside the rect were never computed.
   */
  applyMergedPatch(rect, fresh, adoptDiagnostics = false) {
    const m = this.mergedResult;
    if (!m || !fresh
      || fresh.width !== m.width || fresh.height !== m.height
      || !!fresh.linear !== !!m.linear) return false;
    const zx = m.width / this.session.width, zy = m.height / this.session.height;
    const ch = m.linear ? 3 : 1;
    const x0 = clamp(Math.floor(rect.x0 * zx), 0, m.width);
    const y0 = clamp(Math.floor(rect.y0 * zy), 0, m.height);
    const x1 = clamp(Math.ceil(rect.x1 * zx), 0, m.width);
    const y1 = clamp(Math.ceil(rect.y1 * zy), 0, m.height);
    if (x1 <= x0 || y1 <= y0) return false;
    for (let y = y0; y < y1; y++) {
      const src = (y * fresh.width + x0) * ch;
      m.pixels.set(fresh.pixels.subarray(src, src + (x1 - x0) * ch), (y * m.width + x0) * ch);
    }
    this.session._mergedCache = null;       // display-size overview cache
    this.session._developCache.delete('merged'); // full-res developed RGB cache
    if (adoptDiagnostics) {
      if (fresh.srDiagnostics) m.srDiagnostics = fresh.srDiagnostics;
      if (fresh.lkrDiagnostics) m.lkrDiagnostics = fresh.lkrDiagnostics;
      if (fresh.lkrWarped) m.lkrWarped = fresh.lkrWarped;
      if (fresh.kernelParams) m.kernelParams = fresh.kernelParams;
      // the SR diag caches key on the (unchanged) result identity — drop them so the
      // zoomed recompute re-runs against the fresh flows, and force thumbnail regen
      // (their key only tracks the frame count, which a region update doesn't change)
      this.session._srDiagState = null;
      this.session._srBandCache = null;
      this.lastThumbKey = null;
    }
    if (this.state.refineInfo) {
      this.state.refineInfo += ' · Merged view updated in the refined region';
      this.refreshStatsText();
    }
    this.lastQueuedKey = null; // data changed, render params did not — force the re-render
    this.scheduleRender();
    return true;
  }

  // ------------------------------------------------------------------ toolbar

  /** Alignment stage slider sync: visible in the Alignment and Warped tabs
   *  for a comparison frame (one shared `alignStage` setting drives both —
   *  the Warped tab warps by the selected phase's grid); range/labels from
   *  the session's captured stages (last stop = the final displayed
   *  alignment). Re-synced after renders (refreshStatsText) so refined-plan
   *  stages appear once computed. The selected stage index itself persists
   *  across frames/modes (clamped). */
  _syncStageSlider() {
    const el = this.el;
    if (!el.stageCtl || !el.stageSlider) return;
    const f = this.session.frame?.(this.state.selectedIdx);
    const show = (this.state.mode === 'alignment' || this.state.mode === 'warped') && !!f && !f.isRef;
    el.stageCtl.hidden = !show;
    if (!show) return;
    const stages = this.session.stageListFor?.(this.state.selectedIdx) ?? [];
    const max = stages.length; // slider stops 0..max, where max = final display
    el.stageSlider.max = String(max);
    el.stageSlider.disabled = max === 0;
    const cur = this.state.alignStage == null ? max : Math.min(this.state.alignStage, max);
    if (Number(el.stageSlider.value) !== cur) el.stageSlider.value = String(cur);
    el.stageLabel.textContent = cur >= max ? 'final' : stages[cur].label;
  }

  refreshToolbar() {
    const el = this.el;
    const mode = this.state.mode;
    for (const b of el.modes.querySelectorAll('button')) b.classList.toggle('active', b.dataset.mode === mode);
    el.alignControls.hidden = !MODE_IS_ALIGNMENT(mode);
    this._syncStageSlider();
    el.diffControls.hidden = mode !== 'difference';
    el.srControls.hidden = !(SR_MODES.includes(mode) && mode !== 'srflow');
    el.alignScaleCtl.hidden = this.state.alignShared;
    el.alignScaleLabel.hidden = this.state.alignShared;
    el.alignScale.hidden = this.state.alignShared;
    el.alignScaleLabel.textContent = `±${Math.round(this.state.alignManualScale)} px`;
    // the refinement panel (sliders, all-frames scope, Run button)
    // lives collapsibly under the frame list; expanded = refinement mode on
    this._syncRefinePanel();
    this._syncSegRefineControls();
    // Clear-subject is visible whenever a subject exists — including the
    // auto-selected ones (the load-time SlimSAM mask is installed on the
    // session before construction, the AF box is applied programmatically),
    // which never pass through applySubjectMask/setRoi.
    if (el.clearRoi) el.clearRoi.hidden = !this.currentSubject();
    // subject tools live in the Select sidebar panel (expanded = editing
    // active, in every tab); the robustness tools in theirs. The brush-size
    // slider (Select panel) serves whichever brush is active — a subject
    // brush, or the robustness brush while the Select panel is also open;
    // hardness (robustness panel) only the robustness brush.
    this._syncRobustPanel();
    this._syncSelectPanel();
    // transparency backdrop: the menu shows only in opacity tabs; the holder
    // background (seen through the canvas's transparent pixels) follows the
    // choice — checkerboard for grid, flat white/black; reference/ignore are
    // composited in the render itself, so the holder stays plain
    {
      const bd = this.state.transparencyBackdrop;
      const inOpacity = OPACITY_MODES.includes(mode);
      el.imageWrap?.classList.toggle('checkerboard', inOpacity && bd === 'grid');
      el.imageWrap?.classList.toggle('backdrop-white', inOpacity && bd === 'white');
      el.imageWrap?.classList.toggle('backdrop-black', inOpacity && bd === 'black');
      if (el.backdropCtl) el.backdropCtl.hidden = !inOpacity;
      if (el.backdrop && el.backdrop.value !== bd) el.backdrop.value = bd;
    }
    // HF display menu: Warped/Reference only, and only while the SR HF-only
    // merge setting is on (the two tabs share state.hfDisplayMode)
    {
      const hfVisible = (mode === 'warped' || mode === 'reference') && !!this.session?.srOptions?.srHfMerge;
      if (el.hfDisplayCtl) el.hfDisplayCtl.hidden = !hfVisible;
      if (el.hfDisplay && el.hfDisplay.value !== this.state.hfDisplayMode) el.hfDisplay.value = this.state.hfDisplayMode;
    }
    // view overlay menu: only in the overlay tabs; the strength slider only
    // while an overlay layer is actually selected
    {
      const inOverlay = OVERLAY_MODES.includes(mode);
      if (el.viewOverlayCtl) el.viewOverlayCtl.hidden = !inOverlay;
      // The wireframe overlay only has meaning in the Original tab (it plots
      // warped-space tiles in original-frame coordinates): disable its menu
      // entry elsewhere and hide the strength slider while it is selected
      // outside that tab (the draw itself is gated the same way).
      const wireframeHere = this.state.overlayKind === 'wireframe' && mode === 'original';
      const wfOpt = el.viewOverlayKind?.querySelector?.('option[value="wireframe"]');
      if (wfOpt) wfOpt.disabled = mode !== 'original';
      if (el.viewOverlayStrengthCtl) {
        el.viewOverlayStrengthCtl.hidden = !(inOverlay && this.state.overlayKind !== 'none'
          && (this.state.overlayKind !== 'wireframe' || wireframeHere));
      }
      if (el.viewOverlayKind && el.viewOverlayKind.value !== this.state.overlayKind) {
        el.viewOverlayKind.value = this.state.overlayKind;
      }
      const pct = Math.round(this.state.overlayStrength * 100);
      if (el.viewOverlayStrength && Number(el.viewOverlayStrength.value) !== pct) {
        el.viewOverlayStrength.value = String(pct);
      }
      if (el.viewOverlayStrengthVal) el.viewOverlayStrengthVal.textContent = `${pct}%`;
    }
    el.subjectTools?.querySelectorAll('button[data-tool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.tool === this.state.subjectTool);
    });
    el.refineTools?.querySelectorAll('button[data-tool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.tool === this.state.subjectTool);
    });
    el.robustTools?.querySelectorAll('button[data-rtool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.rtool === this.state.robustTool);
    });
    el.robustIncludeSeg?.querySelectorAll('button[data-rinclude]').forEach((b) => {
      b.classList.toggle('active', (b.dataset.rinclude === '1') === this.state.robustInclude);
    });
    // apply-to scope segmented controls: active = effective scope (stored
    // scope, or Everywhere while no subject is set); Inside/Outside grey
    // out while no subject is selected
    {
      const hasSubject = !!this.currentSubject();
      const syncScopeSeg = (segEl, key, stored) => {
        const eff = hasSubject ? stored : 'everywhere';
        segEl?.querySelectorAll('button').forEach((b) => {
          b.classList.toggle('active', b.dataset[key] === eff);
          b.disabled = b.dataset[key] !== 'everywhere' && !hasSubject;
        });
      };
      syncScopeSeg(el.robustScopeSeg, 'rscope', this.state.robustScope);
      syncScopeSeg(el.refineScopeSeg, 'fscope', this.state.refineScope);
    }
    const selCtlNow = this._selectionEditCtl();
    const brushTool = !!selCtlNow && (selCtlNow.tool === 'paint' || selCtlNow.tool === 'erase');
    const robustActive = this.state.robustPanelOpen && ROBUST_EDIT_MODES.includes(mode);
    const robustBrush = robustActive && this.state.robustTool === 'paint';
    // per-panel brush-size sliders (linked state): each shows only while
    // its own panel's brush tool is the active one
    if (el.brushWrap) el.brushWrap.hidden = !(this.state.selectPanelOpen && brushTool);
    if (el.refineBrushWrap) el.refineBrushWrap.hidden = !(this.state.refinePanelOpen && brushTool);
    if (el.robustBrushWrap) el.robustBrushWrap.hidden = !robustBrush;
    if (el.brushHardWrap) el.brushHardWrap.hidden = !robustBrush;
    this._syncRunButton();
    this._syncBrushControls();
    // Cursor: hide the native cursor only while a brush cursor circle will
    // be drawn; crosshair (CSS default) while any panel's tools own the
    // pointer (Robustness editing / Select / Refinement click-to-seed);
    // the DEFAULT cursor when all three panels are collapsed.
    const brushCursorShown = this._robustCtl() ? robustBrush : brushTool;
    const anyToolPanel = !!this._robustCtl() || !!this._selectionEditCtl() || this.state.refinePanelOpen || this.state.meshPanelOpen;
    if (el.overlay) el.overlay.style.cursor = brushCursorShown ? 'none' : anyToolPanel ? '' : 'default';
    if (el.maskColor && el.maskColor.value !== this.state.maskColor) el.maskColor.value = this.state.maskColor;
  }

  // ---------------------------------------------------------------- rendering

  /** Display rect of the fitted image inside the scroll container (CSS px). */
  fittedRect() {
    if (!this.currentBitmap) return { x: 0, y: 0, w: 0, h: 0 };
    const full = this.fullCssSize();
    // Origin in wrap-content coordinates = the holder's origin: while the image
    // fits the pane the holder is centered there (margin:auto in index.html), so
    // the offsets are > 0 at fit and collapse to 0 per axis once the image
    // overflows that axis (scrolling takes over). Hardcoding 0 here drew the
    // subject box shifted by exactly that centering offset —
    // visibly drifting relative to the image during wheel zoom until both axes
    // overflowed — and skewed every pointer mapping that uses this rect.
    return { x: this.el.holder.offsetLeft, y: this.el.holder.offsetTop, w: full.w, h: full.h };
  }

  /** CSS px per bitmap px: the canvas element is sized bitmap*fit*zoom, so this is fit*zoom. */
  displayScale() {
    return this.baseScale * this.state.zoom;
  }

  /** Content point (image fractions 0..1) currently at the viewport center. */
  viewCenterFractions() {
    const wrap = this.el.imageWrap, holder = this.el.holder;
    const full = this.fullCssSize();
    if (!(full.w > 0 && full.h > 0)) return { x: 0.5, y: 0.5 };
    return {
      x: clamp((wrap.scrollLeft + wrap.clientWidth / 2 - holder.offsetLeft) / full.w, 0, 1),
      y: clamp((wrap.scrollTop + wrap.clientHeight / 2 - holder.offsetTop) / full.h, 0, 1),
    };
  }

  /** Scroll so the given content point (image fractions) sits at the viewport center. */
  _centerViewAt(center) {
    if (!center) return;
    const wrap = this.el.imageWrap, holder = this.el.holder;
    const full = this.fullCssSize();
    wrap.scrollLeft = clamp(center.x, 0, 1) * full.w + holder.offsetLeft - wrap.clientWidth / 2;
    wrap.scrollTop = clamp(center.y, 0, 1) * full.h + holder.offsetTop - wrap.clientHeight / 2;
  }

  overlayPos(e) {
    const r = this.el.overlay.getBoundingClientRect();
    const wrap = this.el.imageWrap;
    // the overlay exactly covers the wrap's viewport box (positionOverlay), so
    // client-relative coords + scroll = wrap-content coords — the space the
    // pointer handlers and setZoom share
    return { x: e.clientX - r.left + wrap.scrollLeft, y: e.clientY - r.top + wrap.scrollTop };
  }

  clampToRect(rect, x0, y0, x1, y1) {
    const ax = clamp(Math.min(x0, x1), rect.x, rect.x + rect.w);
    const ay = clamp(Math.min(y0, y1), rect.y, rect.y + rect.h);
    const bx = clamp(Math.max(x0, x1), rect.x, rect.x + rect.w);
    const by = clamp(Math.max(y0, y1), rect.y, rect.y + rect.h);
    return normalizeRoi({ x0: (ax - rect.x) / rect.w, y0: (ay - rect.y) / rect.h, x1: (bx - rect.x) / rect.w, y1: (by - rect.y) / rect.h });
  }

  setZoom(zoom, anchorEvent = null) {
    const wrap = this.el.imageWrap;
    const prevScale = this.displayScale();
    const holder = this.el.holder;
    const ox0 = holder.offsetLeft, oy0 = holder.offsetTop; // wrap-content → canvas translation
    // anchor point in canvas CSS space (origin at the holder's top-left):
    // overlayPos gives wrap-content coordinates, so subtract the holder origin.
    // Treating the content coordinate as canvas-relative drifted the zoom anchor
    // by ox0·(ratio−1) on every wheel step while the image still fit the pane
    // (centered, ox0 > 0); it was exact only once overflowing (ox0 = 0).
    // Center anchor = viewport center, likewise converted to canvas space.
    const ax = (anchorEvent ? this.overlayPos(anchorEvent).x : wrap.clientWidth / 2 + wrap.scrollLeft) - ox0;
    const ay = (anchorEvent ? this.overlayPos(anchorEvent).y : wrap.clientHeight / 2 + wrap.scrollTop) - oy0;
    const sl = wrap.scrollLeft, st = wrap.scrollTop;
    this.state.zoom = zoom;
    this.applyCanvasSize(); // may clamp the scroll; restored explicitly below
    const scale = this.displayScale();
    // keep the anchor's content point at the same viewport position:
    // ox0 + ax − sl = ox1 + ax·(scale/prevScale) − sl'  →  sl' = ax·(ratio − 1) + sl + (ox1 − ox0)
    // (the holder offset term covers margin:auto centering collapsing to 0 when the
    // canvas outgrows the pane, and restoring when it fits again)
    const ratio = scale / prevScale;
    wrap.scrollLeft = ax * (ratio - 1) + sl + (holder.offsetLeft - ox0);
    wrap.scrollTop = ay * (ratio - 1) + st + (holder.offsetTop - oy0);
    this.updateZoomBadge();
    this.drawOverlay();
    // re-render at the new zoom: past fit, photo views re-render the visible crop at
    // pane device resolution (1:1 detail); back at fit they render the full frame
    this.scheduleRender();
  }

  /** Content point (image fractions 0..1) under a client point — captured
   *  at pinch start so pinchTo can keep that point under the moving
   *  finger midpoint (the analogue of viewCenterFractions for an
   *  arbitrary viewport point). */
  contentFractionsAt(clientX, clientY) {
    const wrap = this.el.imageWrap, holder = this.el.holder;
    const full = this.fullCssSize();
    if (!(full.w > 0 && full.h > 0) || !Number.isFinite(clientX) || !Number.isFinite(clientY)) return { x: 0.5, y: 0.5 };
    const pos = this.overlayPos({ clientX, clientY }); // wrap-content coords
    return {
      x: clamp((pos.x - holder.offsetLeft) / full.w, 0, 1),
      y: clamp((pos.y - holder.offsetTop) / full.h, 0, 1),
    };
  }

  /** Pinch zoom to `zoom` keeping content point `frac` (captured at pinch
   *  start) exactly under the CURRENT midpoint (clientX/Y): translating
   *  both fingers mid-pinch translates the image with them, instead of
   *  the zoom staying anchored to the frozen start midpoint (setZoom's
   *  fixed-anchor semantics). Recomputed from the start fractions on
   *  every move, so zoom clamping doesn't accumulate drift. */
  pinchTo(frac, zoom, clientX, clientY) {
    const wrap = this.el.imageWrap, holder = this.el.holder;
    const r = wrap.getBoundingClientRect();
    this.state.zoom = zoom;
    this.applyCanvasSize(); // may clamp the scroll; restored explicitly below
    const full = this.fullCssSize();
    wrap.scrollLeft = clamp(frac.x, 0, 1) * full.w + holder.offsetLeft - (clientX - r.left);
    wrap.scrollTop = clamp(frac.y, 0, 1) * full.h + holder.offsetTop - (clientY - r.top);
    this.updateZoomBadge();
    this.drawOverlay();
    this.scheduleRender();
  }

  applyCanvasSize() {
    const bmp = this.currentBitmap;
    const holder = this.el.holder;
    if (!bmp) {
      holder.style.width = '100%';
      holder.style.height = '100%';
      holder.style.position = 'static';
      return;
    }
    holder.style.position = 'relative';
    // the holder spans the WHOLE image extent (the overlay maps onto it); when zoomed,
    // the canvas is a crop bitmap positioned absolutely over the visible region
    const full = this.fullCssSize();
    const w = Math.round(full.w);
    const h = Math.round(full.h);
    holder.style.width = `${w}px`;
    holder.style.height = `${h}px`;

    const canvas = this.el.canvas;
    const crop = this._renderedCrop;
    if (crop) {
      canvas.style.position = 'absolute';
      canvas.style.left = `${Math.round(crop.x * w)}px`;
      canvas.style.top = `${Math.round(crop.y * h)}px`;
      canvas.style.width = `${Math.round(crop.w * w)}px`;
      canvas.style.height = `${Math.round(crop.h * h)}px`;
    } else {
      canvas.style.position = 'static';
      canvas.style.left = 'auto';
      canvas.style.top = 'auto';
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    this.positionOverlay();
  }

  /** Position the overlay canvas exactly over the wrap's viewport box: same size
   *  as the viewer (clientWidth/Height — a viewport-sized backing store gives
   *  crisp strokes at device resolution), placed at the wrap's offset inside
   *  #inspMain. The canvas is an absolutely-positioned SIBLING of the scroller
   *  (not inside it, and not fixed): page scroll and Chrome's rubber-band
   *  overscroll translate the wrap and the overlay together, so they stay
   *  overlapped under every scroll state; inner (image) scrolling never moves
   *  the element and is handled purely in drawOverlay's coordinates. Outside
   *  the scroller it also cannot extend the scrollable overflow the way an
   *  in-holder overlay at the scroll offset did (stale scroll offsets stayed
   *  reachable after the content shrank), and a viewport-sized backing store
   *  avoids the canvas-size limits a whole-image-extent overlay would hit at
   *  high zoom. The canvas sits inside an overflow:hidden clip wrapper sized
   *  to the same box: the gesture/wheel preview transform scales the canvas,
   *  and without the clip its painting would spill over the surrounding UI
   *  outside the viewer (the holder, inside the scroller, is clipped by the
   *  wrap itself). */
  positionOverlay() {
    const wrap = this.el.imageWrap;
    const o = this.el.overlay;
    const clip = this.el.overlayClip;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, wrap.clientWidth), h = Math.max(1, wrap.clientHeight);
    const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
    if (o.width !== bw) o.width = bw;
    if (o.height !== bh) o.height = bh;
    clip.style.left = `${wrap.offsetLeft}px`;
    clip.style.top = `${wrap.offsetTop}px`;
    clip.style.width = `${w}px`;
    clip.style.height = `${h}px`;
    o.style.position = 'absolute';
    o.style.width = `${w}px`;
    o.style.height = `${h}px`;
    o.style.left = '0px';
    o.style.top = '0px';
    // The zoom badge is likewise a sibling of the scroller pinned to the
    // viewer's bottom-right corner (inside #inspMain, whose right/bottom edges
    // are the wrap's; the wrap's scrollbar gutter is added to the 10px inset).
    // As a child of the scroller it instead anchored to the content box and
    // drifted/scrolled away with the image.
    const badgeRight = `${wrap.offsetWidth - wrap.clientWidth + 10}px`;
    if (this.el.zoomBadge.style.right !== badgeRight) this.el.zoomBadge.style.right = badgeRight;
    const badgeBottom = `${wrap.offsetHeight - wrap.clientHeight + 10}px`;
    if (this.el.zoomBadge.style.bottom !== badgeBottom) this.el.zoomBadge.style.bottom = badgeBottom;
    if (this.el.shiftBadge) {
      const badgeLeft = `${wrap.offsetLeft + 10}px`;
      if (this.el.shiftBadge.style.left !== badgeLeft) this.el.shiftBadge.style.left = badgeLeft;
      if (this.el.shiftBadge.style.bottom !== badgeBottom) this.el.shiftBadge.style.bottom = badgeBottom;
    }
    // No checkerboard sync here: the pattern is the holder's
    // background-attachment:fixed background (see index.html) — the browser
    // keeps its phase window-locked and clips it to the holder/scroller,
    // so no manual clip-path tracking (and no 1px seams) are needed.
  }

  /** Pre-rendered tint canvas for a mask object (cached per object + color). */
  _tintCanvasFor(seg) {
    const data = seg?.mask ?? seg?.data;
    if (!seg || !data || !seg.width || !seg.height) return null;
    const color = (this.state.maskColor === 'hide' || this.state.maskColor === 'dots') ? 'red' : this.state.maskColor;
    const hit = this._tintCache.get(seg);
    if (hit && hit.color === color) return hit.canvas;
    const [tr, tg, tb] = MASK_TINTS[color] ?? MASK_TINTS.red;
    // Big masks (input-frame resolution): tint at ~pane resolution from the
    // cached downsampled source instead of allocating a 24MP canvas per
    // mask edit (the overlay's drawImage scales it back up).
    const src = this._tintSourceCanvas(seg);
    const w = src ? src.width : seg.width, h = src ? src.height : seg.height;
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    const cctx = cv.getContext('2d');
    const img = cctx.createImageData(w, h);
    if (src) {
      const pix = src.getContext('2d').getImageData(0, 0, w, h).data;
      for (let i = 0; i < w * h; i++) {
        if (pix[4 * i + 3]) {
          const o = i * 4;
          img.data[o] = tr; img.data[o + 1] = tg; img.data[o + 2] = tb; img.data[o + 3] = 255;
        }
      }
    } else {
      for (let i = 0; i < w * h; i++) {
        if (data[i]) {
          const o = i * 4;
          img.data[o] = tr; img.data[o + 1] = tg; img.data[o + 2] = tb; img.data[o + 3] = 255;
        }
      }
    }
    cctx.putImageData(img, 0, 0);
    this._tintCache.set(seg, { color, canvas: cv });
    return cv;
  }

  _maskTintCanvas() {
    return this._tintCanvasFor(this.session.subjectMask);
  }

  /**
   * Boundary path of a mask in mask-pixel coordinates: marching-squares
   * contour segments (iso-0.5 between filled/empty pixel centers, padded
   * by one sample so border-touching masks close) JOINED into continuous
   * polylines — canvas dash patterns restart at every subpath, so a
   * fragmented per-edge path would pulse in sync instead of crawling.
   * Cached per mask object; invalidated alongside the tint cache when the
   * mask mutates.
   */
  _maskBoundaryPath(seg) {
    const hit = this._maskOutlineCache.get(seg);
    if (hit) return hit.path;
    const data = seg?.mask ?? seg?.data;
    const w = seg?.width, h = seg?.height;
    let path = null;
    if (data && w && h) {
      const on = (x, y) => (x < 0 || y < 0 || x >= w || y >= h) ? 0 : (data[y * w + x] ? 1 : 0);
      // Segment endpoints in doubled coordinates (integers): horizontal
      // crossings H(x,y) = (2x+1, 2y), vertical V(x,y) = (2x, 2y+1), for
      // the quad with corners (x,y),(x+1,y),(x,y+1),(x+1,y+1). Continuous
      // mask coords = doubled/2 + 0.5 (pixel-center alignment).
      const H = (x, y) => [2 * x + 1, 2 * y];
      const V = (x, y) => [2 * x, 2 * y + 1];
      // marching-squares case table (bits TL=8 TR=4 BR=2 BL=1; edges T/R/B/L)
      const CASES = {
        1: [['L', 'B']], 2: [['B', 'R']], 3: [['L', 'R']], 4: [['T', 'R']],
        5: [['T', 'L'], ['B', 'R']], 6: [['T', 'B']], 7: [['T', 'L']],
        8: [['T', 'L']], 9: [['T', 'B']], 10: [['T', 'R'], ['L', 'B']],
        11: [['T', 'R']], 12: [['L', 'R']], 13: [['B', 'R']], 14: [['L', 'B']],
      };
      const segs = [];
      const byPoint = new Map();
      const keyOf = (p) => `${p[0]},${p[1]}`;
      const addSeg = (p1, p2) => {
        const idx = segs.length;
        segs.push([p1, p2]);
        for (const p of [p1, p2]) {
          const k = keyOf(p);
          if (!byPoint.has(k)) byPoint.set(k, []);
          byPoint.get(k).push(idx);
        }
      };
      for (let y = -1; y < h; y++) {
        for (let x = -1; x < w; x++) {
          const tl = on(x, y) ? 8 : 0, tr = on(x + 1, y) ? 4 : 0;
          const br = on(x + 1, y + 1) ? 2 : 0, bl = on(x, y + 1) ? 1 : 0;
          const pairs = CASES[tl | tr | br | bl];
          if (!pairs) continue;
          const pt = {
            T: H(x, y), R: V(x + 1, y), B: H(x, y + 1), L: V(x, y),
          };
          for (const [e1, e2] of pairs) addSeg(pt[e1], pt[e2]);
        }
      }
      if (segs.length) {
        const used = new Uint8Array(segs.length);
        // Walk from `from` (having arrived from `prev`) along unused
        // segments to `stop`, preferring the straightest continuation at
        // saddle joins; returns the points beyond `from`.
        const walk = (from, prev, stop) => {
          const pts = [];
          let cur = from, prv = prev;
          for (;;) {
            const cands = (byPoint.get(keyOf(cur)) ?? []).filter((si) => !used[si]);
            if (!cands.length) break;
            let best = -1, bestScore = -Infinity, bestNext = null;
            for (const si of cands) {
              const [p1, p2] = segs[si];
              const nxt = (p1[0] === cur[0] && p1[1] === cur[1]) ? p2 : p1;
              const dx = cur[0] - prv[0], dy = cur[1] - prv[1];
              const ex = nxt[0] - cur[0], ey = nxt[1] - cur[1];
              const score = (dx * ex + dy * ey) / (Math.hypot(dx, dy) * Math.hypot(ex, ey) || 1);
              if (score > bestScore) { bestScore = score; best = si; bestNext = nxt; }
            }
            used[best] = 1;
            pts.push(bestNext);
            prv = cur; cur = bestNext;
            if (cur[0] === stop[0] && cur[1] === stop[1]) break;
          }
          return pts;
        };
        path = new Path2D();
        for (let i = 0; i < segs.length; i++) {
          if (used[i]) continue;
          used[i] = 1;
          const [a, b] = segs[i];
          const fwd = walk(b, a, a);
          const chain = [a, b, ...fwd];
          const closedFwd = fwd.length > 0 && chain[chain.length - 1][0] === a[0] && chain[chain.length - 1][1] === a[1];
          if (!closedFwd) {
            const back = walk(a, b, chain[chain.length - 1]);
            chain.unshift(...back.reverse());
          }
          chain.forEach((p, idx) => {
            const X = p[0] / 2 + 0.5, Y = p[1] / 2 + 0.5;
            if (idx) path.lineTo(X, Y); else path.moveTo(X, Y);
          });
          const first = chain[0], last = chain[chain.length - 1];
          if (first[0] === last[0] && first[1] === last[1]) path.closePath();
        }
      }
    }
    this._maskOutlineCache.set(seg, { path });
    return path;
  }

  /**
   * Animated dashed ("dot crawl" / marching-ants) outline of the subject
   * mask: two dashed strokes (white under, black over, half-period offset)
   * whose dash phase advances with time, so the dashes appear to crawl along
   * the boundary. Dash size/spacing/speed are constant relative to the IMAGE
   * (mask units), scaling with zoom instead of staying screen-sized.
   */
  _drawMaskCrawl(ctx, seg, rect) {
    const path = this._maskBoundaryPath(seg);
    if (!path || !rect.w || !rect.h) return;
    const sx = rect.w / seg.width, sy = rect.h / seg.height;
    // Image-relative geometry: period/width are constant in MASK units, so
    // the dashes scale with the image as you zoom (not screen-constant). The
    // crawl advances one period per 1.2 s — a small fixed fraction of the
    // period per frame at any zoom, so it can never alias into the
    // stop/reverse wagon-wheel effect a screen-constant period causes
    // once the per-frame advance approaches the (shrinking) period.
    const period = 12; // mask px per white+black dash pair
    const phase = ((performance.now() / 1200) % 1) * period;
    ctx.save();
    ctx.translate(rect.x, rect.y);
    ctx.scale(sx, sy);
    ctx.lineCap = 'butt';
    ctx.lineJoin = 'round';
    ctx.setLineDash([period / 2, period / 2]);
    ctx.lineWidth = 1.0; // mask px (~0.4% of mask width at 256px, ~0.1% at 1024px)
    try {
      ctx.strokeStyle = '#ffffff';
      ctx.lineDashOffset = -phase;
      ctx.stroke(path);
      ctx.strokeStyle = '#000000';
      ctx.lineDashOffset = -phase + period / 2;
      ctx.stroke(path);
    } finally {
      ctx.setLineDash([]);
      ctx.lineDashOffset = 0;
      ctx.restore();
    }
  }

  /**
   * Keep the dot-crawl animation loop running exactly while the 'dot crawl'
   * mask option and a subject mask are both active (called from drawOverlay
   * and from the loop itself). Throttled to ~30 fps; stops itself when the
   * option flips away, the subject stops being a mask, or the view dies.
   */
  _syncMaskCrawlAnimation() {
    if (this._maskCrawlRaf != null) return;
    if (this.aborted || this.state.maskColor !== 'dots' || !this.subjectIsMask()) return;
    const tick = () => {
      this._maskCrawlRaf = null;
      if (this.aborted || this.state.maskColor !== 'dots' || !this.subjectIsMask()) return;
      const now = performance.now();
      if (now - this._maskCrawlLast >= 33) {
        this._maskCrawlLast = now;
        this.drawOverlay(); // re-syncs the loop via drawOverlay; scheduling below dedupes
      }
      if (this._maskCrawlRaf == null) this._maskCrawlRaf = requestAnimationFrame(tick);
    };
    this._maskCrawlRaf = requestAnimationFrame(tick);
  }

  drawOverlay(liveRect = null, rectOverride = null) {
    this._updateShiftBadge(); // frame/mode/subject changes route through here
    const wrap = this.el.imageWrap;
    this.positionOverlay();
    const overlay = this.el.overlay;
    const ctx = overlay.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, overlay.width / dpr, overlay.height / dpr);
    const full = this.fittedRect();
    if (!full.w && !rectOverride) return;
    // the overlay covers the viewport box (see positionOverlay), so the
    // full-image-extent geometry shifts by the wrap's scroll offset;
    // rectOverride is the prospective-zoom rect during gesture/wheel previews
    const rect = rectOverride || { x: full.x - wrap.scrollLeft, y: full.y - wrap.scrollTop, w: full.w, h: full.h };

    // view overlay (toolbar): the reference-derived layer, bottom-most so the
    // selection tint/box/cursor below stay on top of it
    this._drawViewOverlay(ctx, rect);

    // Displayed selection: ALWAYS the subject selection. The Refinement
    // panel's committed refine area is deliberately NOT displayed as a
    // selection (it is a temporary area, not the selection) — only the
    // live in-progress previews below (drag liveRect, lasso outline,
    // brush stroke, SlimSAM hover) show the area being drawn right now.
    const dispMaskSeg = this.subjectIsMask() ? this.session.subjectMask : null;
    const dispRoi = this.state.roi;

    // mask fill (when the displayed selection is a mask): translucent tint
    // over the segmented area, under the bbox stroke below. 'dot crawl'
    // suppresses the fill — only the animated outline is shown.
    if (dispMaskSeg && this.state.maskColor !== 'hide' && this.state.maskColor !== 'dots' && !liveRect) {
      const tint = this._tintCanvasFor(dispMaskSeg);
      if (tint) {
        ctx.save();
        ctx.globalAlpha = 0.45;
        ctx.drawImage(tint, rect.x, rect.y, rect.w, rect.h);
        ctx.restore();
      }
    }

    // dot-crawl outline (mask color menu 'dot crawl'): animated dashed
    // boundary with NO tint fill; the rAF sync (also called by the loop)
    // keeps it crawling only while the option + a subject mask are active
    if (dispMaskSeg && this.state.maskColor === 'dots' && !liveRect) {
      this._drawMaskCrawl(ctx, dispMaskSeg, rect);
    }
    this._syncMaskCrawlAnimation();

    // SlimSAM hover preview (SlimSAM tool only): the mask the next click
    // would apply, lighter than the applied tint + dashed bbox
    if (this._segPreviewActive() && this._segPreviewSeg && !liveRect) {
      const tint = this._tintCanvasFor(this._segPreviewSeg);
      if (tint) {
        ctx.save();
        ctx.globalAlpha = 0.3;
        ctx.drawImage(tint, rect.x, rect.y, rect.w, rect.h);
        ctx.restore();
        const b = this._segPreviewSeg.bbox;
        if (b) {
          const [tr, tg, tb] = MASK_TINTS[this.state.maskColor === 'hide' ? 'red' : this.state.maskColor] ?? MASK_TINTS.red;
          ctx.save();
          ctx.strokeStyle = `rgba(${tr}, ${tg}, ${tb}, 0.9)`;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([6, 4]);
          ctx.strokeRect(rect.x + b.x0 * rect.w, rect.y + b.y0 * rect.h,
            Math.max(0, (b.x1 - b.x0) * rect.w), Math.max(0, (b.y1 - b.y0) * rect.h));
          ctx.restore();
        }
      }
    }

    // segment-refinement band overlay: tiles where the prior is bimodal
    // (α strictly between the saturation limits), when the band toggle is on
    if (this.state.segRefine.showBand && !liveRect) {
      const bandGrid = this._subjectAlphaGrid();
      if (bandGrid) {
        const { alpha, w: gw, h: gh, geom } = bandGrid;
        ctx.fillStyle = 'rgba(255, 190, 40, 0.22)';
        for (let ty = 0; ty < gh; ty++) {
          for (let tx = 0; tx < gw; tx++) {
            const a = alpha[ty * gw + tx];
            if (a <= 0.06 || a >= 0.94) continue;
            const r = tileWindowFractions(tx, ty, geom);
            const fx0 = clamp(r.x0, 0, 1), fy0 = clamp(r.y0, 0, 1);
            const fx1 = clamp(r.x1, 0, 1), fy1 = clamp(r.y1, 0, 1);
            ctx.fillRect(rect.x + fx0 * rect.w, rect.y + fy0 * rect.h,
              Math.max(0, (fx1 - fx0) * rect.w), Math.max(0, (fy1 - fy0) * rect.h));
          }
        }
      }
    }

    // active warp's mask region (Mesh warp panel): box stroke or mask tint,
    // under the pin drawing below — the region where this warp overrides.
    if (this.state.meshPanelOpen && !liveRect) {
      const warp = this._activeMeshWarp();
      if (warp?.mask?.kind === 'box') {
        const b = warp.mask.roi;
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 178, 64, 0.9)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(rect.x + b.x0 * rect.w, rect.y + b.y0 * rect.h,
          Math.max(0, (b.x1 - b.x0) * rect.w), Math.max(0, (b.y1 - b.y0) * rect.h));
        ctx.restore();
      } else if (warp?.mask?.kind === 'mask') {
        const tint = this._tintCanvasFor(warp.mask.seg);
        if (tint) {
          ctx.save();
          ctx.globalAlpha = 0.3;
          ctx.drawImage(tint, rect.x, rect.y, rect.w, rect.h);
          ctx.restore();
        }
      }
    }

    // mesh-warp pins (Mesh warp panel): numbered circles shown on EVERY
    // tab — at the per-tab display position (reference anchor, or the
    // input-space material point in Original) with an arrow along each
    // pin's deviation from the original alignment (absolute target minus
    // the selected aligner's original shift at the pin). Tabs without pin
    // editing (Robustness, diagnostics) draw them greyed and inert.
    if (this.state.meshPanelOpen && !liveRect && !(this.state.mode === 'merged' && !this.mergedResult)) {
      const warp = this._activeMeshWarp();
      const pins = warp ? this._meshWarpPins(warp) : [];
      const sel = this._meshSelPin;
      const kind = this._meshPinKind();
      const grey = !kind;
      pins.forEach((p, i) => {
        const { x, y } = this._meshPinDisplayPos(p, rect, this.state.selectedIdx, i);
        const [bx, by] = this.session.meshOriginalShiftAt(this.state.selectedIdx, p.u, p.v);
        // deviation of this frame's target from its original alignment
        const t = this._meshPinTarget(p, this.state.selectedIdx);
        const ex = x + ((t.dx - bx) / this.session.width) * rect.w;
        const ey = y + ((t.dy - by) / this.session.height) * rect.h;
        const active = !grey && sel.index === i;
        // Original tab: the reference patch circle follows the hovered or
        // dragged pin (drawn first, the pin marker on top of it)
        if (kind === 'original'
          && (this._meshHoverPin.index === i || this._meshDraggingPin.index === i)) {
          this._drawMeshRefPatch(ctx, rect, p, x, y);
        }
        ctx.save();
        if (Math.hypot(ex - x, ey - y) > 2) {
          ctx.strokeStyle = grey ? 'rgba(170, 176, 184, 0.8)' : 'rgba(255, 178, 64, 0.95)';
          ctx.lineWidth = 2;
          if (grey) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(ex, ey);
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(x, y, 7, 0, 2 * Math.PI);
        ctx.fillStyle = grey ? 'rgba(96, 100, 106, 0.65)' : active ? 'rgba(255, 140, 0, 0.95)' : 'rgba(20, 20, 20, 0.55)';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = grey ? '#aab0b8' : active ? '#ffffff' : 'rgba(255, 178, 64, 0.95)';
        ctx.stroke();
        ctx.fillStyle = grey ? '#c9ced4' : '#ffffff';
        ctx.beginPath();
        ctx.arc(x, y, 2, 0, 2 * Math.PI);
        ctx.fill();
        ctx.font = '10px sans-serif';
        if (grey) ctx.fillStyle = '#aab0b8';
        ctx.fillText(String(i + 1), x + 9, y - 8);
        ctx.restore();
      });
    }

    // wireframe overlay (Original tab only, toolbar overlay menu): warped-
    // space tile nodes plotted at their original-frame source positions,
    // connected to their NESW warped-space neighbors. Under the subject
    // box/pins so those stay readable on top of the grid.
    if (!liveRect) this._drawWireframeOverlay(ctx, rect);

    // committed displayed area: box boundary only (color from the toolbar setting), no
    // darkened surround — the photo views must stay readable inside and outside the box
    const roi = dispRoi && dispRoi.x1 > dispRoi.x0 && dispRoi.y1 > dispRoi.y0 ? dispRoi : null;
    const boxColor = this.el.roiColor.value || 'white';
    if (roi && !liveRect) {
      const x0 = rect.x + roi.x0 * rect.w, y0 = rect.y + roi.y0 * rect.h;
      const x1 = rect.x + roi.x1 * rect.w, y1 = rect.y + roi.y1 * rect.h;
      ctx.strokeStyle = boxColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);
    }
    // in-progress drag rectangle (same color, thinner)
    if (liveRect) {
      const x0 = rect.x + liveRect.x0 * rect.w, y0 = rect.y + liveRect.y0 * rect.h;
      const x1 = rect.x + liveRect.x1 * rect.w, y1 = rect.y + liveRect.y1 * rect.h;
      ctx.strokeStyle = boxColor;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }

    // lasso outline in progress (filled preview + stroke)
    if (this._lassoPoints?.length) {
      ctx.beginPath();
      this._lassoPoints.forEach((p, i) => {
        const x = rect.x + p.u * rect.w, y = rect.y + p.v * rect.h;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.fill();
      ctx.strokeStyle = boxColor;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Ctrl straight-line preview: the outline of the stroke the next
    // Ctrl+click would paint — a capsule from the last paint point to the
    // cursor, plus the brush circle at the cursor end. Shared by the
    // selection-brush and robustness-paint tools.
    const selCtlDraw = this._selectionEditCtl();
    const brushCtl = !this._robustCtl() && (selCtlDraw?.tool === 'paint' || selCtlDraw?.tool === 'erase');
    const robustCtl2 = this.state.robustTool === 'paint' && this._robustCtl();
    if (this._ctrlStroke && this._cursor && this._lastPaintPoint && (brushCtl || robustCtl2) && !liveRect) {
      const rOutCss = (this.state.brush.size * rect.w) / 2;
      const ax = rect.x + this._lastPaintPoint.u * rect.w, ay = rect.y + this._lastPaintPoint.v * rect.h;
      const bx = rect.x + this._cursor.u * rect.w, by = rect.y + this._cursor.v * rect.h;
      ctx.save();
      ctx.lineWidth = Math.max(1, rOutCss * 2);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      const [tr, tg, tb] = MASK_TINTS[this.state.maskColor] ?? MASK_TINTS.red;
      ctx.strokeStyle = robustCtl2 ? 'rgba(255,255,255,0.22)' : `rgba(${tr}, ${tg}, ${tb}, 0.22)`;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
      ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      const circle = (r) => { ctx.beginPath(); ctx.arc(bx, by, Math.max(0.5, r), 0, 2 * Math.PI); ctx.stroke(); };
      ctx.setLineDash([]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
      circle(rOutCss);
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
      circle(rOutCss);
      if (robustCtl2) {
        const rIn = rOutCss * this.state.brush.hardness;
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
        if (rIn > 0.5) circle(rIn);
      }
      ctx.restore();
    }

    // brush stroke preview + circular brush cursor (radius = brush size) —
    // shared by the subject / refine-area / mesh-mask brush tools
    if (!this._robustCtl() && selCtlDraw && (selCtlDraw.tool === 'paint' || selCtlDraw.tool === 'erase')) {
      const rOutCss = (this.state.brush.size * rect.w) / 2;
      const st = this._brushStroke;
      if (st?.points?.length) {
        // one thick polyline for the swept area (per-dab circles would leave
        // a trail of ghost cursor outlines along the path in erase mode)
        ctx.beginPath();
        st.points.forEach((p, i) => {
          const x = rect.x + p.u * rect.w, y = rect.y + p.v * rect.h;
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        });
        ctx.lineWidth = Math.max(1, rOutCss * 2);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        if (st.erase) {
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
          ctx.setLineDash([6, 4]);
        } else {
          const [tr, tg, tb] = MASK_TINTS[this.state.maskColor] ?? MASK_TINTS.red;
          ctx.strokeStyle = `rgba(${tr}, ${tg}, ${tb}, 0.45)`;
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (this._cursor && !liveRect) {
        const cx = rect.x + this._cursor.u * rect.w;
        const cy = rect.y + this._cursor.v * rect.h;
        const circle = (r) => { ctx.beginPath(); ctx.arc(cx, cy, Math.max(0.5, r), 0, 2 * Math.PI); ctx.stroke(); };
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
        circle(rOutCss);
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
        circle(rOutCss);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
        ctx.beginPath();
        ctx.arc(cx, cy, 1.2, 0, 2 * Math.PI);
        ctx.fill();
      }
    }

    // robustness paint stroke preview + two-circle cursor (outer = brush
    // size, inner = full-strength radius from hardness) in the target color
    if (this.state.robustTool === 'paint' && this._robustCtl()) {
      const rOutCss = (this.state.brush.size * rect.w) / 2;
      const rInCss = rOutCss * this.state.brush.hardness;
      const st = this._robustStroke;
      if (st?.points?.length) {
        ctx.beginPath();
        st.points.forEach((p, i) => {
          const x = rect.x + p.u * rect.w, y = rect.y + p.v * rect.h;
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        });
        ctx.lineWidth = Math.max(1, rOutCss * 2);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = st.target ? 'rgba(255, 255, 255, 0.45)' : 'rgba(0, 0, 0, 0.5)';
        ctx.stroke();
      }
      if (this._cursor && !liveRect) {
        const cx = rect.x + this._cursor.u * rect.w;
        const cy = rect.y + this._cursor.v * rect.h;
        const circle = (r) => { ctx.beginPath(); ctx.arc(cx, cy, Math.max(0.5, r), 0, 2 * Math.PI); ctx.stroke(); };
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
        circle(rOutCss);
        if (rInCss > 0.5) circle(rInCss);
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
        circle(rOutCss);
        if (rInCss > 0.5) circle(rInCss);
      }
    }

    // Warped-tab hover line: cursor -> where that pixel came from in the
    // original frame, medoid-subtracted (selected area, else visible area).
    // Topmost geometry so it stays readable over brushes/badges beneath it.
    if (!liveRect) this._drawWarpCursorLine(ctx, rect);

    // +/- badges southeast of the cursor:
    // - subject tools: while Shift/Alt is held (+ add / − subtract; not
    //   during click-to-seed, whose clicks have no modifiers)
    // - robustness tools: ALWAYS while editing (+ = include / − = exclude,
    //   the effective target incl. Alt inversion; during a paint stroke
    //   the stroke's captured target, which is what will actually apply)
    const drawModBadge = (isPlus, brush) => {
      const rCss = brush ? (this.state.brush.size * rect.w) / 2 : 0;
      const dx = brush ? rCss * 0.75 : 10;
      const dy = brush ? rCss * 0.75 : 12;
      const px = rect.x + this._cursor.u * rect.w + dx;
      const py = rect.y + this._cursor.v * rect.h + dy;
      ctx.beginPath();
      ctx.arc(px, py, 7.5, 0, 2 * Math.PI);
      ctx.fillStyle = isPlus ? 'rgba(46, 160, 80, 0.95)' : 'rgba(210, 80, 60, 0.95)';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.font = '700 11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(isPlus ? '+' : '−', px, py + 0.5);
    };
    const robustCtlNow = this._robustCtl();
    if (this._cursor && this._cursorMod && !robustCtlNow && this._selectionEditCtl() && !this._refineClickActive()) {
      drawModBadge(this._cursorMod === 'add',
        this.state.subjectTool === 'paint' || this.state.subjectTool === 'erase');
    }
    if (this._cursor && robustCtlNow) {
      const target = this._robustStroke?.target ?? robustCtlNow.target;
      drawModBadge(target === 1, this.state.robustTool === 'paint');
    }
  }

  // -------------------------------------------------------------- render queue

  baseScaleFor(bmp) {
    const wrap = this.el.imageWrap;
    const availW = Math.max(wrap.clientWidth - 24, 100);
    const availH = Math.max(wrap.clientHeight - 24, 100);
    // no upper cap: all bitmaps are render-target-sized (≤ pane device pixels), so the fit
    // scale stays ≈1 and the cap would never bind
    return Math.min(availW / bmp.width, availH / bmp.height);
  }

  renderTargetSize() {
    // pooled GPU render size for the photo modes: roughly pane-sized, aspect-preserved.
    // The Merged view shows the merged result, which may be a CROP of the frames and
    // thus a different shape — use its aspect there so the render resolution is
    // not wasted on a letterbox (layout fits the actual bitmap either way).
    const wrap = this.el.imageWrap;
    const m = this.mergedResult;
    const merged = this.state.mode === 'merged' && m;
    const aspect = merged ? m.width / m.height : this.session.width / this.session.height;
    // device pixels: the canvas backing store must match the on-screen pixel grid, or
    // retina-class displays upscale the bitmap 2× and photo views look soft
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let cw = wrap.clientWidth - 24;
    let ch = wrap.clientHeight - 24;
    if (!(cw > 0)) cw = 1440; // pane hidden / not laid out yet — assume a typical fit size
    if (!(ch > 0)) ch = 900;
    let w = Math.min(cw, 1440) * dpr;
    let h = Math.round(w / aspect);
    const maxH = Math.max(Math.round(ch * dpr), 100);
    if (h > maxH) {
      h = maxH;
      w = Math.round(h * aspect);
    }
    return { outWidth: clamp(Math.round(w / 4) * 4, 64, 4096), outHeight: clamp(Math.round(h / 4) * 4, 64, 4096) };
  }

  /**
   * CSS extent of the WHOLE image at the current zoom — the coordinate frame shared by
   * the holder, the overlay and the scroll. Independent of the rendered bitmap, which
   * covers only the visible crop when zoomed in. Based on the last FULL render's bitmap
   * dims, falling back to the render target before the first render.
   */
  fullCssSize() {
    const s = this.displayScale();
    const d = this._lastFullDims;
    if (d) return { w: d.w * s, h: d.h * s };
    const t = this.renderTargetSize();
    return { w: t.outWidth * s, h: t.outHeight * s };
  }

  /**
   * True photographic magnification (image px → device px) for an internal
   * zoom state: 100% = 1 image pixel per display pixel, 200% = 1→2×2, as in
   * other photo programs. Derived from the CSS-extent geometry (independent
   * of bitmap render sizes): (fullCssW / imageW / currentZoom) × zoom × dpr.
   * Image width is the merged result's own dims in Merged mode (its pixels
   * are the image there), else the frame's sensor width. Internal zoom 1 is
   * still "fit" — only the displayed number changes.
   */
  zoomMagnification(zoom = this.state.zoom) {
    const imgW = this.state.mode === 'merged' && this.mergedResult ? this.mergedResult.width : this.session.width;
    if (!imgW || !this.state.zoom) return zoom;
    const cssPerImagePx = this.fullCssSize().w / imgW / this.state.zoom;
    return cssPerImagePx * zoom * (window.devicePixelRatio || 1);
  }

  formatZoomPercent(zoom = this.state.zoom) {
    const m = this.zoomMagnification(zoom);
    return `${m < 0.1 ? (m * 100).toFixed(1) : Math.round(m * 100)}%`;
  }

  updateZoomBadge(suffix = '  (double-click to reset)') {
    this.el.zoomBadge.hidden = false;
    this.el.zoomBadge.textContent = `${this.formatZoomPercent()}${suffix}`;
  }

  /** Texels the Warped view currently warps by: the selected stage grid
   *  while the stage slider is parked on an intermediate phase, else the
   *  cached float display grid (the same peek the shift badge uses). */
  _warpCursorTexels(idx) {
    if (this.state.mode === 'warped' && this.state.alignStage != null) {
      const stage = this.session.stageDisplayTexels?.(idx, this.state.alignStage);
      if (stage) return stage;
    }
    const f = this.session.frame(idx);
    return this.session.displayFloatTexelsCached?.(idx) ?? f?.texels ?? null;
  }

  /** Frame fractions of the viewport's visible window under `rect` (the
   *  overlay rect in CSS px; the viewport is the wrap's client box). At fit
   *  this clamps to the whole frame; zoomed/panned it is the visible crop. */
  _visibleFractions(rect) {
    const full = { x0: 0, y0: 0, x1: 1, y1: 1 };
    if (!rect?.w || !rect?.h) return full;
    const vw = this.el.imageWrap.clientWidth, vh = this.el.imageWrap.clientHeight;
    if (!(vw > 0 && vh > 0)) return full;
    const x0 = clamp(-rect.x / rect.w, 0, 1), y0 = clamp(-rect.y / rect.h, 0, 1);
    const x1 = clamp((vw - rect.x) / rect.w, 0, 1), y1 = clamp((vh - rect.y) / rect.h, 0, 1);
    return (x1 > x0 && y1 > y0) ? { x0, y0, x1, y1 } : full;
  }

  /**
   * Medoid shift (sensor px) subtracted by the Warped-tab cursor line: the
   * subject medoid of the selected area when a subject is set (the canonical
   * registration the Original view and the shift badge use — computed on
   * the medoid-reference grid, frozen-aware), else the medoid of the tiles
   * inside the currently displayed (visible) area, computed on the grid
   * being inspected. Cached per frame/subject/visible-window/grid: the
   * visible-window key is quantized to 1e-3 frame fractions so pans only
   * recompute when the window actually moves.
   */
  _warpCursorMedoidSensor(idx, tex, rect) {
    const subj = this.currentSubject();
    let vis = null, key, medTex = tex;
    if (subj) {
      medTex = this.session.medoidReferenceTexelsCached?.(idx) ?? tex;
      const fr = this.session._frozenMedoid?.idx === idx
        ? `:frozen${this.session._frozenMedoid.dx},${this.session._frozenMedoid.dy}` : '';
      key = `subj:${idx}:${this._subjectVersion ?? 0}${fr}`;
    } else {
      const q = (v) => Math.round(v * 1000) / 1000;
      const v0 = this._visibleFractions(rect);
      vis = { x0: q(v0.x0), y0: q(v0.y0), x1: q(v0.x1), y1: q(v0.y1) };
      key = `vis:${idx}:${vis.x0},${vis.y0},${vis.x1},${vis.y1}`;
    }
    const cached = this._warpMedoidCache;
    if (cached?.key === key && cached.tex === medTex) return [cached.mx, cached.my];
    let mx = 0, my = 0;
    if (subj) {
      [mx, my] = this._meshOriginalMedoidSensor(idx);
    } else if (tex && !this.session.frame(idx)?.isRef) {
      const [dx, dy] = this.session.subjectMedoidShift(idx, { kind: 'box', roi: vis }, tex);
      const ds = this.session.tileInfo.downscale;
      mx = dx * ds; my = dy * ds;
    }
    this._warpMedoidCache = { key, tex: medTex, mx, my };
    return [mx, my];
  }

  /**
   * Warped-tab hover line: from the cursor to where that pixel came from in
   * the original frame (cursor + warp shift there), with the medoid shift
   * of the selected area (or of the visible area when nothing is selected)
   * subtracted — so the line shows the local deformation around the bulk
   * registration, exactly the quantity the Alignment view colors. The
   * endpoint is ringed (source position in the medoid-registered frame).
   * Returns the geometry {x, y, ex, ey, dx, dy} (CSS px + residual sensor
   * px), or null when nothing applies; a ~zero residual returns the
   * geometry without drawing.
   */
  _drawWarpCursorLine(ctx, rect) {
    if (this.state.mode !== 'warped' || !this._cursor || !rect?.w || !rect?.h) return null;
    const idx = this.state.selectedIdx;
    const f = this.session.frame(idx);
    if (!f) return null;
    const tex = this._warpCursorTexels(idx);
    if (!tex) return null;
    const [dx, dy] = this.session._shiftAtTexels(tex, this._cursor.u, this._cursor.v);
    const [mx, my] = this._warpCursorMedoidSensor(idx, tex, rect);
    const x = rect.x + this._cursor.u * rect.w, y = rect.y + this._cursor.v * rect.h;
    const ex = x + ((dx - mx) / this.session.width) * rect.w;
    const ey = y + ((dy - my) / this.session.height) * rect.h;
    if (!Number.isFinite(ex) || !Number.isFinite(ey)) return null;
    const out = { x, y, ex, ey, dx: dx - mx, dy: dy - my };
    if (Math.hypot(ex - x, ey - y) < 1.5) return out;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.6)';
    ctx.lineWidth = 3.5;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 178, 64, 0.95)';
    ctx.lineWidth = 1.75;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey); ctx.stroke();
    const len = Math.hypot(ex - x, ey - y);
    if (len > 10) {
      const ux = (ex - x) / len, uy = (ey - y) / len, px = -uy, py = ux, hs = 7, hw = 4;
      ctx.fillStyle = 'rgba(255, 178, 64, 0.95)';
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - ux * hs + px * hw, ey - uy * hs + py * hw);
      ctx.lineTo(ex - ux * hs - px * hw, ey - uy * hs - py * hw);
      ctx.closePath();
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(ex, ey, 4, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(255, 178, 64, 0.95)';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.stroke();
    ctx.restore();
    return out;
  }

  /**
   * Wireframe overlay (Original tab, overlayKind 'wireframe'): one point
   * per tile node — the node center as positioned in warped (reference)
   * space, mapped to where that location comes from in the original frame
   * (center + the node's display-grid shift) and registered exactly like
   * the Original view itself (subject medoid subtracted, so points land on
   * the pictured content). Each point is connected to its east/south
   * neighbors in warped space, so a well-behaved warp shows a regular grid
   * and a stretched/folded tile shows as a distorted cell. Segments and
   * points are viewport-culled. Returns {points, segments} counts.
   */
  _drawWireframeOverlay(ctx, rect) {
    if (this.state.mode !== 'original' || this.state.overlayKind !== 'wireframe' || !rect?.w || !rect?.h) return null;
    const idx = this.state.selectedIdx;
    const f = this.session.frame(idx);
    if (!f) return null;
    const geom = this.session._meshGeom();
    const gw = geom.gridW, gh = geom.gridH;
    if (!gw || !gh) return null;
    const tex = f.isRef ? null : (this.session.displayFloatTexelsCached?.(idx) ?? f.texels);
    const [mx, my] = this._meshOriginalMedoidSensor(idx);
    const W = this.session.width, H = this.session.height;
    const px = new Float32Array(gw * gh), py = new Float32Array(gw * gh);
    for (let ty = 0; ty < gh; ty++) {
      for (let tx = 0; tx < gw; tx++) {
        const { u, v } = tileNodeSourceFractions(tex, geom, tx, ty);
        const i = ty * gw + tx;
        px[i] = rect.x + (u - mx / W) * rect.w;
        py[i] = rect.y + (v - my / H) * rect.h;
      }
    }
    const alpha = clamp(this.state.overlayStrength, 0, 1);
    const vw = this.el.imageWrap.clientWidth, vh = this.el.imageWrap.clientHeight;
    const m = 48;
    const hits = (ax, ay, bx, by) =>
      Math.max(ax, bx) >= -m && Math.min(ax, bx) <= vw + m
      && Math.max(ay, by) >= -m && Math.min(ay, by) <= vh + m;
    const segPath = new Path2D();
    let segments = 0;
    for (let ty = 0; ty < gh; ty++) {
      for (let tx = 0; tx < gw; tx++) {
        const i = ty * gw + tx;
        if (tx + 1 < gw && hits(px[i], py[i], px[i + 1], py[i + 1])) {
          segPath.moveTo(px[i], py[i]); segPath.lineTo(px[i + 1], py[i + 1]); segments++;
        }
        if (ty + 1 < gh && hits(px[i], py[i], px[i + gw], py[i + gw])) {
          segPath.moveTo(px[i], py[i]); segPath.lineTo(px[i + gw], py[i + gw]); segments++;
        }
      }
    }
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (segments) {
      ctx.strokeStyle = `rgba(0, 0, 0, ${0.55 * alpha})`;
      ctx.lineWidth = 3;
      ctx.stroke(segPath);
      ctx.strokeStyle = `rgba(255, 178, 64, ${alpha})`;
      ctx.lineWidth = 1.25;
      ctx.stroke(segPath);
    }
    const dotPath = new Path2D();
    let dots = 0;
    for (let i = 0; i < gw * gh; i++) {
      if (px[i] < -m || px[i] > vw + m || py[i] < -m || py[i] > vh + m) continue;
      dotPath.rect(px[i] - 1, py[i] - 1, 2, 2);
      dots++;
    }
    if (dots) {
      ctx.fillStyle = `rgba(255, 178, 64, ${alpha})`;
      ctx.fill(dotPath);
    }
    ctx.restore();
    return { points: gw * gh, segments, dots };
  }

  /** Alignment-tab cursor readout (bottom-left badge twin of the zoom
   *  badge): the shift at the cursor in sensor px to 0.1, as displayed in
   *  the Alignment view (subject-medoid-relative when a subject is set).
   *  Fixed-width signed numbers + tabular mono so digits never jitter. */
  _updateShiftBadge() {
    const el = this.el.shiftBadge;
    if (!el) return;
    const hide = () => { el.hidden = true; };
    if (this.aborted || this.state.mode !== 'alignment' || !this._cursor) return hide();
    const idx = this.state.selectedIdx;
    const f = this.session.frame(idx);
    if (!f || f.isRef) return hide();
    const tex = this.session.displayFloatTexelsCached?.(idx) ?? f.texels;
    if (!tex) return hide();
    let [dx, dy] = this.session._shiftAtTexels(tex, this._cursor.u, this._cursor.v);
    const subj = this.currentSubject();
    if (subj) {
      const medTex = this.session.medoidReferenceTexelsCached?.(idx) ?? tex;
      const key = `${idx}|${this._subjectVersion ?? 0}`;
      if (this._shiftMedoidCache?.key !== key || this._shiftMedoidCache?.tex !== medTex) {
        const [mx, my] = this.session.subjectMedoidShift(idx, subj, medTex);
        const ds = this.session.tileInfo.downscale;
        this._shiftMedoidCache = { key, tex: medTex, mx: mx * ds, my: my * ds };
      }
      dx -= this._shiftMedoidCache.mx;
      dy -= this._shiftMedoidCache.my;
    }
    const fmt = (v) => {
      const a = Math.abs(v) < 0.05 ? 0 : v;
      return `${a < 0 ? '-' : '+'}${Math.abs(a).toFixed(1).padStart(5, '0')}`;
    };
    el.textContent = `dx ${fmt(dx)} dy ${fmt(dy)}`;
    el.hidden = false;
  }

  /** Visible-window sensor-px rect when zoomed into a photo view (else null) —
   *  passed to neighbour prefetch so zoomed scrubs warm region develops. */
  _currentCropRectPx() {
    if (this.state.zoom <= 1) return null;
    const c = this.currentRenderParams().crop;
    if (!c) return null;
    const W = this.session.width, H = this.session.height;
    return {
      x0: Math.round(c.x * W), y0: Math.round(c.y * H),
      x1: Math.round((c.x + c.w) * W), y1: Math.round((c.y + c.h) * H),
    };
  }

  currentRenderParams() {
    const s = this.state;
    const target = this.renderTargetSize();
    // photo/merged views zoomed past fit: render only the visible region, at pane device
    // resolution — the bitmap then maps 1:1 onto the screen at any zoom depth
    let crop = null;
    let outWidth = target.outWidth, outHeight = target.outHeight;
    if (s.mode !== 'alignment' && s.mode !== 'lkr-alignment' && s.mode !== 'lkr-weights' && s.mode !== 'difference' && s.mode !== 'mask' && s.zoom > 1) {
      const full = this.fullCssSize();
      const wrap = this.el.imageWrap;
      // visible fraction of the IMAGE: measure from the holder origin in content
      // coordinates (nonzero on an axis the image still fits and is centered on —
      // there the scroll is 0 and the fractions clamp to the full extent, as before)
      const ox = this.el.holder.offsetLeft, oy = this.el.holder.offsetTop;
      let x0 = clamp((wrap.scrollLeft - ox) / full.w, 0, 1);
      let y0 = clamp((wrap.scrollTop - oy) / full.h, 0, 1);
      let x1 = clamp((wrap.scrollLeft - ox + wrap.clientWidth) / full.w, 0, 1);
      let y1 = clamp((wrap.scrollTop - oy + wrap.clientHeight) / full.h, 0, 1);
      // re-inspection restore: the scroll position is still the fresh-view
      // default (top-left), so center the crop on the carried-over point
      // instead — the first paint already shows the restored region.
      if (this._restoreView) {
        const vw = wrap.clientWidth / full.w, vh = wrap.clientHeight / full.h;
        if (vw > 0 && vw < 1 && vh > 0 && vh < 1) {
          x0 = clamp(this._restoreView.x - vw / 2, 0, 1 - vw);
          y0 = clamp(this._restoreView.y - vh / 2, 0, 1 - vh);
          x1 = x0 + vw; y1 = y0 + vh;
        }
      }
      if (x1 - x0 > 0.01 && y1 - y0 > 0.01) {
        crop = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cw = wrap.clientWidth > 0 ? wrap.clientWidth : 1440;
        const ch = wrap.clientHeight > 0 ? wrap.clientHeight : 900;
        outWidth = clamp(Math.round(cw * dpr / 4) * 4, 64, 4096);
        outHeight = clamp(Math.round(ch * dpr / 4) * 4, 64, 4096);
      }
    }
    return {
      mode: s.mode,
      // Alignment stage slider (null = final displayed alignment); the
      // Alignment and Warped tabs both consume it (shared setting)
      stageIdx: (s.mode === 'alignment' || s.mode === 'warped') ? s.alignStage : null,
      alignmentScale: s.alignShared ? this.session.alignmentScale : Math.max(Math.round(s.alignManualScale), 1),
      subject: this.currentSubject(),
      // the mask view computes the selected merge algorithm's robustness weights
      ...(s.mode === 'mask' ? { algorithm: s.algorithm, noiseReduction: s.noiseReduction } : {}),
      diffWhiteOverride: (s.mode === 'difference' && s.diffShared && s.matchExposure && this.session.calibrated)
        ? s.diffGain * this.session.medianDiffMean : null,
      diffGain: s.diffGain,
      matchExposure: s.matchExposure,
      // SR diagnostic planes: linear by default, γ 1/2.2 when the gear-popover toggle is on
      linear: !s.srDiagGamma,
      // Warped/Reference HF display mode (shared setting; inspect.js applies
      // it only while the SR HF merge setting is on)
      hfDisplay: s.hfDisplayMode,
      outWidth,
      outHeight,
      crop,
    };
  }

  scheduleRender() {
    this.updateThumbnails();
    const params = this.currentRenderParams();
    this._lastRenderParams = params; // overlay bitmaps size themselves from these dims
    // the subject (mask data) must never be serialized into the key — use its lightweight fragment
    const key = JSON.stringify(params, (k, v) => (k === 'subject' ? this._subjectRenderKey(v) : v));
    // a parameter change invalidates queued requests so control changes respond instantly;
    // repeated identical requests coalesce
    if (key !== this.lastQueuedKey) {
      this.renderQueue.length = 0;
      this.lastQueuedKey = key;
    }
    const req = { idx: this.state.selectedIdx, params, key };
    const last = this.renderQueue[this.renderQueue.length - 1];
    if (!last || last.idx !== req.idx || last.key !== req.key) {
      this.renderQueue.push(req);
      if (this.renderQueue.length > 64) this.renderQueue.shift();
    }
    this.pumpRenders();
    this.refreshStatsText();
  }

  /**
   * Copy of bitmap.rgba with alpha from the frame's effective robustness
   * mask (computed weights blended with any painted override — the same
   * plane the Robustness tab shows): alpha = weight, so painted-exclude
   * areas become transparent holes over the chosen transparency backdrop
   * and discarded tiles fade to it. Returns the original buffer when no mask
   * applies (LK-Reloaded trust is closed-loop; mask unavailable).
   * Crop renders cover a normalized sub-rect of the frame.
   */
  /** Synchronous core of _applyRobustnessOpacity (mask object already in
   *  hand — e.g. peeked from the session cache for the zoom preview). */
  _opacityRgbaWithMask(bitmap, crop, m) {
    if (!m?.rgba || !m.width || !m.height) return bitmap.rgba;
    const { width: w, height: h } = bitmap;
    const mw = m.width, mh = m.height;
    // Sample the mask's r bytes directly (bilinear in byte units, alpha =
    // round(clamped avg)) — avoids materializing a float weights plane
    // (mw*mh conversion loop + 4-96MB allocation) per mask.
    const weights = m.rgba; // r byte at [4*i]
    // Sampling rect in MASK-plane fractions: full masks map by frame
    // fractions; windowed masks (m.origin set) map the sensor crop window
    // into the cropped mask's local coordinates.
    let rx0 = 0, ry0 = 0, rw = mw, rh = mh;
    if (m.origin) {
      const gb = m.guideBlock || 1;
      const fw = m.frameW || mw * gb, fh = m.frameH || mh * gb;
      const sx0 = crop ? crop.x * fw : 0, sy0 = crop ? crop.y * fh : 0;
      const sw = crop ? crop.w * fw : fw, sh = crop ? crop.h * fh : fh;
      rx0 = (sx0 - m.origin.x) / gb; ry0 = (sy0 - m.origin.y) / gb;
      rw = sw / gb; rh = sh / gb;
    } else if (crop) {
      rx0 = crop.x * mw; ry0 = crop.y * mh;
      rw = crop.w * mw; rh = crop.h * mh;
    }
    // Fused bilinear sample (sampleFloatPlane math) + alpha write, one pass.
    // Column sampling params are y-invariant — precompute once per render.
    const rgba = new Uint8ClampedArray(bitmap.rgba);
    const colX0 = new Int32Array(w), colX1 = new Int32Array(w), colFx = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      const sx = Math.min(mw - 1, Math.max(0, rx0 + ((x + 0.5) / w) * rw - 0.5));
      const x0 = Math.floor(sx);
      colX0[x] = x0; colX1[x] = Math.min(mw - 1, x0 + 1); colFx[x] = sx - x0;
    }
    for (let y = 0; y < h; y++) {
      const sy = Math.min(mh - 1, Math.max(0, ry0 + ((y + 0.5) / h) * rh - 0.5));
      const y0 = Math.floor(sy), y1 = Math.min(mh - 1, y0 + 1), fy = sy - y0;
      const row0 = y0 * mw * 4, row1 = y1 * mw * 4, outRow = y * w;
      for (let x = 0; x < w; x++) {
        const fx = colFx[x];
        const c0 = colX0[x] * 4, c1 = colX1[x] * 4;
        const v = (1 - fy) * ((1 - fx) * weights[row0 + c0] + fx * weights[row0 + c1])
          + fy * ((1 - fx) * weights[row1 + c0] + fx * weights[row1 + c1]);
        rgba[(outRow + x) * 4 + 3] = Math.round(Math.min(255, Math.max(0, v)));
      }
    }
    return rgba;
  }

  /**
   * Composite an alpha-modulated RGBA copy over an opaque backdrop bitmap
   * (same dimensions), in place: out = fg·a + bg·(1−a), alpha forced to 255.
   * Returns the input unchanged when the backdrop doesn't match its size.
   */
  _compositeOverBitmap(rgba, bg) {
    if (!bg?.rgba || bg.rgba.length !== rgba.length) return rgba;
    const b = bg.rgba;
    for (let i = 0; i < rgba.length; i += 4) {
      const a = rgba[i + 3] / 255;
      if (a >= 1) continue;
      const ia = 1 - a;
      rgba[i] = rgba[i] * a + b[i] * ia;
      rgba[i + 1] = rgba[i + 1] * a + b[i + 1] * ia;
      rgba[i + 2] = rgba[i + 2] * a + b[i + 2] * ia;
      rgba[i + 3] = 255;
    }
    return rgba;
  }

  /**
   * The reference frame rendered with the SAME params as the foreground
   * (mode, size, crop, subject…), so it registers pixel-for-pixel under it:
   * Warped/Original composite over the reference photo, Alignment over its
   * (black) zero field, Difference over its (black) self-difference.
   * Cached by params key — the reference bitmap is frame-independent, so
   * scrubbing frames reuses it.
   */
  async _referenceBackdropBitmap(params) {
    const key = JSON.stringify(params, (k, v) => (k === 'subject' ? this._subjectRenderKey(v) : v));
    const c = this._refBackdropCache;
    if (c && c.key === key) return c.bitmap;
    const { bitmap } = await this.session.renderFrame(this.session.refIdx, params);
    this._refBackdropCache = { key, bitmap };
    return bitmap;
  }

  /** Reference photo render params for the view overlay: the reference frame
   *  as the Warped view (itself, unwarped) at the current fit/pane size.
   *  With cropAware (the toolbar overlay), a zoomed view's visible-window
   *  crop rides along so the bitmap is rendered at pane resolution over
   *  just that window — like the main photo renders — instead of a
   *  full-frame bitmap stretched over the zoomed rect (badly pixelated).
   *  The Original-tab pin patch uses the full-frame variant (its canvas
   *  is sampled in full-frame fractions). */
  _viewOverlayParams(cropAware = false) {
    const p = this._lastRenderParams ?? this.currentRenderParams();
    const params = { mode: 'warped', outWidth: p.outWidth, outHeight: p.outHeight };
    if (cropAware && p.crop) params.crop = p.crop;
    return params;
  }

  _semanticUseDepth() {
    return !!document.getElementById('depthEdgePrior')?.checked;
  }

  _viewOverlayKey(kind, cropAware = false) {
    if (kind.startsWith('prob')) {
      // tile-resolution scalar debug grid for the selected frame
      const hov = kind === 'probInfluence' && this._probHover
        ? `:${this._probHover.tx},${this._probHover.ty}` : '';
      return `${kind}:${this.state.selectedIdx}:${this.session._displayGridVersion ?? 0}${hov}`;
    }
    if (kind === 'semanticEdges') {
      // the semantic canvas is built at the edge map's own resolution
      return edgeMapData(this.session.edgeMap)
        ? 'semanticEdges:session'
        : `semanticEdges:${this.session.refIdx}:${this._semanticUseDepth() ? 'depth' : 'sam'}`;
    }
    const p = this._viewOverlayParams(cropAware);
    const c = cropAware && p.crop
      ? `c${p.crop.x.toFixed(4)},${p.crop.y.toFixed(4)},${p.crop.w.toFixed(4)},${p.crop.h.toFixed(4)}:`
      : '';
    return `${kind}:${c}${p.outWidth}x${p.outHeight}`;
  }

  _bitmapToCanvas(bmp) {
    const cv = document.createElement('canvas');
    cv.width = bmp.width; cv.height = bmp.height;
    cv.getContext('2d').putImageData(new ImageData(bmp.rgba, bmp.width, bmp.height), 0, 0);
    return cv;
  }

  /** Semantic edge map as a white-on-transparent canvas (alpha = edge
   *  probability lifted by γ0.6, the Edge prior tab's visibility mapping). */
  _semanticEdgeCanvas(em) {
    const { data, width: w, height: h } = em;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      rgba[o] = 255; rgba[o + 1] = 255; rgba[o + 2] = 255;
      rgba[o + 3] = Math.round(clamp(data[i], 0, 1) ** 0.6 * 255);
    }
    return this._bitmapToCanvas({ rgba, width: w, height: h });
  }

  /**
   * The semantic edge map for the overlay: the session's own edge-prior map
   * when the burst aligned with the prior, else computed on demand with the
   * same provider the prior uses (edgeMapForFrame — SlimSAM, reusing this
   * inspector's cached reference encode, or Depth Anything when the
   * depth-edge prior setting is on). Negative results are cached per key
   * so a failed model load doesn't retry on every overlay redraw.
   */
  /** probLK scalar debug grid as heatmap canvas (tile resolution,
   *  full-frame fractions like the semantic canvas). Uncertainty:
   *  sqrt(trace cov) px, log-ish scale capped 4px, red=uncertain.
   *  Edge proximity e in [0,1] white. Confidence in [0,1] green. */
  /** Exact seed-influence row for hovered tile (adjoint diffusion),
   *  cached per tile/frame/grid-version. Null without probDebug/conf. */
  _probInfluenceData(dbg) {
    if (!dbg?.conf || !this._probHover) return null;
    const key = `${this.state.selectedIdx}:${this.session._displayGridVersion ?? 0}:${this._probHover.tx},${this._probHover.ty}`;
    if (this._probInfluenceCache?.key === key) return this._probInfluenceCache.data;
    const data = diffusionInfluence(dbg.conf, dbg.w, dbg.h,
      this._probHover.tx, this._probHover.ty, {
        iterations: dbg.seedIterations ?? 256,
        alphaScale: dbg.seedAlpha ?? 0.45,
        edgeWeights: dbg.edgeWeights ?? null,
        edgeStrength: dbg.edgeStrength ?? 0,
      });
    this._probInfluenceCache = { key, data };
    return data;
  }

  _probDebugCanvas(kind) {
    const dbg = this.session.probDebugFor?.(this.state.selectedIdx);
    if (!dbg) return null;
    const { w, h } = dbg;
    const data = kind === 'probUncertainty' ? dbg.uncertainty
      : kind === 'probEdge' ? dbg.edgeE
      : kind === 'probInfluence' ? this._probInfluenceData(dbg) : dbg.conf;
    if (!data) return null;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Influence display: log relative to max with floor at 1e-4 of max,
    // transparent below floor (previous absolute log + 0.15 alpha floor
    // painted a pink baseline over the whole frame).
    let infMax = 0;
    if (kind === 'probInfluence') for (let i = 0; i < w * h; i++) if (data[i] > infMax) infMax = data[i];
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      let v = kind === 'probUncertainty'
        ? Math.min(1, Math.log1p(data[i]) / Math.log1p(4))
        : kind === 'probInfluence'
          ? (infMax > 0 && data[i] > infMax * 1e-4
            ? Math.min(1, (Math.log10(data[i] / infMax) + 4) / 4) : 0)
          : Math.min(1, Math.max(0, data[i]));
      if (kind === 'probUncertainty') { rgba[o] = 255; rgba[o + 1] = Math.round(255 * (1 - v)); }
      else if (kind === 'probConf') { rgba[o + 1] = 255; rgba[o] = Math.round(255 * (1 - v)); }
      else if (kind === 'probInfluence') { rgba[o] = 255; rgba[o + 1] = Math.round(200 * v); rgba[o + 2] = Math.round(255 * (1 - v)); }
      else { rgba[o] = 255; rgba[o + 1] = 255; rgba[o + 2] = 255; }
      rgba[o + 3] = kind === 'probInfluence'
        ? Math.round(v * 255)
        : Math.round((0.15 + 0.85 * v) * 255);
    }
    if (kind === 'probInfluence' && this._probHover) {
      const o = (this._probHover.ty * w + this._probHover.tx) * 4;
      rgba[o] = rgba[o + 1] = rgba[o + 2] = 255; rgba[o + 3] = 255;
    }
    const cv = this._bitmapToCanvas({ rgba, width: w, height: h });
    cv._probDebug = true;
    return cv;
  }

  async _semanticEdgeData() {
    const fromSession = edgeMapData(this.session.edgeMap);
    if (fromSession) return fromSession;
    const useDepth = this._semanticUseDepth();
    const key = `${this.session.refIdx}:${useDepth ? 'depth' : 'sam'}`;
    if (this._semanticEdgeCache?.key === key) return this._semanticEdgeCache.data;
    if (this._semanticEdgeLoad?.key === key) return this._semanticEdgeLoad.promise;
    const promise = (async () => {
      const frame = this.session.framesIn[this.session.refIdx];
      const opts = useDepth ? { useDepth: true } : {};
      if (!useDepth) {
        try { opts.handle = await this._segmentationHandle(); } catch { /* the provider encodes itself */ }
      }
      const data = edgeMapData(await edgeMapForFrame(frame, opts));
      this._semanticEdgeCache = { key, data };
      return data;
    })();
    this._semanticEdgeLoad = { key, promise };
    try { return await promise; } finally {
      if (this._semanticEdgeLoad?.promise === promise) this._semanticEdgeLoad = null;
    }
  }

  /** Cache an overlay canvas under its key (Map, insertion-ordered, capped
   *  so a pane-size canvas or two per kind at most — null = load failed). */
  _viewOverlayCacheSet(key, canvas) {
    const c = this._viewOverlayCache;
    if (c.has(key)) c.delete(key);
    c.set(key, canvas);
    while (c.size > 6) c.delete(c.keys().next().value);
  }

  /**
   * Load the overlay layer canvas for `key`. SINGLE-FLIGHT: at most one
   * load runs at a time; a request arriving mid-load becomes the pending
   * (latest-wins) load started when the current one lands. Results are
   * cached PER KEY (never discarded for being superseded), so a key that
   * flip-flops (e.g. fit-size vs crop-size render params during a mode
   * switch + pin drag) hits the cache instead of recomputing a full-frame
   * lumaEdgeBitmap on every redraw — the previous queue-per-key design
   * could saturate the main thread with back-to-back edge computations
   * whose results were all thrown away as "superseded". On completion the
   * canvas is cached (null on failure) and the overlay redraws.
   */
  _loadViewOverlay(kind, key, cropAware = false) {
    if (this._viewOverlayCache.has(key)) return;
    if (this._viewOverlayLoad) {
      this._viewOverlayPending = { kind, key, cropAware };
      return;
    }
    this._viewOverlayStartLoad(kind, key, cropAware);
  }

  _viewOverlayStartLoad(kind, key, cropAware = false) {
    const run = async () => {
      let canvas = null;
      try {
        if (kind.startsWith('prob')) {
          canvas = this._probDebugCanvas(kind);
        } else if (kind === 'semanticEdges') {
          const em = await this._semanticEdgeData();
          if (em) canvas = this._semanticEdgeCanvas(em);
        } else {
          const { bitmap } = await this.session.renderFrame(this.session.refIdx, this._viewOverlayParams(cropAware));
          canvas = this._bitmapToCanvas(kind === 'refEdges'
            ? lumaEdgeBitmap(bitmap.rgba, bitmap.width, bitmap.height)
            : kind === 'refHF'
              ? referenceHfBitmap(bitmap.rgba, bitmap.width, bitmap.height)
              : bitmap);
        }
      } catch { canvas = null; }
      if (!this.aborted) {
        this._viewOverlayCacheSet(key, canvas);
        this.drawOverlay();
      }
    };
    const promise = run();
    this._viewOverlayLoad = { key, promise };
    promise.catch(() => {}).finally(() => {
      if (this._viewOverlayLoad?.promise === promise) this._viewOverlayLoad = null;
      const pending = this._viewOverlayPending;
      if (pending && !this.aborted) {
        this._viewOverlayPending = null;
        if (!this._viewOverlayCache.has(pending.key)) this._viewOverlayStartLoad(pending.kind, pending.key, pending.cropAware);
      }
    });
  }

  /** Synchronous peek at the overlay layer canvas; kicks the async load on a
   *  cache miss and returns null until it lands (drawOverlay redraws then). */
  _viewOverlayCanvas() {
    const kind = this.state.overlayKind;
    // 'wireframe' is drawn as vectors by _drawWireframeOverlay, not a bitmap layer
    if (kind === 'none' || kind === 'wireframe' || !OVERLAY_MODES.includes(this.state.mode)) return null;
    const key = this._viewOverlayKey(kind, true);
    if (this._viewOverlayCache.has(key)) return this._viewOverlayCache.get(key);
    this._loadViewOverlay(kind, key, true);
    return null;
  }

  _drawViewOverlay(ctx, rect) {
    const cv = this._viewOverlayCanvas();
    if (!cv) return;
    ctx.save();
    if (cv._probDebug) ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = clamp(this.state.overlayStrength, 0, 1);
    // Zoomed photo views render only the visible crop: the reference-kind
    // canvases are themselves that crop (drawn into the crop's sub-rect of
    // the full-image rect); the semantic canvas is full-frame, so its
    // source is sub-rect cropped instead. At fit (no crop) both are the
    // plain full-rect draw.
    const crop = this._lastRenderParams?.crop;
    if (!crop) {
      ctx.drawImage(cv, rect.x, rect.y, rect.w, rect.h);
    } else {
      const dx = rect.x + crop.x * rect.w, dy = rect.y + crop.y * rect.h;
      const dw = crop.w * rect.w, dh = crop.h * rect.h;
      if (this.state.overlayKind === 'semanticEdges' || this.state.overlayKind.startsWith('prob')) {
        ctx.drawImage(cv, crop.x * cv.width, crop.y * cv.height, crop.w * cv.width, crop.h * cv.height, dx, dy, dw, dh);
      } else {
        ctx.drawImage(cv, dx, dy, dw, dh);
      }
    }
    ctx.restore();
    if (this.state.overlayKind === 'probInfluence' && this._probHover) {
      this._drawProbInfluenceReadout(ctx, rect);
    }
  }

  /** Data-term diagnostic lines for the hovered tile (probLK.js
   *  debugDataTerm capture): per-level fy trajectory prior -> posterior
   *  with the data-only estimate, cost-vs-dy argmin and cost at
   *  prior/posterior/neighbor-median dy (coarsest + finest), top/bottom
   *  window-half implied fy, and the gain/bias counterfactual. All
   *  flows level-0 px; dy offsets relative to that level's prior fy. */
  _probDataTermLines(dbg, tx, ty) {
    const dt = dbg.dataTerm;
    if (!dt?.traj || !dbg.flow) return [];
    const i = ty * dbg.w + tx;
    const f1 = (v) => Number.isFinite(v) ? v.toFixed(1) : 'n/a';
    const f2 = (v) => Number.isFinite(v) ? v.toFixed(2) : 'n/a';
    const f3 = (v) => Number.isFinite(v) ? v.toFixed(3) : 'n/a';
    const fc = (v) => !Number.isFinite(v) ? 'n/a' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2);
    // Neighbor-median final flow (3x3 excluding center): the
    // "aligned like the adjacent tiles" reference.
    const nfx = [], nfy = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const xx = tx + dx, yy = ty + dy;
      if (xx < 0 || yy < 0 || xx >= dbg.w || yy >= dbg.h) continue;
      const o = (yy * dbg.w + xx) * 2;
      nfx.push(dbg.flow[o]); nfy.push(dbg.flow[o + 1]);
    }
    const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
    const neighFx = median(nfx), neighFy = median(nfy);
    const F = PROB_DEBUG_TRAJ, nTiles = dbg.w * dbg.h;
    const trajAt = (li) => (li * nTiles + i) * dt.trajStride;
    const lines = [
      `data term: final fy ${f1(dbg.flow[i * 2 + 1])}  neighbor-median fy ${f1(neighFy)} (fx ${f1(neighFx)})`,
    ];
    for (let li = 0; li < dt.levels.length; li++) {
      const t = trajAt(li);
      lines.push(`L${dt.levels[li]} fy ${f1(dt.traj[t + F.priorFy])} -> ${f1(dt.traj[t + F.postFy])}`
        + ` (data-only ${f1(dt.traj[t + F.dataFy])})`
        + `  fx ${f1(dt.traj[t + F.priorFx])} -> ${f1(dt.traj[t + F.postFx])}`
        + ` (data ${f1(dt.traj[t + F.dataFx])})`
        + `${dt.clamped?.[li * nTiles + i] ? '  [step clamped]' : ''}`
        + `  cond ${Number.isFinite(dt.traj[t + F.cond]) ? dt.traj[t + F.cond].toFixed(1) : 'n/a'}`);
    }
    // Cost curve helpers: interpolate at a dy offset, discrete argmin
    // with parabolic refinement.
    const offsets = dt.offsets;
    const costAt = (arr, base, d) => {
      if (!Number.isFinite(d)) return NaN;
      const dd = Math.min(offsets[offsets.length - 1], Math.max(offsets[0], d));
      for (let k = 1; k < offsets.length; k++) {
        if (dd <= offsets[k]) {
          const u = (dd - offsets[k - 1]) / (offsets[k] - offsets[k - 1]);
          return arr[base + k - 1] * (1 - u) + arr[base + k] * u;
        }
      }
      return arr[base + offsets.length - 1];
    };
    const argminDy = (arr, base) => {
      let best = 0;
      for (let k = 1; k < offsets.length; k++) if (arr[base + k] < arr[base + best]) best = k;
      if (best > 0 && best < offsets.length - 1) {
        const y0 = arr[base + best - 1], y1 = arr[base + best], y2 = arr[base + best + 1];
        const den = y0 - 2 * y1 + y2;
        if (den > 0) {
          const u = 0.5 * (y0 - y2) / den; // in index units, uneven spacing: approx
          if (Math.abs(u) <= 1) {
            return offsets[best] + u * (u > 0
              ? offsets[best + 1] - offsets[best] : offsets[best] - offsets[best - 1]);
          }
        }
      }
      return offsets[best];
    };
    const Hf = PROB_DEBUG_HALVES, G = PROB_DEBUG_GAINBIAS;
    dt.slotLevels.forEach((li, slot) => {
      const t = trajAt(li);
      const priorFy = dt.traj[t + F.priorFy];
      const dPost = dt.traj[t + F.postFy] - priorFy;
      const dNeigh = neighFy - priorFy;
      const cBase = (slot * nTiles + i) * offsets.length;
      for (const [name, arr] of [['robust', dt.costRobust], ['SSD   ', dt.costSsd]]) {
        lines.push(`L${dt.levels[li]} cost ${name} argmin dy ${f1(argminDy(arr, cBase))}`
          + `  @prior ${fc(costAt(arr, cBase, 0))}`
          + ` @post ${fc(costAt(arr, cBase, dPost))}`
          + ` @neigh ${fc(costAt(arr, cBase, dNeigh))} (sigma^2)`);
      }
      const hb = (slot * nTiles + i) * dt.halvesStride;
      const linFy = dt.traj[t + F.linFy];
      const halfLine = (label, byF, ayyF, rmsF, meanF) => {
        const ayy = dt.halves[hb + ayyF];
        const fy = ayy > 0 ? linFy + dt.halves[hb + byF] / ayy : NaN;
        return `L${dt.levels[li]} ${label} half fy~${f1(fy)}`
          + `  Ayy ${Number.isFinite(ayy) ? ayy.toExponential(1) : 'n/a'}`
          + `  res rms ${f3(dt.halves[hb + rmsF])} mean ${f3(dt.halves[hb + meanF])}`;
      };
      lines.push(halfLine('top', Hf.topBy, Hf.topAyy, Hf.topRms, Hf.topMean));
      lines.push(halfLine('bot', Hf.botBy, Hf.botAyy, Hf.botRms, Hf.botMean));
      const gb = (slot * nTiles + i) * dt.gainBiasStride;
      // Raw vs gain-corrected from the SAME prior/subsamples (the traj
      // data-only above is final-linearization, full window — not the
      // apples-to-apples baseline for the isolated gain/bias effect).
      lines.push(`L${dt.levels[li]} gain/bias g=${f2(dt.gainBias[gb + G.gain])}`
        + ` b=${f3(dt.gainBias[gb + G.bias])}`
        + `  data fy ${f1(dt.gainBias[gb + G.rawDataFy])} -> gain-corr ${f1(dt.gainBias[gb + G.dataFy])}`);
    });
    return lines;
  }

  _drawProbInfluenceReadout(ctx, rect) {
    const dbg = this.session.probDebugFor?.(this.state.selectedIdx);
    if (!dbg?.conf) return;
    const { tx, ty } = this._probHover;
    const i = ty * dbg.w + tx;
    const data = this._probInfluenceData(dbg);
    let self = data ? data[i] : 0, top = 0, topIdx = i;
    if (data) for (let j = 0; j < data.length; j++) {
      if (j !== i && data[j] > top) { top = data[j]; topIdx = j; }
    }
    const postVar = dbg.cov ? (dbg.cov[i * 3] + dbg.cov[i * 3 + 2]) / 2 : null;
    const priorPct = postVar != null && dbg.priorVarTiles?.[i] > 0
      ? Math.round(100 * Math.min(1, postVar / dbg.priorVarTiles[i])) : null;
    let radius90 = null;
    if (data) {
      if (this._probInfluenceRadius?.data !== data) {
        const idx = Array.from(data.keys()).sort((a, b) => data[b] - data[a]);
        let acc = 0, r = 0;
        for (const j of idx) {
          acc += data[j];
          r = Math.max(r, Math.abs((j % dbg.w) - tx), Math.abs(Math.floor(j / dbg.w) - ty));
          if (acc >= 0.9) break;
        }
        this._probInfluenceRadius = { data, r };
      }
      radius90 = this._probInfluenceRadius.r;
    }
    const lines = [
      `tile ${tx},${ty}  flow ${dbg.flow ? `${dbg.flow[i * 2].toFixed(1)},${dbg.flow[i * 2 + 1].toFixed(1)}` : '?'} px`,
      `uncertainty ${dbg.uncertainty?.[i]?.toFixed(2) ?? '?'}px  conf ${dbg.conf[i].toFixed(2)}  edge e ${dbg.edgeE ? dbg.edgeE[i].toFixed(2) : 'n/a'}`,
      `seed influence: self ${(100 * self).toFixed(1)}%  top other ${(100 * top).toFixed(1)}% @ ${topIdx % dbg.w},${Math.floor(topIdx / dbg.w)}${radius90 != null ? `  90% within ${radius90} tiles` : ''}`,
      priorPct != null ? `prior vs data: ~${priorPct}% prior / ${100 - priorPct}% data` : '',
      ...this._probDataTermLines(dbg, tx, ty),
    ].filter(Boolean);
    ctx.save();
    ctx.font = '11px ui-monospace, monospace';
    const lh = 14;
    const wpx = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 16;
    const hpx = lines.length * lh + 10;
    // Anchor inside the VISIBLE canvas, not the full-image rect: when
    // zoomed/scrolled, rect.x/y are offscreen and the readout vanished.
    const dpr = ctx.getTransform?.().a || 1;
    const cw = ctx.canvas.width / dpr, ch = ctx.canvas.height / dpr;
    const x = Math.min(Math.max(rect.x + 8, 8), Math.max(8, cw - wpx - 8));
    const y = Math.min(Math.max(rect.y + 8, 8), Math.max(8, ch - hpx - 8));
    ctx.fillStyle = 'rgba(0,0,0,0.72)';
    ctx.fillRect(x, y, wpx, hpx);
    ctx.fillStyle = '#fff';
    lines.forEach((l, k) => ctx.fillText(l, x + 8, y + 16 + k * lh));
    ctx.restore();
  }

  /** Mask-local sampling rect {mask, rx0, ry0, rw, rh} for GPU opacity —
   *  mirrors _opacityRgbaWithMask's rect math (mask px). */
  _opacityMaskRect(m, crop) {
    const mw = m.width, mh = m.height;
    if (m.origin) {
      const gb = m.guideBlock || 1;
      const fw = m.frameW || mw * gb, fh = m.frameH || mh * gb;
      const sx0 = crop ? crop.x * fw : 0, sy0 = crop ? crop.y * fh : 0;
      const sw = crop ? crop.w * fw : fw, sh = crop ? crop.h * fh : fh;
      return { mask: m, rx0: (sx0 - m.origin.x) / gb, ry0: (sy0 - m.origin.y) / gb, rw: sw / gb, rh: sh / gb };
    }
    return {
      mask: m,
      rx0: crop ? crop.x * mw : 0, ry0: crop ? crop.y * mh : 0,
      rw: crop ? crop.w * mw : mw, rh: crop ? crop.h * mh : mh,
    };
  }

  async _applyRobustnessOpacity(bitmap, crop, idx, params = null, fetchedMask = null) {
    if (this.state.algorithm === 'lkr') return bitmap.rgba;
    const backdrop = this.state.transparencyBackdrop;
    if (backdrop === 'ignore') return bitmap.rgba; // no transparency at all
    let m = fetchedMask;
    try {
      // Zoomed SR: windowed mask (only the visible window's weights are
      // computed) instead of the full-frame mask.
      if (!m && crop && this.state.algorithm === 'sr') {
        const W = this.session.width, H = this.session.height;
        m = await this.session.maskForWindow(idx, {
          x0: Math.round(crop.x * W), y0: Math.round(crop.y * H),
          x1: Math.round((crop.x + crop.w) * W), y1: Math.round((crop.y + crop.h) * H),
        }, { algorithm: 'sr', noiseReduction: this.state.noiseReduction }).catch(() => null);
      }
      m ??= await this.session.maskFor(idx, { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction });
    } catch { return bitmap.rgba; }
    const modulated = this._opacityRgbaWithMask(bitmap, crop, m);
    if (backdrop !== 'reference') return modulated; // white/black/grid: the holder background shows through
    try {
      const refBmp = await this._referenceBackdropBitmap(params ?? this.currentRenderParams());
      if (refBmp.width === bitmap.width && refBmp.height === bitmap.height) {
        return this._compositeOverBitmap(modulated, refBmp);
      }
    } catch { /* fall through to plain alpha */ }
    return modulated;
  }

  async pumpRenders() {
    if (this.renderBusy) return;
    const req = this.renderQueue.shift();
    if (!req) return;
    this.renderBusy = true;
    this.el.spinner.hidden = false;
    try {
      const s = this.state;
      // Opacity mask fetched BEFORE the render so photo views can fold it
      // into their GPU warp/downsample dispatch (backdrop 'reference' keeps
      // the JS path: its composite mutates a copy, and cached bitmaps must
      // never be modulated in place). Alignment/Difference renders don't
      // consume it (their session paths don't take opacityMask) — the JS
      // pass below applies the same fetched mask.
      let fetchedMask = null;
      const opacityMode = OPACITY_MODES.includes(req.params.mode)
        && this.state.algorithm !== 'lkr' && this.state.transparencyBackdrop !== 'ignore';
      if (opacityMode) {
        try {
          if (req.params.crop && this.state.algorithm === 'sr') {
            const W = this.session.width, H = this.session.height;
            const c = req.params.crop;
            fetchedMask = await this.session.maskForWindow(req.idx, {
              x0: Math.round(c.x * W), y0: Math.round(c.y * H),
              x1: Math.round((c.x + c.w) * W), y1: Math.round((c.y + c.h) * H),
            }, { algorithm: 'sr', noiseReduction: this.state.noiseReduction }).catch(() => null);
          }
          fetchedMask ??= await this.session.maskFor(req.idx, { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction });
        } catch { fetchedMask = null; }
        if (fetchedMask && this.state.transparencyBackdrop !== 'reference') {
          req.params = { ...req.params, opacityMask: this._opacityMaskRect(fetchedMask, req.params.crop || null) };
        }
      }
      // subject-relative offsets (alignment/Original medoid, Difference subject fit)
      // are computed inside the session from req.params.subject at render time
      const { bitmap, info, crop, opacityApplied } = await this.session.renderFrame(req.idx, req.params);
      const prevBmp = this.currentBitmap;
      // on a mode switch, capture where the viewport center sits in the current image
      // (normalized 0..1 of the WHOLE image extent) so the same content point can be
      // restored in the new view — zooming into a subject and flipping Original/Warped/
      // Reference/Merged with ←/→ then keeps that subject under the same screen point.
      const modeChanged = this._renderedMode !== req.params.mode;
      this._renderedMode = req.params.mode;
      let centerFrac = null;
      if (modeChanged && prevBmp) {
        const wrap = this.el.imageWrap, holder = this.el.holder;
        const full = this.fullCssSize();
        const cx = wrap.scrollLeft + wrap.clientWidth / 2 - holder.offsetLeft;
        const cy = wrap.scrollTop + wrap.clientHeight / 2 - holder.offsetTop;
        centerFrac = { x: clamp(cx / full.w, 0, 1), y: clamp(cy / full.h, 0, 1) };
      } else if (modeChanged && this._restoreView) {
        // first render of a re-inspected view: restore the carried-over
        // viewport center instead of defaulting to the image center
        centerFrac = { ...this._restoreView };
      }
      this._renderedCrop = crop || null;
      this.currentBitmap = bitmap;
      this.state.renderedInfo = info;
      const ctx = this.el.canvas.getContext('2d');
      // Opacity tabs (not Robustness/Reference/Merged): the effective
      // robustness mask as opacity over the chosen transparency backdrop
      // (copy, so cached bitmaps keep their alpha). Computed BEFORE resizing
      // the canvas (which clears it), so the previous frame stays up during
      // the async mask fetch.
      const rgba = opacityMode
        ? (opacityApplied ? bitmap.rgba : await this._applyRobustnessOpacity(bitmap, crop, req.idx, req.params, fetchedMask))
        : bitmap.rgba;
      // Scrub dwell, pipelined: this frame's render already completed ahead;
      // hold the draw (and the canvas resize that clears the previous frame)
      // until the previous displayed frame has had its dwell. Display
      // interval is then max(dwell, render time) instead of dwell + render.
      if (this._scrubHeldDir !== 0 && this._lastDisplayedAt) {
        const wait = SCRUB_DWELL_MS - (performance.now() - this._lastDisplayedAt);
        if (wait > 0) await new Promise((r) => setTimeout(r, wait));
        if (this.aborted) return;
      }
      this.el.canvas.width = bitmap.width;
      this.el.canvas.height = bitmap.height;
      ctx.putImageData(new ImageData(rgba, bitmap.width, bitmap.height), 0, 0);
      this._lastDisplayedAt = performance.now(); // scrub dwell anchors here
      // the alignment view now renders the warp's bilinear field at display resolution —
      // CSS smoothing is what matches it; only the mask view stays a blocky per-cell grid
      // nearest-neighbor once bitmap pixels are magnified: crop-rendered views map the
      // canvas 1:1 onto the screen already (their deep-zoom magnification is the
      // sampler's nearest-neighbor degenerate case — downsampleRGBAWindow samples one
      // source px per output px), while the full-frame field views CSS-scale the canvas
      // and switch to image-rendering: pixelated past ~2 CSS px per bitmap pixel.
      // The alignment field views are exempt: their content is a smooth interpolated
      // field, so CSS smoothing (not nearest blocks) is the truthful rendering.
      this.el.holder.classList.toggle('pixelated',
        req.params.mode === 'mask'
        || (!this._renderedCrop && this.displayScale() > 2
          && req.params.mode !== 'alignment' && req.params.mode !== 'lkr-alignment'));
      // baseScale belongs to the full-image bitmap, not the zoom level: recompute when
      // the FULL-render dims change (mode switches — alignment's tile-grid bitmap is tiny
      // compared to the photo views) or the pane box changed since the last fit. Crop
      // renders (zoomed views) leave the scale state untouched — their dims are the pane,
      // not the image.
      if (!crop) {
        const dimsChanged = !this._lastFullDims || this._lastFullDims.w !== bitmap.width || this._lastFullDims.h !== bitmap.height;
        const wrapKey = `${this.el.imageWrap.clientWidth}x${this.el.imageWrap.clientHeight}`;
        if (dimsChanged || wrapKey !== this._baseScaleWrap) {
          this.baseScale = this.baseScaleFor(bitmap);
        }
        this._lastFullDims = { w: bitmap.width, h: bitmap.height };
        this._baseScaleWrap = wrapKey;
      }
      this.applyCanvasSize();
      this.updateZoomBadge(); // percent tracks mode/resize too (merged width, pane fit)
      // restore the pre-switch content point under the viewport center (zoom level is
      // untouched). At fit this degrades to plain centering; same-mode renders (frame
      // scrubs, subject edits, target-size drift) keep the scroll exactly.
      if (modeChanged) {
        const wrap = this.el.imageWrap, holder = this.el.holder;
        const f = centerFrac || { x: 0.5, y: 0.5 };
        const full = this.fullCssSize();
        wrap.scrollLeft = f.x * full.w + holder.offsetLeft - wrap.clientWidth / 2;
        wrap.scrollTop = f.y * full.h + holder.offsetTop - wrap.clientHeight / 2;
        const restoredView = this._restoreView;
        this._restoreView = null;
        // a crop render was computed from the pre-switch scroll position — re-crop around
        // the restored point (one cheap pane-sized render); likewise the first
        // render of a restored view may have been computed full-frame
        if (crop || restoredView) this.scheduleRender();
      }
      this.drawOverlay();
      this.refreshStatsText();
    } catch (err) {
      console.error('inspector render failed:', err);
      this.state.renderedInfo = `render failed: ${err.message}`;
      this.refreshStatsText();
    } finally {
      this.renderBusy = false;
      this.el.spinner.hidden = true;
      let more = this.renderQueue.length > 0;
      if (this.pendingMoves !== 0) {
        const delta = this.pendingMoves;
        this.pendingMoves = 0;
        // Start the next scrub render immediately (ahead of the dwell —
        // pumpRenders delays its draw); hitting the end is a no-op.
        more = this.applySelectionMove(delta) || more;
      }
      if (more) this.pumpRenders();
    }
  }

  // -------------------------------------------------------------- thumbnails

  /** Regenerate the frame-list thumbnails if the parameters they depend on changed. */
  updateThumbnails() {
    if (MODE_KEEP_THUMBS(this.state.mode)) return;
    const s = this.state;
    const scale = s.alignShared ? this.session.alignmentScale : Math.max(Math.round(s.alignManualScale), 1);
    // calibration progress is part of the key so difference/warped thumbnails are regenerated
    // periodically while the calibration pass fills in the per-frame data
    const subject = this.currentSubject();
    const key = [
      s.mode, scale,
      MODE_IS_ALIGNMENT(s.mode) ? this._subjectRenderKey(subject) : '',
      s.mode === 'difference' ? s.diffGain : 0,
      s.mode === 'mask' ? `${s.algorithm}|${s.noiseReduction}` : '',
      this.session.calibrated,
      (this.session.calibrationProgress / 10) | 0,
      LKR_MODES.includes(s.mode) ? this.mergedResult?.count ?? 0 : 0,
      SR_MODES.includes(s.mode) ? (this.mergedResult?.srDiagnostics ? this.mergedResult.count : 0) : 0,
      SR_MODES.includes(s.mode) && s.srDiagGamma ? 'g' : 'l',
    ].join('|');
    if (key === this.lastThumbKey) return;
    this.lastThumbKey = key;

    for (const f of this.session.frameList) {
      const thumb = this.rows.get(f.idx)?.thumb;
      if (!thumb) continue;
      let bitmap = null;
      if (MODE_IS_ALIGNMENT(s.mode)) {
        // thumbnails keep the blocky per-tile rendering: at 44×30 the bilinear field would
        // alias the flow wheel, and the per-tile look communicates the grid structure
        const texels = f.isRef ? new Int32Array(this.session.tileInfo.w * this.session.tileInfo.h * 2) : (this.session.displayTexelsCached?.(f.idx) ?? f.texels);
        let ox = 0, oy = 0;
        if (subject && !f.isRef) [ox, oy] = this.session.subjectMedoidShift(f.idx, subject, this.session.medoidReferenceTexelsCached?.(f.idx) ?? texels);
        bitmap = renderAlignmentField(texels, this.session.tileInfo.w, this.session.tileInfo.h, {
          scale, offsetX: ox, offsetY: oy,
        });
      } else if (s.mode === 'difference') {
        const data = this.session.frameData.get(f.idx);
        if (f.isRef) {
          const d = this.session.refThumbnailData;
          bitmap = d && grayBitmapFromValues(new Float32Array(d.values.length), d.width, d.height, 1);
        } else if (data) {
          const white = (this.session.calibrated ? this.session.medianDiffMean : data.diffMean) * s.diffGain;
          bitmap = grayBitmapFromValues(data.diff48.values, data.diff48.width, data.diff48.height, Math.max(white, 1e-6));
        }
      } else if (s.mode === 'warped') {
        if (f.isRef) {
          const d = this.session.refThumbnailData;
          bitmap = d && grayBitmapFromValues(d.values, d.width, d.height, Math.max(d.max, 1e-6));
        } else if (s.algorithm === 'lkr' && this.mergedResult?.lkrWarped) {
          // LK-Reloaded: the solver's own final motion resampling the comparison —
          // the grid-warped thumbnails below show only the seed's warp. Slot =
          // merge-frame order (frameIndices[0] is the reference); absent until the
          // first LKR merge, or when the frame didn't participate.
          const slot = this.mergedResult.mergeContext?.frameIndices?.indexOf(f.idx) ?? -1;
          const lw = slot >= 1 ? this.mergedResult.lkrWarped[slot] : null;
          if (lw) bitmap = grayBitmapFromValues(lw.values, lw.width, lw.height, Math.max(lw.max, 1e-6));
          else {
            const data = this.session.frameData.get(f.idx);
            if (data) bitmap = grayBitmapFromValues(data.warped48.values, data.warped48.width, data.warped48.height, Math.max(data.warpedMax, 1e-6));
          }
        } else {
          const data = this.session.frameData.get(f.idx);
          if (data) bitmap = grayBitmapFromValues(data.warped48.values, data.warped48.width, data.warped48.height, Math.max(data.warpedMax, 1e-6));
        }
      } else if (s.mode === 'mask') {
        // robustness masks are computed on demand (async GPU work): cached entries render
        // synchronously; misses kick off a chained background computation that fills the
        // thumbnail in when it lands
        if (f.isRef) {
          bitmap = { rgba: new Uint8ClampedArray(8 * 6 * 4).fill(255), width: 8, height: 6 };
        } else {
          const entry = this.session.peekMask(f.idx, s.algorithm, s.noiseReduction);
          if (entry) bitmap = maskThumbBitmap(entry);
          else this.queueMaskThumbnail(f.idx, key);
        }
      } else if (LKR_MODES.includes(s.mode)) {
        // the LK-Reloaded views come from the merge result's diagnostics (CPU
        // rendering, cheap at thumbnail size); absent until the first merge
        const diag = this.mergedResult?.lkrDiagnostics;
        if (diag) {
          // diag slots are merge-frame order — translate the capture index
          const slot = this.mergedResult?.mergeContext?.frameIndices?.indexOf(f.idx) ?? -1;
          const lkrScale = lkrFieldScale(diag);
          if (s.mode === 'lkr-alignment') {
            let ox = 0, oy = 0;
            if (subject && slot >= 1) {
              [ox, oy] = this.session.lkrSubjectMedoidOffset(diag, slot, subject);
            }
            bitmap = f.isRef || slot < 1
              ? { rgba: new Uint8ClampedArray(44 * 30 * 4), width: 44, height: 30 }
              : renderLkrMotionField(diag, slot, 44, 30, { scale: lkrScale, offsetX: ox, offsetY: oy });
          } else {
            bitmap = f.isRef || slot < 1
              ? { rgba: new Uint8ClampedArray(44 * 30 * 4).fill(255), width: 44, height: 30 }
              : renderLkrWeights(diag, slot, 44, 30);
          }
        }
      } else if (SR_MODES.includes(s.mode)) {
        // super-res per-frame views at thumbnail resolution (CPU-rendered, shared
        // scale across frames); frames excluded from the merge have no slot →
        // black placeholder. (Σ Weights is frame-independent and in the
        // MODE_KEEP_THUMBS set, so it never reaches this branch.)
        const diag = this.mergedResult?.srDiagnostics;
        if (diag) {
          const slot = this.mergedResult.mergeContext?.frameIndices?.indexOf(f.idx) ?? -1;
          if (s.mode === 'srflow') {
            // refined LK flow: hue = direction, brightness = magnitude — a bad
            // frame's wild flow glows here before its accumulators even look off
            const fl = slot > 0 ? diag.flows?.[slot - 1] : null;
            if (fl?.texels?.length && this.session) {
              bitmap = srFlowBitmap(fl, this.session.srFlowGeo(diag), 44, 30,
                { white: this.session.srFlowWhite(diag), arrows: false });
            }
          } else {
            const plane = s.mode === 'contribution' ? diag.frames[slot]?.num : diag.frames[slot]?.den;
            if (plane) {
              const white = s.mode === 'contribution' ? diag.white.contribution : diag.white.weights;
              const bmp = srDiagRGBBitmap(plane, diag.w, diag.h, white, { linear: !s.srDiagGamma });
              const long = Math.max(diag.w, diag.h);
              bitmap = downsampleRGBA(bmp.rgba, bmp.width, bmp.height,
                Math.max(1, Math.round(diag.w * 44 / long)), Math.max(1, Math.round(diag.h * 44 / long)));
            }
          }
          if (!bitmap) bitmap = { rgba: new Uint8ClampedArray(44 * 30 * 4), width: 44, height: 30 };
        }
      }
      if (!bitmap) continue; // keep the previous mode's thumbnail until data exists
      this.drawThumbBitmap(thumb, bitmap);
    }
  }

  /** Draw a bitmap into a 44×30 thumbnail canvas, preserving aspect. */
  drawThumbBitmap(thumb, bitmap) {
    if (!bitmap?.width || !bitmap?.height) return;
    const ctx = thumb.getContext('2d');
    const tmp = new OffscreenCanvas(bitmap.width, bitmap.height);
    tmp.getContext('2d').putImageData(new ImageData(bitmap.rgba, bitmap.width, bitmap.height), 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, thumb.width, thumb.height);
    // preserve aspect inside the 44x30 box
    const scaleFit = Math.min(thumb.width / bitmap.width, thumb.height / bitmap.height);
    const w = bitmap.width * scaleFit, h = bitmap.height * scaleFit;
    ctx.drawImage(tmp, (thumb.width - w) / 2, (thumb.height - h) / 2, w, h);
  }

  /**
   * Compute one frame's robustness mask in the background (chained so burst-wide
   * thumbnail refreshes don't stampede the GPU) and fill the row's thumbnail in when it
   * lands. Skipped silently when the mode, the settings or the view changed meanwhile.
   */
  queueMaskThumbnail(idx, key) {
    const params = { algorithm: this.state.algorithm, noiseReduction: this.state.noiseReduction };
    this.maskThumbChain = (this.maskThumbChain ?? Promise.resolve())
      .then(() => this.session.maskFor(idx, params))
      .then((entry) => {
        if (this.aborted || this.state.mode !== 'mask' || this.lastThumbKey !== key) return;
        const thumb = this.rows.get(idx)?.thumb;
        if (thumb) this.drawThumbBitmap(thumb, maskThumbBitmap(entry));
      })
      .catch(() => {}); // a failed mask computation just keeps the previous thumbnail
  }

  // -------------------------------------------------------------- calibration

  async startCalibration() {
    // Memory-constrained devices (iOS): calibration allocates full-frame
    // planes on the session device and can by itself push the tab over
    // the jetsam limit before any merge runs. Skip it — difference views
    // fall back to per-frame scales, scores stay uncalibrated (existing
    // pre-calibration behavior).
    {
      const ua = navigator.userAgent ?? '';
      const iosLike = /iPhone|iPad|iPod/.test(ua)
        || (ua.includes('Macintosh') && (navigator.maxTouchPoints ?? 0) > 1);
      const maxBuf = this.session?.gpu?.device?.limits?.maxBufferSize ?? Infinity;
      if (iosLike || maxBuf <= 1100 * 1024 * 1024) {
        console.warn('[inspector] background calibration skipped on this device (memory)');
        return;
      }
    }
    this.calibrating = true;
    try {
      await this.session.calibrate(({ frame, total }) => {
        if (this.aborted) return true; // cancel the pass (session is being disposed)
        if (frame % 5 === 0 || frame === total) {
          this.refreshScores(); // diff scores appear frame by frame
          if (this.el.infoLine) this.el.infoLine.textContent = `measuring shared scale… ${frame}/${total}`;
          this.scheduleRender();
        }
        return false;
      });
    } catch (err) {
      console.error('calibration failed:', err);
    } finally {
      this.calibrating = false;
    }
    if (this.aborted) return;
    // calibration complete: shared scales are now available — refresh everything
    this.lastThumbKey = null;
    this.refreshScores();
    this.scheduleRender();
  }

  // -------------------------------------------------------------- stats text
  // The stats bar UI was removed; the composed strings are kept on the
  // instance (statsText/infoText) for tests and diagnostics. This method
  // also maintains the Make-reference button state.

  refreshStatsText() {
    this._syncStageSlider(); // stage list may have grown (refined compute finished during the render)
    this._syncRunButton(); // Refine selection greys out without a selection / while running
    this._syncMeshInfo(); // pin count/mask label follows the selected frame + subject
    const s = this.state;
    const f = this.session.frame(s.selectedIdx);
    // "Make reference" acts on the selected frame — enabled unless it already is the reference
    this.el.makeRef.disabled = !this.onReferenceChange || s.selectedIdx === this.session.refIdx;
    this.el.makeRef.title = s.selectedIdx === this.session.refIdx
      ? 'The selected frame already is the reference'
      : `Designate frame ${String(s.selectedIdx).padStart(2, '0')} as the reference frame and re-align the burst against it (r)`;
    let stats;
    if (f.isRef) {
      stats = `frame ${f.idx} — ${f.name} — reference frame`;
    } else if (f.stats) {
      const st = f.stats;
      stats = `frame ${f.idx} — ${f.name} · mean |shift| ${st.meanMagnitude.toFixed(1)} l0-px (${(st.meanMagnitude * this.session.tileInfo.downscale).toFixed(1)} sensor px) · max ${st.maxAbsShift} l0-px`;
    } else {
      stats = `frame ${f.idx} — ${f.name}`;
    }
    let medoidText = '';
    const subjNow = this.currentSubject();
    if (subjNow && !f.isRef && (s.mode === 'alignment' || s.mode === 'original')) {
      const [dx, dy] = this.session.subjectMedoidShift(s.selectedIdx, subjNow,
        this.session.medoidReferenceTexelsCached?.(s.selectedIdx) ?? f.texels);
      const factor = this.session.tileInfo.downscale;
      medoidText = ` · subject medoid shift (${dx}, ${dy}) l0-px = (${(dx * factor).toFixed(0)}, ${(dy * factor).toFixed(0)}) sensor px`;
    }
    const calibrating = s.mode === 'difference' && s.diffShared && s.matchExposure && !this.session.calibrated;
    const calibText = calibrating ? ` · measuring shared scale… ${this.session.calibrationProgress}/${this.session.comparisonFrames().length}` : '';
    this.statsText = stats + calibText;
    const robustCtlNow = this._robustCtl();
    const robustScopeEff = this._effectiveRobustScope();
    const robustTarget = `${(robustCtlNow ? robustCtlNow.target === 1 : s.robustInclude) ? 'include (white)' : 'exclude (black)'}${this._robustAlt && robustCtlNow ? ' (Alt-inverted)' : ''} (Alt flips)${robustScopeEff === 'everywhere' ? '' : ` — ${robustScopeEff} subject only`}`;
    const robustCtx = s.robustPanelOpen && ROBUST_EDIT_MODES.includes(s.mode);
    const actions = robustCtx
      ? (s.robustTool === 'paint'
        ? `ROBUSTNESS PAINT: drag to paint ${robustTarget} weights on this frame (hardness = soft edge) — applies to merges`
        : s.robustTool === 'lasso'
          ? `ROBUSTNESS LASSO: drag an outline to set it ${robustTarget} on this frame`
          : s.robustTool === 'slimsam'
            ? `ROBUSTNESS SLIMSAM: click to set the segmented object ${robustTarget} on this frame`
            : `ROBUSTNESS BOX: drag a rectangle to set it ${robustTarget} on this frame`)
      : this._refineClickActive()
      ? 'REFINE MODE (panel open): drag/paint = draw the temporary refine area (subject selection untouched, area not shown once drawn); finishing it runs refinement automatically — click inside it to seed a run, or press Refine selection to re-run the whole area'
      : s.meshPanelOpen && !this._activeMeshWarp()
        ? 'MESH WARP (panel open): click the image to create a warp and drop a pin (or press New), then draw its mask and pins'
      : s.meshPanelOpen
        ? (s.meshTool === 'pins'
          ? (this._meshPinKind() === 'puppet'
            ? 'MESH WARP (panel open): click = drop a control pin, drag it = warp its region toward your hand (pins override the automatic alignment inside this warp\'s mask; original mesh kept outside); Alt+click a pin or Delete removes it'
            : (this._meshPinKind() === 'ref' ? 'MESH WARP (panel open): click = drop a control pin, drag it = move its reference-space position (its shift stays the same, so the field re-anchors there); Alt+click a pin or Delete removes it' : this._meshPinKind() === 'original' ? 'MESH WARP (panel open): click = drop a control pin in the input frame, drag it = set its offset with the reference position fixed (the inverse of the Warped tab; hover or drag shows the reference patch at the pin); Alt+click a pin or Delete removes it' : 'MESH WARP (panel open): pins are shown greyed and cannot be edited in this tab — switch to Warped, Difference, Alignment, Original, Reference, or Merged to edit them'))
          : `MESH MASK (panel open): ${s.meshTool} edits the active warp\'s own mask — the subject selection in Select is untouched and stays usable for scoring/other tools`) 
      : !this._selectionEditCtl()
        ? 'no panel open: expand Select to edit the subject, Robustness to paint weights, or Refinement to refine'
        : s.subjectTool === 'slimsam'
        ? 'SLIMSAM: click = segment the object there as the subject (Shift adds · Alt subtracts)'
        : s.subjectTool === 'lasso'
          ? 'LASSO: drag an outline around the subject, release to fill it as the mask (Shift adds · Alt subtracts)'
          : s.subjectTool === 'paint'
            ? 'PAINT: drag to add to the subject mask (Alt erases)'
            : s.subjectTool === 'erase'
              ? 'ERASE: drag to remove from the subject mask (Shift paints)'
              : 'drag = subject area (Shift/Alt+drag add/subtract a box)';
    const refineText = s.refineInfo ? ` · ${s.refineInfo}` : '';
    const dblReset = !!this._selectionEditCtl() && !robustCtx && !this._refineClickActive();
    const actionsShown = s.refinePanelOpen && !robustCtx && !this._refineClickActive()
      ? `${actions} · then press Refine selection` : actions;
    this.infoText = [s.renderedInfo, medoidText].filter(Boolean).join('')
      + refineText
      + `  — ↑/↓ frame · ←/→ mode · space = check · r = make reference · ${actionsShown} · wheel = zoom${dblReset ? ', double-click reset' : ''}`;
  }
}

/* ==================== persistent inspector chrome ====================
   The sidebar resize handle and "Make reference"'s phone placement belong
   to the static page markup, not to a session: they are bound once at
   import time (main.js imports this module), never re-bound per
   inspection, and they work before any burst is loaded. */

function initInspectorChrome() {
  if (typeof document === 'undefined') return; // node-side imports (tests)
  const $ = (id) => document.getElementById(id);
  const sidebar = $('inspSidebar');
  const sbResize = $('inspSbResize');
  const inspMain = $('inspMain');
  if (!sidebar || !sbResize || !inspMain) return;

  /** Sidebar size/collapse preferences. Dragging the handle resizes the
   *  sidebar (width on desktop, height on phones where it sits below the
   *  image); a click without drag toggles a thin collapsed strip, and the
   *  next click restores the previous size. Sizes are persisted per
   *  orientation so a saved desktop width is never applied as a phone
   *  height. The pane's ResizeObserver re-renders the image for the new
   *  size, exactly as for a window resize. */
  const mqMobile = window.matchMedia('(max-width: 560px)');
  const store = {
    get collapsed() { try { return localStorage.getItem('bpw.sbCollapsed') === '1'; } catch { return false; } },
    set collapsed(v) { try { localStorage.setItem('bpw.sbCollapsed', v ? '1' : '0'); } catch { /* ignore */ } },
    get size() {
      try { return Number(localStorage.getItem(mqMobile.matches ? 'bpw.sbSizeRow' : 'bpw.sbSizeCol')) || 0; } catch { return 0; }
    },
    set size(v) { try { localStorage.setItem(mqMobile.matches ? 'bpw.sbSizeRow' : 'bpw.sbSizeCol', String(Math.round(v))); } catch { /* ignore */ } },
  };
  const applySidebarPrefs = () => {
    sidebar.classList.toggle('sb-collapsed', store.collapsed);
    if (store.collapsed) sidebar.style.flexBasis = '14px';
    else sidebar.style.flexBasis = store.size ? `${store.size}px` : '';
  };
  applySidebarPrefs();
  mqMobile.addEventListener?.('change', applySidebarPrefs);

  let drag = null;
  sbResize.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    e.preventDefault();
    try { sbResize.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    drag = {
      x: e.clientX, y: e.clientY, moved: false,
      start: mqMobile.matches ? sidebar.offsetHeight : sidebar.offsetWidth,
    };
    document.body.classList.add(mqMobile.matches ? 'sb-resizing-row' : 'sb-resizing-col');
  });
  sbResize.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.abs(dx) + Math.abs(dy) < 4) return;
    drag.moved = true;
    if (store.collapsed) { // drag on the collapsed strip: bring it back first
      store.collapsed = false;
      sidebar.classList.remove('sb-collapsed');
      drag.start = mqMobile.matches ? sidebar.offsetHeight : sidebar.offsetWidth;
    }
    const max = mqMobile.matches
      ? Math.max(180, inspMain.clientHeight - 140)
      : Math.max(220, inspMain.clientWidth - 140);
    const size = Math.round(clamp(drag.start + (mqMobile.matches ? -dy : dx), 96, max));
    store.size = size;
    sidebar.style.flexBasis = `${size}px`;
  });
  const finishResize = () => {
    if (!drag) return;
    if (!drag.moved) { // plain click: collapse the sidebar / restore it
      store.collapsed = !store.collapsed;
      applySidebarPrefs();
    }
    document.body.classList.remove('sb-resizing-col', 'sb-resizing-row');
    drag = null;
  };
  sbResize.addEventListener('pointerup', finishResize);
  sbResize.addEventListener('pointercancel', finishResize);

  /** "Make reference" sits in the merge bar on desktop; on phones it moves
   *  into the frame list (the bottom bar is too cramped) as its own
   *  full-width row under the column header. */
  const placeMakeRef = () => {
    const makeRef = $('inspMakeRef');
    if (!makeRef) return;
    makeRef.textContent = 'Make reference';
    if (mqMobile.matches) {
      // directly below the column header, above the frame list
      if (makeRef.previousElementSibling !== $('inspColHead')) {
        $('inspColHead').after(makeRef);
      }
    } else if (makeRef.parentElement !== $('inspMergeBar')) {
      $('inspMergeBar').insertBefore(makeRef, $('actionSplit'));
    }
  };
  placeMakeRef();
  mqMobile.addEventListener?.('change', placeMakeRef);
}

initInspectorChrome();
