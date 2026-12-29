// UI orchestration: file loading, flashraw decode, WebGPU pipeline, preview + DNG output.
//
// Flow: drop → decode → the alignment inspector (src/inspector.js) → merge. The burst is
// always aligned without merging first (src/inspect.js): with "Inspect alignment first"
// checked the inspector lets the user review every frame's alignment, score them inside
// a subject area and exclude bad frames, merging the frames that remain checked when
// Merge is pressed; unchecked (default) it starts that merge automatically the moment
// alignment is done.

import { initGPU, GPUContext } from './gpu.js';
import { WGSL } from './kernels.js';
import { planForAlgorithm, makePlan, mergeBurst, validatePlan } from './burst/orchestrator.js';
import { detectBurstRuns, runAlignmentStats, detectionFrameFromRgba, detectionFrameFromRaw, parseCaptureTime } from './burst/detect.js';
import { performInspection } from './inspect.js';
import { InspectorUI } from './inspector.js';
import { decodeRaw, disposeFlashrawWorkers, cropBayerFrame, developBayer, decodePreviewRgba } from './raw.js';
import { downsampleRGBA, burstStateKey } from './viz.js';
import { segmentSubject } from './segment.js';
import { edgeMapForFrame } from './edge_prior.js';
import { slimSamEmbeddingFieldForFrame } from './slimsam_align.js';
// Test seams (e2e): window.__edgeMapForFrame / window.__slimSamEmbFieldForFrame
// override the providers so the re-inspection-on-toggle flows can be exercised
// without a model download.
const computeEdgeMap = (...args) => (window.__edgeMapForFrame ?? edgeMapForFrame)(...args);
const computeSlimSamField = (...args) => (window.__slimSamEmbFieldForFrame ?? slimSamEmbeddingFieldForFrame)(...args);
import { detectAfAreaRoi, fixedAfBox } from './af_area.js';
import {
  sampleFrameSharpness, analyzeReferenceSharpness, sharpestIdx,
} from './reference_frame.js';
import { writeDNG, writeDNGFromOpfs } from './dng_writer.js';
import { JXL_QUALITY_DEFAULT } from './jxl.js';
import { planProgressStages, stageFraction, mergeStageInner, inspectStageInner, clamp01, zoomWorkFactor, mpScaleOf } from './progress.js';

const logEl = document.getElementById('log');
const drop = document.getElementById('drop');
const stage = document.getElementById('stage');
const introPane = document.getElementById('intro');
const progressPane = document.getElementById('progressPane');
const inspectorPane = document.getElementById('inspectorPane');
const fileInput = document.getElementById('fileInput');
const folderInput = document.getElementById('folderInput');
const folderPick = document.getElementById('folderPick');
const runsPane = document.getElementById('runsPane');
const runsList = document.getElementById('runsList');
const runsSummary = document.getElementById('runsSummary');
const runsProgress = document.getElementById('runsProgress');
const runsLoadAll = document.getElementById('runsLoadAll');
const runsChooseFolder = document.getElementById('runsChooseFolder');
const runsTable = document.getElementById('runsTable');
const runPreviewPop = document.getElementById('runPreviewPop');
const runPreviewImg = document.getElementById('runPreviewImg');
const runPreviewCaption = document.getElementById('runPreviewCaption');
const runPreviewPrev = document.getElementById('runPreviewPrev');
const runPreviewNext = document.getElementById('runPreviewNext');
const backToRuns = document.getElementById('backToRuns');
const burstGapInput = document.getElementById('burstGap');
const burstMinFramesInput = document.getElementById('burstMinFrames');

/** Shortest burst span (frames, bridged included) the runs pane shows: the
 *  Minimum burst frames number input, clamped to its 2–10 range (default 2). A
 *  display filter over the detected runs — detection itself always finds
 *  pairs, so changing it never needs a rescan. */
function burstMinFramesValue() {
  const v = Math.round(Number(burstMinFramesInput?.value));
  return Number.isFinite(v) ? Math.min(10, Math.max(2, v)) : 2;
}

// Bursts-table sort state (header clicks; persisted). dir: 1 ascending, -1
// descending. Loaded lazily on first renderRuns (SETTINGS_KEY is defined
// further down the module; the legacy select value migrates once).
const RUNS_SORT_KEYS = ['burst', 'frames', 'avgAlign', 'maxAlign', 'time'];
const RUNS_SORT_DEFAULT_DIR = { burst: 1, frames: -1, avgAlign: 1, maxAlign: 1, time: 1 };
let runsTableSort = null;
function ensureRunsTableSort() {
  if (runsTableSort) return runsTableSort;
  let loaded = null;
  try {
    const v = JSON.parse(localStorage.getItem('bpw.runsTableSort') ?? 'null');
    if (v && RUNS_SORT_KEYS.includes(v.key) && (v.dir === 1 || v.dir === -1)) loaded = v;
  } catch { /* fall through to legacy/default */ }
  if (!loaded) {
    try {
      const legacy = { time: 'time', align: 'avgAlign', frames: 'frames' }[JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}').runsSort];
      if (legacy) loaded = { key: legacy, dir: RUNS_SORT_DEFAULT_DIR[legacy] };
    } catch { /* fall through to default */ }
  }
  runsTableSort = loaded ?? { key: 'time', dir: 1 };
  return runsTableSort;
}
const inspectFirst = document.getElementById('inspectFirst');
const autoDownload = document.getElementById('autoDownload');
const dngCompression = document.getElementById('dngCompression');
const appEl = document.getElementById('app');
const panel = document.getElementById('panel');
const panelToggle = document.getElementById('panelToggle');
const panelHead = document.getElementById('panelHead');
const inspToolbar = document.getElementById('inspToolbar');
const actionBtn = document.getElementById('actionBtn'); // the single bottom-right Merge/Re-process/Download button
const loadStateBtn = document.getElementById('inspLoadState');
const stateFileInput = document.getElementById('stateFileInput');
const stateFramesInput = document.getElementById('stateFramesInput');
const actionMenuBtn = document.getElementById('actionMenuBtn'); // the ▾ half of the split button
const actionMenu = document.getElementById('actionMenu');
const actionReprocess = document.getElementById('actionReprocess'); // the menu's forced "Re-process burst" item
const actionDownloadCropped = document.getElementById('actionDownloadCropped');
const mergedPane = document.getElementById('mergedPane');
const mergedWrap = document.getElementById('mergedWrap');
const mergedCanvas = document.getElementById('mergedCanvas');
const mergedTitle = document.getElementById('mergedTitle');
const mergedInfo = document.getElementById('mergedInfo');
const mergedDownloadBtn = document.getElementById('mergedDownload');
let croppedDownloadPending = false; // one-shot: download the DNG right after the menu's cropped merge
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const progressRemergeBtn = document.getElementById('progressRemerge'); // shown only after a failed merge (the inspector's action button is hidden with its pane)
const progressBackBtn = document.getElementById('progressBack'); // back to the inspector/merged pane a failed merge was launched from

// Programmatic "save to Downloads": click a temp anchor with the blob URL. The URL
// is revoked a minute later — immediately would risk cancelling the download, and
// leaks of one URL per merge are harmless compared to the DNGs themselves.
function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/* ---- crash-surviving diagnostics ----
   iOS Safari kills the tab (usually the jetsam OOM) with no chance to run
   cleanup, and the on-screen log would die with it. Every log line is
   therefore also appended to a localStorage ring buffer synchronously;
   on the next load the previous session's log is restored at the top of
   the panel, so the last stage reached before a crash/reload is visible
   afterwards. Console errors and unhandled rejections are mirrored in. */
const PERSISTED_LOG_KEY = 'bpw.persistedLog.v1';
let persistedLogText = '';
function persistLogLine(msg) {
  persistedLogText = (persistedLogText + msg + '\n').slice(-60000);
  try { localStorage.setItem(PERSISTED_LOG_KEY, persistedLogText); } catch { /* private mode / quota */ }
}
// Error-shaped log lines reopen the settings panel at the log; ordinary
// progress lines (loaded/aligned/ready/done, streaming strip chatter) do not.
const ERROR_LOG_RE = /\b(?:ERROR|failed|failure|Could not|NotFoundError|mismatch|incomplete decode|not supported|Invalid plan combination|Please provide at least|At least \d+ (?:frames|images) must|Still working|contains no RAW|no longer contains all|missing (?:some|input file|file)|no subject area)\b/i;
let errorLogRevealQueued = false;
function isErrorLogMessage(msg, severity = null) {
  if (severity === 'error') return true;
  const text = String(msg);
  if (/^\[(?:window\.error|unhandledrejection)\]/.test(text)) return true;
  // The streaming pipelines report routine progress through console.warn;
  // only failure-shaped lines from them count as errors.
  if (/^\[console\.warn\] \[(?:spatial|spatial-stream|freq-stream|sr-stream)\]/.test(text)
      && !/\b(?:failed|failure|ERROR|mismatch)\b/i.test(text)) return false;
  return ERROR_LOG_RE.test(text);
}
function revealLogForError() {
  try {
    if (appEl.classList.contains('panel-collapsed')) setPanelCollapsed(false);
    if (errorLogRevealQueued) return;
    errorLogRevealQueued = true;
    requestAnimationFrame(() => {
      errorLogRevealQueued = false;
      logEl.scrollTop = logEl.scrollHeight;
      scrollPanelToLog();
    });
  } catch { /* diagnostics must never break the caller */ }
}
function log(msg, { severity = null } = {}) {
  const text = String(msg);
  logEl.textContent += text + '\n';
  logEl.scrollTop = logEl.scrollHeight;
  persistLogLine(text);
  if (isErrorLogMessage(text, severity)) revealLogForError();
}

function initDiagnostics() {
  try {
    const prev = localStorage.getItem(PERSISTED_LOG_KEY);
    if (prev) {
      logEl.textContent = `--- restored log from the previous session (the tab may have crashed/reloaded) ---\n${prev}--- new session ---\n`;
      localStorage.removeItem(PERSISTED_LOG_KEY);
    }
  } catch { /* storage unavailable */ }
  persistedLogText = '';
  const fmt = (a) => {
    try { return a instanceof Error ? `${a.name}: ${a.message}` : typeof a === 'string' ? a : JSON.stringify(a); }
    catch { return String(a); }
  };
  for (const level of ['error', 'warn']) {
    const orig = console[level].bind(console);
    console[level] = (...args) => {
      orig(...args);
      try { log(`[console.${level}] ${args.map(fmt).join(' ').slice(0, 500)}`, { severity: level }); } catch { /* ignore */ }
    };
  }
  window.addEventListener('error', (e) => {
    log(`[window.error] ${e.message}${e.filename ? ` @ ${e.filename}:${e.lineno}:${e.colno}` : ''}`, { severity: 'error' });
  });
  window.addEventListener('unhandledrejection', (e) => {
    log(`[unhandledrejection] ${fmt(e.reason)}`, { severity: 'error' });
  });
  log(`session: ${navigator.userAgent} | secure=${window.isSecureContext} gpu=${!!navigator.gpu} ${location.protocol}//${location.host} viewport=${window.innerWidth}x${window.innerHeight}@${window.devicePixelRatio}`);
}
initDiagnostics();

/** iOS-class devices: the tab's GPU/JS memory budget is small enough that
 *  retaining an inspector session alongside a merge gets it killed
 *  mid-merge (observed repeatedly at 24 MP). Used to skip the inspector
 *  (and, in the pipeline, to trigger strip processing / calibration
 *  skipping via the same heuristic family). */
function isConstrainedDevice() {
  const ua = navigator.userAgent ?? '';
  return /iPhone|iPad|iPod/.test(ua)
    || (ua.includes('Macintosh') && (navigator.maxTouchPoints ?? 0) > 1);
}

/* OPFS frame cache (constrained loads): decoded frames are written to
   origin-private storage during the sequential load pass and read back
   per band during streaming merges — each frame decodes exactly once,
   instead of once per strip (hundreds of flashraw decodes grow the
   WASM heap by fragmentation and eventually jetsam the tab). */
let frameCacheDir = null;
async function initFrameCache() {
  if (frameCacheDir !== null) return frameCacheDir;
  frameCacheDir = undefined;
  try {
    if (navigator.storage?.getDirectory) frameCacheDir = await navigator.storage.getDirectory();
  } catch { frameCacheDir = undefined; }
  return frameCacheDir;
}
async function cacheFrameData(idx, data) {
  if (!frameCacheDir) return false;
  try {
    const handle = await frameCacheDir.getFileHandle(`frame-${idx}.bin`, { create: true });
    const writable = await handle.createWritable();
    await writable.write(data);
    await writable.close();
    return true;
  } catch { return false; }
}
async function readCachedFrame(idx) {
  const handle = await frameCacheDir.getFileHandle(`frame-${idx}.bin`);
  const file = await handle.getFile();
  return new Uint16Array(await file.arrayBuffer());
}

// Read only a byte range of a cached frame (band streaming: a 512-row band
// of a 24 MP frame is ~6 MB, not the full ~49 MB — reading whole frames
// per band per slot churned the JS heap into jetsam on iOS, where the
// band-2 load died after band 1 had already completed cleanly).
async function readCachedFrameRange(idx, byteStart, byteEnd) {
  const handle = await frameCacheDir.getFileHandle(`frame-${idx}.bin`);
  const file = await handle.getFile();
  return new Uint16Array(await file.slice(byteStart, byteEnd).arrayBuffer());
}

let progressHighWater = 0; // monotonic guard: the bar never runs backwards within a run

function setProgress(fraction, text) {
  const f = Number.isFinite(fraction) ? Math.min(1, Math.max(0, fraction)) : progressHighWater;
  progressHighWater = Math.max(progressHighWater, f);
  progressFill.style.width = `${Math.round(progressHighWater * 100)}%`;
  if (text) progressText.textContent = text;
}

/** True after a merge failed with the burst still loaded: the progress
 *  pane (which replaces the inspector/merged pane — and its Merge/Re-process
 *  button — while a merge runs) offers Re-merge so the user can retry with
 *  tweaked settings instead of reloading the page. Cleared whenever a new
 *  run starts (resetProgress / a fresh processBurst attempt) or the user
 *  leaves the progress pane. */
let mergeRetryAvailable = false;

function syncProgressFailureButtons() {
  if (!progressRemergeBtn) return;
  const canRetry = mergeRetryAvailable && loadedFrames.length >= 2;
  progressRemergeBtn.hidden = !canRetry;
  progressRemergeBtn.disabled = decoding || processing || !canRetry;
  if (progressBackBtn) {
    const backTarget = inspector ? 'inspector' : lastDngBlob ? 'merged' : null;
    progressBackBtn.hidden = !canRetry || !backTarget;
    progressBackBtn.textContent = backTarget === 'merged' ? 'Back to merged result' : 'Back to inspector';
    progressBackBtn.title = backTarget === 'merged' ? 'Back to the merged result' : 'Back to the inspector';
    progressBackBtn.disabled = decoding || processing || !canRetry;
  }
}

function setMergeRetryAvailable(available) {
  mergeRetryAvailable = !!available && loadedFrames.length >= 2;
  syncProgressFailureButtons();
}

/** Restart the monotonic run at `fraction` (new burst, re-inspection, or a
 *  fresh merge launched from the inspector/merged pane). */
function resetProgress(fraction = 0) {
  progressHighWater = Math.min(1, Math.max(0, fraction));
  progressFill.style.width = `${Math.round(progressHighWater * 100)}%`;
  setMergeRetryAvailable(false); // a new run supersedes a failed merge's retry offer
}

/** Failure: keep the bar where it died (never rewind to 0), just label it.
 *  Always surface the progress pane — a failure thrown after the success
 *  path already switched panes (e.g. an allocation failure while handing
 *  the result to the inspector) would otherwise label a hidden bar. */
function failProgress(text) {
  try { showPane('progress'); } catch { /* pane routing unavailable */ }
  progressText.textContent = text;
}

// ---- progress-bar stage allocation ----
// ONE bar for the whole process: decode → inspection prep → inspection
// alignment → merge → DNG → preview, as contiguous slices weighted by
// expected duration (planProgressStages in src/progress.js). Widths are
// re-planned per burst (planStageWidths) from duration estimates: decode,
// inspection and align+merge scale with the shot count (merge also with
// the SR/LKR zoom factor), DNG/preview with output megapixels. Estimates
// are EWMA averages persisted in localStorage, so the bar converges to
// this machine's real speeds after a few runs. Every setProgress call maps
// through stageProgress() — raw 0..1 fractions only ever appear as a
// stage's INNER progress, never on the bar itself.
const TIMINGS_KEY = 'burst-photo-web-timings-v1';
const EWMA_ALPHA = 0.3; // weight of a new measurement in the running average
const DEFAULT_TIMINGS = { // ms, used until localStorage has real measurements
  decodePerShot: 120,
  inspectPrep: 4000,      // AF-area detect + optional segmentation/edge prep, once per stack
  inspectPerShot: 700,    // pyramid alignment search per comparison frame
  alignMergePerShot: 900,
  alignMergePerShotHQ: 3600,
  alignMergePerShotSR: 2600,
  alignMergePerShotLKR: 1400,
  dng: 500,               // per 24 MP (recorded normalized — see processBurst)
  preview: 500,           // per 24 MP
};

let PROGRESS_STAGES = planProgressStages({ estimates: DEFAULT_TIMINGS });

const stageProgress = (stage, inner) => stageFraction(PROGRESS_STAGES, stage, inner);

function loadTimingEstimates() {
  try {
    return { ...DEFAULT_TIMINGS, ...JSON.parse(localStorage.getItem(TIMINGS_KEY) ?? '{}') };
  } catch {
    return { ...DEFAULT_TIMINGS }; // corrupted/absent entry — fall back to defaults
  }
}

// Fold a fresh measurement into the persisted EWMA.
function recordTiming(key, ms) {
  if (!Number.isFinite(ms) || ms <= 0) return;
  try {
    const est = loadTimingEstimates();
    est[key] = est[key] * (1 - EWMA_ALPHA) + ms * EWMA_ALPHA;
    localStorage.setItem(TIMINGS_KEY, JSON.stringify(est));
  } catch {
    // storage unavailable (e.g. private mode) — estimates just stay at defaults
  }
}

// Re-weight the bar for a burst: per-shot stages scale with shot count,
// the merge with the SR/LKR zoom factor, DNG/preview with output
// megapixels (known only after decode — call again then; the monotonic
// guard in setProgress keeps the bar from ever running backwards when
// the slices shift). algorithm: 'fast' | 'hq' | 'sr' | 'lkr' | 'custom'
// (per-shot merge estimates are zoom-normalized at record time).
function planStageWidths(nShots, algorithm = 'fast', { zoom = 1, outMP = null, inspect = false, inspectPrep = false } = {}) {
  PROGRESS_STAGES = planProgressStages({
    nShots, algorithm, zoom, outMP, inspect, inspectPrep,
    estimates: loadTimingEstimates(),
  });
}

// Merge-algorithm select value → the keys used for planning/timings/logging.
// 'sr1' | 'sr1.5' | 'sr2' select the Wronski merge at a (possibly fractional) zoom.
// (LK-Reloaded and 3× SR have no main-menu presets anymore — they remain
// available through the Custom selects; the lk/sr3 prefixes are still
// decoded here so any stale programmatic value keeps working.)
function algorithmSettingForValue(value) {
  if (value === 'custom') return { algorithm: 'custom', zoom: Number(document.getElementById('planZoom')?.value) || 1 };
  if (value.startsWith('sr')) return { algorithm: 'sr', zoom: Number(value.slice(2)) || 1 };
  if (value.startsWith('lk')) return { algorithm: 'lkr', zoom: Number(value.slice(2)) || 1 };
  return { algorithm: value === 'hq' ? 'hq' : 'fast', zoom: 1 };
}
function algorithmSetting() {
  return algorithmSettingForValue(document.getElementById('mergeAlgorithm').value);
}

// The plan the current UI selection describes (custom builds from the
// advanced selects and may throw on an incompatible combination — callers
// that only need inspector context use planForCurrentSelectionOrNull).
function planFromUI() {
  const algo = algorithmSetting();
  if (algo.algorithm !== 'custom') {
    // Presets honor the global-affine-first checkbox too (their aligners all
    // begin with the pyramid search).
    const plan = { ...planForAlgorithm(algo.algorithm, algo.zoom), affineFirst: document.getElementById('planAffineFirst')?.checked ?? false };
    return validatePlan(plan);
  }
  let align = document.getElementById('planAlign').value;
  let affineFirst = document.getElementById('planAffineFirst')?.checked ?? false;
  // Legacy select values (pre-checkbox saves): the affineSeed aligners are
  // now 'pyramid' + the affine-first checkbox.
  if (align === 'pyramid+affineSeed' || align === 'pyramid+affineSeedGPU') {
    align = 'pyramid';
    affineFirst = true;
  }
  // temporalPrior + affineFirst is valid in innovation form (align.js):
  // the affine carries global motion and the temporal chain predicts/
  // penalizes only the innovation residual, so no double-spend.
  return makePlan({
    align,
    trust: document.getElementById('planTrust').value,
    merge: document.getElementById('planMerge').value,
    zoom: algo.zoom,
    affineFirst,
  });
}
function planForCurrentSelectionOrNull() {
  try { return planFromUI(); } catch { return null; }
}

// The aligner of the EFFECTIVE plan (preset algorithms ignore the Custom
// selects). The inspection edge-prior provider must follow this, not the
// raw planAlign select: that select is hidden under presets but retains
// (and persists) its last Custom value, which must have no effect there.
function effectiveAligner() {
  return planForCurrentSelectionOrNull()?.align ?? null;
}
// Preset-equivalent label for logging/timing when the plan is custom.
function logAlgorithmForPlan(plan, algorithm) {
  if (algorithm !== 'custom') return algorithm;
  return { 'spatial-pairwise': 'fast', 'freq-wiener': 'hq', 'sr-gather': 'sr', 'lkr-hqs': 'lkr', 'weighted-average': 'fast' }[plan?.merge] ?? 'fast';
}

// Automatic reference-frame selection mode (the "Reference frame" dropdown):
// 'center' — Burst Photo's default burst-center frame;
// 'sharp' — the sharpest frame (structure-tensor λmin ranking,
//   src/reference_frame.js, subject-area scores when a subject is known);
// 'align' — the frame with the lowest total bbox alignment residual
//   (trial alignment of the subject bbox against every other frame,
//   decided inside performInspection — src/inspect.js).
function referenceModeSetting() {
  const value = document.getElementById('refMode')?.value;
  return value === 'center' || value === 'align' ? value : 'sharp';
}

let loadedFrames = []; // [{ name, width, height, data, blackLevel, whiteLevel, cfa, colorMatrix, make, model, sharpSamples?, sharpness? }]
let loadedRefAnalysis = null; // analyzeReferenceSharpness(loadedFrames) for the current burst (null until scored)
let folderFiles = []; // RAW files of the last dropped folder (burst detection source)
let folderRuns = []; // detected candidate runs, each with its files/pairs attached
let folderActiveRun = -1; // run currently loaded in the inspector
let currentFolderRecentId = null; // recents id of the folder behind folderFiles (for the #dir= URL fragment)
let detectionInProgress = false; // a folder scan is running: folderRuns fills in as bursts seal
let detectionScanned = 0; // frames read so far by the running scan (runs summary counts)
let runThumbToken = 0; // bumped per renderRuns: stale async thumbnail fills check it
let runPreviewState = null; // { run, k, pos, timer } while the hover preview is open
let previewHoverThumb = false;
let previewHoverPop = false;
let runPreviewCloseTimer = null; // grace period for thumb -> popup pointer travel
const RUN_PREVIEW_CYCLE_MS = 200; // 5 fps hover-preview slideshow
const largeFrameCache = new WeakMap(); // File -> Promise<dataURL|null> (hover previews)
let idleGpu = null; // GPUContext left over from burst detection, reused by the next inspection
// The bbox-align trial's winner of the most recent inspection ("Best
// alignment" reference mode): reused when a later merge has to align from
// scratch (the inspection alignment-reuse offer was invalidated) and the
// trial pick is among the included frames. null when the trial never ran.
let loadedAlignPick = null;
let decoding = false; // a dropped burst is currently being decoded
let processing = false; // the GPU pipeline is currently running
let inspecting = false; // an alignment inspection is running (no live inspector yet / being rebuilt)
let inspector = null; // active InspectorUI (alignment inspection session)
let lastDngBlob = null; // DNG of the last completed merge, for the Download action
let lastDngName = null;
let panelAutoCollapseDone = false; // the settings panel auto-collapses once per stack

// ---- collapsible settings panel ----
// Expanded by default; collapses itself once per dropped stack has finished
// processing (inspection ready, or the auto-merge done — see maybeAutoCollapsePanel),
// and anytime via the panel header toggle. The toggle state is not persisted.
function setPanelCollapsed(collapsed) {
  appEl.classList.toggle('panel-collapsed', collapsed);
  // the chevron SVG rotates with aria-expanded (CSS): left/right on desktop, down/up on small screens
  panelToggle.title = collapsed ? 'Show the settings panel' : 'Collapse the settings panel';
  panelToggle.setAttribute('aria-label', panelToggle.title);
  panelToggle.setAttribute('aria-expanded', String(!collapsed));
  placePanelToggle();
}
panelToggle.addEventListener('click', () => {
  setPanelCollapsed(!appEl.classList.contains('panel-collapsed'));
});
// Settings-pane title = homepage link: plain click returns to the intro
// pane in-page (and clears the URL fragment, so Back returns here);
// modifier/middle clicks keep the browser behavior (fresh tab at "/").
document.getElementById('homeLink')?.addEventListener('click', (e) => {
  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  showPane('intro');
  pushHashFragment('');
});

/** Where the panel toggle lives: collapsed with the inspector up, it moves to
 *  the left edge of the inspector toolbar (the floating panel box is hidden —
 *  its only content would be the toggle); otherwise it sits in the panel
 *  header. Same node, so listeners persist across the moves. */
function placePanelToggle() {
  const inToolbar = !inspectorPane.hidden && appEl.classList.contains('panel-collapsed');
  if (inToolbar) {
    if (panelToggle.parentElement !== inspToolbar) {
      inspToolbar.prepend(panelToggle);
      panelToggle.classList.add('in-insp-toolbar');
    }
    panel.hidden = true;
  } else {
    if (panelToggle.parentElement !== panelHead) {
      panelHead.appendChild(panelToggle);
      panelToggle.classList.remove('in-insp-toolbar');
    }
    panel.hidden = false;
  }
}

/** Collapse the panel by default once per stack, after processing finishes. */
function maybeAutoCollapsePanel() {
  if (panelAutoCollapseDone) return;
  panelAutoCollapseDone = true;
  setPanelCollapsed(true);
}

function disposeInspector() {
  if (inspector) {
    inspector.destroy();
    inspector.session.destroy();
    window.__inspector = undefined;
    inspector = null;
  }
  inspectionReuse = null;
  lastMergeContext = null;
  remergePending = null;
  lastDngBlob = null;
  lastDngName = null;
  updateActionButton();
}

// ---- drag & drop + right-pane switching ----
drop.addEventListener('click', () => fileInput.click());
folderPick.addEventListener('click', (e) => { e.stopPropagation(); void pickFolder(); });
// Intro-screen entry to Load state (same flow as the inspector bottom-bar
// button): the JSON picker, then the RAW-files picker matched by name.
document.getElementById('statePick')?.addEventListener('click', (e) => {
  e.stopPropagation();
  stateFileInput?.click();
});
folderInput.addEventListener('change', () => {
  const files = [...folderInput.files];
  folderInput.value = ''; // re-picking the same folder must fire change again
  loadFiles(files, { folder: true });
});

/**
 * Folder picking via the File System Access API where available: some
 * browsers' webkitdirectory picker only expands a folder to show the files
 * inside instead of letting you select the folder itself, whereas
 * showDirectoryPicker selects the folder directly. Falls back to the hidden
 * webkitdirectory input (Firefox/Safari). Picked files get a synthesized
 * webkitRelativePath so the folder name shows in the log like input picks.
 */
async function pickFolder() {
  if (window.showDirectoryPicker) {
    try {
      const dir = await window.showDirectoryPicker();
      const files = [];
      const walk = async (handle, path) => {
        for await (const entry of handle.values()) {
          if (entry.kind === 'file') {
            const f = await entry.getFile();
            try { Object.defineProperty(f, 'webkitRelativePath', { value: `${path}/${f.name}` }); } catch { /* label only */ }
            files.push(f);
          } else if (entry.kind === 'directory') {
            await walk(entry, `${path}/${entry.name}`);
          }
        }
      };
      await walk(dir, dir.name);
      if (files.length) await loadFiles(files, { folder: true, folderName: dir.name, folderHandle: dir });
    } catch (err) {
      if (err?.name !== 'AbortError') log(`Could not read the picked folder: ${err?.message || err}`);
    }
    return;
  }
  folderInput.click();
}
// The whole right pane is a drop target in every state: the intro pane has
// the visible drop zone, and dropping onto the preview starts a new burst
// without leaving the current result first.
stage.addEventListener('dragover', (e) => { e.preventDefault(); stage.classList.add('dropping'); });
stage.addEventListener('dragleave', (e) => { if (!stage.contains(e.relatedTarget)) stage.classList.remove('dropping'); });
stage.addEventListener('drop', (e) => {
  e.preventDefault();
  stage.classList.remove('dropping');
  collectDroppedFiles(e.dataTransfer).then(({ files, folder, folderName, folderHandle }) => {
    if (files.length) loadFiles(files, { folder, folderName: folderName ?? null, folderHandle: folderHandle ?? null });
  });
});
fileInput.addEventListener('change', () => loadFiles(fileInput.files));

// ---- load saved state (Save state JSON) ----
// Two-step picker: the .json first (validated + held), then the RAW files
// matched by filename. Merge settings are written into the selects (no
// change events — inspection reads them live, and dispatching could
// re-inspect the burst currently on screen), then the normal load path
// runs with the saved reference forced and the warps restored into the
// fresh inspector (runInspection's state hook).
//
// Pickers: <input type=file> cannot suggest a starting directory (browser
// security), so where available (Chromium) the File System Access pickers
// are used — the frames picker starts in the state file's folder (startIn:
// its handle) and both pickers share an id, which Chrome remembers per
// picker anyway. Better still, the RAW-files DIRECTORY can be remembered:
// a FileSystemDirectoryHandle persists in IndexedDB across reloads; with
// a re-granted read permission (requested on the Load-state click, while
// its transient activation is live) the frames step scans that folder for
// the state's filenames and loads them with no picker at all. Elsewhere
// the hidden inputs are clicked (their change handlers feed the same
// onState* functions). User-cancel is AbortError in both worlds: a
// cancelled FS pick must NOT fall back to the input.
let pendingStateObj = null;
let lastStateJsonHandle = null; // FS handle of the picked state file (frames-picker startIn)
let framesDirHandle = null; // remembered RAW-files directory (IndexedDB)
let framesDirGranted = false;
let _stateIdbP = null;
function stateIdb() {
  _stateIdbP ??= new Promise((res, rej) => {
    const r = indexedDB.open('bpw-state-load', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('kv');
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  return _stateIdbP;
}
async function idbGet(key) {
  const db = await stateIdb();
  return new Promise((res, rej) => {
    const rq = db.transaction('kv', 'readonly').objectStore('kv').get(key);
    rq.onsuccess = () => res(rq.result ?? null);
    rq.onerror = () => rej(rq.error);
  });
}
async function idbSet(key, value) {
  const db = await stateIdb();
  return new Promise((res, rej) => {
    const tx = db.transaction('kv', 'readwrite');
    tx.objectStore('kv').put(value, key);
    tx.oncomplete = () => res();
    tx.onerror = () => rej(tx.error);
  });
}
async function loadFramesDirHandle() {
  if (framesDirHandle) return framesDirHandle;
  try { framesDirHandle = await idbGet('framesDir'); } catch { framesDirHandle = null; }
  return framesDirHandle;
}
async function ensureFramesDirPermission(handle) {
  try {
    if (!handle?.queryPermission) return false;
    if (await handle.queryPermission({ mode: 'read' }) === 'granted') return true;
    return await handle.requestPermission({ mode: 'read' }) === 'granted';
  } catch { return false; }
}
/** Permission-state-only check (no prompt): for silent URL-fragment restores. */
async function handleGranted(handle) {
  try {
    return !!handle?.queryPermission && await handle.queryPermission({ mode: 'read' }) === 'granted';
  } catch { return false; }
}
/** All named files from a directory handle, or null when any is absent. */
async function scanDirForFiles(dir, names) {
  const files = [];
  for (const name of names) {
    try {
      const fh = await dir.getFileHandle(name);
      files.push(await fh.getFile());
    } catch { return null; }
  }
  return files;
}
function applyStateMergeSettings(settings) {
  const entries = { ...(settings ?? {}) };
  // Legacy saves: affineSeed aligners are now 'pyramid' + affine-first.
  if (entries.planAlign === 'pyramid+affineSeed' || entries.planAlign === 'pyramid+affineSeedGPU') {
    entries.planAlign = 'pyramid';
    entries.planAffineFirst = true;
  }
  for (const [id, v] of Object.entries(entries)) {
    const el = document.getElementById(id);
    if (!el) continue;
    if (el.type === 'checkbox') el.checked = v === true || v === 'true';
    else if (el.value !== String(v)) el.value = String(v);
  }
}
/** Transient status on the intro page (the settings log may be collapsed). */
function setIntroStatus(msg) {
  const el = document.getElementById('introStatus');
  if (!el) return;
  el.textContent = msg ?? '';
  el.hidden = !msg;
}
/** FS-Access pick: {files, handles} | {cancelled:true} | null (fall back to the input). */
async function pickFilesFS({ multiple, types, startIn }) {
  if (!window.showOpenFilePicker) return null;
  try {
    const handles = await window.showOpenFilePicker({
      multiple, id: 'bpw-state-load',
      ...(types ? { types } : {}),
      ...(startIn ? { startIn } : {}),
    });
    return { files: await Promise.all(handles.map((h) => h.getFile())), handles };
  } catch (err) {
    if (err?.name === 'AbortError') return { cancelled: true };
    return null;
  }
}
const STATE_JSON_TYPES = [{ description: 'Burst state JSON', accept: { 'application/json': ['.json'] } }];
async function chooseStateJson() {
  // Refresh the remembered folder's permission NOW, while the Load-state
  // click's transient activation is live (it has usually expired by the
  // frames step, after the JSON picker).
  framesDirHandle = await loadFramesDirHandle();
  if (framesDirHandle) framesDirGranted = await ensureFramesDirPermission(framesDirHandle);
  const picked = await pickFilesFS({
    multiple: false, types: STATE_JSON_TYPES,
    startIn: lastStateJsonHandle ?? framesDirHandle ?? undefined,
  });
  if (picked?.cancelled) return;
  if (picked) {
    lastStateJsonHandle = picked.handles[0] ?? null;
    await onStateJsonFile(picked.files[0]);
    return;
  }
  stateFileInput?.click();
}
async function chooseStateFrames() {
  const obj = pendingStateObj;
  if (obj) {
    // 1) Remembered directory: scan it for the named RAW files — no picker.
    framesDirHandle = await loadFramesDirHandle();
    if (framesDirHandle && (framesDirGranted || await ensureFramesDirPermission(framesDirHandle))) {
      framesDirGranted = true;
      const files = await scanDirForFiles(framesDirHandle, obj.inputs.map((i) => i.name));
      if (files) {
        const msg = `Load state: found all ${files.length} RAW files in the remembered folder.`;
        log(msg);
        await onStateFramesFiles(files);
        return;
      }
      log('Load state: the remembered folder no longer contains all the named RAW files — pick them manually.');
    }
    // 2) Directory picker: choose the RAW folder once; it is remembered.
    if (window.showDirectoryPicker) {
      try {
        const dir = await window.showDirectoryPicker({ id: 'bpw-state-load-frames' });
        framesDirHandle = dir;
        framesDirGranted = true;
        try { await idbSet('framesDir', dir); } catch { /* memory-only */ }
        const files = await scanDirForFiles(dir, obj.inputs.map((i) => i.name));
        if (files) {
          await onStateFramesFiles(files);
          return;
        }
        log('Load state: that folder is missing some named RAW files — pick them manually.');
      } catch (err) {
        if (err?.name === 'AbortError') {
          pendingStateObj = null;
          setIntroStatus(null);
          return;
        }
        // e.g. no transient activation left after the JSON picker — fall through
      }
    }
  }
  // 3) File picker (FS Access where available, else the hidden input).
  const picked = await pickFilesFS({
    multiple: true, types: undefined,
    startIn: lastStateJsonHandle ?? framesDirHandle ?? undefined,
  });
  if (picked?.cancelled) return;
  if (picked) {
    await onStateFramesFiles(picked.files);
    return;
  }
  stateFramesInput?.click();
}
async function onStateJsonFile(f) {
  if (!f) return;
  try {
    const obj = JSON.parse(await f.text());
    if (obj?.format !== 'burst-photo-web/state' || !Array.isArray(obj.inputs) || !obj.inputs.length) {
      throw new Error('not a burst-photo-web state file');
    }
    pendingStateObj = obj;
    const msg = `State file loaded (${obj.inputs.length} frames, reference ${obj.reference?.name ?? '?'}). Now choose the matching RAW files…`;
    log(msg);
    setIntroStatus(msg);
    await chooseStateFrames();
  } catch (err) {
    const msg = `Could not load the state file: ${err.message}`;
    log(msg);
    setIntroStatus(msg);
  }
}
async function onStateFramesFiles(files) {
  const obj = pendingStateObj;
  pendingStateObj = null;
  if (!obj || !files.length) return;
  const byName = new Map(files.map((f) => [f.name, f]));
  const missing = obj.inputs.filter((i) => !byName.has(i.name));
  if (missing.length) {
    const msg = `Load state: missing input file(s): ${missing.map((i) => i.name).join(', ')} — choose all ${obj.inputs.length} RAW files named in the state file.`;
    log(msg);
    setIntroStatus(msg);
    return;
  }
  const ordered = [...obj.inputs].sort((a, b) => a.index - b.index).map((i) => byName.get(i.name));
  applyStateMergeSettings(obj.merge?.settings);
  setIntroStatus(null); // the progress pane takes over from here
  log(`Load state: loading ${ordered.length} frames (reference ${obj.reference?.name ?? '?'}) with the saved merge settings and ${obj.meshWarps?.length ?? 0} mesh warp(s)…`);
  await loadFiles(ordered, { state: obj });
}
loadStateBtn?.addEventListener('click', () => { void chooseStateJson(); });
stateFileInput?.addEventListener('change', async () => {
  const f = stateFileInput.files?.[0];
  stateFileInput.value = '';
  await onStateJsonFile(f);
});
stateFramesInput?.addEventListener('change', async () => {
  const files = [...(stateFramesInput.files ?? [])];
  stateFramesInput.value = '';
  await onStateFramesFiles(files);
});

// Dropping a directory gives no files in dataTransfer.files on most browsers:
// walk the entries instead (webkitGetAsEntry must be captured synchronously,
// before any await invalidates the DataTransferItemList).
async function collectDroppedFiles(dt) {
  const items = dt?.items ? [...dt.items] : [];
  // FS Access first (Chromium OS drops): DataTransferItem handles are the
  // real, persistable FileSystemHandles — a dropped DIRECTORY handle can
  // be remembered (IndexedDB) exactly like a picked one, so its Recent
  // entry reopens without a picker. Synthetic/page-internal drags yield
  // null here and fall through to the legacy entry walk below. Must be
  // called promptly in the drop handler (synchronous until the first
  // await) while the drag is still active.
  if (items.length && typeof items[0].getAsFileSystemHandle === 'function') {
    try {
      const handles = await Promise.all(items.map((it) => it.getAsFileSystemHandle().catch(() => null)));
      if (handles.some((h) => h?.kind === 'directory') || handles.every((h) => h?.kind === 'file')) {
        const files = [];
        let folder = false, folderName = null, folderHandle = null;
        for (const h of handles) {
          if (!h) continue;
          if (h.kind === 'directory') {
            folder = true;
            folderName ??= h.name;
            folderHandle ??= h;
            files.push(...await walkDirHandle(h));
          } else {
            files.push(await h.getFile());
          }
        }
        if (files.length) return { files, folder, folderName, folderHandle };
      }
    } catch { /* fall through to the entry walk */ }
  }
  const entries = items.map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return { files: [...(dt?.files ?? [])], folder: false };
  const files = [];
  let folder = false;
  let folderName = null;
  // Files from entry.file() carry no webkitRelativePath (only picker/drop
  // FileLists synthesize it), so rebuild "TopDir/sub/file" paths from the
  // entry names — the folder name + relative paths feed the log and the
  // Recently-opened folder title.
  const walk = async (entry, path) => {
    if (entry.isFile) {
      const f = await new Promise((resolve, reject) => entry.file(resolve, reject));
      try { Object.defineProperty(f, 'webkitRelativePath', { value: `${path}/${f.name}` }); } catch { /* label only */ }
      files.push(f);
    } else if (entry.isDirectory) {
      folder = true;
      if (!folderName) folderName = entry.name;
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child, `${path}/${entry.name}`);
      }
    }
  };
  for (const entry of entries) await walk(entry, '');
  return { files, folder, folderName };
}

// The right pane shows exactly one of: intro / runs / progress / inspector / preview.
const panes = { intro: introPane, runs: runsPane, progress: progressPane, inspector: inspectorPane, merged: mergedPane };

/** Scroll the settings panel so the log's bottom edge is visible inside it
 *  (streaming merges: the panel shows controls at the top and the log far
 *  below them in its internal scroll — the long crash/diagnostic logs are
 *  the whole point of the no-inspector screen). */
function scrollPanelToLog() {
  requestAnimationFrame(() => {
    const delta = logEl.getBoundingClientRect().bottom - panel.getBoundingClientRect().bottom;
    if (delta > 0) panel.scrollBy({ top: delta, behavior: 'smooth' });
  });
}

function showPane(name) {
  if (name !== 'progress') setMergeRetryAvailable(false); // the failure actions live on the progress pane only
  if (name !== 'runs') closeRunPreview();
  for (const key of Object.keys(panes)) panes[key].hidden = key !== name;
  // Streaming merges (constrained devices: no inspector, direct merge):
  // bottom-pin the progress bar and give the log panel the screen
  // (CSS: #app.streaming rules in index.html).
  const streaming = name === 'progress' && isConstrainedDevice();
  appEl.classList.toggle('streaming', streaming);
  if (streaming) {
    if (appEl.classList.contains('panel-collapsed')) setPanelCollapsed(false);
    scrollPanelToLog();
  }
  placePanelToggle(); // the collapsed panel's toggle parks in the inspector toolbar
}

// Extensions flashraw is documented to decode (docs/formats.md); DNG subsumes
// most phone RAWs. Decoding itself is format-agnostic — see src/raw.js.
const RAW_EXTENSIONS = new Set([
  'dng', 'nef', 'nrw', 'arw', 'srf', 'sr2', 'arq', 'cr2', 'cr3', 'crw', 'raf',
  'rwl', 'rw2', 'orf', 'ori', 'pef', 'srw', 'mrw', 'iiq', 'mos', '3fr', 'fff',
  'kdc', 'dcr', 'dcs', 'erf', 'mef', 'x3f', 'ari',
]);

async function loadFiles(fileList, { folder = false, carried = null, keepFolder = false, toInspector = false, folderName = null, state = null, folderHandle = null } = {}) {
  let files = [...fileList].filter((f) => RAW_EXTENSIONS.has(f.name.split('.').pop().toLowerCase()));
  const rejected = [...fileList].filter((f) => !RAW_EXTENSIONS.has(f.name.split('.').pop().toLowerCase()));
  if (rejected.length) log(`Skipped ${rejected.length} unsupported file(s): ${rejected.map((f) => f.name).join(', ')}`);
  if (files.length < 2) {
    log('Please provide at least 2 RAW files from the same burst (e.g. .dng, .nef, .arw, .cr3).');
    return;
  }
  if (decoding || processing || inspecting) {
    log('Still working on the previous burst — wait for it to finish first.');
    return;
  }
  // Camera folders usually enumerate in capture order, but neither the file
  // picker nor a directory drop guarantees it: sort naturally for detection.
  if (folder) files = files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }));
  if (folder) {
    recordRecentFolder(files, folderName, folderHandle);
    await loadFolder(files, folderName);
    return;
  }
  const exts = new Set(files.map((f) => f.name.split('.').pop().toLowerCase()));
  if (exts.size > 1) {
    log(`Mixed formats in one burst are not supported (${[...exts].join(', ')}). Use files from a single camera/format.`);
    return;
  }
  if (!keepFolder) {
    folderFiles = [];
    folderRuns = [];
    folderActiveRun = -1;
    currentFolderRecentId = null;
    backToRuns.hidden = true;
  }
  decoding = true;
  logEl.textContent = ''; // a new burst starts a fresh visible log — and a fresh persisted one
  persistedLogText = '';
  try { localStorage.removeItem(PERSISTED_LOG_KEY); } catch { /* ignore */ }
  loadedFrames = [];
  loadedRefAnalysis = null;
  loadedAlignPick = null; // the new burst has its own trial (if "Best alignment" is selected)
  panelAutoCollapseDone = false; // a new stack: the panel may auto-collapse again when done
  disposeInspector();
  updateActionButton(); // clears the previous burst's Download state
  resetProgress(0); // new burst: the single bar starts over
  showPane('progress');

  // Size the bar for this burst (per-shot merge cost for the selected
  // algorithm/zoom; inspection stages included when the flow will run
  // them — constrained devices skip the inspector entirely). Output MP
  // is unknown until the first decode lands, so DNG/preview weights are
  // re-planned after decode below.
  const willInspect = !isConstrainedDevice();
  planStageWidths(files.length, algorithmSetting().algorithm, {
    zoom: algorithmSetting().zoom,
    inspect: willInspect,
    inspectPrep: willInspect && (document.getElementById('segmentSubject')?.checked
      || effectiveAligner() === 'pyramid+edgePrior'
      || effectiveAligner() === 'pyramid+slimsamEmb'
      || referenceModeSetting() !== 'center'),
  });

  let decodeMsTotal = 0;
  try {
    // Decodes run in parallel: decodeRaw executes flashraw inside a worker pool
    // (src/raw.js) — every File streams into a free worker and decodes there, so the
    // whole burst decodes concurrently while this thread stays free for the UI.
    const decodeT0 = performance.now();
    let done = 0;
    const decodeOne = async (f) => {
      const t = performance.now();
      const frame = await decodeRaw(f, f.name);
      const ms = Math.round(performance.now() - t);
      decodeMsTotal += ms;
      setProgress(stageProgress('decode', ++done / files.length), `decoding ${done}/${files.length}: ${f.name}`);
      // Sharpness sampling for reference selection (src/reference_frame.js) runs
      // here, on this frame's decode completion, while the other frames are
      // still decoding in their workers — ~a few 10 ms of CPU, hidden under the
      // parallel decode. Failures just leave the frame unscored (center default).
      try { frame.sharpSamples = sampleFrameSharpness(frame); } catch { /* unscored */ }
      return { f, frame, ms };
    };
    // Constrained devices decode/score/discards sequentially: retaining
    // every frame's pixels (~49 MB each at 24 MP) jetsams iOS Safari at
    // ~6 frames. The merge later re-decodes per frame (streaming path).
    const constrainedLoad = isConstrainedDevice();
    if (constrainedLoad) await initFrameCache();
    const decoded = constrainedLoad
      ? await (async () => {
          const out = [];
          for (let idx = 0; idx < files.length; idx++) {
            const r = await decodeOne(files[idx]);
            if (frameCacheDir) await cacheFrameData(idx, r.frame.data);
            // Drop the pixels NOW, not when this scope exits: `decoded`
            // otherwise retains every frame's data (~49 MB × n at 24 MP)
            // through the merge start, and JSC's lazy GC may never return
            // those heap pages before the streaming merge allocates its
            // working set on top — a direct iOS jetsam contributor.
            r.frame.data = null;
            out.push(r);
          }
          if (frameCacheDir) {
            log('Decoded frames cached to local storage — the merge reads bands from there instead of re-decoding per strip.');
            // Free the decode workers' retained WASM heaps before the
            // merge allocates its working set on top (iOS jetsam margin).
            // The merge reads bands from the cache; a cache-miss decode
            // respawns the pool lazily.
            await disposeFlashrawWorkers();
          }
          return out;
        })()
      : await Promise.all(files.map(decodeOne));
    for (const { f, frame, ms } of decoded) {
      if (loadedFrames.length > 0) {
        const ref = loadedFrames[0];
        if (frame.width !== ref.width || frame.height !== ref.height) {
          throw new Error(`${f.name}: resolution ${frame.width}x${frame.height} differs from ${ref.width}x${ref.height}`);
        }
        if ((frame.mosaic ?? 2) !== (ref.mosaic ?? 2)) {
          throw new Error(`${f.name}: sensor layout (${frame.mosaic === 6 ? 'X-Trans' : 'Bayer'}) differs from ${ref.name} (${ref.mosaic === 6 ? 'X-Trans' : 'Bayer'}) — burst frames must share the same CFA`);
        }
      }
      loadedFrames.push({ name: f.name, file: f, ...frame, ...(constrainedLoad ? { data: null } : {}) });
      // summarize per-position black levels (X-Trans has 36 — don't dump them all on
      // one log line; Bayer keeps its 4 values verbatim)
      const bl = frame.blackLevel;
      const blackSummary = bl.length <= 4
        ? JSON.stringify(bl)
        : `${Math.min(...bl)}–${Math.max(...bl)} (${bl.length} values)`;
      log(`${f.name}: ${frame.width}x${frame.height}, black=${blackSummary}, white=${frame.whiteLevel} (${ms} ms)`);
    }
    // Every merge algorithm accepts Bayer and X-Trans bursts: the Wronski
    // super-resolution generalizes through the mosaic² CFA table (guide cell,
    // merge gather and grid lookups are all driven by frames[0].mosaic/cfa).
    const wallMs = Math.max(1, performance.now() - decodeT0);
    const parallelism = (decodeMsTotal / wallMs).toFixed(1);
    log(`Loaded ${loadedFrames.length} frames in ${(wallMs / 1000).toFixed(2)} s (${(decodeMsTotal / files.length).toFixed(0)} ms/frame average, ${parallelism}× parallel).`);
    recordRecentBurst(files, {
      folderName: folderName || files[0]?.webkitRelativePath?.split('/')?.[0] || null,
    });
    // Reference-frame sharpness ranking (structure-tensor λmin on sampled
    // patches, paired across frames — src/reference_frame.js). With the
    // "Sharpest frame" reference mode on, the sharpest frame (argmax score,
    // outright) is the default reference; "Center frame" keeps the Burst
    // Photo center default; "Best alignment" decides by a trial alignment of
    // the subject bbox during the inspection (the sharpest pick is still
    // logged here as the fallback when no subject is known). "Make
    // reference" in the inspector always overrides.
    try {
      loadedRefAnalysis = analyzeReferenceSharpness(loadedFrames);
    } catch (err) {
      console.warn('reference sharpness scoring failed — using the burst center', err);
      loadedRefAnalysis = null;
    }
    if (loadedRefAnalysis) {
      loadedFrames.forEach((fr, i) => { fr.sharpness = loadedRefAnalysis.scores[i]; });
    }
    if (!loadedRefAnalysis) {
      log(`Default reference: ${loadedFrames[Math.floor(loadedFrames.length / 2)].name} (burst center — sharpness scoring unavailable).`);
    } else {
      const a = loadedRefAnalysis;
      const ratios = a.scores.map((s) => `f${s.idx} ×${s.ratio.toFixed(2)}`).join(' ');
      const mode = referenceModeSetting();
      const pick = sharpestIdx(a.scores, a.centerIdx);
      const pickName = loadedFrames[pick].name;
      if (a.informativePatchCount >= 8) {
        log(`Reference sharpness (gradient amplitude vs burst median = 1.00): ${ratios}`);
        if (mode === 'align') {
          log(`Default reference: decided by the subject-bbox alignment trial during alignment (without a subject it falls back to the sharpest frame, ${pickName}; center is ${loadedFrames[a.centerIdx].name}).`);
        } else if (mode === 'center') {
          log(`Default reference: ${loadedFrames[a.centerIdx].name} (burst center — "Center frame" mode; sharpest is ${pickName}).`);
        } else if (pick !== a.centerIdx) {
          log(`Default reference: ${pickName} (sharpest frame; center is ${loadedFrames[a.centerIdx].name}). Override with "Make reference" in the inspector.`);
        } else {
          log(`Default reference: ${pickName} (burst center, also the sharpest) — override with "Make reference" in the inspector.`);
        }
      } else {
        log(`Default reference: ${loadedFrames[a.centerIdx].name} (burst center — too few textured patches (${a.informativePatchCount}) to rank sharpness).`);
      }
    }
    recordTiming('decodePerShot', decodeMsTotal / files.length);
    // Re-plan with the real output size now known (DNG/preview weights
    // scale with megapixels; the monotonic guard absorbs any slice shift).
    planStageWidths(loadedFrames.length, algorithmSetting().algorithm, {
      zoom: algorithmSetting().zoom,
      outMP: (loadedFrames[0].width * loadedFrames[0].height) / 1e6,
      inspect: willInspect,
      inspectPrep: willInspect && (document.getElementById('segmentSubject')?.checked
        || effectiveAligner() === 'pyramid+edgePrior'
        || effectiveAligner() === 'pyramid+slimsamEmb'
        || referenceModeSetting() !== 'center'),
    });
    setProgress(stageProgress('decode', 1), 'decoding complete');
  } catch (err) {
    log(`ERROR: ${err.message}`);
    console.error(err);
    failProgress('decode failed');
    return;
  } finally {
    decoding = false;
  }
  // Memory-constrained devices (iOS): the inspector session retains a
  // full-frame reference plane and other GPU state that, combined with the
  // merge's working set, gets the tab killed mid-merge. Skip the inspector
  // entirely there and merge directly (strip-processed); reprocessing then
  // means dropping the burst again with new settings.
  if (isConstrainedDevice()) {
    log('Memory-constrained device: skipping the alignment inspector (too much retained GPU memory on iOS) — merging directly.');
    if (state) log('Load state: mesh warps need the inspector — they were not restored on this device.');
    await processBurst(null, { reuse: null, returnToInspector: false });
    return;
  }
  // With "Inspect alignment first" checked: align the burst and let the user review the
  // frames before merging. Unchecked (default): the alignment view still comes up — but
  // the merge starts automatically the moment alignment is done (runInspection's
  // autoMerge), so the user only ever sees the merged result (plus the inspector views
  // behind it). Either way the "Process burst" button stays enabled afterwards for
  // reprocessing with different settings.
  const stateRef = Number.isInteger(state?.reference?.index) ? state.reference.index : null;
  await runInspection(stateRef, carried, toInspector ? false : !inspectFirst.checked, state);
}

// ---- folder burst detection -----------------------------------------------
// A dropped folder is scanned before any inspection: coarse pyramid alignment
// scores nearby pairs and the detected runs are offered in the runs pane.
// Loading a run re-decodes just its files and hands them to the normal
// inspector flow (frames bridged across a bad one arrive excluded).
async function loadFolder(files, pickedFolderName = null) {
  decoding = true;
  logEl.textContent = '';
  persistedLogText = '';
  try { localStorage.removeItem(PERSISTED_LOG_KEY); } catch { /* ignore */ }
  loadedFrames = [];
  loadedRefAnalysis = null;
  loadedAlignPick = null;
  panelAutoCollapseDone = false;
  disposeInspector();
  updateActionButton();
  resetProgress(0);
  folderFiles = files;
  folderRuns = [];
  folderActiveRun = -1;
  backToRuns.hidden = true;
  // Show the runs pane immediately: bursts appear as the scan seals them
  // (onProgress 'run' below) instead of after the last frame is processed.
  detectionInProgress = true;
  detectionScanned = 0;
  if (runsProgress) runsProgress.textContent = '';
  renderRuns();
  showPane('runs');
  const folderName = pickedFolderName || files[0]?.webkitRelativePath?.split('/')[0] || 'dropped folder';
  log(`Folder: ${files.length} RAW files from ${folderName}. Scanning for bursts…`);
  planStageWidths(files.length, algorithmSetting().algorithm, {
    zoom: algorithmSetting().zoom,
    inspect: true,
  });
  try {
    const { adapter, device } = await initGPU();
    log(`Adapter: ${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''} — max buffer ${(device.limits.maxStorageBufferBindingSize / 1e6).toFixed(0)} MB`);
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    idleGpu = gpu; // the first inspection reuses this device
    const maxGapSeconds = Math.max(0.1, Number(burstGapInput?.value) || 1);
    const t0 = performance.now();
    // Detection frames come from each file's embedded preview when usable
    // (no RAW decode/demosaic); files without one fall back to a full decode
    // reduced to CFA-cell means. Both paths land on the same ≤1280px luma
    // frames, so pair compatibility is unaffected.
    let previewCount = 0, rawCount = 0;
    const detected = await detectBurstRuns(gpu, files.length, {
      decode: async (i) => {
        const f = files[i];
        const pv = await decodePreviewRgba(f).catch(() => null);
        if (pv) {
          previewCount++;
          return detectionFrameFromRgba(pv.rgba, pv.width, pv.height, {
            name: f.name, captureTimeMs: parseCaptureTime(pv.captureTime),
          });
        }
        rawCount++;
        return detectionFrameFromRaw(await decodeRaw(f, f.name));
      },
      maxGapSeconds,
      onProgress: (p) => {
        if (p.phase === 'decode') {
          detectionScanned = Math.max(detectionScanned, p.done);
          if (runsProgress) runsProgress.textContent = `Reading ${p.done}/${p.total} for burst detection…`;
        } else if (p.phase === 'align') {
          detectionScanned = Math.max(detectionScanned, p.frame);
          if (runsProgress) runsProgress.textContent =
            `Matching frames ${p.frame}/${p.total}${p.ms ? ` (pair ${p.pair[0] + 1}–${p.pair[1] + 1}, ${p.ms.toFixed(0)} ms)` : ''}…`;
        } else if (p.phase === 'run') {
          // A burst just sealed: append it canonically and show its card now.
          const run = { ...p.run, files: p.run.indices.map((i) => files[i]), startTimeMs: p.run.startTimeMs ?? null };
          const st = runAlignmentStats(run);
          run.meanAlign = st?.mean ?? null;
          run.maxAlign = st?.max ?? null;
          folderRuns.push(run);
          renderRuns();
        } else if (p.phase === 'error') {
          log(`Could not decode ${files[p.index]?.name ?? `file ${p.index + 1}`}: ${p.error}`);
        }
      },
    });
    folderRuns = detected.runs.map((run) => ({
      ...run,
      files: run.indices.map((i) => files[i]),
      startTimeMs: detected.times[run.start] ?? null,
    }));
    for (const run of folderRuns) {
      const st = runAlignmentStats(run);
      run.meanAlign = st?.mean ?? null;
      run.maxAlign = st?.max ?? null;
    }
    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    const viaPreview = previewCount ? ` (${previewCount}/${files.length} via embedded preview${rawCount ? `, ${rawCount} full decode${rawCount > 1 ? 's' : ''}` : ''})` : '';
    log(`Burst detection: ${folderRuns.length} candidate burst(s) in ${elapsed} s (${detected.pairCount} pair alignment${detected.pairCount === 1 ? '' : 's'}, gap limit ${maxGapSeconds} s)${viaPreview}.`);
    folderRuns.forEach((r, k) => {
      const span = r.timeSpanS != null ? `, ${r.timeSpanS.toFixed(1)} s` : '';
      const align = r.meanAlign != null ? `, align ${r.meanAlign.toFixed(2)} (max ${r.maxAlign.toFixed(2)})` : '';
      const bridged = r.excluded.length ? `, ${r.excluded.length} bridged` : '';
      log(`  burst ${k + 1}: ${files[r.start].name} … ${files[r.end].name} (${r.indices.length} frames${span}${align}${bridged})`);
    });
  } catch (err) {
    log(`ERROR: burst detection failed: ${err.message}`);
    console.error(err);
    failProgress('burst detection failed');
  } finally {
    detectionInProgress = false;
    decoding = false;
  }
  const visibleRuns = folderRuns.map((run, k) => ({ run, k }))
    .filter(({ run }) => run.indices.length >= burstMinFramesValue());
  if (visibleRuns.length === 1) {
    log('One burst found — loading it in the inspector.');
    await activateRun(visibleRuns[0].k);
    return;
  }
  renderRuns();
  showPane('runs');
}

/** Fill the runs pane for the current folderRuns. */
function renderRuns() {
  previewHoverThumb = false;
  previewHoverPop = false;
  closeRunPreview();
  const thumbToken = ++runThumbToken;
  runsList.textContent = '';
  backToRuns.hidden = folderRuns.length === 0;
  runsLoadAll.hidden = folderFiles.length === 0;
  // The Minimum burst frames slider filters what is shown; `k` stays the
  // canonical (chronological) burst index either way.
  const minFrames = burstMinFramesValue();
  const visible = folderRuns.map((run, k) => ({ run, k }))
    .filter(({ run }) => run.indices.length >= minFrames);
  // table header sort indicator follows the persisted sort state
  const sort = ensureRunsTableSort();
  if (runsTable) {
    runsTable.dataset.dir = sort.dir > 0 ? 'asc' : 'desc';
    runsTable.querySelectorAll('[data-runs-sort]').forEach((b) =>
      b.classList.toggle('active', b.dataset.runsSort === sort.key));
  }
  if (runsProgress) {
    runsProgress.hidden = !detectionInProgress;
    if (detectionInProgress && !runsProgress.textContent) {
      runsProgress.textContent = `Scanning ${folderFiles.length} photos for bursts…`;
    }
  }
  runsSummary.textContent = detectionInProgress
    ? (visible.length
      ? `${visible.length} candidate burst${visible.length === 1 ? '' : 's'} found so far among ${folderFiles.length} photos (scanned ${detectionScanned}/${folderFiles.length}). More may appear as the scan continues.`
      : `Scanning ${folderFiles.length} photos for bursts…`)
    : visible.length
      ? (visible.length === folderRuns.length
        ? `${visible.length} candidate burst${visible.length === 1 ? '' : 's'} among ${folderFiles.length} photos. Pick one to review in the inspector.`
        : `${visible.length} of ${folderRuns.length} candidate bursts with at least ${minFrames} frames among ${folderFiles.length} photos. Pick one to review in the inspector.`)
      : folderRuns.length
        ? `No candidate bursts with at least ${minFrames} frames among ${folderFiles.length} photos. Lower the Minimum burst frames slider, or load everything as one burst.`
        : `No burst-like runs found among ${folderFiles.length} photos. You can still load everything as one burst.`;
  // Display order follows the table header sort; `k` stays the canonical
  // (chronological) burst index used by titles, logs and activateRun.
  // Ties always fall back to chronological (start) order, either direction.
  const ordered = visible.sort((a, b) => {
    let cmp = 0;
    if (sort.key === 'frames') {
      cmp = a.run.indices.length - b.run.indices.length;
    } else if (sort.key === 'avgAlign' || sort.key === 'maxAlign') {
      const am = (sort.key === 'avgAlign' ? a.run.meanAlign : a.run.maxAlign) ?? Infinity;
      const bm = (sort.key === 'avgAlign' ? b.run.meanAlign : b.run.maxAlign) ?? Infinity;
      cmp = am === bm ? 0 : am - bm;
    } else if (sort.key === 'burst') {
      cmp = a.k - b.k;
    } else {
      const at = a.run.startTimeMs, bt = b.run.startTimeMs;
      if (at != null && bt != null) cmp = at - bt;
      else if ((at == null) !== (bt == null)) cmp = at == null ? 1 : -1;
    }
    if (cmp) return cmp * sort.dir;
    return a.run.start - b.run.start;
  });
  const numCell = (text, col) => {
    const d = document.createElement('div');
    d.className = 'run-cell';
    d.dataset.col = col;
    d.textContent = text;
    return d;
  };
  for (const { run, k } of ordered) {
    const row = document.createElement('div');
    row.className = 'run-row' + (k === folderActiveRun ? ' active' : '');
    row.setAttribute('role', 'row');
    const thumb = document.createElement('img');
    thumb.className = 'run-thumb';
    thumb.alt = '';
    thumb.title = 'Hover to preview this burst’s frames';
    thumb.tabIndex = 0;
    thumb.addEventListener('mouseenter', () => { previewHoverThumb = true; openRunPreview(run, k, thumb); });
    thumb.addEventListener('mouseleave', () => { previewHoverThumb = false; updateRunPreviewVisibility(); });
    thumb.addEventListener('focus', () => { previewHoverThumb = true; openRunPreview(run, k, thumb); });
    thumb.addEventListener('blur', () => { previewHoverThumb = false; updateRunPreviewVisibility(); });
    const burstCell = document.createElement('div');
    burstCell.className = 'run-burst';
    const title = document.createElement('div');
    title.className = 'run-title';
    title.append(`Burst ${k + 1}`);
    if (run.excluded.length) {
      const b = document.createElement('span');
      b.className = 'run-badge';
      b.textContent = `${run.excluded.length} bridged`;
      title.append(b);
    }
    const meta = document.createElement('div');
    meta.className = 'run-meta';
    const bits = [`${folderFiles[run.start].name} … ${folderFiles[run.end].name}`];
    if (run.timeSpanS != null) bits.push(`${run.timeSpanS.toFixed(1)} s`);
    meta.textContent = bits.join(' · ');
    burstCell.append(title, meta);
    if (run.excluded.length) {
      const skipped = document.createElement('div');
      skipped.className = 'run-skipped';
      skipped.textContent = `Bridged across (loaded unchecked): ${run.excluded.map((i) => folderFiles[i].name).join(', ')}`;
      burstCell.append(skipped);
    }
    const actionCell = document.createElement('div');
    actionCell.className = 'run-action';
    const btn = document.createElement('button');
    btn.className = 'primary run-load';
    btn.textContent = 'Load in inspector';
    btn.disabled = detectionInProgress; // sealed runs are final, but loading waits for the scan
    btn.addEventListener('click', () => activateRun(k));
    actionCell.append(btn);
    row.append(
      thumb, burstCell,
      numCell(String(run.indices.length), 'frames'),
      numCell(run.meanAlign != null ? run.meanAlign.toFixed(2) : '—', 'avgAlign'),
      numCell(run.maxAlign != null ? run.maxAlign.toFixed(2) : '—', 'maxAlign'),
      numCell(run.startTimeMs != null ? new Date(run.startTimeMs).toISOString().slice(11, 19) : '—', 'time'),
      actionCell,
    );
    runsList.append(row);
    fillRunThumbnail(thumb, run, thumbToken);
  }
}

/** Position within run.indices of the representative frame (middle included). */
function representativeFramePos(run) {
  const excluded = new Set(run.excluded);
  const includedPos = run.indices.map((idx, pos) => (excluded.has(idx) ? -1 : pos)).filter((p) => p >= 0);
  return includedPos.length ? includedPos[Math.floor(includedPos.length / 2)] : 0;
}

/**
 * Fill one card's thumbnail from a representative frame (the middle included
 * one), via loadLargeFrameImage: the file's embedded preview decoded and
 * downscaled to ≤640 px when usable (no demosaic), else a developed
 * half-size frame. Cached per File (shared with the hover preview), so the
 * progressive re-renders during a scan reuse it instead of re-decoding.
 * Async fills from a superseded render are dropped via the token.
 */
async function fillRunThumbnail(img, run, token) {
  const file = folderFiles[run.indices[representativeFramePos(run)]];
  if (!file) return;
  const url = await loadLargeFrameImage(file);
  if (url && token === runThumbToken && img.isConnected) {
    img.src = url;
    img.classList.add('loaded');
  }
}

/**
 * Higher-resolution image URL for one file, for the hover preview: the
 * embedded preview decoded and downscaled to ≤640 px (decodePreviewRgba —
 * no demosaic), falling back to a developed half-size frame. Cached per
 * File for the session (WeakMap — entries die with the folder's Files).
 */
function loadLargeFrameImage(file) {
  if (!file) return Promise.resolve(null);
  let pending = largeFrameCache.get(file);
  if (pending) return pending;
  pending = (async () => {
    try {
      let src = null;
      const pv = await decodePreviewRgba(file).catch(() => null);
      if (pv) {
        src = { rgba: pv.rgba, width: pv.width, height: pv.height };
      } else {
        const frame = await decodeRaw(file, file.name);
        const dev = await developBayer(frame, { demosaic: 'half-size' });
        src = { rgba: dev.rgba, width: dev.width, height: dev.height };
      }
      const tw = Math.max(2, Math.min(640, src.width));
      const th = Math.max(1, Math.round((tw * src.height) / src.width));
      const small = downsampleRGBA(src.rgba, src.width, src.height, tw, th);
      const c = document.createElement('canvas');
      c.width = small.width; c.height = small.height;
      c.getContext('2d').putImageData(new ImageData(small.rgba, small.width, small.height), 0, 0);
      return c.toDataURL('image/jpeg', 0.85);
    } catch {
      return null;
    }
  })();
  largeFrameCache.set(file, pending);
  return pending;
}

// ---- recently opened (intro page) ----
// Metadata (titles, filenames, counts) in localStorage; thumbnails (small
// JPEG blobs) and folder directory handles in IndexedDB (the state-load
// kv store). Bursts reopen by matching filenames in a remembered folder
// or a fresh pick; folders reopen via their remembered handle or a fresh
// directory pick. Capped at 8 entries, most-recent first.
const RECENTS_KEY = 'bpw.recents.v1';
const RECENTS_MAX = 8;
let recentThumbUrls = [];
function loadRecents() {
  try {
    const v = JSON.parse(localStorage.getItem(RECENTS_KEY) ?? '[]');
    return Array.isArray(v) ? v.filter((e) => e && typeof e.id === 'string') : [];
  } catch { return []; }
}
function saveRecents(list) {
  try { localStorage.setItem(RECENTS_KEY, JSON.stringify(list.slice(0, RECENTS_MAX))); } catch { /* quota/unavailable */ }
}
function recentBurstTitle(names) {
  if (!names?.length) return 'Burst';
  return names.length === 1 ? names[0] : `${names[0]} - ${names[names.length - 1]}`;
}
function upsertRecent(entry) {
  const list = loadRecents().filter((e) => e.id !== entry.id && e.key !== entry.key);
  list.unshift(entry);
  const evicted = list.slice(RECENTS_MAX);
  saveRecents(list);
  for (const e of evicted) {
    void idbSet(`thumb:${e.id}`, null).catch(() => {});
    void idbSet(`folderHandle:${e.id}`, null).catch(() => {});
  }
  void renderRecents();
}
async function storeRecentThumb(id, file) {
  try {
    const url = await loadLargeFrameImage(file);
    if (!url) return;
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
    if (!img.naturalWidth) return;
    const tw = 192, th = Math.max(1, Math.round((tw * img.naturalHeight) / img.naturalWidth));
    const cv = document.createElement('canvas');
    cv.width = tw; cv.height = th;
    cv.getContext('2d').drawImage(img, 0, 0, tw, th);
    const blob = await new Promise((res) => cv.toBlob(res, 'image/jpeg', 0.7));
    if (blob) await idbSet(`thumb:${id}`, blob);
    void renderRecents();
  } catch { /* thumbnail is best-effort */ }
}
function recordRecentBurst(fileList, { folderName = null } = {}) {
  const names = [...fileList].map((f) => f.name).filter(Boolean);
  if (!names.length) return;
  const key = `burst|${folderName ?? ''}|${names[0]}|${names[names.length - 1]}|${names.length}`;
  const existing = loadRecents().find((e) => e.key === key);
  const id = existing?.id ?? `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  const stateKey = burstStateKey(names);
  upsertRecent({
    id, key, kind: 'burst', title: recentBurstTitle(names), names, folderName,
    count: names.length, ts: Date.now(), stateKey,
  });
  pendingHashTarget = null; // a fresh load supersedes any deferred URL restore
  pushHashFragment(`burst=${encodeURIComponent(stateKey)}`);
  void storeRecentThumb(id, fileList[Math.floor(fileList.length / 2)]);
  return { id, stateKey };
}
function recordRecentFolder(fileList, folderName, handle = null) {
  const name = folderName || fileList?.[0]?.webkitRelativePath?.split('/')?.[0] || fileList?.[0]?.name || 'Folder';
  const key = `folder|${name}`;
  const existing = loadRecents().find((e) => e.key === key);
  const id = existing?.id ?? `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  upsertRecent({
    id, key, kind: 'folder', title: name, names: null, folderName: name,
    count: fileList?.length ?? 0, ts: Date.now(),
  });
  currentFolderRecentId = id;
  pendingHashTarget = null; // a fresh load supersedes any deferred URL restore
  pushHashFragment(`dir=${encodeURIComponent(id)}`);
  if (handle) void idbSet(`folderHandle:${id}`, handle).catch(() => {});
  if (fileList?.length) void storeRecentThumb(id, fileList[Math.floor(fileList.length / 2)]);
}
async function walkDirHandle(dir, path = dir.name) {
  const files = [];
  for await (const entry of dir.values()) {
    if (entry.kind === 'file') {
      const f = await entry.getFile();
      try { Object.defineProperty(f, 'webkitRelativePath', { value: `${path}/${f.name}` }); } catch { /* label only */ }
      files.push(f);
    } else if (entry.kind === 'directory') {
      files.push(...await walkDirHandle(entry, `${path}/${entry.name}`));
    }
  }
  return files;
}
let recentFramesResolve = null;
let reopenInFlight = false;
/** Reopen a recents entry; resolves true when a burst/folder was loaded.
 *  allowPickers=false restricts to already-granted directory handles (the
 *  silent path used when restoring from the URL fragment at page load,
 *  where permission prompts and pickers have no user activation). */
async function reopenRecent(entry, { allowPickers = true } = {}) {
  if (decoding || processing || !entry || reopenInFlight) return false;
  reopenInFlight = true;
  try { return await reopenRecentInner(entry, { allowPickers }); }
  finally { reopenInFlight = false; }
}
async function reopenRecentInner(entry, { allowPickers = true } = {}) {
  try {
    if (entry.kind === 'folder') {
      let handle = null;
      try { handle = await idbGet(`folderHandle:${entry.id}`); } catch { handle = null; }
      if (handle && (allowPickers ? await ensureFramesDirPermission(handle) : await handleGranted(handle))) {
        const files = (await walkDirHandle(handle)).filter((f) => RAW_EXTENSIONS.has(f.name.split('.').pop().toLowerCase()));
        if (files.length) { await loadFiles(files, { folder: true, folderName: entry.folderName ?? handle.name, folderHandle: handle }); return true; }
      }
      if (!allowPickers) return false;
      if (window.showDirectoryPicker) {
        const dir = await window.showDirectoryPicker({ id: 'bpw-recent-folder' }).catch((e) => {
          if (e?.name !== 'AbortError') log(`Could not open the folder: ${e?.message || e}`);
          return null;
        });
        if (!dir) return false;
        const files = (await walkDirHandle(dir)).filter((f) => RAW_EXTENSIONS.has(f.name.split('.').pop().toLowerCase()));
        if (files.length) { await loadFiles(files, { folder: true, folderName: dir.name, folderHandle: dir }); return true; }
        log('That folder contains no RAW files.');
        return false;
      }
      folderInput?.click();
      return false;
    }
    const names = entry.names ?? [];
    if (!names.length) return false;
    // Most-recent autosaved state for this burst (inspector autosaves to
    // IndexedDB on edits): restores merge settings, checked frames,
    // reference and mesh warps via the normal state-apply hook. Files are
    // ordered by the saved inputs so reference/per-frame indices line up.
    const savedState = entry.stateKey
      ? await idbGet(entry.stateKey).catch(() => null)
      : null;
    const orderNames = savedState?.inputs?.length
      ? [...savedState.inputs].sort((a, b) => a.index - b.index).map((i) => i.name)
      : names;
    const loadReopened = async (files) => {
      if (savedState) {
        applyStateMergeSettings(savedState.merge?.settings);
        log('Recently opened: restoring the most recent saved state for this burst.');
      }
      await loadFiles(files, { toInspector: true, state: savedState ?? undefined });
    };
    // Remembered folders first (state-load frames dir + folder recents).
    const dirCandidates = [];
    const fd = await loadFramesDirHandle();
    if (fd) dirCandidates.push(fd);
    for (const e of loadRecents()) {
      if (e.kind !== 'folder') continue;
      try { const h = await idbGet(`folderHandle:${e.id}`); if (h) dirCandidates.push(h); } catch { /* skip */ }
    }
    for (const dir of dirCandidates) {
      if (!(allowPickers ? await ensureFramesDirPermission(dir) : await handleGranted(dir))) continue;
      const files = await scanDirForFiles(dir, orderNames);
      if (files) { await loadReopened(files); return true; }
    }
    if (!allowPickers) return false;
    // Directory picker (Chromium): scan, and remember for next time.
    if (window.showDirectoryPicker) {
      const dir = await window.showDirectoryPicker({ id: 'bpw-recent-burst', startIn: fd ?? undefined })
        .catch((e) => {
          if (e?.name !== 'AbortError') log(`Could not open the folder: ${e?.message || e}`);
          return null;
        });
      if (!dir) return false;
      framesDirHandle = dir;
      try { await idbSet('framesDir', dir); } catch { /* memory-only */ }
      const files = await scanDirForFiles(dir, orderNames);
      if (files) { await loadReopened(files); return true; }
      log('That folder is missing some of the burst’s files — pick the files directly.');
    }
    // File picker (FS Access where available, else the hidden input).
    const picked = await pickFilesFS({ multiple: true, startIn: fd ?? undefined });
    if (picked?.cancelled) return false;
    if (picked) { await loadFilesIfNamesMatch(picked.files, orderNames, loadReopened); return true; }
    recentFramesResolve = (files) => { void loadFilesIfNamesMatch(files, orderNames, loadReopened); };
    document.getElementById('recentFramesInput')?.click();
    return false;
  } catch (err) {
    console.warn('reopening recent failed', err);
  }
}
async function loadFilesIfNamesMatch(files, names, loadReopened = null) {
  const byName = new Map(files.map((f) => [f.name, f]));
  const missing = names.filter((n) => !byName.has(n));
  if (missing.length) {
    const msg = `Recently opened: missing file(s): ${missing.join(', ')} — pick all ${names.length} files.`;
    log(msg);
    setIntroStatus(msg);
    return false;
  }
  const ordered = names.map((n) => byName.get(n));
  if (loadReopened) await loadReopened(ordered);
  else await loadFiles(ordered, { toInspector: true });
  return true;
}
// ---- URL fragment history ---------------------------------------------------
// The currently loaded folder (#dir=<folder recents id>) and burst
// (#burst=<burstStateKey>) are encoded in the fragment via pushState, so
// Back from a burst returns to its folder's burst list, and reloading with
// a burst open reopens it. Boot/Back restores are best-effort: silently
// when a remembered folder handle is already granted, otherwise deferred
// to the first click (permission prompts/pickers need user activation) —
// see reopenRecent's allowPickers.
let suppressHistoryPush = false;
let pendingHashTarget = null;
let pendingHashRetryBound = false;
function parseHashFragment() {
  const raw = location.hash.replace(/^#/, '');
  if (!raw) return null;
  const params = new URLSearchParams(raw);
  const burst = params.get('burst');
  const dir = params.get('dir');
  return (burst || dir) ? { burst, dir } : null;
}
function pushHashFragment(frag) {
  if (suppressHistoryPush) return;
  const target = frag ? `#${frag}` : '';
  if (location.hash === target) return;
  try { history.pushState(null, '', frag ? target : `${location.pathname}${location.search}`); } catch { /* sandboxed context */ }
}
function loadedBurstKey() {
  if (!loadedFrames?.length) return null;
  return burstStateKey(loadedFrames.map((f) => f.name).filter(Boolean));
}
/** Normalize a burst state key for comparison: pre-'-' keys (from stored
 *  colon-format URLs, recents entries and autosaves) used ':' separators.
 *  The hash/count are base36/digits, so ':' can only be a separator. */
function burstKeyNorm(k) {
  return typeof k === 'string' ? k.replaceAll(':', '-') : k;
}
async function restoreHashDir(id, allowPickers) {
  if (id && currentFolderRecentId === id && folderFiles.length) {
    folderActiveRun = -1;
    renderRuns();
    showPane('runs');
    return true;
  }
  const entry = loadRecents().find((e) => e.kind === 'folder' && e.id === id);
  if (!entry) return false;
  return reopenRecent(entry, { allowPickers });
}
async function restoreHashBurst(key, allowPickers) {
  const norm = burstKeyNorm(key);
  if (key && inspector && burstKeyNorm(loadedBurstKey()) === norm) { showPane('inspector'); return true; }
  const k = folderRuns.findIndex((run) => burstKeyNorm(burstStateKey(run.files.map((f) => f.name))) === norm);
  if (k >= 0) { await activateRun(k, { forceInspector: true }); return true; }
  const entry = loadRecents().find((e) => e.kind === 'burst' && burstKeyNorm(e.stateKey) === norm);
  if (!entry) return false;
  return reopenRecent(entry, { allowPickers });
}
function deferHashRestore(target, msg) {
  pendingHashTarget = target;
  if (msg) { setIntroStatus(msg); log(msg); }
  if (pendingHashRetryBound) return;
  pendingHashRetryBound = true;
  window.addEventListener('pointerdown', () => {
    pendingHashRetryBound = false;
    const t = pendingHashTarget;
    pendingHashTarget = null;
    if (t) void navigateFromHash({ target: t, interactive: true, deferOnFail: false });
  }, { once: true });
}
async function navigateFromHash({ initial = false, interactive = null, target = null, deferOnFail = true } = {}) {
  const t = target ?? parseHashFragment();
  if (!t) { showPane('intro'); return; }
  const allowPickers = interactive ?? !initial;
  suppressHistoryPush = true;
  try {
    let ok = false;
    if (t.dir) ok = await restoreHashDir(t.dir, allowPickers);
    else if (t.burst) ok = await restoreHashBurst(t.burst, allowPickers);
    if (!ok) {
      showPane('intro');
      if (deferOnFail) {
        deferHashRestore(t, t.dir
          ? 'This page was opened with a folder in its URL — click anywhere to pick that folder again.'
          : 'This page was opened with a burst in its URL — click anywhere to pick its files again (or use Recently opened).');
      } else {
        log('Could not reopen from the URL fragment — use Recently opened, or drop/pick the files again.');
      }
    }
  } finally { suppressHistoryPush = false; }
}
window.addEventListener('popstate', () => { void navigateFromHash(); });

async function renderRecents() {
  const section = document.getElementById('recents');
  const listEl = document.getElementById('recentsList');
  const clearBtn = document.getElementById('recentsClear');
  if (!section || !listEl) return;
  for (const u of recentThumbUrls) URL.revokeObjectURL(u);
  recentThumbUrls = [];
  const entries = loadRecents();
  section.hidden = !entries.length;
  if (clearBtn) clearBtn.hidden = !entries.length;
  listEl.textContent = '';
  for (const entry of entries) {
    const btn = document.createElement('button');
    btn.className = 'recent-row';
    btn.dataset.recentId = entry.id;
    const img = document.createElement('img');
    img.className = 'recent-thumb';
    img.alt = '';
    const texts = document.createElement('div');
    texts.style.minWidth = '0';
    const title = document.createElement('div');
    title.className = 'recent-title';
    title.textContent = entry.title;
    const meta = document.createElement('div');
    meta.className = 'recent-meta';
    meta.textContent = entry.kind === 'folder'
      ? `${entry.count} files · folder${entry.folderName ? ` · ${entry.folderName}` : ''}`
      : `${entry.count} frames${entry.folderName ? ` · ${entry.folderName}` : ''}`;
    texts.append(title, meta);
    btn.append(img, texts);
    btn.addEventListener('click', () => { void reopenRecent(entry); });
    listEl.append(btn);
    void (async () => {
      try {
        const blob = await idbGet(`thumb:${entry.id}`);
        if (blob && img.isConnected) {
          const url = URL.createObjectURL(blob);
          recentThumbUrls.push(url);
          img.src = url;
        }
      } catch { /* placeholder stays */ }
    })();
  }
}
document.getElementById('recentsClear')?.addEventListener('click', () => {
  for (const e of loadRecents()) {
    void idbSet(`thumb:${e.id}`, null).catch(() => {});
    void idbSet(`folderHandle:${e.id}`, null).catch(() => {});
    if (e.stateKey) {
      void idbSet(e.stateKey, null).catch(() => {});
      void idbSet(burstKeyNorm(e.stateKey).replaceAll('-', ':'), null).catch(() => {}); // pre-'-' autosave key
    }
  }
  saveRecents([]);
  void renderRecents();
});
document.getElementById('recentFramesInput')?.addEventListener('change', (e) => {
  const files = [...(e.target.files ?? [])];
  e.target.value = '';
  const resolve = recentFramesResolve;
  recentFramesResolve = null;
  resolve?.(files);
});

function positionRunPreview(anchor) {
  if (!runPreviewPop || !anchor) return;
  const rect = anchor.getBoundingClientRect();
  runPreviewPop.hidden = false;
  const pw = runPreviewPop.offsetWidth || 356;
  const ph = runPreviewPop.offsetHeight || 320;
  let left = rect.right + 12;
  if (left + pw > window.innerWidth - 8) left = rect.left - pw - 12;
  left = Math.min(Math.max(8, left), Math.max(8, window.innerWidth - pw - 8));
  const top = Math.min(Math.max(8, rect.top), Math.max(8, window.innerHeight - ph - 8));
  runPreviewPop.style.left = `${left}px`;
  runPreviewPop.style.top = `${top}px`;
}

/** Show the frame at `pos` (index into run.indices) in the hover preview. */
async function showRunPreviewFrame(pos) {
  const st = runPreviewState;
  if (!st) return;
  const run = st.run;
  const fileIdx = run.indices[pos];
  const file = folderFiles[fileIdx];
  runPreviewCaption.textContent =
    `Burst ${st.k + 1} · ${pos + 1}/${run.indices.length} · ${file?.name ?? ''}${run.excluded.includes(fileIdx) ? ' · bridged' : ''}`;
  runPreviewCaption.title = runPreviewCaption.textContent;
  const url = await loadLargeFrameImage(file);
  if (runPreviewState !== st || st.pos !== pos) return; // superseded/closed
  if (url) {
    runPreviewImg.src = url;
    runPreviewImg.classList.add('loaded');
  }
  // prefetch the next frame so the loop doesn't flicker on slow decodes
  const nextFile = folderFiles[run.indices[(pos + 1) % run.indices.length]];
  if (nextFile && nextFile !== file) void loadLargeFrameImage(nextFile);
}

/**
 * Keep the cycle timer in step with the pointer: it runs only while the
 * pointer (or focus) is on the small thumbnail, so moving onto the larger
 * preview freezes the current frame for inspection; returning to the
 * thumbnail resumes cycling from that frame.
 */
function syncRunPreviewAnimation() {
  const st = runPreviewState;
  if (!st) return;
  const animating = previewHoverThumb && !previewHoverPop && st.run.indices.length > 1;
  if (animating && !st.timer) {
    st.timer = setInterval(() => advanceRunPreview(st, 1), RUN_PREVIEW_CYCLE_MS);
  } else if (!animating && st.timer) {
    clearInterval(st.timer);
    st.timer = null;
  }
}

/** Advance the hover preview by delta frames (wrapping); manual steps reset the cycle when animating. */
function advanceRunPreview(st, delta, manual = false) {
  if (runPreviewState !== st) return;
  st.pos = (st.pos + delta + st.run.indices.length) % st.run.indices.length;
  void showRunPreviewFrame(st.pos);
  if (manual) {
    // Restart the cycle from this frame — unless the pointer is on the
    // popup (where manual stepping happens), which stays frozen.
    if (st.timer) { clearInterval(st.timer); st.timer = null; }
    syncRunPreviewAnimation();
  }
}

/** Open the hover preview for one burst, anchored at its card thumbnail, and start cycling its frames. */
function openRunPreview(run, k, anchor) {
  if (!runPreviewPop) return;
  // Re-entering the thumbnail while this burst's preview is still open
  // (e.g. coming back from the popup) resumes cycling from the frozen
  // frame instead of jumping back to the representative frame.
  if (runPreviewState && runPreviewState.run === run && runPreviewState.k === k) {
    if (runPreviewCloseTimer) { clearTimeout(runPreviewCloseTimer); runPreviewCloseTimer = null; }
    positionRunPreview(anchor);
    syncRunPreviewAnimation();
    return;
  }
  closeRunPreview();
  runPreviewImg.classList.remove('loaded');
  const st = { run, k, pos: representativeFramePos(run), timer: null };
  runPreviewState = st;
  positionRunPreview(anchor);
  void showRunPreviewFrame(st.pos);
  syncRunPreviewAnimation();
}

function closeRunPreview() {
  if (runPreviewCloseTimer) { clearTimeout(runPreviewCloseTimer); runPreviewCloseTimer = null; }
  if (runPreviewState?.timer) clearInterval(runPreviewState.timer);
  runPreviewState = null;
  if (runPreviewPop) runPreviewPop.hidden = true;
}

// Leaving the thumbnail closes the preview only after a grace period, so
// the pointer can cross the gap to the popup (positioned beside the
// thumbnail) without it vanishing first; entering either cancels it.
// Animation, by contrast, pauses as soon as the thumbnail is left (see
// syncRunPreviewAnimation), so the frame freezes while inspecting the popup.
function updateRunPreviewVisibility() {
  syncRunPreviewAnimation();
  if (previewHoverThumb || previewHoverPop) {
    if (runPreviewCloseTimer) { clearTimeout(runPreviewCloseTimer); runPreviewCloseTimer = null; }
    return;
  }
  if (!runPreviewCloseTimer) {
    runPreviewCloseTimer = setTimeout(() => {
      runPreviewCloseTimer = null;
      if (!previewHoverThumb && !previewHoverPop) closeRunPreview();
    }, 300);
  }
}

runPreviewPop?.addEventListener('mouseenter', () => { previewHoverPop = true; updateRunPreviewVisibility(); });
runPreviewPop?.addEventListener('mouseleave', () => { previewHoverPop = false; updateRunPreviewVisibility(); });
runPreviewPop?.addEventListener('focusin', () => { previewHoverPop = true; updateRunPreviewVisibility(); });
runPreviewPop?.addEventListener('focusout', () => { previewHoverPop = false; updateRunPreviewVisibility(); });
runPreviewPrev?.addEventListener('click', () => { if (runPreviewState) advanceRunPreview(runPreviewState, -1, true); });
runPreviewNext?.addEventListener('click', () => { if (runPreviewState) advanceRunPreview(runPreviewState, 1, true); });
stage.addEventListener('scroll', () => { previewHoverThumb = false; previewHoverPop = false; closeRunPreview(); }, { passive: true });
window.addEventListener('resize', () => closeRunPreview());

/** Load one detected run (re-decoding only its files). Like any burst load
 *  it honors "Inspect alignment first" — unchecked merges automatically
 *  after alignment — unless forceInspector (URL-fragment restore) asks for
 *  the manual inspection stop. */
async function activateRun(k, { forceInspector = false } = {}) {
  const run = folderRuns[k];
  if (!run || decoding || processing) return;
  folderActiveRun = k;
  log(`Loading burst ${k + 1} (${run.indices.length} frames) into the inspector…`);
  // Bridged frames arrive unchecked: the inspector keeps them visible (and
  // re-includable) but out of the merge.
  const carried = run.excluded.length ? { excluded: new Set(run.excluded) } : null;
  await loadFiles(run.files, { carried, keepFolder: true, toInspector: forceInspector });
  renderRuns();
}

runsLoadAll.addEventListener('click', () => loadFiles(folderFiles));
runsChooseFolder.addEventListener('click', () => { void pickFolder(); });
// Bursts-table header sorting: click a column to sort by it (frames starts
// descending — most frames first, as the old select did); clicking the
// active column again reverses direction. Persisted across sessions.
runsTable?.querySelector('.runs-head')?.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-runs-sort]');
  if (!btn) return;
  const sort = ensureRunsTableSort();
  const key = btn.dataset.runsSort;
  if (sort.key === key) sort.dir = -sort.dir;
  else { sort.key = key; sort.dir = RUNS_SORT_DEFAULT_DIR[key] ?? 1; }
  try { localStorage.setItem('bpw.runsTableSort', JSON.stringify(sort)); } catch { /* ignore */ }
  renderRuns();
});
// The runs list re-filters on commit (change); the typed value is clamped
// back into the 2–10 range on commit and persisted either way.
burstMinFramesInput?.addEventListener('change', () => {
  if (burstMinFramesInput) burstMinFramesInput.value = String(burstMinFramesValue());
  saveSettings();
  if (folderRuns.length || detectionInProgress) renderRuns();
});
backToRuns.addEventListener('click', () => {
  renderRuns();
  showPane('runs');
  if (currentFolderRecentId) pushHashFragment(`dir=${encodeURIComponent(currentFolderRecentId)}`);
});

// Snapshot of an inspection view's user decisions, for carrying them across a
// re-inspection triggered by "Make reference".
function carriedInspectionState() {
  if (!inspector) return null;
  const s = inspector.state;
  return {
    excluded: new Set(s.excluded),
    roi: s.roi, // in mask mode this is the mask bbox (see InspectorUI.applySubjectMask)
    subjectSource: s.subjectSource,
    roiTouched: s.roiTouched,
    mode: s.mode === 'merged' ? 'alignment' : s.mode, // the merged result is stale after re-alignment
    alignShared: s.alignShared,
    alignManualScale: s.alignManualScale,
    diffShared: s.diffShared,
    diffGain: s.diffGain,
    matchExposure: s.matchExposure,
    zoom: s.zoom, // keep the user's zoom (and viewport center) across re-inspection
    viewCenter: inspector.viewCenterFractions ? inspector.viewCenterFractions() : null,
    // viewed frame: preserved across same-reference re-inspections (aligner
    // toggles); restoreState ignores it when the reference changed
    selectedIdx: s.selectedIdx,
    selection: new Set(s.selection),
    lastClicked: s.lastClicked,
    refIdx: inspector.session.refIdx,
  };
}

// Designate frame idx as the new reference: dispose the current inspection view
// (freeing its GPU planes), re-align the whole burst against the new reference and
// rebuild the view with the user's decisions carried over.
async function redesignateReference(idx, reason = 'reference change') {
  if (decoding || processing || inspecting) {
    log('Still working — the reference can only be changed while the burst is idle.');
    return;
  }
  log(`Re-aligning (${reason}) with frame ${String(idx).padStart(2, '0')} (${loadedFrames[idx].name}) as the reference…`);
  const carried = carriedInspectionState();
  disposeInspector();
  await runInspection(idx, carried);
}

// Captures the live inspection session's alignment grids for a merge (null while no
// inspection view exists). Set by runInspection, cleared by disposeInspector.
let inspectionReuse = null;

// Merge settings of the most recent successful merge (frame selection + algorithm +
// zoom + noise reduction + tile/search/kernel/DCT/depth/SR-regularization options) —
// the Merged-view region update must reproduce THAT merge, not whatever the selects
// show when a refinement lands, and mergedSettingsMismatch compares them vs now.
let lastMergeContext = null;
// Sensor-px rect awaiting a background region update of the Merged view (union of the
// refinements that happened since the last update/merge).
let remergePending = null;

// ---- alignment inspection (pre-merge review) ----
// refIdxOverride: designate a specific frame as the reference ("Make reference" action).
// Otherwise the reference is auto-selected by the "Reference frame" mode:
// "Sharpest frame" picks the sharpest (loadedRefAnalysis,
// src/reference_frame.js — subject-area scores when a focused subject is
// known); "Best alignment" runs the bbox-align trial inside performInspection
// (every frame is a candidate, the lowest total subject-bbox alignment
// residual wins); "Center frame" keeps the Burst Photo center default.
// carried: user decisions from a
// previous inspection view (exclusions, subject area, controls) to restore
// in the rebuilt view. autoMerge: start merging all frames as soon as alignment
// finishes ("Inspect alignment first" unchecked) — the view still comes up; the
// merged result is added to it.
// The wrapper owns the `inspecting` flag: while an inspection runs and no
// live inspector exists yet, the action button must stay disabled — a click
// in that window used to launch a bare merge (returnToInspector =
// !!inspector = false) concurrently with the inspection, which then hijacked
// the pane to the minimal merged view when it finished, long after the
// inspector had appeared. (Once the inspector is created the auto-merge and
// manual merges may launch; the guards key on `inspecting && !inspector`.)
async function runInspection(refIdxOverride = null, carried = null, autoMerge = false, state = null) {
  if (decoding || processing || inspecting || loadedFrames.length < 2) return;
  inspecting = true;
  updateActionButton();
  try {
    await runInspectionInner(refIdxOverride, carried, autoMerge, state);
  } finally {
    inspecting = false;
    updateActionButton();
  }
}

async function runInspectionInner(refIdxOverride = null, carried = null, autoMerge = false, state = null) {
  const prepT0 = performance.now();
  // Restart the bar at the inspection-prep slice (a no-op jump for the
  // initial inspection right after decode; a real restart on
  // re-inspection, where the previous run may have completed the bar).
  resetProgress(stageProgress('inspectPrep', 0));
  setProgress(stageProgress('inspectPrep', 0), 'aligning…');
  const centerIdx = Math.floor(loadedFrames.length / 2);
  const explicitRef = Number.isInteger(refIdxOverride) ? refIdxOverride : null;
  const refMode = referenceModeSetting();
  const autoSharp = explicitRef == null && refMode === 'sharp';
  const wantAlignTrial = explicitRef == null && refMode === 'align';
  const sharpPick = loadedRefAnalysis ? sharpestIdx(loadedRefAnalysis.scores, loadedRefAnalysis.centerIdx) : centerIdx;
  // AF-area detection: WASM exiftool on a frame's maker notes (lazy-loaded —
  // the ~25 MB interpreter downloads on the first inspection only). On the
  // auto path it is awaited BEFORE the pick, on the center frame (the AF
  // point is a burst-level choice): focus is depth-dependent, so the frame
  // sharpest on the subject (in the AF area) can differ from the globally
  // sharpest — when a subject ranking is scoreable it replaces the global
  // pick outright. The result also becomes the default subject area unless
  // the user has already drawn one.
  // Skipped on re-inspection with a carried-over subject area.
  const afCache = new Map();
  const afFor = (idx) => {
    if (!afCache.has(idx)) {
      const f = loadedFrames[idx].file;
      // maker-note fractions are sensor-order; the decoded frame is rotated to
      // display orientation, so hand over the orientation it was rotated by.
      // Test seam (e2e): window.__detectAfAreaRoi overrides detection (the
      // synthetic fixtures carry no maker notes).
      const detect = window.__detectAfAreaRoi ?? detectAfAreaRoi;
      afCache.set(idx, detect(f.name, f, loadedFrames[idx].sensorOrientation ?? 1)
        .then((roi) => ({ roi, error: null }))
        .catch((err) => ({ roi: null, error: err?.message || String(err) })));
    }
    return afCache.get(idx);
  };
  let roiForPick = carried?.roi ?? null;
  let roiUsed = false;
  let roiPick = null;
  // Subject segmentation is independent of the reference mode: with the
  // SlimSAM checkbox on, the AF area is awaited for the segment prompt even
  // when neither sharpness pick nor align trial needs it (the mask then
  // still becomes the inspector's default subject, so diff/align scores run
  // inside it). Both the sharpness pick and the align trial need the
  // subject: sharpness ranks inside it, the trial crops to its bbox.
  const wantSegment = document.getElementById('segmentSubject')?.checked ?? false;
  if (explicitRef == null && !roiForPick && (autoSharp || wantAlignTrial || wantSegment)) {
    setProgress(stageProgress('inspectPrep', 0.05), 'detecting AF area…');
    const { roi: afRoi } = await afFor(centerIdx);
    // Fixed 12% box centered on the AF point for the subject ranking only
    // (the inspector's subject box stays the maker-note box); the recorded AF box
    // size is a camera setting, not subject information
    if (afRoi && afRoi.x1 > afRoi.x0 && afRoi.y1 > afRoi.y0) roiForPick = fixedAfBox(afRoi);
  }
  // Subject segmentation (SlimSAM, src/segment.js): segment the object at the
  // AF point on the center frame (developed half-size, downscaled to 1024px).
  // In "Sharpest frame" mode, sharpness ranks over patches inside the MASK
  // instead of a rect; in "Best alignment" mode the trial crops to the mask
  // bbox. Either way the mask becomes the inspector's default subject (scores
  // inside it). Runs whenever the checkbox is on and an AF area is available
  // — independent of the reference mode. Any failure (model download,
  // runtime, degenerate mask) falls back to the AF box (logged, not just
  // console.warn).
  let subjectMask = null;
  if (explicitRef == null && roiForPick && wantSegment) {
    try {
      setProgress(stageProgress('inspectPrep', 0.15), 'segmenting subject…');
      const dev = await developBayer(loadedFrames[centerIdx], { demosaic: 'half-size' });
      const segW = 1024;
      const segH = Math.max(1, Math.round(segW * dev.height / dev.width));
      const small = downsampleRGBA(dev.rgba, dev.width, dev.height, segW, segH);
      const promptCx = (roiForPick.x0 + roiForPick.x1) / 2;
      const promptCy = (roiForPick.y0 + roiForPick.y1) / 2;
      subjectMask = await segmentSubject(
        { rgba: small.rgba, width: segW, height: segH },
        { cx: promptCx, cy: promptCy, box: roiForPick },
        {
          onProgress: (e) => {
            if (e?.status === 'progress' && e.progress != null) setProgress(stageProgress('inspectPrep', 0.15 + 0.1 * clamp01(e.progress / 100)), `downloading SlimSAM model… ${Math.round(e.progress)}%`);
          },
        });
      if (subjectMask) {
        const pct = (v) => Math.round(v * 100);
        const b = subjectMask.bbox;
        log(`Subject mask (SlimSAM ${subjectMask.device}${subjectMask.score != null ? `, score ${subjectMask.score.toFixed(2)}` : ''}): coverage ${(subjectMask.coverage * 100).toFixed(1)}%, bbox x ${pct(b.x0)}–${pct(b.x1)}%, y ${pct(b.y0)}–${pct(b.y1)}%.`);
      } else {
        log('Subject segmentation produced no mask — using the AF box as the subject area.');
      }
    } catch (err) {
      console.warn('subject segmentation failed — AF-box ranking only', err);
      log('Subject segmentation failed — using the AF box as the subject area.');
      subjectMask = null;
    }
  }
  if (explicitRef == null && autoSharp && roiForPick) {
    try {
      const maskAnalysis = subjectMask
        ? analyzeReferenceSharpness(loadedFrames, { mask: subjectMask })
        : null;
      const analysis = maskAnalysis?.maskUsed
        ? maskAnalysis
        : analyzeReferenceSharpness(loadedFrames, { roi: roiForPick });
      if (analysis.roiUsed) {
        roiUsed = true;
        roiPick = sharpestIdx(analysis.scores, analysis.centerIdx);
        loadedFrames.forEach((fr, i) => {
          fr.sharpness = analysis.scores[i];
          fr.sharpnessRoi = analysis.scores[i];
        });
        const pct = (v) => Math.round(v * 100);
        log(`Subject-area sharpness (${analysis.maskUsed ? 'subject mask' : `AF area x ${pct(roiForPick.x0)}–${pct(roiForPick.x1)}%, y ${pct(roiForPick.y0)}–${pct(roiForPick.y1)}%`}): ${analysis.scores.map((s) => `f${s.idx} ×${s.ratio.toFixed(2)}`).join(' ')} — sharpest on the subject is f${roiPick} (${loadedFrames[roiPick].name}); it becomes the default reference.`);
      }
    } catch (err) {
      console.warn('subject-area sharpness scoring failed — global pick only', err);
    }
  }
  // "Best alignment" mode: the trial runs inside performInspection over the
  // automatically-selected subject's bbox — the SlimSAM mask bbox when a
  // mask was segmented (it tracks the actual subject), else the fixed AF box
  // (segmentation unavailable/off). Without any subject the trial would have
  // nothing to crop to, so the mode falls back to the sharpest-frame pick.
  let alignTrialRoi = null;
  if (wantAlignTrial && roiForPick) {
    alignTrialRoi = (subjectMask?.bbox && subjectMask.bbox.x1 > subjectMask.bbox.x0)
      ? subjectMask.bbox
      : roiForPick;
    if (alignTrialRoi !== roiForPick) {
      const pct = (v) => Math.round(v * 100);
      log(`Align-trial subject: SlimSAM mask bbox x ${pct(alignTrialRoi.x0)}–${pct(alignTrialRoi.x1)}%, y ${pct(alignTrialRoi.y0)}–${pct(alignTrialRoi.y1)}%.`);
    }
  } else if (wantAlignTrial) {
    log(`No subject area available — the alignment trial needs one; falling back to the sharpest frame (${loadedFrames[sharpPick].name}).`);
  }
  // The reference is settled here: explicit designation, else the sharpest
  // frame (subject-area pick when scoreable, else global) in "Sharpest
  // frame" mode, else the burst center — with one exception: "Best
  // alignment" mode defers to the bbox-align trial inside performInspection
  // (refIdx below is a provisional placeholder and candidates[0] is the
  // trial's fallback if its subject bbox turns out degenerate — both the
  // sharpest pick). AF-area detection for the subject-area default starts on
  // it in parallel with the alignment.
  const trialPickSeed = wantAlignTrial && alignTrialRoi ? sharpPick : null;
  const refIdx = explicitRef ?? (autoSharp ? (roiUsed ? roiPick : sharpPick)
    : (trialPickSeed ?? (wantAlignTrial ? sharpPick : centerIdx)));
  const refCandidates = explicitRef != null
    ? null
    : (trialPickSeed != null
      ? [trialPickSeed, ...loadedFrames.map((_, i) => i).filter((i) => i !== trialPickSeed)]
      : [refIdx]);
  const afRoiPromise = carried?.roi
    ? Promise.resolve({ roi: null, error: null })
    : afFor(refIdx);
  try {
    let gpu = idleGpu;
    idleGpu = null;
    if (gpu) {
      log('Reusing the GPU context from burst detection.');
    } else {
      log('Initializing WebGPU…');
      const { adapter, device } = await initGPU();
      log(`Adapter: ${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''} — max buffer ${(device.limits.maxStorageBufferBindingSize / 1e6).toFixed(0)} MB`);
      gpu = new GPUContext(device);
    }
    if (!gpu.module) gpu.setShaderModule(WGSL);
    // 'pyramid+edgePrior' aligner: the dense edge map is resolved for the
    // settled reference frame by the provider below
    // (SlimSAM boundary accumulation, + Depth Anything edges when the
    // depth-edge checkbox is on); any failure falls back to plain pyramid.
    const edgeAligner = effectiveAligner() === 'pyramid+edgePrior';
    // probLK prior conditioning: SlimSAM edge map of the reference,
    // resolved at inspection load when probLK + edge strength > 0.
    // Separate provider from edgePrior's: it must not turn the session
    // seed search into the edge-prior search.
    const probEdgeAligner = (effectiveAligner() === 'pyramid+probLK'
      && probLKOptionsFromUI().edgeStrength > 0)
      || (effectiveAligner() === 'pyramid+temporalPrior'
        && temporalPriorOptionsFromUI().smoothness > 0);
    // 'pyramid+slimsamEmb' aligner: per-frame SlimSAM embedding fields are
    // resolved sequentially by the provider below (the shared encoder session
    // cannot run concurrently); any failure falls back to the plain pyramid.
    const slimAligner = effectiveAligner() === 'pyramid+slimsamEmb';
    // The plan the inspector will display with: a refined aligner (srLK /
    // gnRefine / affine(Local|Seed) / globalAffine) is not what
    // performInspection computes (plain pyramid) — its grids are prewarmed
    // below, under the progress bar, instead of freezing the first render.
    // Exception: affineSeed(+GPU) — performInspection computes the seeded
    // grids AS the session grids (affineSeedSession below), so there is no
    // second pyramid pass and the prewarm is cache hits.
    const initialPlan = planForCurrentSelectionOrNull();
    const refinedInitial = !!initialPlan?.align
      && !['pyramid', 'pyramid+edgePrior', 'pyramid+slimsamEmb'].includes(initialPlan.align);
    const seededAtLoad = !!initialPlan?.affineFirst;
    const inspectProgressScale = refinedInitial && !seededAtLoad ? 0.6 : 1;
    let slimFieldFailed = false;
    let slimFieldLogged = false;
    const options = {
      tileSize: Number(document.getElementById('tileSize').value),
      searchDistance: Number(document.getElementById('searchDistance').value),
      pyramidNcc: document.getElementById('pyramidNcc')?.checked ?? false,
      // Seed the session's srOptions NOW (not at inspector creation):
      // prewarmDisplayGrids below computes refined display grids from
      // session.srOptions, and without this it ran with null options
      // (temporalPrior defaults, smoothness 0), after which the
      // inspector's setMergeContext(srOptionsFromUI()) invalidated and
      // recomputed everything with the real options — a full second
      // refined compute on every load/redesignate.
      srOptions: srOptionsFromUI(),
      ...(edgeAligner ? {
        edgePriorProvider: async (idx) => {
          setProgress(stageProgress('inspect', 0.02), 'computing semantic edge map…');
          const m = await computeEdgeMap(loadedFrames[idx], {
            useDepth: document.getElementById('depthEdgePrior')?.checked ?? false,
            onProgress: (p) => {
              if (p?.stage === 'edge-grid' && p.total > 1) setProgress(stageProgress('inspect', 0.02 + 0.1 * clamp01(p.points / p.total)), `semantic edge map… ${p.points}/${p.total}`);
              else if (p?.status === 'progress' && p.progress != null) setProgress(stageProgress('inspect', 0.02 + 0.05 * clamp01(p.progress / 100)), `downloading segmentation/depth model… ${Math.round(p.progress)}%`);
            },
          });
          if (m) log(`Semantic edge map (${m.sources?.sam ? 'SlimSAM' : ''}${m.sources?.sam && m.sources?.depth ? ' + ' : ''}${m.sources?.depth ? 'Depth Anything v3' : ''}): ${m.width}×${m.height}${m.kept != null ? `, ${m.kept} kept masks` : ''} — aligning with the edge prior at every pyramid level.`);
          else log('Semantic edge map unavailable — aligning with the plain pyramid search.');
          return m;
        },
      } : {}),
      ...(probEdgeAligner ? {
        probLKEdgeMapProvider: async (idx) => {
          setProgress(stageProgress('inspect', 0.02), 'computing SlimSAM edge map (probLK prior)…');
          const m = await computeEdgeMap(loadedFrames[idx], {
            useDepth: false,
            onProgress: (p) => {
              if (p?.stage === 'edge-grid' && p.total > 1) setProgress(stageProgress('inspect', 0.02 + 0.1 * clamp01(p.points / p.total)), `SlimSAM edge map… ${p.points}/${p.total}`);
              else if (p?.status === 'progress' && p.progress != null) setProgress(stageProgress('inspect', 0.02 + 0.05 * clamp01(p.progress / 100)), `downloading segmentation model… ${Math.round(p.progress)}%`);
            },
          });
          if (m) log(`SlimSAM edge map for probLK prior conditioning: ${m.width}×${m.height}${m.kept != null ? `, ${m.kept} kept masks` : ''}.`);
          else log('SlimSAM edge map unavailable — probLK prior unconditioned.');
          return m;
        },
      } : {}),
      ...(slimAligner ? {
        slimSamEmbProvider: async (idx) => {
          if (slimFieldFailed) return null;
          setProgress(stageProgress('inspect', 0.02), `encoding frame ${idx + 1}/${loadedFrames.length} with SlimSAM…`);
          const f = await computeSlimSamField(loadedFrames[idx], {
            onProgress: (p) => {
              if (p?.status === 'progress' && p.progress != null) setProgress(stageProgress('inspect', 0.02 + 0.05 * clamp01(p.progress / 100)), `downloading SlimSAM model… ${Math.round(p.progress)}%`);
            },
          });
          if (!f) {
            slimFieldFailed = true;
            if (!slimFieldLogged) { slimFieldLogged = true; log('SlimSAM embedding field unavailable — aligning with the plain pyramid search.'); }
            return null;
          }
          if (!slimFieldLogged) {
            slimFieldLogged = true;
            log(`SlimSAM embedding fields: ${f.width}×${f.height}×${f.channels} tokens (${f.via}; encoder ${f.device ?? '?'}) — scoring the coarsest pyramid levels by embedding cosine similarity.`);
          }
          return f;
        },
      } : {}),
      ...(seededAtLoad ? { affineSeedSession: { gpu: true } } : {}),
      // the reference is already settled above (explicit designation, the
      // sharpest/center pick as a single candidate, or — "Best alignment"
      // mode — all frames as candidates for the bbox-align trial, scored on
      // the automatically-selected subject's bbox)
      ...(explicitRef != null
        ? { refIdx: explicitRef }
        : { refCandidates, ...(trialPickSeed != null ? { refAlignTrial: { roi: alignTrialRoi } } : {}) }),
    };
    log(`Aligning ${loadedFrames.length} frames for inspection (tile=${options.tileSize}, search=${options.searchDistance})…`);
    recordTiming('inspectPrep', performance.now() - prepT0);
    const session = await performInspection(gpu, loadedFrames, options, (p) => {
      // With a refined display aligner (non-seeded), the inspect slice
      // reserves its last 40% for the prewarm below; seeded sessions compute
      // their grids inside performInspection itself (full slice).
      setProgress(stageProgress('inspect', inspectStageInner(p) * inspectProgressScale), `aligning ${p.frame}/${p.total}`);
      if (p.ms !== undefined) log(`aligned ${p.frame}/${p.total} — ${p.ms.toFixed(0)} ms`);
    });
    if (subjectMask) session.subjectMask = subjectMask; // inspector scores/overlay use it (most-recent subject)
    // Report the bbox-align trial's outcome and remember its winner for a
    // possible from-scratch merge alignment (loadedAlignPick).
    loadedAlignPick = null;
    const trialSel = session.refSelection;
    if (trialSel?.mode === 'bbox-align') {
      if (Array.isArray(trialSel.results) && trialSel.results.length) {
        loadedAlignPick = session.refIdx;
        const pct = (v) => Math.round(v * 100);
        const totals = trialSel.results.map((r) => `f${r.idx} ${r.score.toFixed(2)}`).join(' ');
        log(`Align trial (subject bbox x ${pct(trialSel.roi.x0)}–${pct(trialSel.roi.x1)}%, y ${pct(trialSel.roi.y0)}–${pct(trialSel.roi.y1)}%, ${(trialSel.results[0].pairs)} trial alignments per candidate): Σ residual ${totals} — frame ${session.refIdx} (${loadedFrames[session.refIdx].name}) has the lowest total and becomes the reference.`);
      } else if (trialSel.skipped) {
        log(`Align trial skipped (${trialSel.skipped}) — using ${loadedFrames[session.refIdx].name} instead.`);
      }
    }
    // Refined display alignment, up front under the progress bar (see
    // refinedInitial): the per-frame CPU solves must not block the first
    // inspector render after the pane shows.
    let prewarmMs = 0;
    if (refinedInitial) {
      const prewarmT0 = performance.now();
      try {
        await session.prewarmDisplayGrids(initialPlan, {
          onProgress: (p) => {
            if (p?.total > 0) {
              // affineSeed reports over 2 passes (global affine, then seeded
              // pyramid) as one 0…2(n−1) counter for a monotonic bar; label it
              // per phase so the frame count reads /99, not /198.
              const twoPhase = initialPlan.align === 'pyramid+affineSeed';
              const phaseFrame = p.stage === 'affine-seeded-align' ? p.frame - p.total / 2 : p.frame;
              const phaseTotal = twoPhase ? p.total / 2 : p.total;
              const phaseName = !twoPhase ? null
                : p.stage === 'affine-seeded-align' ? 'seeded pyramid' : 'global affine';
              const label = phaseName
                ? `refining alignment (${initialPlan.align}): ${phaseName} ${phaseFrame}/${phaseTotal}…`
                : `refining alignment (${initialPlan.align}) ${p.frame}/${p.total}…`;
              setProgress(stageProgress('inspect', 0.6 + 0.4 * clamp01(p.frame / p.total)), label);
            }
          },
        });
        prewarmMs = performance.now() - prewarmT0;
        log(`Refined display alignment (${initialPlan.align}) computed up front in ${(prewarmMs / 1000).toFixed(2)} s.`);
      } catch (err) {
        console.warn('refined display alignment prewarm failed; inspector falls back to the seed grid', err);
        log(`Refined display alignment (${initialPlan.align}) failed to precompute — the inspector will fall back to the pyramid seed grid.`);
      }
    }
    setProgress(stageProgress('inspect', 1), 'preparing inspector…');
    const at = session.timings;
    if (at.frames > 0) recordTiming('inspectPerShot', (at.totalMs + prewarmMs) / at.frames);
    const avg = at.frames > 0 ? at.totalMs / at.frames : 0;
    log(`Inspection aligned: ${session.tileInfo.w}×${session.tileInfo.h} tile grid, shared alignment scale ${session.alignmentScale} l0-px — alignment took ${(at.totalMs / 1000).toFixed(2)} s (${avg.toFixed(0)} ms/frame). Background calibration measures the shared difference scale.`);
    showPane('inspector'); // pane must be visible before the UI measures its canvas area
    // Let the pane paint before the synchronous UI construction below
    // blocks the main thread (100-frame bursts: row building, mask
    // upscale, score refresh) — otherwise the user watches a frozen
    // progress pane after the "ready" label instead of the inspector.
    const paintTwice = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    await paintTwice();
    // Capture the inspection alignment for the merge: the session's retained per-frame
    // grids are plain CPU arrays (Int32Array texels) — exactly what alignTextureEx —
    // and thus the merge pipeline — would compute again. Only reusable while the merge
    // parameters still match what the inspection used.
    const alignmentReuse = () => {
      const tileSize = Number(document.getElementById('tileSize').value);
      const searchDistance = Number(document.getElementById('searchDistance').value);
      if (tileSize !== options.tileSize || searchDistance !== options.searchDistance) {
        return { reason: `alignment parameters changed since the inspection (tile=${tileSize}, search=${searchDistance} vs ${options.tileSize}/${options.searchDistance})` };
      }
      if (!!session.pyramidNcc !== (document.getElementById('pyramidNcc')?.checked ?? false)) {
        return { reason: 'Pyramid NCC scoring was toggled since the inspection aligned — merging aligns from scratch with the current scoring' };
      }
      if (effectiveAligner() === 'pyramid+edgePrior' && !session.edgeMap) {
        return { reason: 'the edge-prior aligner is selected but the inspection aligned with the plain pyramid search — merging aligns from scratch with the edge prior' };
      }
      if (effectiveAligner() === 'pyramid+slimsamEmb' && !session.slimSamEmb) {
        return { reason: 'the SlimSAM-embedding aligner is selected but the inspection aligned with the plain pyramid search — merging aligns from scratch with embedding fields' };
      }
      const grids = new Map(session.frameList.map((f) =>
        [f.idx, f.isRef ? null : { texels: f.texels, w: session.tileInfo.w, h: session.tileInfo.h }]));
      // Mesh-warp override alpha (per tile node): SR/LK refinement in the merge
      // blends back to the seed flow where this is 1 (no refinement in-mask).
      return { refCaptureIdx: session.refIdx, grids, meshAlpha: session.meshCombinedAlphaGrid?.() ?? null, seeded: !!session.seededSessionAlign };
    };
    inspectionReuse = alignmentReuse; // also used by the bottom-right action button
    // The auto-merge shares the action button's path: reuse the inspection
    // alignment, and — the inspection view STAYS ALIVE — keep its grids enabling
    // alignment reuse on re-merges, handing the merged result back as an extra
    // "Merged" view instead of replacing the whole inspection.
    const mergeIncluded = (includedIndices) => {
      const reuse = alignmentReuse();
      showPane('progress');
      return processBurst(includedIndices, { reuse, returnToInspector: true });
    };
    inspector = new InspectorUI(session, {
      // frame inclusion / crop / subject-area changes refresh the action button
      onMergeStateChange: () => updateActionButton(),
      debugViews: document.getElementById('debugViews').checked,
      scrollToZoom: document.getElementById('scrollToZoom').checked,
      // carried-over view (zoom/center/mode) applies from the first render —
      // no Alignment-tab flash, no zoom reset on re-inspection
      initialMode: carried?.mode ?? null,
      initialZoom: carried?.zoom ?? 1,
      initialViewCenter: carried?.viewCenter ?? null,
      initialSelectedIdx: (carried && carried.refIdx === session.refIdx) ? carried.selectedIdx : null,
      // "Make reference" re-aligns the burst against the chosen frame and rebuilds
      // this view with the user's decisions carried over
      onReferenceChange: (idx) => redesignateReference(idx),
      // manual refinement: background region update of the Merged view (deferred by
      // the inspector until the Merged tab is viewed; this side queues + pumps it)
      onRemerge: requestMergedRegionUpdate,
    });
    // the Robustness view mirrors the merge settings (algorithm + noise reduction)
    const algo = algorithmSetting();
    inspector.setMergeContext({ algorithm: algo.algorithm, noiseReduction: Number(document.getElementById('noiseReduction').value), plan: initialPlan, srOptions: srOptionsFromUI() });
    window.__inspector = inspector; // exposed for tests
    inspector.restoreState(carried);
    updateActionButton();
    // Saved-state load: restore exclusions + mesh warps into the fresh
    // inspector BEFORE the auto-merge below (it must merge the checked
    // frames with the warped alignment).
    if (state) {
      // First scheduled render gets its paint before the restore replay
      // (saved-baseline recompute / recalibration can run for tens of
      // seconds on 100-frame bursts — the pane stays live meanwhile).
      setProgress(stageProgress('inspect', 1), 'restoring saved state…');
      await paintTwice();
      try {
        await inspector.applyStateJson(state);
        log(`Load state: restored the saved state (${state.meshWarps?.length ?? 0} mesh warp(s), checked frames, refinements, robustness paint and selections).`);
      } catch (err) {
        console.warn('applying saved state failed', err);
        log(`Load state: could not fully restore the saved state (${err.message}).`);
      }
      // Seed the action button's baseline from the just-loaded settings: this
      // session has no merged result/DNG to download, but the burst was
      // processed under the state's settings, so changing any of them (SR
      // regularization toggles included) must flip Merge -> Re-process burst
      // instead of looking like a first merge. A real merge (auto-merge below
      // or the button itself) overwrites this context. capturedSettingsSnapshot's
      // plan is a JSON string; the mismatch check wants the plan object.
      {
        const planNow = planForCurrentSelectionOrNull();
        lastMergeContext = {
          ...currentSettingsSnapshot(),
          plan: planNow,
          linear: planNow?.output === 'linearRGB',
          frameIndices: inspector.includedFrames().map((f) => f.idx),
          cropRoi: null,
        };
        updateActionButton();
      }
    }
    // The inspector is constructed and any saved state restored: this is
    // the honest "ready" point (the inspect slice of the shared bar ends
    // short of 100% by design — merge/DNG/preview slices follow in a
    // merge run — so complete the bar here in the manual flow).
    setProgress(1, 'inspection ready');
    // apply the AF area (if any) as the subject area — by now it has usually finished
    // downloading/running alongside the alignment. On a "Make reference" re-inspection
    // the subject area was carried over, so there is nothing to apply or report.
    const applyAfArea = async () => {
      if (carried?.roi) return;
      let { roi: afRoi, error: afError } = await afRoiPromise;
      // defensive: if the settled reference differs from the provisional pick
      // the parallel detection ran on, re-detect on the actual reference frame
      const actualRefIdx = session.refIdx;
      if (actualRefIdx !== refIdx) {
        ({ roi: afRoi, error: afError } = await afFor(actualRefIdx));
      }
      const view = inspector; // may have been disposed/rebuilt while detection ran
      if (!view) return;
      if (afRoi) {
        const pct = (v) => Math.round(v * 100);
        if (view.applyAfAreaRoi(afRoi)) {
          log(`AF area from ${loadedFrames[actualRefIdx].name} maker notes: x ${pct(afRoi.x0)}-${pct(afRoi.x1)}%, y ${pct(afRoi.y0)}-${pct(afRoi.y1)}% — using it as the subject area.`);
        } else {
          log(`AF area found, but you already set a subject area — keeping yours.`);
        }
      } else if (afError) {
        log(`AF-area detection failed (${afError}) — subject area defaults to the centered half.`);
      } else {
        log(`No AF area metadata in the reference frame (currently decoded for Nikon Z bodies) — subject area defaults to the centered half.`);
      }
    };
    if (autoMerge) {
      // fire off the merge without holding it up for AF-area detection: the subject
      // area only guides the inspector's scores/overlay, not the merge — the result
      // is applied to the view whenever detection finishes.
      applyAfArea();
      const included = inspector.includedFrames(); // nothing excluded yet: all frames
      log(`Auto-merge: running "Merge ${included.length} of ${loadedFrames.length} images" now.`);
      mergeIncluded(included.map((f) => f.idx));
    } else {
      // Fire-and-forget like the auto-merge path: the AF area only guides
      // scores/overlay, and awaiting a re-detection on the settled
      // reference would hold the already-visible inspector hostage.
      applyAfArea();
      log('Merge the checked frames with the bottom-right button in the inspector.');
      maybeAutoCollapsePanel(); // processing this stack finished at the inspection
    }
  } catch (err) {
    log(`ERROR: ${err.message}`);
    console.error(err);
    failProgress('inspection failed');
  }
}

// ---- processing ----
// Core merge pipeline: GPU init → order frames around the reference → validate the
// alignment-reuse offer → run the selected merge → build the inspector payload
// (pixels + metadata + the merge context that produced it). No DNG writing, no
// download-link updates, no pane switching, and — with quiet — no per-frame progress.
// Shared by processBurst (the user-facing flow) and the inspector's background region
// update of the Merged view after a manual refinement: `overrides` pins algorithm /
// zoom / noise reduction to a previous merge's context, because the region update must
// reproduce THAT merge, not whatever the selects show when the refinement lands.
// Returns the payload; throws on failure (callers log their own errors).
async function computeMergedPayload({ frameIndices = null, reuse = null, overrides = null, quiet = false, cropRoi = null, blockRect = null } = {}) {
  const indices = frameIndices && frameIndices.length >= 2
    ? frameIndices
    : loadedFrames.map((_, i) => i);
  if (indices.length < 2) throw new Error('at least 2 frames are needed to merge');
  // Reuse the inspector session's GPU context when merging from the
  // inspector: a second device doubles context overhead, which is exactly
  // what memory-tight devices (iOS) cannot afford alongside the merge.
  let gpu = inspector?.session?.gpu ?? null;
  if (gpu?.device) {
    if (!gpu.module) gpu.setShaderModule(WGSL);
    if (!quiet) log(`Adapter: (inspector device) — max buffer ${(gpu.device.limits.maxStorageBufferBindingSize / 1e6).toFixed(0)} MB`);
  } else {
    const { adapter, device } = await initGPU();
    if (!quiet) log(`Adapter: ${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''} — max buffer ${(device.limits.maxStorageBufferBindingSize / 1e6).toFixed(0)} MB`);
    gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
  }

  // reference frame: when merging from the inspection view, keep the inspection's
  // reference (the alignment grids are relative to it, and it's the frame the user
  // reviewed). Otherwise (fresh alignment, e.g. reuse invalidated by a
  // tile-size change) follow the "Reference frame" mode: "Best alignment"
  // reuses the bbox-align trial's winner when it is among the included
  // frames; "Sharpest frame" uses the sharpest included frame (scores
  // computed at load; ties to the list center); "Center frame" keeps the
  // list center (Burst Photo default).
  const pinnedRef = reuse && indices.includes(reuse.refCaptureIdx) ? reuse.refCaptureIdx : -1;
  let refPos = pinnedRef >= 0 ? indices.indexOf(pinnedRef) : Math.floor(indices.length / 2);
  if (pinnedRef < 0 && referenceModeSetting() !== 'center') {
    const centerCapture = indices[refPos];
    const pickCapture = referenceModeSetting() === 'align' && Number.isInteger(loadedAlignPick) && indices.includes(loadedAlignPick)
      ? loadedAlignPick
      : sharpestIdx(
        indices.map((idx) => ({ idx, logScore: loadedFrames[idx]?.sharpness?.logScore ?? 0 })),
        centerCapture);
    refPos = indices.indexOf(pickCapture);
  }
  const refIdxCapture = indices[refPos];
  const ordered = [indices[refPos], ...indices.slice(0, refPos), ...indices.slice(refPos + 1)];
  let frames = ordered.map((i) => loadedFrames[i]);

  // On constrained devices frames may be metadata-only (data == null,
  // decoded on demand by the streaming merge). Paths that need every
  // frame's pixels at once (crop, non-spatial operators) materialize them.
  const materializeFrames = async () => {
    for (const m of frames) {
      if (m.data == null && m.file) {
        const fr = await decodeRaw(m.file, m.name);
        m.data = fr.data;
      }
    }
  };

  // ---- optional crop: merge only the subject area (normalized rect on the
  // frame) for fast iteration on LK-Reloaded, whose solve time scales with
  // the pixel count. Frames are cropped to an even-phase, multiple-of-4 sensor
  // rect; the result is a small full-resolution image of that region and the
  // DNG is written at the crop's size. Any pre-aligned grids describe the
  // WHOLE frames and cannot be reused on a crop.
  let crop = null;
  if (cropRoi) {
    await materializeFrames();
    const n = normalizeRoiForCrop(cropRoi);
    if (!n) throw new Error('crop rectangle is degenerate');
    const ref = frames[0];
    const rect = { x0: n.x0 * ref.width, y0: n.y0 * ref.height, x1: n.x1 * ref.width, y1: n.y1 * ref.height };
    const cropped = frames.map((f) => cropBayerFrame(f, rect));
    if (cropped[0]) {
      frames = cropped;
      crop = { x0: cropped[0].cropOrigin.x, y0: cropped[0].cropOrigin.y, x1: cropped[0].cropOrigin.x + cropped[0].width, y1: cropped[0].cropOrigin.y + cropped[0].height, fullWidth: ref.width, fullHeight: ref.height };
      if (!quiet) log(`Crop: merging ${frames[0].width}×${frames[0].height} px at (x ${crop.x0}–${crop.x1}, y ${crop.y0}–${crop.y1}) of ${ref.width}×${ref.height}.`);
      if (reuse) {
        if (!quiet) log('Not reusing the inspection alignment on a crop: its grids describe the whole frames — aligning from scratch.');
        reuse = null;
      }
    } else if (!quiet) log('Crop covers the whole frame — merging in full.');
  }

  // Per-slot robustness overrides (painted in the inspector's Robustness
  // tab, stored on the frame records): aligned with the merge order below
  // (reference slot 0 unused). On a crop merge the override planes still
  // cover the full frame — carry the crop rect (normalized) so resampling
  // samples the cropped sub-region.
  const robustnessOverrides = ordered.map((ci, slot) => {
    const ov = loadedFrames[ci]?.robustnessOverride;
    if (!ov || slot === 0) return null;
    return crop
      ? { ...ov, rect: { x0: crop.x0 / crop.fullWidth, y0: crop.y0 / crop.fullHeight, x1: crop.x1 / crop.fullWidth, y1: crop.y1 / crop.fullHeight } }
      : ov;
  });
  if (!quiet && robustnessOverrides.some(Boolean)) {
    log(`Robustness overrides painted on ${robustnessOverrides.filter(Boolean).length} frame(s) — applied to the computed weights.`);
  }

  const algoSel = algorithmSetting();
  const algorithm = overrides?.algorithm ?? algoSel.algorithm;
  const zoom = overrides?.zoom ?? algoSel.zoom;
  // Composable merge plan (phase 4): a stored plan (region-update re-merge)
  // wins; otherwise derive the preset / custom plan from the UI selection.
  let plan;
  try {
    plan = overrides?.plan ?? planFromUI();
  } catch (err) {
    log(`Invalid plan combination: ${err.message}`);
    throw err;
  }
  const logAlgo = logAlgorithmForPlan(plan, algorithm);
  const options = {
    tileSize: Number(document.getElementById('tileSize').value),
    searchDistance: Number(document.getElementById('searchDistance').value),
    noiseReduction: overrides?.noiseReduction ?? Number(document.getElementById('noiseReduction').value),
    // Wronski gather kernel width (UI select; only consumed by sr-gather).
    kernelScale: overrides?.kernelScale ?? Number(document.getElementById('srKernelSize')?.value),
    dctPrior: document.getElementById('lkrPrior').checked,
    depthEdgePrior: overrides?.depthEdgePrior ?? document.getElementById('depthEdgePrior')?.checked ?? false,
    ...srOptionsFromUI(overrides),
    temporalIndices: ordered,
    // block-windowed merge (region updates only): same-size buffers, compute
    // dispatched only inside the rect; pixels there are bit-identical to a
    // full merge. Null (user merges) = full frame, exactly as before.
    blockRect: blockRect ?? null,
    robustnessOverrides,
  };
  // validate the reuse offer (grid presence is guaranteed — the inspection aligned
  // every frame — but stay defensive)
  let prealigned = null;
  let seededPrealigned = false;
  if (reuse) {
    if (reuse.reason) {
      if (!quiet) log(`Not reusing the inspection alignment: ${reuse.reason} — aligning from scratch.`);
    } else if (refIdxCapture !== reuse.refCaptureIdx) {
      if (!quiet) log('Not reusing the inspection alignment: its reference frame is excluded from the merge — aligning from scratch.');
    } else {
      prealigned = ordered.map((ci) => reuse.grids.get(ci) ?? null);
      if (prealigned.slice(1).some((g) => !g)) {
        prealigned = null;
        if (!quiet) log('Not reusing the inspection alignment: missing alignment grids — aligning from scratch.');
      } else {
        seededPrealigned = !!reuse.seeded;
      }
    }
  }
  // 'pyramid+edgePrior' without reusable inspection grids: compute the edge
  // map of the merge reference (frames[0] as ordered/cropped) and let
  // mergeBurst run the edge-prior pyramid search centrally. Any failure
  // falls back to the plain pyramid aligner for this merge.
  let edgeMap = null;
  if (plan.align === 'pyramid+probLK' && (options.probLKOptions?.edgeStrength ?? 1) > 0) {
    // Reuse the inspection's map when it matches the merge reference;
    // otherwise compute (edge_prior caches per frame identity).
    edgeMap = (inspector?.session?.probLKEdgeMap && inspector.session.refIdx === refIdxCapture)
      ? inspector.session.probLKEdgeMap
      : frames[0].data ? await computeEdgeMap(frames[0], { useDepth: false }) : null;
    if (!edgeMap && !quiet) log('SlimSAM edge map unavailable — probLK prior unconditioned for this merge.');
  }
  // temporalPrior spatial smoothness: SlimSAM edge map gates the ICM
  // pairwise weights when available (uniform weights otherwise).
  if (plan.align === 'pyramid+temporalPrior' && (options.temporalPriorOptions?.smoothness ?? 0) > 0 && !edgeMap) {
    edgeMap = (inspector?.session?.probLKEdgeMap && inspector.session.refIdx === refIdxCapture)
      ? inspector.session.probLKEdgeMap
      : frames[0].data ? await computeEdgeMap(frames[0], { useDepth: false }) : null;
    if (!edgeMap && !quiet) log('SlimSAM edge map unavailable — temporal smoothness ungated (uniform weights) for this merge.');
  }
  if (plan.align === 'pyramid+edgePrior' && !prealigned) {
    edgeMap = frames[0].data ? await computeEdgeMap(frames[0], {
      useDepth: options.depthEdgePrior,
      onProgress: quiet ? null : (p) => {
        if (p?.stage === 'edge-grid' && p.total > 1) setProgress(stageProgress('alignMerge', 0.02 + 0.08 * clamp01(p.points / p.total)), `semantic edge map… ${p.points}/${p.total}`);
        else if (p?.status === 'progress' && p.progress != null) setProgress(stageProgress('alignMerge', 0.02 + 0.03 * clamp01(p.progress / 100)), `downloading segmentation/depth model… ${Math.round(p.progress)}%`);
      },
    }) : null;
    if (!edgeMap) {
      if (!quiet) log('Semantic edge map unavailable — falling back to the plain pyramid aligner for this merge.');
      plan = { ...plan, align: 'pyramid' };
    }
  }
  const algoName = algorithm === 'custom'
    ? `custom plan (${plan.merge}, ${plan.align} + ${plan.trust})`
    : algorithm === 'hq'
    ? 'frequency domain (higher quality)'
    : algorithm === 'sr'
      ? `super-resolution ${zoom}× (Wronski 2019) — RGB output, linear DNG`
      : algorithm === 'lkr'
        ? `LK-Reloaded ${zoom}× (Lecouat 2021) — RGB output, linear DNG${options.dctPrior ? ', DCT prior' : ', no prior'}`
        : 'spatial domain (fast)';
  if (!quiet) {
    log(`${prealigned ? 'Merging' : 'Aligning & merging'} ${frames.length} frames (${algoName}, tile=${options.tileSize}, search=${options.searchDistance}, noise=${options.noiseReduction})${prealigned ? ' — reusing the inspection alignment' : ''}…`);
    if (prealigned) log(`reference: frame ${String(refIdxCapture).padStart(2, '0')} (inspection reference) — the per-frame pyramid search is skipped.`);
  }

  // Streaming decode-per-frame merge on constrained devices (bare spatial /
  // frequency / SR merges with their native aligners): frames stay
  // metadata-only in JS; the pipeline loads each frame by slot, strips it,
  // and drops it. Other plans materialize.
  const wantStreaming = isConstrainedDevice() && !inspector && !cropRoi && !blockRect && !prealigned && !edgeMap
    && ((plan.merge === 'spatial-pairwise' && plan.align === 'pyramid')
      || (plan.merge === 'freq-wiener' && plan.align === 'pyramid')
      || (plan.merge === 'sr-gather' && plan.align === 'pyramid+srLK'));
  if (wantStreaming) scrollPanelToLog(); // merge start: logs front and center (see showPane)
  if (!wantStreaming && frames[0].data == null) await materializeFrames();
  // Optional second argument {y0, y1}: a ROW RANGE of the frame to return
  // (height/data cover only those rows). Band-streaming merges that pass
  // it get a band slice straight from the OPFS cache (range read) or a
  // decode+slice; loaders that pass no range get the full frame, as the
  // spatial/SR paths do.
  const frameLoader = wantStreaming
    ? async (slot, range = null) => {
        const ci = ordered[slot];
        if (frameCacheDir) {
          try {
            const W = loadedFrames[ci].width;
            const data = range
              ? await readCachedFrameRange(ci, range.y0 * W * 2, range.y1 * W * 2)
              : await readCachedFrame(ci);
            return { ...loadedFrames[ci], ...(range ? { height: range.y1 - range.y0 } : {}), data };
          }
          catch { /* cache miss (e.g. reprocess after reload): decode below */ }
        }
        const f = loadedFrames[ci].file;
        const full = await decodeRaw(f, f.name);
        return range
          ? { ...full, height: range.y1 - range.y0, data: full.data.slice(range.y0 * full.width, range.y1 * full.width) }
          : full;
      }
    : null;

  const result = await mergeBurst(gpu, frames, plan, { ...options, zoom, prealigned, meshAlphaGrid: reuse?.meshAlpha ?? null, ...(seededPrealigned ? { seededPrealigned: true } : {}), ...(edgeMap ? { edgeMap } : {}), ...(frameLoader ? { frameLoader } : {}), ...(wantStreaming && frameCacheDir && (plan.merge === 'sr-gather' || plan.merge === 'freq-wiener') ? { outDir: frameCacheDir } : {}) }, (p) => {
    if (quiet) return;
    // Per-pipeline event sequences differ (frequency restarts its frame
    // counter per iteration; striped wrappers report per band): fold them
    // into one monotonic inner fraction of the merge stage.
    // affineSeed's two passes report over one 0…2(n−1) counter (see the
    // prewarm label): display per-phase frame counts against n−1.
    const affSeed = plan.align === 'pyramid+affineSeed';
    const dispFrame = affSeed && p.stage === 'affine-seeded-align' ? p.frame - p.total / 2 : p.frame;
    const dispTotal = affSeed && (p.stage === 'global-affine-align' || p.stage === 'affine-seeded-align') ? p.total / 2 : p.total;
    setProgress(stageProgress('alignMerge', mergeStageInner(p)), `${p.stage} ${dispFrame}/${dispTotal}`);
    const t = p.timings;
    log(`${p.stage} ${p.frame}/${p.total}${t ? ` — prepare ${t.prepareMs.toFixed(0)} ms, ${t.reused ? 'warp' : 'align'} ${t.alignMs.toFixed(0)} ms, merge ${t.mergeMs.toFixed(0)} ms` : ''}`);
  });

  if (!quiet) {
    if (logAlgo === 'hq') {
      log(`align+merge: ${result.timings.totalMs.toFixed(0)} ms ` +
          `(align ${result.timings.alignMs.toFixed(0)} ms, 4 merge iterations ${result.timings.mergeMs.toFixed(0)} ms) — ` +
          `robustness_norm=${result.params.robustnessNorm.toFixed(2)}, read_noise=${result.params.readNoise.toFixed(0)}, max_motion_norm=${result.params.maxMotionNorm.toFixed(2)}, merge canvas ${result.freq.canvasW}×${result.freq.canvasH}`);
    } else if (logAlgo === 'sr') {
      log(`align+merge: ${result.timings.totalMs.toFixed(0)} ms — ` +
          `zoom ${zoom}× → ${result.width}×${result.height} RGB, ` +
          `SNR ≈ ${result.noise.snr.toFixed(1)} dB (k_detail=${result.kernelParams.k_detail.toFixed(2)}, k_denoise=${result.kernelParams.k_denoise.toFixed(1)}, D_th=${result.kernelParams.d_th.toFixed(2)}), ` +
          `noise fit α=${result.noise.alpha.toExponential(2)}, β=${result.noise.beta.toExponential(2)}`);
      const med = (arr) => {
        const s = [...arr].filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
        return s.length ? s[s.length >> 1] : NaN;
      };
      for (let i = 0; i < result.flows.length; i++) {
        const fl = result.flows[i];
        const mx = [], my = [];
        for (let k = 0; k < fl.texels.length; k += 2) { mx.push(fl.texels[k]); my.push(fl.texels[k + 1]); }
        log(`frame ${i + 1}: LK flow median (${med(mx).toFixed(2)}, ${med(my).toFixed(2)}) level-0 px`);
      }
    } else if (logAlgo === 'lkr') {
      log(`align+merge: ${result.timings.totalMs.toFixed(0)} ms — ` +
          `${result.zoom}× → ${result.width}×${result.height} RGB, ${result.params.tiles} tiles of ${result.params.tile} px ` +
          `(${result.params.iterations} HQS iterations × ${result.params.zSteps} image steps${result.params.prior ? ', sliding-DCT prior' : ', no prior'})`);
      log(`noise: σ=${result.noise.sigma.toFixed(5)}, a=${result.noise.a.toExponential(2)}, b=${result.noise.b.toExponential(2)} ` +
          `(look ${Math.round(result.noise.look * 100)}% night), operator bound L=${result.noise.L.toFixed(1)}`);
      const sm = result.motions.map((m) => `(${m.tx.toFixed(2)}, ${m.ty.toFixed(2)})`).join(' ');
      if (sm) log(`refined tile translations (last tile, px): ${sm}`);
    } else {
      log(`align+merge: ${result.timings.alignMergeMs.toFixed(0)} ms ` +
          `(prepare ${result.timings.prepareMs.toFixed(0)} ms, finalize ${result.timings.finalizeMs.toFixed(0)} ms) — noise_sd=${result.noiseSd?.toFixed(2) ?? 'n/a'}`);
    }
  }
  // Per-shot pipeline cost for the bar's width estimate (per algorithm — the
  // frequency-domain merge and super-resolution are substantially slower than
  // the spatial one), normalized to zoom=1 for SR/LKR so the estimate stays
  // zoom-agnostic (planProgressStages re-applies zoomWorkFactor).
  // totalMs is used deliberately: the CPU-side loop finishes enqueueing
  // long before the GPU drains, and the drain lands in the final readBack.
  const timingKey = logAlgo === 'hq' ? 'alignMergePerShotHQ'
    : logAlgo === 'sr' ? 'alignMergePerShotSR'
    : logAlgo === 'lkr' ? 'alignMergePerShotLKR'
    : 'alignMergePerShot';
  const recordZoomF = (logAlgo === 'sr' || logAlgo === 'lkr') ? zoomWorkFactor(zoom) : 1;
  recordTiming(timingKey, result.timings.totalMs / frames.length / recordZoomF);

  // ---- inspector payload (DNG write + download link stay with the UI-flow caller) ----
  const refMeta = frames[0];
  const n = frames.length;
  const isLinear = (result.plan?.output ?? plan.output) === 'linearRGB';   // full RGB (linear DNG) — black level per channel
  const srBlack3 = isLinear
    ? (() => {
        const sum = [0, 0, 0], cnt = [0, 0, 0];
        const m = refMeta.mosaic ?? 2;
        const cfa = Array.isArray(refMeta.cfa) && refMeta.cfa.length === m * m ? refMeta.cfa : [0, 1, 1, 2];
        for (let i = 0; i < cfa.length; i++) { const c = Math.min(2, Math.max(0, cfa[i] | 0)); sum[c] += refMeta.blackLevel[i]; cnt[c] += 1; }
        return sum.map((s, c) => s / Math.max(1, cnt[c]));
      })()
    : null;
  const exposureTimes = frames.map((f) => f.exif?.exposureTime).filter((t) => Number.isFinite(t) && t > 0);
  const totalExposure = exposureTimes.length === n
    ? exposureTimes.reduce((a, b) => a + b, 0)
    : null;
  const refIso = refMeta.exif?.iso;
  const exif = {
    // total integration time across the burst (matches Night Sight/HDR+ output)
    exposureTime: totalExposure,
    // effective ISO: reference ISO / number of shots
    iso: Number.isFinite(refIso) && refIso > 0 ? refIso / n : null,
    fNumber: refMeta.exif?.fNumber ?? null,
    focalLength: refMeta.exif?.focalLength ?? null,
    captureTime: refMeta.exif?.captureTime ?? null,
  };
  if (!quiet && totalExposure) log(`metadata: exposure ${totalExposure.toFixed(3)} s (Σ ${n} frames), ISO ≈ ${Math.round(exif.iso)} (ref ${refIso} / ${n})`);
  return {
    pixels: result.pixels,
    outputFile: result.outputFile ?? null, // streamed SR output (OPFS): pixels stay on disk
    width: result.width,
    height: result.height,
    blackLevel: isLinear ? srBlack3 : refMeta.blackLevel,
    linear: isLinear,
    whiteLevel: refMeta.whiteLevel,
    cfa: refMeta.cfa,
    colorMatrix: refMeta.colorMatrix,
    whiteBalance: refMeta.whiteBalance,
    whiteBalanceApplied: refMeta.whiteBalanceApplied,
    orientation: refMeta.orientation,
    make: refMeta.make,
    model: refMeta.model,
    count: n,
    name: refMeta.name,
    noiseSd: result.noiseSd,
    // LK-Reloaded: the solver's per-tile motion/weights powering the inspector's
    // LK-Reloaded alignment + robustness views, plus solver-warped content
    // thumbnails for its Warped view
    lkrDiagnostics: result.lkrDiagnostics,
    lkrWarped: result.lkrWarped,
    // Super-resolution merges: the per-frame merge accumulators (numerator Σ w·v /
    // denominator Σ w per channel, at diagnostic resolution) + the total denominator
    // + the refined LK grids, powering the inspector's Contribution / Weights /
    // Sum Weights views (the kernelParams ride along for the zoomed views'
    // full-resolution recompute of the merge's reference prelude)
    srDiagnostics: result.srDiagnostics,
    kernelParams: result.kernelParams,
    exif,
    // sensor-px rect of the frame this result covers (null = whole frame). The DNG
    // is written as a standalone image at the crop's own size (no DefaultCrop tags —
    // see src/dng_writer.js); the crop's place on the sensor travels in the DNG
    // filename (via payload.crop in processBurst) and the inspector's Merged label
    crop,
    // how this result was produced — the Merged-view region update reproduces it
    // frameIndices is MERGE order — reference first, matching the frames the merge
    // pipelines actually received (and the slot order of per-frame diagnostics like
    // lkrDiagnostics/srDiagnostics). The inspector's slot mapping and the LKR/sr
    // views translate capture idx → merge slot with indexOf on this list.
    mergeContext: { frameIndices: ordered, algorithm, zoom, plan: result.plan ?? plan, noiseReduction: options.noiseReduction, kernelScale: options.kernelScale, tileSize: options.tileSize, searchDistance: options.searchDistance, dctPrior: options.dctPrior, depthEdgePrior: options.depthEdgePrior, pyramidNcc: options.pyramidNcc, srSlopeRobustness: options.srSlopeRobustness, srSlopeK: options.srSlopeK, srDisableJacobian: options.srDisableJacobian, srHfMerge: options.srHfMerge, srHfBlur: options.srHfBlur, srHfKernel: options.srHfKernel, srHfWhen: options.srHfWhen, srHfRecombine: options.srHfRecombine, probLKOptions: options.probLKOptions, temporalPriorOptions: options.temporalPriorOptions, cropRoi: crop ? { ...cropRoi } : null, robustness: robustnessStamp() },
  };
}

// (Fixed 12% scoring box around the AF point: fixedAfBox in af_area.js —
// the recorded AF box size is a camera setting, not subject information.)

// normalized [0,1] subject-area rect → ordered, finite, non-degenerate rect or null
function normalizeRoiForCrop(roi) {
  if (!roi || ![roi.x0, roi.y0, roi.x1, roi.y1].every(Number.isFinite)) return null;
  const n = { x0: Math.min(roi.x0, roi.x1), x1: Math.max(roi.x0, roi.x1), y0: Math.min(roi.y0, roi.y1), y1: Math.max(roi.y0, roi.y1) };
  if (n.x1 - n.x0 < 1e-3 || n.y1 - n.y0 < 1e-3) return null;
  return n;
}

// ---- background region update of the Merged view after a manual refinement ----
// The merge pipelines are whole-frame, so the update re-merges with the refined
// alignment grids (the same merge context as the result being updated) and then patches
// ONLY the refined region into the displayed payload — outside it the new merge is
// pixel-identical (same frames, same algorithm, untouched alignments). Operators
// without block-windowed support (super-resolution, frequency) take the full
// re-merge path and also adopt the fresh diagnostics (SR Weights/Contributions/
// Flow follow the refinement). The inspector defers the request until the Merged
// tab is viewed; updates never blank the preview.

function unionSensorRects(a, b) {
  if (!a) return b;
  if (!b) return a;
  return { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) };
}

/** Inspector callback: queue a region update; false when there is no merged result. */
function requestMergedRegionUpdate(rect) {
  if (!inspector || !inspector.mergedResult) return false;
  remergePending = unionSensorRects(remergePending, rect);
  pumpMergedRegionUpdate();
  return true;
}

/** Start the queued region update when nothing else is using the GPU pipeline. */
function pumpMergedRegionUpdate() {
  if (decoding || processing || !remergePending || !inspector || !inspector.mergedResult) return;
  const rect = remergePending;
  remergePending = null;
  runMergedRegionUpdate(rect);
}

async function runMergedRegionUpdate(rect) {
  processing = true;
  updateActionButton(); // disabled while the region re-merge runs
  try {
    if (lastMergeContext?.cropRoi) {
      log('Not updating the Merged view after the refinement: the merge was a crop — merge again to apply the fix.');
      return;
    }
    const reuse = inspectionReuse ? inspectionReuse() : null;
    if (!reuse || reuse.reason) {
      log(`Not updating the Merged view after the refinement: ${reuse?.reason ?? 'no inspection alignment available'} — merge manually to apply the fix.`);
      return;
    }
    const ctx = lastMergeContext;
    if (!ctx) return;
    // Block-windowed re-merge where the operator supports it (spatial and
    // LK-Reloaded dispatch compute only inside the rect; the payload is
    // full-size and only the rect is patched below). Other operators keep
    // the full re-merge. Slight expansion guards tile-boundary effects.
    const blockSupported = ctx.plan?.merge === 'spatial-pairwise' || ctx.plan?.merge === 'lkr-hqs';
    const blockRect = blockSupported
      ? {
        x0: Math.max(0, rect.x0 - 32), y0: Math.max(0, rect.y0 - 32),
        x1: rect.x1 + 32, y1: rect.y1 + 32,
      }
      : null;
    log(`Updating the Merged view in the refined region (x ${rect.x0}–${rect.x1}, y ${rect.y0}–${rect.y1}) — re-merging ${ctx.frameIndices.length} frames with the refined alignment (${ctx.algorithm})${blockRect ? ' (block-windowed)' : ''}…`);
    const t0 = performance.now();
    const fresh = await computeMergedPayload({ frameIndices: ctx.frameIndices, reuse, overrides: ctx, quiet: true, blockRect });
    if (!inspector || !inspector.mergedResult) return; // view disposed while re-merging
    // full re-merge (no block support): fresh diagnostics are complete + consistent,
    // adopt them with the patched pixels; block-windowed: diagnostics outside the
    // rect were never computed, so the previous merge's stay
    const patched = inspector.applyMergedPatch(rect, fresh, !blockRect);
    log(patched
      ? `Merged view updated in the refined region in ${(performance.now() - t0).toFixed(0)} ms — the DNG download still reflects the last full merge (re-merge to refresh it).`
      : 'Merged-view region update produced a mismatched result — keeping the previous merge.');
  } catch (err) {
    log(`ERROR updating the Merged view: ${err.message}`);
    console.error(err);
  } finally {
    processing = false;
    updateActionButton();
    pumpMergedRegionUpdate(); // another refinement may have queued an update meanwhile
  }
}

// frameIndices: optional list of indices into loadedFrames to merge (inspector selection);
// defaults to every loaded frame. The reference is the inspection's reference when merging
// with alignment reuse, otherwise the center frame of the merged list (Burst Photo default).
async function processBurst(frameIndices = null, { reuse = null, returnToInspector = false, cropRoi = null } = {}) {
  // Blocked only while inspecting with NO live inspector: such a merge would
  // capture returnToInspector=false and hijack the pane to the minimal
  // merged view. The auto-merge launches from inside runInspection after the
  // inspector is created, so it passes (inspector non-null).
  if (decoding || processing || (inspecting && !inspector)) {
    log('Still working — wait for the current operation to finish first.');
    return null;
  }
  if (loadedFrames.length < 2) return null;
  const indices = frameIndices && frameIndices.length >= 2
    ? frameIndices
    : loadedFrames.map((_, i) => i);
  if (indices.length < 2) {
    log('At least 2 frames must be selected to merge.');
    return;
  }
  const tAll = performance.now(); // wall time of the whole merge (for the final summary)
  processing = true;
  setMergeRetryAvailable(false); // a fresh attempt supersedes a previous failure's Re-merge offer
  // let background calibration finish first: it allocates full-frame planes
  // on the inspector's own GPU device — running it concurrently with the
  // merge doubles the live GPU working set (fatal on iOS)
  try { await inspector?.session?.whenCalibrationIdle?.(); } catch { /* older session shape */ }
  // reclaim the inspector's full-res image caches before allocating the
  // merge's GPU buffers (peak memory is what kills iOS tabs mid-merge)
  try { inspector?.session?.releaseImageCaches?.(); } catch { /* older session shape */ }
  updateActionButton(); // disabled while merging
  if (!inspectorPane.hidden || !mergedPane.hidden) {
    // A fresh merge launched from the inspector/merged pane restarts the
    // bar at the merge slice (the auto-merge right after inspection does
    // NOT come through here — its bar continues from the inspect slice).
    resetProgress(stageProgress('alignMerge', 0));
    showPane('progress');
  }
  try {
    const payload = await computeMergedPayload({ frameIndices: indices, reuse, cropRoi });
    payload.wallMs = performance.now() - tAll;
    // stamp the effective write-time compression so the action-button dirty
    // check notices a later toggle (only meaningful for linear output)
    const compression = payload.linear ? linearCompression() : 'none';
    const jxlQuality = compression === 'jxl' ? jxlQualitySetting() : null;
    payload.mergeContext.compression = compression;
    payload.mergeContext.jxlQuality = jxlQuality;
    payload.mergeContext.linear = !!payload.linear;
    lastMergeContext = payload.mergeContext;

    // ---- DNG output (metadata follows Google's HDR+ convention) ----
    setProgress(stageProgress('dng', 0), 'writing DNG');
    const tDng = performance.now();
    const dngMeta = {
      width: payload.width,
      height: payload.height,
      blackLevel: payload.blackLevel,
      linear: payload.linear,
      whiteLevel: payload.whiteLevel,
      cfa: payload.cfa,
      colorMatrix: payload.colorMatrix,
      whiteBalance: payload.whiteBalance,
      whiteBalanceApplied: payload.whiteBalanceApplied,
      orientation: payload.orientation,
      make: payload.make,
      model: payload.model,
      exif: payload.exif,
    };
    let blob;
    let dngBytes = null;
    let dngSize;
    if (payload.outputFile) {
      // streamed output: pixels live in OPFS; assemble the DNG as
      // [header, rawFile] without materializing either in JS
      const rawTempHandle = frameCacheDir
        ? await frameCacheDir.getFileHandle('sr-raw.bin', { create: true })
        : null;
      blob = await writeDNGFromOpfs(payload.outputFile, dngMeta, { compression, jxlQuality, rawTempHandle });
      dngSize = blob.size;
    } else {
      dngBytes = await writeDNG(payload.pixels, dngMeta, { compression, jxlQuality });
      dngSize = dngBytes.length;
      blob = new Blob([dngBytes], { type: 'image/x-adobe-dng' });
    }
    recordTiming('dng', (performance.now() - tDng) / mpScaleOf((payload.width * payload.height) / 1e6));
    const rawMB = (((payload.pixels ? payload.pixels.length : payload.width * payload.height * (payload.linear ? 3 : 1))) * 2 / 1e6).toFixed(1);
    const compressionLabel = compression === 'ljpeg' ? `, LJPEG-compressed from ${rawMB} MB raw`
      : compression === 'jxl' ? `, JPEG XL-compressed (lossy, ${jxlQualityLabel(jxlQuality)} quality) from ${rawMB} MB raw`
      : compression === 'jxl-lossless' ? `, JPEG XL-compressed (lossless) from ${rawMB} MB raw`
      : ', uncompressed';
    const compressionDetail = payload.linear ? ` — linear RGB (pre-demosaicked, PhotometricInterpretation 34892, ${compression === 'ljpeg' ? 'lossless-JPEG' : compression === 'jxl' ? 'lossy JPEG XL' : compression === 'jxl-lossless' ? 'lossless JPEG XL' : 'uncompressed'} raw)` : '';
    log(`DNG written in ${(performance.now() - tDng).toFixed(0)} ms (${(dngSize / 1e6).toFixed(1)} MB${payload.linear ? compressionLabel : ''})${compressionDetail}${payload.crop ? ` — crop ${payload.width}×${payload.height} of ${payload.crop.fullWidth}×${payload.crop.fullHeight} at (x ${payload.crop.x0}, y ${payload.crop.y0})` : ''}`);
    // Output name: <reference base>_<merge>[_<zoom>x]_nr<noise reduction>.dng
    // (the reference's own extension is stripped — the output is always a DNG).
    const ctx = payload.mergeContext;
    const merge = ctx.plan?.merge;
    const mergeTag = merge === 'lkr-hqs' || (!merge && ctx.algorithm === 'lkr') ? `lkr${ctx.zoom}x`
      : merge === 'sr-gather' || (!merge && payload.linear) ? `sr${ctx.zoom}x`
      : merge === 'freq-wiener' ? 'freq'
      : 'merged'; // spatial-pairwise / weighted-average
    const nr = Math.round(ctx.noiseReduction ?? 13);
    const filename = `${payload.name.replace(/\.[^./\\]+$/, '')}_${mergeTag}_nr${nr}.dng`;
    const outName = payload.crop
      ? filename.replace(/\.dng$/i, `_crop${payload.crop.x1 - payload.crop.x0}x${payload.crop.y1 - payload.crop.y0}_${payload.crop.x0}-${payload.crop.y0}.dng`)
      : filename;
    lastDngBlob = blob;
    lastDngName = outName;
    if (autoDownload?.checked) downloadBlob(blob, outName);
    // one-shot cropped merge from the action menu: the merge above existed to
    // produce this DNG — save it now unless auto-download already did
    if (croppedDownloadPending) {
      croppedDownloadPending = false;
      if (!autoDownload?.checked) {
        downloadBlob(blob, outName);
        log(`Cropped DNG saved to your downloads (${outName}).`);
      }
    }

    // hand the result to the inspection view (extra "Merged" tab) or finish on the intro
    // panel. The developed RGB preview is no longer rendered here: the Merged view
    // develops the DNG lazily (src/inspect.js) with the same flashraw chain.
    const merged = { ...payload, dngBytes, downloadName: outName };
    if (returnToInspector && inspector) {
      showPane('inspector'); // pane must be visible before the UI measures its canvas area
      inspector.setMerged(merged);
      setProgress(stageProgress('preview', 1), 'done');
      log(`Merged result added to the inspector as the "Merged" view (${(merged.wallMs / 1000).toFixed(2)} s wall)${autoDownload?.checked ? ' — DNG saved to your downloads' : ' — download it with the bottom-right button'}.`);
    } else {
      // no inspector session (bare merge): show the minimal merged-result
      // pane so the DNG is downloadable even without auto-download. The
      // full-res preview develop inside showMergedPane is the preview
      // stage's work — time it (MP-normalized) and only then complete it;
      // streamed outputs skip the develop entirely (no timing recorded).
      showPane('merged');
      setProgress(stageProgress('preview', 0.15), 'developing preview…');
      const tPreview = performance.now();
      await showMergedPane(merged);
      if (merged.pixels) recordTiming('preview', (performance.now() - tPreview) / mpScaleOf((merged.width * merged.height) / 1e6));
      setProgress(stageProgress('preview', 1), 'done');
      log(`Done in ${((performance.now() - tAll) / 1000).toFixed(2)} s (wall)${autoDownload?.checked ? ' — merged DNG saved to your downloads' : ' — the merged DNG is ready to download'}.`);
    }
    maybeAutoCollapsePanel(); // processing this stack finished with a merge
    return merged;
  } catch (err) {
    log(`ERROR: ${err.message}`);
    console.error(err);
    failProgress('failed');
    // The merge replaced the inspector/merged pane (and its merge button)
    // with the progress pane: offer Re-merge here so the failure can be
    // retried — with settings tweaked in the panel — instead of soft-locking
    // the page until a reload. (processBurst's finally re-syncs the button
    // enabled once `processing` clears.)
    setMergeRetryAvailable(true);
    croppedDownloadPending = false;
  } finally {
    processing = false;
    updateActionButton();
    pumpMergedRegionUpdate(); // a refinement queued a Merged-view update while this ran
  }
}

// ---- minimal merged-result pane (merges without an inspector session) ----
// Shows the developed full-res preview with Download / Re-process actions;
// the preview source is retained as an offscreen canvas so zoom redraws
// don't re-develop. Backing store is capped so zooming a 24 MP preview
// doesn't allocate a second full-res canvas at devicePixelRatio.
let mergedSourceCanvas = null;
let mergedZoom = 1;

async function showMergedPane(merged) {
  mergedZoom = 1;
  const n = merged.mergeContext?.frameIndices?.length ?? merged.count ?? loadedFrames.length;
  mergedTitle.textContent = merged.downloadName || 'Merged result';
  mergedInfo.textContent = `${merged.downloadName} · ${merged.width}×${merged.height} · ${n} frames · developing preview…`;
  mergedDownloadBtn.disabled = !lastDngBlob;
  try {
    if (merged.outputFile && !merged.pixels) {
      // streamed SR output lives in OPFS: a faithful in-app preview would
      // need the full developed image resident again (the memory this path
      // exists to avoid), and an approximate one isn't worth the code path.
      // The pane is download-first; clear any stale canvas from a prior result.
      mergedSourceCanvas = null;
      mergedCanvas.width = 0;
      mergedCanvas.height = 0;
      mergedInfo.textContent = `${merged.downloadName} · ${merged.width}×${merged.height} · ${n} frames · no preview for streamed merges — download the DNG to view it`;
      return;
    }
    const frame = {
      data: merged.pixels, width: merged.width, height: merged.height,
      blackLevel: merged.blackLevel, whiteLevel: merged.whiteLevel,
      cfa: merged.cfa, linear: merged.linear,
      colorMatrix: merged.colorMatrix, whiteBalance: merged.whiteBalance,
      whiteBalanceApplied: merged.whiteBalanceApplied,
      orientation: merged.orientation, make: merged.make, model: merged.model, exif: merged.exif,
    };
    const img = await developBayer(frame); // full-res preview (bilinear demosaic)
    const src = document.createElement('canvas');
    src.width = img.width; src.height = img.height;
    src.getContext('2d').putImageData(
      new ImageData(img.rgba instanceof Uint8ClampedArray ? img.rgba : new Uint8ClampedArray(img.rgba), img.width, img.height), 0, 0);
    mergedSourceCanvas = src;
    layoutMergedCanvas();
    mergedInfo.textContent = `${merged.downloadName} · ${merged.width}×${merged.height} · ${n} frames · full-res preview${merged.crop ? ` · crop ${merged.crop.x1 - merged.crop.x0}×${merged.crop.y1 - merged.crop.y0} of ${merged.crop.fullWidth}×${merged.crop.fullHeight} at (× ${merged.crop.x0}, y ${merged.crop.y0})` : ''}`;
  } catch (err) {
    console.error('merged preview development failed:', err);
    mergedInfo.textContent = `${merged.downloadName} · ${merged.width}×${merged.height} · preview unavailable (${String(err?.message ?? err).slice(0, 80)}) — the DNG itself is ready to download`;
  }
}

function layoutMergedCanvas() {
  const src = mergedSourceCanvas;
  if (!src?.width) return;
  const cw = mergedWrap.clientWidth - 24, ch = mergedWrap.clientHeight - 24;
  if (!(cw > 0) || !(ch > 0)) return;
  const fit = Math.min(cw / src.width, ch / src.height);
  const cssW = Math.max(1, Math.round(src.width * fit * mergedZoom));
  const cssH = Math.max(1, Math.round(src.height * fit * mergedZoom));
  mergedCanvas.style.width = `${cssW}px`;
  mergedCanvas.style.height = `${cssH}px`;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (cssW * cssH * dpr * dpr > 16_000_000) dpr = Math.sqrt(16_000_000 / (cssW * cssH));
  mergedCanvas.width = Math.max(1, Math.round(cssW * dpr));
  mergedCanvas.height = Math.max(1, Math.round(cssH * dpr));
  const ctx = mergedCanvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(src, 0, 0, mergedCanvas.width, mergedCanvas.height);
}

document.getElementById('mergedZoomIn').addEventListener('click', () => { mergedZoom = Math.min(8, mergedZoom * 1.5); layoutMergedCanvas(); });
document.getElementById('mergedZoomOut').addEventListener('click', () => { mergedZoom = Math.max(0.2, mergedZoom / 1.5); layoutMergedCanvas(); });
document.getElementById('mergedZoomFit').addEventListener('click', () => { mergedZoom = 1; layoutMergedCanvas(); });
mergedWrap.addEventListener('dblclick', () => { mergedZoom = 1; layoutMergedCanvas(); });
mergedDownloadBtn.addEventListener('click', () => { if (lastDngBlob) downloadBlob(lastDngBlob, lastDngName); });
document.getElementById('mergedReprocess').addEventListener('click', () => {
  processBurst(null, { reuse: null, returnToInspector: false });
});
document.getElementById('mergedNewBurst').addEventListener('click', () => { showPane('intro'); pushHashFragment(''); });
// Deferred + size-deduped like the inspector's pane observer: laying out the
// canvas synchronously inside the callback resizes scrollable content, which
// re-triggers the observer in the same frame ("ResizeObserver loop ...").
let mergedResizeQueued = false, mergedResizeSize = '';
new ResizeObserver((entries) => {
  const r = entries[0].contentRect;
  const size = `${Math.round(r.width)}x${Math.round(r.height)}`;
  if (size === mergedResizeSize || mergedResizeQueued) return;
  mergedResizeSize = size;
  mergedResizeQueued = true;
  requestAnimationFrame(() => { mergedResizeQueued = false; layoutMergedCanvas(); });
}).observe(mergedWrap);
// mouse drag-to-scroll (touch uses native overflow scrolling)
let mergedPan = null;
mergedWrap.addEventListener('pointerdown', (e) => {
  if (e.pointerType !== 'mouse' || e.button !== 0) return;
  mergedPan = { x: e.clientX, y: e.clientY, sl: mergedWrap.scrollLeft, st: mergedWrap.scrollTop };
  mergedWrap.setPointerCapture?.(e.pointerId);
});
mergedWrap.addEventListener('pointermove', (e) => {
  if (!mergedPan) return;
  mergedWrap.scrollLeft = mergedPan.sl - (e.clientX - mergedPan.x);
  mergedWrap.scrollTop = mergedPan.st - (e.clientY - mergedPan.y);
});
const endMergedPan = () => { mergedPan = null; };
mergedWrap.addEventListener('pointerup', endMergedPan);
mergedWrap.addEventListener('pointercancel', endMergedPan);

// ---- the single bottom-right action button ----
// One button for the whole merge/download flow, its label driven by comparing
// the current settings + frame selection (+ crop region) against the snapshot
// of the last completed merge (lastMergeContext + the inspector's inclusion).
// A burst reopened from a saved state has no merge/result this session, so
// runInspection seeds lastMergeContext from the loaded state's settings as
// the baseline instead — settings changes then still read "Re-process burst"
// (there is just no DNG to download until it is clicked):
//   - matches: "Download DNG" (saves the last merge's DNG)
//   - settings differ: "Re-process burst"
//   - not merged yet, or the selected frames/crop differ: "Merge M of N images"
// Merging/re-processing always runs the currently checked frames with the
// current settings (alignment reuse + crop handling as in mergeIncluded).
/** Sum of per-frame robustness-override versions: changes on every painted edit. */
function robustnessStamp() {
  return loadedFrames.reduce((sum, f) => sum + (f.robustnessOverride?.version ?? 0), 0);
}

/** Raw compression a linear DNG would be written with under the current setting. */
function linearCompression() {
  const v = dngCompression?.value;
  return v === 'none' || v === 'jxl' || v === 'jxl-lossless' ? v : 'ljpeg'; // tolerate stale/unknown saved values
}

/** Lossy JPEG XL distance multiplier from the quality select (the values are
 *  the multipliers themselves: 1 = Fast, 0.5 = Balanced, 0.25 = High (the
 *  default), 0.125 = Maximum). */
function jxlQualitySetting() {
  const v = parseFloat(document.getElementById('jxlQuality')?.value);
  return Number.isFinite(v) && v > 0 && v <= 25 ? v : JXL_QUALITY_DEFAULT;
}

const JXL_QUALITY_LABELS = new Map([[1, 'fast'], [0.5, 'balanced'], [0.25, 'high'], [0.125, 'maximum']]);
const jxlQualityLabel = (q) => JXL_QUALITY_LABELS.get(q) ?? `distance ×${q}`;

/** The JPEG XL quality select applies to the lossy mode only. */
function updateJxlQualityVisibility() {
  const row = document.getElementById('jxlQualityRow');
  if (row) row.hidden = dngCompression?.value !== 'jxl';
}

function currentSettingsSnapshot() {
  const algo = algorithmSetting();
  return {
    algorithm: algo.algorithm,
    zoom: algo.zoom,
    noiseReduction: Number(document.getElementById('noiseReduction').value),
    kernelScale: Number(document.getElementById('srKernelSize')?.value),
    tileSize: Number(document.getElementById('tileSize').value),
    searchDistance: Number(document.getElementById('searchDistance').value),
    dctPrior: document.getElementById('lkrPrior').checked,
    depthEdgePrior: document.getElementById('depthEdgePrior')?.checked ?? false,
    ...srOptionsFromUI(),
    compression: linearCompression(),
    jxlQuality: linearCompression() === 'jxl' ? jxlQualitySetting() : null,
    plan: (() => { const pl = planForCurrentSelectionOrNull(); return pl ? JSON.stringify([pl.align, pl.trust, pl.merge, pl.zoom, !!pl.affineFirst]) : null; })(),
    robustness: robustnessStamp(),
  };
}

/** Settings (only) of the last merge vs now. tile/search/dctPrior may be absent
 *  on contexts recorded before they were snapshotted — treat absent as match. */
function mergedSettingsMismatch() {
  const ctx = lastMergeContext;
  if (!ctx) return false;
  const cur = currentSettingsSnapshot();
  if (ctx.algorithm !== cur.algorithm || ctx.zoom !== cur.zoom || ctx.noiseReduction !== cur.noiseReduction) return true;
  if (ctx.tileSize !== undefined && ctx.tileSize !== cur.tileSize) return true;
  if (ctx.kernelScale !== undefined && ctx.kernelScale !== cur.kernelScale) return true;
  if (ctx.searchDistance !== undefined && ctx.searchDistance !== cur.searchDistance) return true;
  if ((ctx.algorithm === 'lkr' || ctx.plan?.merge === 'lkr-hqs') && ctx.dctPrior !== undefined && ctx.dctPrior !== cur.dctPrior) return true;
  // SR alignment/robustness regularization (srOptionsFromUI snapshot): only
  // the plans whose alignment/trust stages consume them can stale the merge —
  // the LK-refinement toggles feed sr-gather / weighted-average merges and the
  // refined-grid aligners, and the slope pair feeds the SR trust. Toggling
  // any of them under such a plan must flip Download -> Re-process burst (the
  // handlers already call updateActionButton; without this comparison the
  // button never flips).
  {
    const mergeOp = ctx.plan?.merge;
    const slopeTrustUsed = !ctx.plan || mergeOp === 'sr-gather' || mergeOp === 'weighted-average';
    // the Jacobian area factor lives only in the SR gather
    const jacobianUsed = !ctx.plan || mergeOp === 'sr-gather';
    // ?? false: a context recorded before this toggle existed ran WITH the
    // correction (disable = false), so checking the box still stales it
    if (jacobianUsed && (ctx.srDisableJacobian ?? false) !== cur.srDisableJacobian) return true;
    // HF-only gather (sr-gather only); blur kernel/timing only matter while
    // HF is on (either side), like the slope-k pair below
    if (jacobianUsed && !!ctx.srHfMerge !== !!cur.srHfMerge) return true;
    if (jacobianUsed && (ctx.srHfMerge || cur.srHfMerge)
      && ((ctx.srHfBlur ?? '4') !== String(cur.srHfBlur ?? '4') || (ctx.srHfKernel ?? 'gaussian') !== (cur.srHfKernel ?? 'gaussian')
        || (ctx.srHfWhen ?? 'before') !== (cur.srHfWhen ?? 'before')
        || !!ctx.srHfRecombine !== !!cur.srHfRecombine)) return true;
    if (slopeTrustUsed && ctx.srSlopeRobustness !== undefined && ctx.srSlopeRobustness !== cur.srSlopeRobustness) return true;
    // the slope k only matters while slope robustness is on (either side)
    if (slopeTrustUsed && (ctx.srSlopeRobustness || cur.srSlopeRobustness) && ctx.srSlopeK !== undefined && ctx.srSlopeK !== cur.srSlopeK) return true;
    // NCC scoring stales the merge under EVERY plan (unlike the toggles
    // above): pyramid searches across plans consume it — the inspection
    // grids a merge reuses (the reuse gate drops them on a mismatch, so a
    // re-merge aligns from scratch with the new scoring), fresh plain
    // pyramid alignment, affine-seeded/refined searches, and the
    // SR/LKR/weighted-average pipelines. (Absent = a context recorded
    // before this toggle existed, run with NCC off: treat as match.)
    if (ctx.pyramidNcc !== undefined && ctx.pyramidNcc !== cur.pyramidNcc) return true;
    // probLK tuning sliders: only the probLK aligner consumes them.
    // Absent ctx value = merge recorded before the sliders existed, which
    // ran with the defaults — compare against the default object.
    if (ctx.plan?.align === 'pyramid+probLK') {
      const dflt = { priorVar: 4, processNoise: 0.25, confTrace0: 2e-4, sigmaScale: 1, seedAlpha: 0.6, seedIterations: 256, residualK: 3, maxLevel: 3, iterations: 2, windowSamples: 16, clampPx: 4, edgeStrength: 0, gainBias: 0, chainQ: 0, chainVelocity: true };
      if (JSON.stringify(ctx.probLKOptions ?? dflt) !== JSON.stringify(cur.probLKOptions)) return true;
    }
    // temporalPrior tuning sliders: only the temporalPrior aligner consumes them.
    if (ctx.plan?.align === 'pyramid+temporalPrior') {
      const dflt = { weight: 2 ** -1.75, sigma: 2, lk: true, velocity: true, smoothness: 0 };
      if (JSON.stringify(ctx.temporalPriorOptions ?? dflt) !== JSON.stringify(cur.temporalPriorOptions)) return true;
    }
  }
  // Depth-vs-SlimSAM edge source: only the edge-prior aligner consumes it
  // (its handler also re-inspects live, which drops the merged result).
  if (ctx.plan?.align === 'pyramid+edgePrior' && ctx.depthEdgePrior !== undefined && ctx.depthEdgePrior !== cur.depthEdgePrior) return true;
  if (ctx.linear && ctx.compression !== undefined
    && (ctx.compression !== cur.compression
      || (ctx.compression === 'jxl' && (ctx.jxlQuality ?? 1) !== (cur.jxlQuality ?? 1)))) return true; // linear-DNG compression or JPEG XL quality toggled since the merge (absent jxlQuality = the pre-preset ×1 default; Bayer output is always uncompressed)
  if (ctx.plan && cur.plan && JSON.stringify([ctx.plan.align, ctx.plan.trust, ctx.plan.merge, ctx.plan.zoom, !!ctx.plan.affineFirst]) !== cur.plan) return true;
  if (ctx.robustness !== undefined && ctx.robustness !== cur.robustness) return true; // painted overrides changed since the merge
  return false;
}

/** Frame selection of the last merge vs now. Crop merges are one-shot (the
 *  action menu's "Download cropped DNG"): the current mode always merges the
 *  full frame, so a cropped last merge counts as a selection mismatch. */
function mergedSelectionMismatch() {
  const ctx = lastMergeContext;
  if (!ctx) return false;
  const included = inspector ? inspector.includedFrames().map((f) => f.idx) : loadedFrames.map((_, i) => i);
  const mergedSet = new Set(ctx.frameIndices);
  if (included.length !== mergedSet.size || included.some((i) => !mergedSet.has(i))) return true;
  if (ctx.cropRoi) return true;
  return false;
}

function updateActionButton() {
  const included = inspector ? inspector.includedFrames().length : loadedFrames.length;
  const total = loadedFrames.length;
  const hasMerged = !!inspector?.mergedResult && !!lastMergeContext;
  // Also true for the seeded baseline of a state-reopened burst (no merged
  // result/DNG this session): a settings mismatch there reads "Re-process
  // burst" even though there is nothing to download yet. mergedSettingsMismatch
  // is false without a context, so this stays false for never-merged bursts.
  const settingsMismatch = mergedSettingsMismatch();
  let label, action;
  if (hasMerged && !settingsMismatch && !mergedSelectionMismatch()) {
    label = 'Download DNG';
    action = 'download';
  } else if (settingsMismatch) {
    label = 'Re-process burst';
    action = 'merge';
  } else {
    label = `Merge ${included} of ${total} images`;
    action = 'merge';
  }
  actionBtn.textContent = label;
  actionBtn.dataset.action = action;
  // `inspecting && !inspector`: once the inspector exists (alignment done,
  // AF-area detection still finishing) a merge can safely launch from it.
  actionBtn.disabled = decoding || processing || (inspecting && !inspector)
    || (action === 'merge' && included < 2)
    || (action === 'download' && !lastDngBlob);
  actionBtn.title = action === 'download'
    ? 'Download the merged DNG (settings and selected images match the last merge)'
    : settingsMismatch
      ? 'Settings have changed since the last merge — re-run it with the current settings'
      : included < 2
        ? 'Select at least 2 images to merge'
        : 'Merge the checked images with the current settings';
  // the ▾ menu's forced re-process item: unlike the main button it merges
  // even in the clean "Download DNG" state (where the main button only
  // downloads) — the escape hatch for re-running with unchanged settings.
  // In the Merge/Re-process states it simply duplicates the main button.
  actionReprocess.disabled = decoding || processing || (inspecting && !inspector) || included < 2;
  actionReprocess.title = included < 2
    ? 'Select at least 2 images to merge'
    : 'Re-run the merge with the current settings, even if they match the last merge';
  // the ▾ menu's cropped-DNG item: usable whenever a subject area exists
  const roi = inspector?.subjectRoi ?? null;
  actionDownloadCropped.disabled = decoding || processing || !roi || included < 2;
  actionDownloadCropped.title = roi
    ? 'Merge just the subject area and download the cropped DNG (the inspection alignment is not reused)'
    : 'Drag a box on the image (or “Set subject from autofocus point”) to choose the crop region';
  syncProgressFailureButtons(); // keep a failed merge's Re-merge offer enabled/disabled with the busy flags
}

actionBtn.addEventListener('click', () => {
  if (actionBtn.dataset.action === 'download') {
    if (lastDngBlob) downloadBlob(lastDngBlob, lastDngName);
    return;
  }
  processBurst(inspector ? inspector.includedFrames().map((f) => f.idx) : null,
    { reuse: inspectionReuse ? inspectionReuse() : null, returnToInspector: !!inspector });
});

// The progress pane's failure actions: a failed merge leaves the user on the
// progress pane (the inspector/merged pane and its merge button are hidden),
// so Re-merge retries from here with the CURRENT settings/selection — the
// same selection + alignment reuse the inspector's button would use, but
// always merging (never its Download state: after a cropped-merge failure,
// say, this must re-merge rather than download the previous DNG). Back
// returns to the pane the merge was launched from, to adjust the selection
// (or download the previous result) before trying again.
progressRemergeBtn?.addEventListener('click', () => {
  if (decoding || processing || inspecting) return;
  const included = inspector ? inspector.includedFrames().map((f) => f.idx) : null;
  if (included && included.length < 2) {
    log('At least 2 frames must be selected to merge.');
    return;
  }
  log(included
    ? `Re-merging ${included.length} of ${loadedFrames.length} images with the current settings…`
    : 'Re-merging with the current settings…');
  resetProgress(stageProgress('alignMerge', 0)); // restart the bar at the merge slice (processBurst only resets from the inspector/merged pane, both hidden here)
  showPane('progress');
  processBurst(included, { reuse: inspectionReuse ? inspectionReuse() : null, returnToInspector: !!inspector });
});
progressBackBtn?.addEventListener('click', () => {
  if (inspector) showPane('inspector');
  else if (lastDngBlob) showPane('merged');
});

// ---- the action button's ▾ menu ----
// Two items: "Re-process burst" — a forced merge with the current settings,
// offered even in the clean "Download DNG" state where the main button only
// downloads (no setting changed to flip it to "Re-process burst") — and
// "Download cropped DNG", a one-shot merge of just the subject area (drawn
// with the inspector's subject tools) whose DNG downloads as soon as the
// merge finishes.
const closeActionMenu = () => {
  actionMenu.hidden = true;
  actionMenuBtn.setAttribute('aria-expanded', 'false');
};
actionMenuBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  actionMenu.hidden = !actionMenu.hidden;
  actionMenuBtn.setAttribute('aria-expanded', String(!actionMenu.hidden));
});
document.addEventListener('click', (e) => {
  if (!actionMenu.hidden && !e.target.closest('#actionSplit')) closeActionMenu();
});

/** True when lastDngBlob is exactly the cropped merge the menu would re-run
 *  (same settings, same frames, same region) — it can download as-is. */
function croppedMergeMatchesCurrent(roi) {
  const ctx = lastMergeContext;
  if (!lastDngBlob || !ctx?.cropRoi) return false;
  if (mergedSettingsMismatch()) return false;
  const included = inspector ? inspector.includedFrames().map((f) => f.idx) : loadedFrames.map((_, i) => i);
  const mergedSet = new Set(ctx.frameIndices);
  if (included.length !== mergedSet.size || included.some((i) => !mergedSet.has(i))) return false;
  const c = ctx.cropRoi;
  return c.x0 === roi.x0 && c.y0 === roi.y0 && c.x1 === roi.x1 && c.y1 === roi.y1;
}

function downloadCroppedDng() {
  const roi = inspector?.subjectRoi ?? null;
  if (!roi) {
    log('No subject area — drag a box on the image (or use “Set subject from autofocus point”) first.');
    return;
  }
  if (decoding || processing) {
    log('Still working — wait for the current operation to finish first.');
    return;
  }
  const included = inspector ? inspector.includedFrames().map((f) => f.idx) : null;
  if (included && included.length < 2) {
    log('At least 2 images must be checked to merge.');
    return;
  }
  if (croppedMergeMatchesCurrent(roi)) {
    downloadBlob(lastDngBlob, lastDngName);
    return;
  }
  croppedDownloadPending = true;
  log('Merging the subject area only — the cropped DNG downloads when the merge finishes.');
  processBurst(included, { reuse: null, returnToInspector: true, cropRoi: roi });
}

actionDownloadCropped.addEventListener('click', () => {
  closeActionMenu();
  downloadCroppedDng();
});

// Forced re-process: always merges with the current settings/selection —
// in particular in the clean "Download DNG" state, where the main button
// only downloads and nothing has changed to flip it to "Re-process burst".
// (In the Merge/Re-process states this just duplicates the main button.)
actionReprocess.addEventListener('click', () => {
  closeActionMenu();
  if (decoding || processing || (inspecting && !inspector)) {
    log('Still working — wait for the current operation to finish first.');
    return;
  }
  const included = inspector ? inspector.includedFrames().map((f) => f.idx) : null;
  if (included && included.length < 2) {
    log('At least 2 images must be checked to merge.');
    return;
  }
  processBurst(included,
    { reuse: inspectionReuse ? inspectionReuse() : null, returnToInspector: !!inspector });
});

// ---- persisted settings ----
// The user-facing controls survive a page refresh: every change is written
// to localStorage and the saved values are restored at startup (falling back to
// the HTML defaults on the first visit or when the entry is corrupted).
// ADDING A SETTING? See the checklist comment above the toggles in index.html
// — in particular mergedSettingsMismatch() below must compare the new value
// (stored in mergeContext) or the bottom-right button never flips from
// "Download DNG" to "Re-process burst" when the setting changes post-merge.
const SETTINGS_KEY = 'burst-photo-web-settings-v1';
const SETTING_IDS = ['mergeAlgorithm', 'noiseReduction', 'tileSize', 'searchDistance', 'inspectFirst', 'autoDownload', 'dngCompression', 'jxlQuality', 'lkrPrior', 'debugViews', 'scrollToZoom', 'planAlign', 'planAffineFirst', 'planTrust', 'planMerge', 'planZoom', 'refMode', 'segmentSubject', 'depthEdgePrior', 'burstMinFrames', 'srKernelSize', 'srSlopeRobustness', 'srSlopeK', 'srDisableJacobian', 'srHfMerge', 'srHfBlur', 'srHfKernel', 'srHfWhen', 'srHfRecombine', 'pyramidNcc', 'probPriorVar', 'probProcessNoise', 'probConfTrace0', 'probSigmaScale', 'probSeedAlpha', 'probSeedIters', 'probResidualK', 'probMaxLevel', 'probIters', 'probWindowSamples', 'probClampPx', 'probEdgeStrength', 'probGainBias', 'probChainQ', 'probChainVelocity', 'tpWeight', 'tpSigma', 'tpLK', 'tpVelocity', 'tpSpatialSmoothness'];

function loadSettings() {
  let saved;
  try {
    saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}');
  } catch {
    saved = {}; // corrupted entry — keep the HTML defaults
  }
  if (!saved || typeof saved !== 'object') saved = {};
  // migration: the compression checkbox became a dropdown (uncompressed /
  // lossless / lossy) — an unchecked checkbox meant 'none'
  if (saved.compressDng === false && saved.dngCompression === undefined) {
    saved.dngCompression = 'none';
    delete saved.compressDng;
  }
  // migration: the affineSeed aligners became 'pyramid' + the affine-first checkbox
  if (saved.planAlign === 'pyramid+affineSeed' || saved.planAlign === 'pyramid+affineSeedGPU') {
    saved.planAlign = 'pyramid';
    saved.planAffineFirst = true;
  }
  for (const id of SETTING_IDS) {
    const el = document.getElementById(id);
    const value = saved[id];
    if (!el || value === undefined) continue;
    if (el.type === 'checkbox') {
      el.checked = value === true;
    } else if (el.type === 'range' || el.type === 'number') {
      const num = Number(value);
      if (Number.isFinite(num)) el.value = String(num); // the input clamps to its range
    } else if ([...el.options].some((o) => o.value === value)) {
      el.value = value; // ignore values that no longer exist among the options
    }
  }
}

// SR alignment regularization toggles (settings checkboxes -> merge options).
// `overrides` (a previous merge's context, for region-update re-merges) wins
// per key: those re-merges must reproduce the last merge's settings, not
// whatever the toggles show now.
// probLK tuning sliders -> probLKOptions object consumed by
// computeRoundedRefinedGrids (inspector display + every merge branch).
// Log-scale sliders store exponents; defaults reproduce PROB_LK_* exactly.
function probLKOptionsFromUI(overrides = null) {
  if (overrides?.probLKOptions !== undefined) return overrides.probLKOptions;
  const num = (id, dflt) => {
    const v = Number(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : dflt;
  };
  return {
    priorVar: 2 ** num('probPriorVar', 2),
    processNoise: 2 ** num('probProcessNoise', -2),
    confTrace0: 10 ** num('probConfTrace0', -3.7),
    sigmaScale: 2 ** num('probSigmaScale', 0),
    seedAlpha: num('probSeedAlpha', 0.6),
    seedIterations: Math.round(2 ** num('probSeedIters', 8)),
    residualK: num('probResidualK', 3),
    maxLevel: Math.round(num('probMaxLevel', 3)),
    iterations: Math.round(num('probIters', 2)),
    windowSamples: Math.round(num('probWindowSamples', 16)),
    clampPx: 2 ** num('probClampPx', 2),
    edgeStrength: num('probEdgeStrength', 1),
    chainQ: num('probChainQ', -5) <= -5 ? 0 : 2 ** num('probChainQ', -5),
    chainVelocity: document.getElementById('probChainVelocity')?.checked ?? true,
    gainBias: num('probGainBias', 0),
  };
}

// temporalPrior tuning controls -> temporalPriorOptions consumed by
// computeRoundedRefinedGrids. Log-scale sliders store exponents;
// defaults reproduce TEMPORAL_PRIOR_* in temporalPrior.js exactly.
function temporalPriorOptionsFromUI(overrides = null) {
  if (overrides?.temporalPriorOptions !== undefined) return overrides.temporalPriorOptions;
  const num = (id, dflt) => {
    const v = Number(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : dflt;
  };
  return {
    weight: 2 ** num('tpWeight', -1.75),
    sigma: 2 ** num('tpSigma', 1),
    lk: document.getElementById('tpLK')?.checked ?? true,
    velocity: document.getElementById('tpVelocity')?.checked ?? true,
    smoothness: num('tpSpatialSmoothness', 0),
  };
}

function srOptionsFromUI(overrides = null) {
  const on = (id) => document.getElementById(id)?.checked ?? false;
  const pick = (key, id) => overrides?.[key] !== undefined ? overrides[key] : on(id);
  return {
    pyramidNcc: pick('pyramidNcc', 'pyramidNcc'),
    srSlopeRobustness: pick('srSlopeRobustness', 'srSlopeRobustness'),
    srSlopeK: overrides?.srSlopeK !== undefined ? overrides.srSlopeK : Number(document.getElementById('srSlopeK')?.value ?? 0.1),
    srDisableJacobian: pick('srDisableJacobian', 'srDisableJacobian'),
    srHfMerge: pick('srHfMerge', 'srHfMerge'),
    srHfBlur: overrides?.srHfBlur !== undefined ? overrides.srHfBlur : (document.getElementById('srHfBlur')?.value ?? '4'),
    srHfKernel: overrides?.srHfKernel !== undefined ? overrides.srHfKernel : (document.getElementById('srHfKernel')?.value ?? 'gaussian'),
    srHfWhen: overrides?.srHfWhen !== undefined ? overrides.srHfWhen : (document.getElementById('srHfWhen')?.value ?? 'before'),
    srHfRecombine: pick('srHfRecombine', 'srHfRecombine'),
    probLKOptions: probLKOptionsFromUI(overrides),
    temporalPriorOptions: temporalPriorOptionsFromUI(overrides),
  };
}

function saveSettings() {
  try {
    const settings = {};
    for (const id of SETTING_IDS) {
      const el = document.getElementById(id);
      if (!el) continue;
      settings[id] = el.type === 'checkbox' ? el.checked : el.value;
    }
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // storage unavailable (e.g. private mode) — settings just don't persist
  }
}

/** The LK-Reloaded DCT-prior checkbox only exists for LK-Reloaded merges;
 *  likewise the SR kernel-size select only exists for Wronski gather merges
 *  (the sr preset, or a Custom plan whose merge is sr-gather), the
 *  Depth-edge prior checkbox only exists for the pyramid+edgePrior aligner,
 *  and the HF blur/kernel/timing/recombine controls only exist while the
 *  SR high-frequency-only merge is checked. */
function updateLkrPriorVisibility() {
  const sel = document.getElementById('mergeAlgorithm')?.value;
  // the custom-plan selects are split across the Alignment/Robustness/Merge
  // sections (one .planControl wrapper each) — show/hide them together
  for (const pc of document.querySelectorAll('.planControl')) pc.hidden = sel !== 'custom';
  const depthEdgePriorWrap = document.getElementById('depthEdgePriorWrap');
  if (depthEdgePriorWrap) depthEdgePriorWrap.hidden = effectiveAligner() !== 'pyramid+edgePrior';
  const probLKControls = document.getElementById('probLKControls');
  if (probLKControls) probLKControls.hidden = effectiveAligner() !== 'pyramid+probLK';
  const temporalPriorControls = document.getElementById('temporalPriorControls');
  if (temporalPriorControls) temporalPriorControls.hidden = effectiveAligner() !== 'pyramid+temporalPrior';
  const hfOn = !!document.getElementById('srHfMerge')?.checked;
  for (const id of ['srHfBlurWrap', 'srHfKernelWrap', 'srHfWhenWrap', 'srHfRecombineWrap']) {
    const wrap = document.getElementById(id);
    if (wrap) wrap.hidden = !hfOn;
  }
  const isLkr = sel === 'custom'
    ? document.getElementById('planMerge')?.value === 'lkr-hqs'
    : algorithmSetting().algorithm === 'lkr';
  const lkrPriorWrap = document.getElementById('lkrPriorWrap');
  if (lkrPriorWrap) lkrPriorWrap.hidden = !isLkr;
  const isSrGather = sel === 'custom'
    ? document.getElementById('planMerge')?.value === 'sr-gather'
    : algorithmSetting().algorithm === 'sr';
  const srKernelWrap = document.getElementById('srKernelWrap');
  if (srKernelWrap) srKernelWrap.hidden = !isSrGather;
}

loadSettings();
void renderRecents();
// Reloading (or arriving) with a #burst=/#dir= fragment reopens that
// burst/folder best-effort (granted handles silently; otherwise deferred
// to the first click — see deferHashRestore).
if (parseHashFragment()) void navigateFromHash({ initial: true });
// The last non-custom preset selected (seeded from the restored select, or
// 'fast' when the restored state is Custom): switching to Custom seeds the
// advanced selects from this preset's plan (see the mergeAlgorithm change
// handler below), so Custom starts from what the user just had.
let lastPresetAlgorithm = (() => {
  const v = document.getElementById('mergeAlgorithm')?.value;
  return v && v !== 'custom' ? v : 'fast';
})();
function seedCustomSelectsFromPreset(value) {
  const algo = algorithmSettingForValue(value);
  let plan;
  try { plan = planForAlgorithm(algo.algorithm, algo.zoom); } catch { return; }
  const set = (id, v) => {
    const el = document.getElementById(id);
    if (el && [...el.options].some((o) => o.value === String(v))) el.value = String(v);
  };
  set('planAlign', plan.align);
  set('planTrust', plan.trust);
  set('planMerge', plan.merge);
  set('planZoom', plan.zoom);
}
updateLkrPriorVisibility(); // in case a saved LK-Reloaded algorithm was restored
updateJxlQualityVisibility(); // in case a saved Lossy compression was restored
for (const id of ['noiseReduction', 'tileSize', 'searchDistance', 'mergeAlgorithm', 'planAlign', 'planAffineFirst', 'planTrust', 'planMerge', 'planZoom', 'srKernelSize']) {
  document.getElementById(id)?.addEventListener('change', () => {
    // Custom (advanced)… inherits the Alignment/Trust/Merge/Zoom of the
    // preset it was just switched from — seed BEFORE the handlers below
    // read the plan (persist, inspector context, LKR visibility).
    if (id === 'mergeAlgorithm') {
      const sel = document.getElementById('mergeAlgorithm').value;
      if (sel === 'custom') seedCustomSelectsFromPreset(lastPresetAlgorithm);
      else lastPresetAlgorithm = sel;
    }
    saveSettings();
    updateLkrPriorVisibility();
    updateActionButton(); // settings may no longer match the last merge
    // an open inspector's Robustness view mirrors the merge settings live
    if (inspector) {
      const algo = algorithmSetting();
      inspector.setMergeContext({ algorithm: algo.algorithm, noiseReduction: Number(document.getElementById('noiseReduction').value), plan: planForCurrentSelectionOrNull(), srOptions: srOptionsFromUI() });
    }
    // The Alignment view shows the INSPECTION grids: toggling the
    // edge-prior / SlimSAM-embedding aligner — or the global-affine-first
    // checkbox, which switches the session grids between plain-pyramid and
    // affine-seeded — after loading must re-run the inspection (same
    // reference, user state carried over) or the view silently keeps showing
    // the previous session alignment. Session.edgeMap / Session.slimSamEmb /
    // Session.seededSessionAlign record which providers the current grids used.
    if (id === 'planAlign') void ensureProbLKEdgeMap();
    if ((id === 'planAlign' || id === 'planAffineFirst') && inspector && loadedFrames.length >= 2) {
      const planNow = planForCurrentSelectionOrNull();
      if (planNow) {
        const alignKind = (a) => (a === 'pyramid+edgePrior' ? 'edge' : a === 'pyramid+slimsamEmb' ? 'slim' : 'plain');
        const nowKind = alignKind(effectiveAligner());
        const wasKind = inspector.session.edgeMap ? 'edge' : inspector.session.slimSamEmb ? 'slim' : 'plain';
        const nowSeeded = !!planNow.affineFirst;
        const wasSeeded = !!inspector.session.seededSessionAlign;
        if (nowKind !== wasKind || nowSeeded !== wasSeeded) {
          void redesignateReference(inspector.session.refIdx,
            nowSeeded ? 'global affine first selected'
              : nowKind === 'edge' ? 'semantic edge-prior aligner selected'
                : nowKind === 'slim' ? 'SlimSAM-embedding aligner selected'
                  : 'plain pyramid aligner selected');
        }
      }
    }
  });
}
// Depth edges feed the same inspection alignment when the edge-prior
// aligner is selected (depth-only in that mode): toggling re-inspects
// (same reference) so the view reflects the newly selected source.
document.getElementById('depthEdgePrior')?.addEventListener('change', () => {
  saveSettings();
  updateActionButton(); // an edge-prior merge stales when the edge source changes
  if (inspector && loadedFrames.length >= 2
    && effectiveAligner() === 'pyramid+edgePrior') {
    void redesignateReference(inspector.session.refIdx, 'depth-edge prior toggled');
  }
});
// The DCT prior changes the LK-Reloaded result: persist + refresh the button.
document.getElementById('lkrPrior')?.addEventListener('change', () => {
  saveSettings();
  updateActionButton();
});
// Compression only changes the written bytes, not the merge itself: persist +
// refresh the button, so changing it after a linear merge flips Download ->
// Re-process burst instead of silently re-downloading the old blob.
document.getElementById('dngCompression')?.addEventListener('change', () => {
  updateJxlQualityVisibility();
  saveSettings();
  updateActionButton();
});
// Lossy JPEG XL quality: same deal — bytes-only change, stale-marks a lossy merge.
document.getElementById('jxlQuality')?.addEventListener('change', () => {
  saveSettings();
  updateActionButton();
});
// Contribution/Weights/Σ Weights are debug views: gate them live on the inspector.
document.getElementById('debugViews')?.addEventListener('change', (e) => {
  saveSettings();
  inspector?.setDebugViews(e.target.checked);
});
// Wheel-over-image zoom vs natural scroll (trackpad pinch always zooms).
document.getElementById('scrollToZoom')?.addEventListener('change', (e) => {
  saveSettings();
  inspector?.setScrollToZoom(e.target.checked);
});
// "Inspect alignment first" and "Auto-download when done" only affect the flow,
// not the result, so they persist without changing the action button state.
for (const el of [inspectFirst, autoDownload]) {
  el?.addEventListener('change', saveSettings);
}
// The "Reference frame" mode only affects the NEXT burst load's default
// reference (an open inspection keeps the reference it was aligned against —
// change it there with "Make reference"), so it just persists.
document.getElementById('refMode')?.addEventListener('change', saveSettings);
document.getElementById('segmentSubject')?.addEventListener('change', saveSettings);

const syncNoiseReductionLabel = () => {
  const el = document.getElementById('noiseReduction');
  const lab = document.getElementById('noiseReductionVal');
  if (el && lab) lab.textContent = String(Math.round(Number(el.value) || 0));
};
document.getElementById('noiseReduction')?.addEventListener('input', () => {
  syncNoiseReductionLabel();
  updateActionButton(); // flip to Re-process live while dragging (change commits the inspector context)
});
syncNoiseReductionLabel();

const syncSlopeKLabel = () => {
  const el = document.getElementById('srSlopeK');
  const lab = document.getElementById('srSlopeKVal');
  if (el && lab) lab.textContent = Number(el.value).toFixed(2);
};
document.getElementById('srSlopeK')?.addEventListener('input', () => {
  syncSlopeKLabel();
  updateActionButton(); // flip to Re-process live while dragging (change commits the inspector context)
});
syncSlopeKLabel();

// probLK tuning sliders: label shows the actual (de-logged) value.
const PROB_SLIDER_LABELS = {
  probPriorVar: (v) => String(Number((2 ** v).toPrecision(3))),
  probProcessNoise: (v) => String(Number((2 ** v).toPrecision(3))),
  probConfTrace0: (v) => (10 ** v).toExponential(1),
  probSigmaScale: (v) => String(Number((2 ** v).toPrecision(3))),
  probSeedAlpha: (v) => v.toFixed(2),
  probSeedIters: (v) => String(Math.round(2 ** v)),
  probResidualK: (v) => v.toFixed(1),
  probMaxLevel: (v) => String(Math.round(v)),
  probIters: (v) => String(Math.round(v)),
  probWindowSamples: (v) => String(Math.round(v)),
  probClampPx: (v) => String(Number((2 ** v).toPrecision(3))),
  probEdgeStrength: (v) => v.toFixed(2),
  probChainQ: (v) => v <= -5 ? 'off' : String(Number((2 ** v).toPrecision(3))),
  probGainBias: (v) => v.toFixed(2),
};
const syncProbLKLabels = () => {
  for (const [id, fmt] of Object.entries(PROB_SLIDER_LABELS)) {
    const el = document.getElementById(id);
    const lab = document.getElementById(id + 'Val');
    if (el && lab) lab.textContent = fmt(Number(el.value));
  }
};
for (const id of Object.keys(PROB_SLIDER_LABELS)) {
  document.getElementById(id)?.addEventListener('input', () => {
    syncProbLKLabels();
document.getElementById('probEdgeStrength')?.addEventListener('change', () => { void ensureProbLKEdgeMap(); });
document.getElementById('tpSpatialSmoothness')?.addEventListener('change', () => { void ensureProbLKEdgeMap(); });
    updateActionButton(); // flip to Re-process live while dragging
  });
}
syncProbLKLabels();

// temporalPrior tuning sliders: label shows the actual (de-logged) value.
const TP_SLIDER_LABELS = {
  tpWeight: (v) => String(Number((2 ** v).toPrecision(3))),
  tpSigma: (v) => String(Number((2 ** v).toPrecision(3))),
  tpSpatialSmoothness: (v) => v.toFixed(2),
};
const syncTemporalPriorLabels = () => {
  for (const [id, fmt] of Object.entries(TP_SLIDER_LABELS)) {
    const el = document.getElementById(id);
    const lab = document.getElementById(id + 'Val');
    if (el && lab) lab.textContent = fmt(Number(el.value));
  }
};
for (const id of Object.keys(TP_SLIDER_LABELS)) {
  document.getElementById(id)?.addEventListener('input', () => {
    syncTemporalPriorLabels();
    updateActionButton(); // flip to Re-process live while dragging
  });
}
syncTemporalPriorLabels();

// probLK edge conditioning switched on after load (aligner change or
// strength 0 -> >0): fetch the SlimSAM edge map for the session
// reference lazily and invalidate display grids so the Warped/Alignment
// views pick it up without a reload. Failure leaves plain probLK.
let probEdgeFetchInflight = false;
async function ensureProbLKEdgeMap() {
  if (!inspector || probEdgeFetchInflight) return;
  const alignerNow = effectiveAligner();
  if (alignerNow === 'pyramid+probLK') {
    if (probLKOptionsFromUI().edgeStrength <= 0) return;
  } else if (alignerNow === 'pyramid+temporalPrior') {
    if (!(temporalPriorOptionsFromUI().smoothness > 0)) return;
  } else return;
  const session = inspector.session;
  if (session.probLKEdgeMap || session.edgeMap) return;
  const refFrame = loadedFrames[session.refIdx];
  if (!refFrame?.data) return;
  probEdgeFetchInflight = true;
  try {
    const m = await computeEdgeMap(refFrame, { useDepth: false });
    if (m && inspector?.session === session) {
      session.probLKEdgeMap = m;
      session._invalidateDisplayGrids();
      log(`SlimSAM edge map for probLK prior conditioning: ${m.width}×${m.height} — display grids refreshed.`);
      const algo = algorithmSetting();
      inspector.setMergeContext({ algorithm: algo.algorithm, noiseReduction: Number(document.getElementById('noiseReduction').value), plan: planForCurrentSelectionOrNull(), srOptions: srOptionsFromUI() });
    } else if (!m) {
      log('SlimSAM edge map unavailable — probLK prior unconditioned.');
    }
  } catch (err) {
    console.warn('probLK edge map fetch failed (plain probLK):', err?.stack ?? err);
  } finally {
    probEdgeFetchInflight = false;
  }
}

// SR regularization toggles: persist, stale-mark the merge, and refresh the
// inspector's display alignment / robustness mask live.
for (const id of ['srSlopeRobustness', 'srSlopeK', 'srDisableJacobian', 'srHfMerge', 'srHfBlur', 'srHfKernel', 'srHfWhen', 'srHfRecombine', 'pyramidNcc', 'probPriorVar', 'probProcessNoise', 'probConfTrace0', 'probSigmaScale', 'probSeedAlpha', 'probSeedIters', 'probResidualK', 'probMaxLevel', 'probIters', 'probWindowSamples', 'probClampPx', 'probEdgeStrength', 'probGainBias', 'probChainQ', 'probChainVelocity', 'tpWeight', 'tpSigma', 'tpLK', 'tpVelocity', 'tpSpatialSmoothness']) {
  document.getElementById(id)?.addEventListener('change', () => {
    saveSettings();
    updateActionButton();
    updateLkrPriorVisibility(); // HF sub-controls follow srHfMerge
    if (inspector) {
      const algo = algorithmSetting();
      inspector.setMergeContext({ algorithm: algo.algorithm, noiseReduction: Number(document.getElementById('noiseReduction').value), plan: planForCurrentSelectionOrNull(), srOptions: srOptionsFromUI() });
    }
  });
}
