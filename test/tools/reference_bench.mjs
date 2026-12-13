// Reference-selection check on a real burst: sharpness ranking (CPU) +
// trial alignment (GPU) + a head-to-head of the two full inspections
// (center vs sharp-pick): per-frame alignment roughness and calibrated
// difference, aggregated. Answers "does the sharp pick actually align
// the burst cleaner on this data?"
//
// Usage: node test/tools/reference_bench.mjs --dir "~/Downloads/untitled folder" --first 50 --count 10
// Requires: Google Chrome (headed; override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  if (!m) continue;
  // a bare flag (--afroi) must not swallow the next --flag as its value
  args[m[1]] = m[2] ?? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : true);
}
const nefDir = (args.dir || '~/Downloads').replace(/^~/, homedir());
const first = Number(args.first ?? 50);
const count = Number(args.count ?? 10);
const prefix = args.prefix || 'DSC_45';
const ext = args.ext || 'NEF';
const tileSize = Number(args.tile ?? 32);
const searchDistance = Number(args.search ?? 64);
// --roi x0,y0,x1,y1 (fractions): also score alignment variation + diff inside
// this subject region per candidate (focus can be depth-dependent: the global
// sharpest frame need not be sharpest on the subject)
// --extra 7,1: additional explicit reference indices to inspect head-to-head
// --afroi: read the AF area from the center frame's maker notes (in-browser
// exiftool), rank by ROI sharpness inside it, and run the trial with the
// center/global/ROI picks scored by subject-area roughness
const roi = args.roi ? Object.fromEntries(['x0', 'y0', 'x1', 'y1'].map((k, i) => [k, Number(String(args.roi).split(',')[i])])) : null;
const extraIdxs = args.extra ? String(args.extra).split(',').map(Number).filter((v) => Number.isInteger(v)) : [];
const afroi = !!args.afroi;
const afExpand = Number(args.afexpand ?? 0.12); // fixed scoring-box fraction (app parity); 0 = raw AF box
const maskFlag = !!args.mask; // also segment the subject (SlimSAM) and rank/trial by mask
const names = Array.from({ length: count }, (_, i) => `${prefix}${String(first + i).padStart(2, '0')}.${ext}`);

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8132;
const chromePath = process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};

const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.startsWith('/nef/')) {
      const file = join(nefDir, normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
      const st = await stat(file);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': st.size });
      createReadStream(file).pipe(res);
      return;
    }
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    if (!data) throw new Error('no data');
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch (e) {
    if (!res.headersSent) res.writeHead(404);
    res.end(String(e));
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: false,
  args: ['--window-size=900,700', '--enable-unsafe-webgpu'],
});

try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async ({ names, tileSize, searchDistance, roi, extraIdxs, afroi, afExpand, maskFlag }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { performInspection } = await import('/src/inspect.js');
    const { decodeRaw, developBayer } = await import('/src/raw.js');
    const { analyzeReferenceSharpness, sampleFrameSharpness } = await import('/src/reference_frame.js');
    const { alignmentRoughness } = await import('/src/viz.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    const frames = [];
    for (const name of names) {
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      const frame = await decodeRaw(buf, name);
      frame.sharpSamples = sampleFrameSharpness(frame);
      frames.push(frame);
    }
    const analysis = analyzeReferenceSharpness(frames);
    const centerIdx = analysis.centerIdx;
    const pickIdx = analysis.bestIdx;
    const optsBase = { tileSize, searchDistance };

    const summarize = async (session) => {
      const perFrame = [];
      for (const f of session.comparisonFrames()) {
        const r = alignmentRoughness(f.texels, session.tileInfo.w, session.tileInfo.h);
        perFrame.push({ idx: f.idx, median: r.median, p90: r.p90, score: 0.5 * (r.median + r.p90) });
      }
      await session.calibrate(null);
      const diffs = session.comparisonFrames()
        .map((f) => session.frameData.get(f.idx)?.diffMean).filter((v) => v != null);
      const med = (arr) => { const s = [...arr].filter((v) => v != null).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };
      // subject-region metrics: alignment-field variation + brightness-matched
      // diff inside the ROI (the inspector's own per-frame scores, aggregated)
      let roiAlignMedian = null, roiDiffMedian = null, roiAligns = null, roiDiffs = null;
      if (roi) {
        roiAligns = session.comparisonFrames().map((f) => session.alignmentVariation(f.idx, roi));
        roiDiffs = session.comparisonFrames().map((f) => session.roiDiffScore(f.idx, roi));
        roiAlignMedian = med(roiAligns);
        roiDiffMedian = med(roiDiffs);
      }
      return {
        perFrame,
        medianScore: med(perFrame.map((p) => p.score)),
        meanScore: perFrame.reduce((a, p) => a + p.score, 0) / Math.max(1, perFrame.length),
        medianP90: med(perFrame.map((p) => p.p90)),
        medianDiffMean: session.medianDiffMean,
        diffs,
        roiAlignMedian, roiDiffMedian, roiAligns, roiDiffs,
        alignMs: session.timings.totalMs,
      };
    };

    // 1) the trial itself (center vs sharp pick on shared probes)
    let trial = null;
    if (pickIdx !== centerIdx && frames.length > 2) {
      const sess = await performInspection(gpu, frames, { ...optsBase, refCandidates: [centerIdx, pickIdx] }, null);
      trial = { selection: sess.refSelection, refIdx: sess.refIdx, trialMs: sess.timings.trialMs };
      sess.destroy();
    }

    // 1b) AF-area ROI ranking + ROI trial (the app's auto path with --afroi)
    let afRoi = null, afAnalysis = null, afTrial = null, afMask = null, afMaskAnalysis = null, afMaskTrial = null;
    if (afroi) {
      const { detectAfAreaRoi } = await import('/src/af_area.js');
      const cBuf = await fetch(`/nef/${names[centerIdx]}`).then((r) => r.arrayBuffer());
      afRoi = await detectAfAreaRoi(names[centerIdx], new Blob([cBuf]), frames[centerIdx].sensorOrientation ?? 1);
      if (afRoi && afExpand > 0) {
        // fixed-size box (afExpand of frame per dimension) centered on the AF
        // point — app parity (fixedAfBox in af_area.js); recorded AF box size
        // is a camera setting, not subject information. 0 = raw AF box.
        const s = Math.min(afExpand, 1);
        const cx = (afRoi.x0 + afRoi.x1) / 2, cy = (afRoi.y0 + afRoi.y1) / 2;
        const x0 = Math.min(Math.max(cx - s / 2, 0), 1 - s);
        const y0 = Math.min(Math.max(cy - s / 2, 0), 1 - s);
        afRoi = { x0, y0, x1: x0 + s, y1: y0 + s };
      }
      if (afRoi) {
        const ra = analyzeReferenceSharpness(frames, { roi: afRoi });
        afAnalysis = {
          roiUsed: ra.roiUsed, bestIdx: ra.bestIdx,
          patches: ra.patchCount, informative: ra.informativePatchCount,
          scores: ra.scores.map((s) => ({ idx: s.idx, logScore: +s.logScore.toFixed(3), ratio: +s.ratio.toFixed(3) })),
        };
        if (ra.roiUsed) {
          const cands = [...new Set([centerIdx, pickIdx, ra.bestIdx])];
          if (cands.length > 1 && frames.length > 2) {
            const sess = await performInspection(gpu, frames, { ...optsBase, refCandidates: cands, roi: afRoi }, null);
            afTrial = { selection: sess.refSelection, refIdx: sess.refIdx, trialMs: sess.timings.trialMs };
            sess.destroy();
          }
        }
        // SlimSAM subject mask (app parity): segment center frame at AF point,
        // rank by mask patches, trial over the grown mask-bbox rect
        if (maskFlag) {
          const { downsampleRGBA } = await import('/src/viz.js');
          const { segmentSubject } = await import('/src/segment.js');
          const dev = await developBayer(frames[centerIdx], { demosaic: 'half-size' });
          const segW = 1024, segH = Math.max(1, Math.round(segW * dev.height / dev.width));
          const small = downsampleRGBA(dev.rgba, dev.width, dev.height, segW, segH);
          const seg = await segmentSubject(
            { rgba: small.rgba, width: segW, height: segH },
            { cx: (afRoi.x0 + afRoi.x1) / 2, cy: (afRoi.y0 + afRoi.y1) / 2, box: afRoi });
          if (seg) {
            afMask = { score: seg.score, coverage: seg.coverage, bbox: seg.bbox, device: seg.device };
            const ma = analyzeReferenceSharpness(frames, { mask: seg });
            afMaskAnalysis = {
              maskUsed: ma.maskUsed, bestIdx: ma.bestIdx, maskBbox: ma.maskBbox,
              patches: ma.patchCount, informative: ma.informativePatchCount,
              scores: ma.scores.map((s) => ({ idx: s.idx, logScore: +s.logScore.toFixed(3), ratio: +s.ratio.toFixed(3) })),
            };
            if (ma.maskUsed && frames.length > 2) {
              const b = ma.maskBbox;
              const grow = (lo, hi) => {
                const c = (lo + hi) / 2;
                let a = c - Math.max((hi - lo) / 2, 0.06), bb = c + Math.max((hi - lo) / 2, 0.06);
                if (a < 0) { bb -= a; a = 0; }
                if (bb > 1) { a -= bb - 1; bb = 1; }
                return [Math.max(0, a), Math.min(1, bb)];
              };
              const [gx0, gx1] = grow(b.x0, b.x1);
              const [gy0, gy1] = grow(b.y0, b.y1);
              const trialRoi = { x0: gx0, y0: gy0, x1: gx1, y1: gy1 };
              const cands = [...new Set([centerIdx, pickIdx, ma.bestIdx])];
              if (cands.length > 1) {
                const sess = await performInspection(gpu, frames, { ...optsBase, refCandidates: cands, roi: trialRoi }, null);
                afMaskTrial = { selection: sess.refSelection, refIdx: sess.refIdx, trialMs: sess.timings.trialMs, trialRoi };
                sess.destroy();
              }
            }
          }
        }
      }
    }

    // 2) head-to-head full inspections
    const sessCenter = await performInspection(gpu, frames, { ...optsBase, refIdx: centerIdx }, null);
    const centerSummary = await summarize(sessCenter);
    sessCenter.destroy();

    let pickSummary = null;
    if (pickIdx !== centerIdx) {
      const sessPick = await performInspection(gpu, frames, { ...optsBase, refIdx: pickIdx }, null);
      pickSummary = await summarize(sessPick);
      sessPick.destroy();
    }

    const extras = [];
    for (const idx of extraIdxs) {
      if (idx === centerIdx || idx === pickIdx || idx < 0 || idx >= frames.length) continue;
      const sess = await performInspection(gpu, frames, { ...optsBase, refIdx: idx }, null);
      extras.push({ idx, summary: await summarize(sess) });
      sess.destroy();
    }

    return {
      stage: 'done',
      adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      dims: { w: frames[0].width, h: frames[0].height, mosaic: frames[0].mosaic ?? 2 },
      analysis: {
        centerIdx, pickIdx,
        patchCount: analysis.patchCount, informative: analysis.informativePatchCount,
        scores: analysis.scores.map((s) => ({ idx: s.idx, logScore: +s.logScore.toFixed(3), ratio: +s.ratio.toFixed(3), combined: +s.combined.toFixed(3) })),
      },
      trial,
      afRoi, afAnalysis, afTrial, afExpand, afMask, afMaskAnalysis, afMaskTrial,
      center: centerSummary,
      pick: pickSummary,
      extras,
    };
  }, { names, tileSize, searchDistance, roi, extraIdxs, afroi, afExpand, maskFlag });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
  } else {
    const namesOf = (i) => names[i];
    console.log(`\nadapter: ${out.adapter} — ${out.dims.w}×${out.dims.h} mosaic ${out.dims.mosaic}`);
    console.log(`sharpness: center=f${out.analysis.centerIdx} (${namesOf(out.analysis.centerIdx)}), pick=f${out.analysis.pickIdx} (${namesOf(out.analysis.pickIdx)}), informative patches ${out.analysis.informative}/${out.analysis.patchCount}`);
    console.log('scores: ' + out.analysis.scores.map((s) => `f${s.idx} ×${s.ratio.toFixed(2)}`).join(' '));
    if (out.trial?.selection) {
      const s = out.trial.selection;
      console.log(`\ntrial (${out.trial.trialMs.toFixed(0)} ms, probes ${s.probes.join(',')}):`);
      for (const r of s.results) console.log(`  f${r.idx} (${namesOf(r.idx)}): roughness ${r.score.toFixed(3)} (probes ${r.probeScores.map((v) => v.toFixed(3)).join(', ')})`);
      console.log(`  -> ${s.switched ? `SWITCHED to f${s.refIdx}` : `kept center f${s.baselineIdx}`}`);
    }
    if (afroi) {
      console.log(`\nAF area (from center frame ${namesOf(out.analysis.centerIdx)}, fixed ${out.afExpand} box for scoring): ${out.afRoi ? JSON.stringify(out.afRoi) : 'none detected'}`);
      if (out.afAnalysis) {
        console.log(`ROI sharpness: roiUsed=${out.afAnalysis.roiUsed} pick=f${out.afAnalysis.bestIdx} (${namesOf(out.afAnalysis.bestIdx)}) patches=${out.afAnalysis.patches} informative=${out.afAnalysis.informative}`);
        console.log('  ' + out.afAnalysis.scores.map((s) => `f${s.idx} ×${s.ratio.toFixed(2)}`).join(' '));
      }
      if (out.afTrial?.selection) {
        const s = out.afTrial.selection;
        console.log(`ROI trial (${out.afTrial.trialMs.toFixed(0)} ms, probes ${s.probes.join(',')}, subject-area alignment variation):`);
        for (const r of s.results) console.log(`  f${r.idx} (${namesOf(r.idx)}): ${r.score.toFixed(3)} (probes ${r.probeScores.map((v) => v.toFixed(3)).join(', ')})`);
        console.log(`  -> ${s.switched ? `SWITCHED to f${s.refIdx} (${namesOf(s.refIdx)})` : `kept center f${s.baselineIdx}`}`);
      }
    }
    if (out.afMask || out.afMaskAnalysis) {
      console.log(`\nSubject mask (SlimSAM ${out.afMask?.device ?? '?'}${out.afMask?.score != null ? `, score ${out.afMask.score.toFixed(2)}` : ''}): ${out.afMask ? `coverage ${(out.afMask.coverage * 100).toFixed(1)}%, bbox ${JSON.stringify(out.afMask.bbox)}` : 'segmentation failed'}`);
      if (out.afMaskAnalysis) {
        console.log(`Mask sharpness: maskUsed=${out.afMaskAnalysis.maskUsed} pick=f${out.afMaskAnalysis.bestIdx} (${namesOf(out.afMaskAnalysis.bestIdx)}) patches=${out.afMaskAnalysis.patches} informative=${out.afMaskAnalysis.informative}`);
        console.log('  ' + out.afMaskAnalysis.scores.map((s) => `f${s.idx} ×${s.ratio.toFixed(2)}`).join(' '));
      }
      if (out.afMaskTrial?.selection) {
        const s = out.afMaskTrial.selection;
        console.log(`Mask-bbox trial (${out.afMaskTrial.trialMs.toFixed(0)} ms, probes ${s.probes.join(',')}, subject-area variation, rect ${JSON.stringify(out.afMaskTrial.trialRoi)}):`);
        for (const r of s.results) console.log(`  f${r.idx} (${namesOf(r.idx)}): ${r.score.toFixed(3)} (probes ${r.probeScores.map((v) => v.toFixed(3)).join(', ')})`);
        console.log(`  -> ${s.switched ? `SWITCHED to f${s.refIdx} (${namesOf(s.refIdx)})` : `kept center f${s.baselineIdx}`}`);
      }
    }
    const show = (label, sum) => {
      if (!sum) return;
      console.log(`\n${label}: medianScore=${sum.medianScore?.toFixed(3)} meanScore=${sum.meanScore?.toFixed(3)} medianP90=${sum.medianP90?.toFixed(3)} medianDiff=${sum.medianDiffMean?.toFixed(2)}`
        + (sum.roiAlignMedian != null ? ` | ROI alignVar=${sum.roiAlignMedian?.toFixed(3)} roiDiff=${sum.roiDiffMedian?.toFixed(2)}` : ''));
      console.log('  per-frame scores: ' + sum.perFrame.map((p) => `f${p.idx}:${p.score.toFixed(2)}`).join(' '));
      console.log('  per-frame diff:   ' + sum.diffs.map((d, i) => `${d?.toFixed(1)}`).join(' '));
      if (sum.roiAligns) console.log('  ROI alignVar:     ' + sum.roiAligns.map((v) => v?.toFixed(2)).join(' '));
      if (sum.roiDiffs) console.log('  ROI diff:         ' + sum.roiDiffs.map((v) => v?.toFixed(1)).join(' '));
    };
    show('full inspection vs CENTER', out.center);
    show('full inspection vs PICK', out.pick);
    for (const ex of out.extras ?? []) show(`full inspection vs EXTRA f${ex.idx} (${namesOf(ex.idx)})`, ex.summary);
    if (out.center && out.pick) {
      const pct = (a, b) => (b ? (((a - b) / b) * 100).toFixed(1) : 'n/a');
      console.log(`\npick vs center: medianScore ${pct(out.pick.medianScore, out.center.medianScore)}%, meanScore ${pct(out.pick.meanScore, out.center.meanScore)}%, medianP90 ${pct(out.pick.medianP90, out.center.medianP90)}%, medianDiff ${pct(out.pick.medianDiffMean, out.center.medianDiffMean)}%`);
      if (out.center.roiAlignMedian != null) console.log(`pick vs center ROI: alignVar ${pct(out.pick.roiAlignMedian, out.center.roiAlignMedian)}%, roiDiff ${pct(out.pick.roiDiffMedian, out.center.roiDiffMedian)}%`);
    }
    for (const ex of out.extras ?? []) {
      const pct = (a, b) => (b ? (((a - b) / b) * 100).toFixed(1) : 'n/a');
      console.log(`extra f${ex.idx} vs center: medianScore ${pct(ex.summary.medianScore, out.center.medianScore)}%, medianDiff ${pct(ex.summary.medianDiffMean, out.center.medianDiffMean)}%`
        + (out.center.roiAlignMedian != null ? `, ROI alignVar ${pct(ex.summary.roiAlignMedian, out.center.roiAlignMedian)}%, ROI diff ${pct(ex.summary.roiDiffMedian, out.center.roiDiffMedian)}%` : ''));
    }
  }
} finally {
  await browser.close();
  server.close();
}
