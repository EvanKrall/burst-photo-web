#!/usr/bin/env node
// Download the SlimSAM-77 weights (Xenova/slimsam-77-uniform) into
// vendor/models/ — gitignored like the other vendor assets, copied into
// dist/ by scripts/build.mjs, and loaded same-origin by src/segment.js
// (transformers.js local models with HF-hub fallback when absent).
// Only the fp16 (WebGPU attempt) and quantized (WASM attempt) ONNX pairs
// plus the two configs are fetched (~35 MB total); files already present
// with the expected size are skipped, so re-runs are free and the GitHub
// Actions deploy can cache vendor/models between deploys.

import { mkdir, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_ID = 'Xenova/slimsam-77-uniform';
const OUT = join(root, 'vendor', 'models', MODEL_ID);

const wanted = (f) =>
  f === 'config.json' || f === 'preprocessor_config.json' ||
  /^onnx\/.+_(fp16|quantized)\.onnx$/.test(f);

async function main() {
  const metaRes = await fetch(`https://huggingface.co/api/models/${MODEL_ID}?blobs=true`);
  if (!metaRes.ok) throw new Error(`HF API ${metaRes.status} for ${MODEL_ID}`);
  const meta = await metaRes.json();
  const files = (meta.siblings ?? [])
    .filter((s) => wanted(s.rfilename))
    .map((s) => ({ path: s.rfilename, size: s.size ?? s.lfs?.size ?? null }));
  if (!files.length) throw new Error(`no matching files in ${MODEL_ID}`);

  let total = 0;
  for (const f of files) {
    const dest = join(OUT, f.path);
    try {
      const st = await stat(dest);
      if (f.size == null || st.size === f.size) {
        console.log(`cached  ${f.path} (${(st.size / 1e6).toFixed(1)} MB)`);
        continue;
      }
      console.log(`refetch ${f.path} (size ${st.size} != ${f.size})`);
    } catch { /* missing — download below */ }
    const url = `https://huggingface.co/${MODEL_ID}/resolve/main/${f.path}`;
    let buf = null;
    for (let attempt = 1; attempt <= 4 && !buf; attempt++) {
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`download failed ${res.status}: ${url}`);
        buf = Buffer.from(await res.arrayBuffer());
      } catch (err) {
        if (attempt === 4) throw err;
        console.log(`retry ${attempt + 1}/4 for ${f.path} (${err.cause?.code ?? err.message})`);
        await new Promise((r) => setTimeout(r, 2000 * attempt));
      }
    }
    if (f.size != null && buf.length !== f.size) {
      throw new Error(`size mismatch for ${f.path}: got ${buf.length}, expected ${f.size}`);
    }
    await mkdir(dirname(dest), { recursive: true });
    await writeFile(`${dest}.tmp`, buf);
    await rename(`${dest}.tmp`, dest);
    total += buf.length;
    console.log(`fetched ${f.path} (${(buf.length / 1e6).toFixed(1)} MB)`);
  }
  console.log(`vendor/models/${MODEL_ID} ready${total ? ` (${(total / 1e6).toFixed(1)} MB downloaded)` : ''}.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
