// Unit test: cropBayerFrame geometry invariants (src/raw.js).
//   node test/raw_crop.mjs
import { cropBayerFrame } from '../src/raw.js';

const W = 4000, H = 3000;
const data = new Uint16Array(W * H);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) data[y * W + x] = (y * 7 + x * 3) % 65536;
const frame = { width: W, height: H, data, cfa: [0, 1, 1, 2], blackLevel: [64, 65, 65, 66], whiteLevel: 4095 };

let failures = 0;
const check = (name, r, { expectNull = false, minSize = 96, allowSmall = false } = {}) => {
  const c = cropBayerFrame(frame, r, { minSize });
  if (expectNull) {
    const ok = c === null;
    console.log(`${ok ? 'PASS' : 'FAIL'} ${name}: ${ok ? 'null (whole frame)' : `got ${c.width}x${c.height}`}`);
    if (!ok) failures++;
    return;
  }
  if (!c) { console.log(`FAIL ${name}: unexpectedly null`); failures++; return; }
  const evenOrigin = c.cropOrigin.x % 2 === 0 && c.cropOrigin.y % 2 === 0;
  const minW = allowSmall ? 4 : Math.min(minSize, W), minH = allowSmall ? 4 : Math.min(minSize, H);
  const sizeOk = c.width % 4 === 0 && c.height % 4 === 0 && c.width >= minW && c.height >= minH;
  const inFrame = c.cropOrigin.x + c.width <= W && c.cropOrigin.y + c.height <= H && c.width > 0 && c.height > 0;
  let pixelsOk = true;
  for (let y = 0; y < c.height && pixelsOk; y += 37) for (let x = 0; x < c.width; x += 53)
    if (c.data[y * c.width + x] !== data[(c.cropOrigin.y + y) * W + c.cropOrigin.x + x]) pixelsOk = false;
  // CFA phase: the crop's cell (0,0) is the parent's cell (x0%2, y0%2) — with an
  // even origin it is the parent's (0,0), so `cfa` carries over unchanged
  const metaOk = c.cfa === frame.cfa && c.blackLevel === frame.blackLevel && c.whiteLevel === frame.whiteLevel
    && c.fullWidth === W && c.fullHeight === H;
  const ok = evenOrigin && sizeOk && inFrame && pixelsOk && metaOk;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}: ${c.width}x${c.height} @ (${c.cropOrigin.x},${c.cropOrigin.y})`
    + `  evenOrigin=${evenOrigin} size=${sizeOk} inFrame=${inFrame} pixels=${pixelsOk} meta=${metaOk}`);
  if (!ok) failures++;
};

check('typical fractional rect', { x0: 1001.3, y0: 1502.7, x1: 1600.9, y1: 2000.2 });
check('odd origin snaps even', { x0: 999, y0: 999, x1: 1401, y1: 1401 });
check('tiny rect grows to minSize', { x0: 1000, y0: 1000, x1: 1010, y1: 1010 });
check('top-left corner', { x0: 0, y0: 0, x1: 200, y1: 200 });
check('bottom-right overhang clamps', { x0: 3900, y0: 2900, x1: 5000, y1: 5000 });
check('left overhang clamps to 0', { x0: -50, y0: 1000, x1: 100, y1: 1200 });
check('reversed coords normalize', { x0: 1500, y0: 2000, x1: 1000, y1: 1500 });
check('whole frame → null', { x0: 0, y0: 0, x1: W, y1: H }, { expectNull: true });
check('thin strip stays thin (cannot grow past edge)', { x0: 0, y0: 0, x1: 20, y1: H }, { allowSmall: true });

// a crop must be bit-identical to a second crop of the same rect (determinism)
const a = cropBayerFrame(frame, { x0: 11, y0: 22, x1: 333, y1: 444 });
const b = cropBayerFrame(frame, { x0: 11, y0: 22, x1: 333, y1: 444 });
const same = a.width === b.width && a.height === b.height && a.data.every((v, i) => v === b.data[i]);
console.log(`${same ? 'PASS' : 'FAIL'} deterministic`);
if (!same) failures++;

console.log(failures ? `\n${failures} FAILED` : '\nALL PASS');
process.exit(failures ? 1 : 0);
