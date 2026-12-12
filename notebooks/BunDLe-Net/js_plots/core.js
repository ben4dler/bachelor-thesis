/**
 * Core utilities for fast zero-dependency Canvas 2D / WebGL scientific plotting.
 *
 * Performance principles:
 * - Zero external dependencies, flat TypedArrays (Float32Array / Int32Array / Uint32Array)
 * - Precomputed 256-entry packed Uint32 RGBA look-up tables for O(1) pixel writes
 * - O(N) Quickselect for percentiles/quantiles instead of O(N log N) sorting
 * - Pixel-exact M4 min-max decimation for arbitrarily long time series
 * - Binary Base64 <-> TypedArray transport for compact Python -> JS handoff
 */

// Seaborn "deep" and "pastel" color order (10 base colors, cycling for >10 categories)
export const SEABORN_DEEP = [
  '#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3',
  '#937860', '#da8bc3', '#8c8c8c', '#ccb974', '#64b5cd',
];

export const SEABORN_PASTEL = [
  '#a1c9f4', '#ffb482', '#8de5a1', '#ff9f9b', '#d0bbff',
  '#debb9b', '#fab0e4', '#cfcfcf', '#fffea3', '#b9f2f0',
];

// Detect host endianness once for direct Uint32Array writes into Canvas ImageData
const _endianBuf = new ArrayBuffer(4);
new DataView(_endianBuf).setUint32(0, 0x0a0b0c0d, true);
const IS_LITTLE_ENDIAN = new Uint8Array(_endianBuf)[0] === 0x0d;

/**
 * Pack 8-bit RGBA components into a single 32-bit integer matching ImageData byte order.
 */
export function packRGBA(r, g, b, a = 255) {
  if (IS_LITTLE_ENDIAN) {
    return ((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255);
  }
  return ((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | (a & 255);
}

/**
 * Parse a #rrggbb hex string or [r,g,b] (0..1 or 0..255) into [r, g, b] in 0..255.
 */
export function parseColorRGB(color) {
  if (typeof color === 'string') {
    const hex = color.startsWith('#') ? color.slice(1) : color;
    const n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  if (Array.isArray(color) || ArrayBuffer.isView(color)) {
    const scale = (color[0] <= 1 && color[1] <= 1 && color[2] <= 1) ? 255 : 1;
    return [
      Math.round(color[0] * scale),
      Math.round(color[1] * scale),
      Math.round(color[2] * scale),
    ];
  }
  return [76, 114, 176];
}

export function rgbToHex(r, g, b) {
  const h = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return `#${h(r)}${h(g)}${h(b)}`;
}

/**
 * Fixed color per category, matching Seaborn "pastel" (light=true) and "deep" (light=false).
 * Returns an array of CSS hex strings.
 */
export function categoryColors(numberOfCategories, light = false) {
  const palette = light ? SEABORN_PASTEL : SEABORN_DEEP;
  const out = new Array(numberOfCategories);
  for (let i = 0; i < numberOfCategories; i++) {
    out[i] = palette[i % palette.length];
  }
  return out;
}

/**
 * Build a Uint32Array RGBA LUT for discrete category indices.
 */
export function buildCategoryLUT(colorsOrCount, light = false) {
  const list = typeof colorsOrCount === 'number'
    ? categoryColors(colorsOrCount, light)
    : colorsOrCount;
  const lut = new Uint32Array(list.length);
  for (let i = 0; i < list.length; i++) {
    const [r, g, b] = parseColorRGB(list[i]);
    lut[i] = packRGBA(r, g, b, 255);
  }
  return lut;
}

/**
 * Build a 256-entry packed Uint32 RGBA LUT by piecewise-linear interpolation over RGB stops.
 */
function buildGradientLUT(stops) {
  const lut = new Uint32Array(256);
  const last = stops.length - 1;
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < last - 1 && t > stops[s + 1][0]) s++;
    const [t0, r0, g0, b0] = stops[s];
    const [t1, r1, g1, b1] = stops[s + 1];
    const f = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
    lut[i] = packRGBA(
      Math.round(r0 + (r1 - r0) * f),
      Math.round(g0 + (g1 - g0) * f),
      Math.round(b0 + (b1 - b0) * f),
      255
    );
  }
  return lut;
}

let _rdbuLut = null;
let _viridisLut = null;

/**
 * Diverging blue -> white -> red LUT (matching RdBu_r semantics for centered EEG data).
 */
export function getRdBuReversedLUT() {
  if (!_rdbuLut) {
    _rdbuLut = buildGradientLUT([
      [0.0, 5, 48, 97],
      [0.2, 42, 113, 178],
      [0.38, 146, 197, 222],
      [0.5, 247, 247, 247],
      [0.62, 244, 165, 130],
      [0.8, 202, 45, 52],
      [1.0, 103, 0, 31],
    ]);
  }
  return _rdbuLut;
}

/**
 * Perceptually uniform dark-purple -> teal -> yellow LUT (Viridis-style).
 */
export function getViridisLUT() {
  if (!_viridisLut) {
    _viridisLut = buildGradientLUT([
      [0.0, 68, 1, 84],
      [0.25, 59, 82, 139],
      [0.5, 33, 145, 140],
      [0.75, 94, 201, 98],
      [1.0, 253, 231, 37],
    ]);
  }
  return _viridisLut;
}

/**
 * Decode a packed uint32 LUT entry back into [r, g, b] for contrast calculations / CSS.
 */
export function unpackRGB(packed) {
  if (IS_LITTLE_ENDIAN) {
    return [packed & 255, (packed >> 8) & 255, (packed >> 16) & 255];
  }
  return [(packed >>> 24) & 255, (packed >>> 16) & 255, (packed >>> 8) & 255];
}

// ============================================================================
// Binary & TypedArray Data Normalization
// ============================================================================

function decodeBase64ToBytes(b64) {
  if (typeof Buffer !== 'undefined' && typeof atob === 'undefined') {
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

/**
 * Convert an incoming array payload (TypedArray, nested JS Array, or Python binary descriptor
 * `{ __typed__: 'float32'|'int32'|'uint8', data: '<base64>', shape: [...] }`) into
 * `{ data: TypedArray, shape: number[] }`.
 */
export function normalizeTensor(input, expectedDtype = 'float32') {
  if (input && typeof input === 'object' && input.__typed__ && typeof input.data === 'string') {
    const bytes = decodeBase64ToBytes(input.data);
    // Ensure aligned ArrayBuffer for multi-byte views
    const aligned = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? bytes.buffer
      : bytes.slice().buffer;
    let typed;
    if (input.__typed__ === 'float32') typed = new Float32Array(aligned);
    else if (input.__typed__ === 'float64') typed = new Float64Array(aligned);
    else if (input.__typed__ === 'int32') typed = new Int32Array(aligned);
    else if (input.__typed__ === 'uint8') typed = new Uint8Array(aligned);
    else typed = new Float32Array(aligned);
    return { data: typed, shape: input.shape ? input.shape.slice() : [typed.length] };
  }

  if (input && typeof input === 'object' && ArrayBuffer.isView(input.data) && Array.isArray(input.shape)) {
    return { data: input.data, shape: input.shape.slice() };
  }

  if (ArrayBuffer.isView(input)) {
    return { data: input, shape: [input.length] };
  }

  // Nested JS array -> infer shape and flatten once into a TypedArray
  const shape = [];
  let cursor = input;
  while (Array.isArray(cursor)) {
    shape.push(cursor.length);
    cursor = cursor[0];
  }
  let total = 1;
  for (let i = 0; i < shape.length; i++) total *= shape[i];
  const Ctor = expectedDtype === 'int32' ? Int32Array : expectedDtype === 'uint8' ? Uint8Array : Float32Array;
  const out = new Ctor(total);
  let offset = 0;
  function fill(node, depth) {
    if (depth === shape.length - 1) {
      for (let i = 0; i < node.length; i++) out[offset++] = node[i];
    } else {
      for (let i = 0; i < node.length; i++) fill(node[i], depth + 1);
    }
  }
  if (total > 0) fill(input, 0);
  return { data: out, shape };
}

/**
 * Flatten (epochs, time, ...) -> (epochs*time, ...) for up to maxEpochs,
 * returning boundary x-positions between epochs (matching Python `_concatenate_epochs`).
 */
export function concatenateEpochs(YInput, BInput, maxEpochs = 20) {
  const Yt = normalizeTensor(YInput, 'float32');
  const Bt = normalizeTensor(BInput, 'int32');

  if (Bt.shape.length === 1) {
    const timePoints = Bt.shape[0];
    const dims = Yt.shape.length >= 2 ? Yt.shape[1] : 1;
    return {
      Y: Yt.data,
      B: Bt.data,
      timePoints,
      dims,
      boundaries: [],
    };
  }

  const totalEpochs = Bt.shape[0];
  const timePerEpoch = Bt.shape[1];
  const nEpochs = Math.min(totalEpochs, maxEpochs);
  const dims = Yt.shape.length >= 3 ? Yt.shape[2] : 1;
  const totalTime = nEpochs * timePerEpoch;

  const YSlice = Yt.data.subarray(0, totalTime * dims);
  const BSlice = Bt.data.subarray(0, totalTime);
  const boundaries = new Float32Array(Math.max(0, nEpochs - 1));
  for (let e = 1; e < nEpochs; e++) {
    boundaries[e - 1] = e * timePerEpoch - 0.5;
  }

  return {
    Y: YSlice,
    B: BSlice,
    timePoints: totalTime,
    dims,
    boundaries,
  };
}

// ============================================================================
// Fast Numerical Primitives
// ============================================================================

/**
 * Deterministic PRNG (Mulberry32) for reproducible sampling in JS standalone mode.
 */
export function createSeededRng(seed = 0) {
  let state = (seed >>> 0) || 1;
  return function nextFloat() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * In-place Hoare Quickselect with median-of-three pivot.
 * Rearranges `arr` so `arr[k]` holds the k-th smallest element in O(N) average time.
 */
export function quickselectInPlace(arr, k, left = 0, right = arr.length - 1) {
  while (right > left) {
    // Median-of-three pivot selection prevents worst-case O(N^2) on sorted arrays
    const mid = (left + right) >>> 1;
    if (arr[mid] < arr[left]) {
      const tmp = arr[left]; arr[left] = arr[mid]; arr[mid] = tmp;
    }
    if (arr[right] < arr[left]) {
      const tmp = arr[left]; arr[left] = arr[right]; arr[right] = tmp;
    }
    if (arr[mid] < arr[right]) {
      const tmp = arr[mid]; arr[mid] = arr[right]; arr[right] = tmp;
    }
    const pivot = arr[right];
    let i = left;
    let j = right - 1;
    while (true) {
      while (i <= j && arr[i] < pivot) i++;
      while (j >= i && arr[j] > pivot) j--;
      if (i >= j) break;
      const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
      i++;
      j--;
    }
    arr[right] = arr[i];
    arr[i] = pivot;
    if (i === k) return arr[k];
    if (k < i) right = i - 1;
    else left = i + 1;
  }
  return arr[k];
}

/**
 * Linear-interpolated quantile matching NumPy's default `np.quantile(arr, q)`.
 * Mutates `arr` in place for maximum speed and zero extra memory allocation.
 */
export function quantileInPlace(arr, q) {
  const n = arr.length;
  if (n === 0) return NaN;
  if (n === 1) return arr[0];
  const clamped = Math.max(0, Math.min(1, q));
  const pos = clamped * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const vLo = quickselectInPlace(arr, lo, 0, n - 1);
  if (lo === hi) return vLo;
  // Minimum of elements in [lo+1 .. n-1] gives the exact next order statistic in O(N - lo)
  let vHi = arr[lo + 1];
  for (let i = lo + 2; i < n; i++) {
    if (arr[i] < vHi) vHi = arr[i];
  }
  return vLo + (vHi - vLo) * (pos - lo);
}

/**
 * Compute percentile of |arr| without mutating the input array.
 * For very large arrays (>250k), uses exact strided copy only if stride > 1 is requested;
 * by default copies into a scratch Float32Array and runs O(N) quickselect.
 */
export function absPercentile(arr, percentile) {
  const n = arr.length;
  if (n === 0) return 1.0;
  const scratch = new Float32Array(n);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const v = Math.abs(arr[i]);
    if (Number.isFinite(v)) scratch[count++] = v;
  }
  if (count === 0) return 1.0;
  const view = count === n ? scratch : scratch.subarray(0, count);
  return quantileInPlace(view, percentile / 100);
}

/**
 * Pixel-exact M4 min-max decimation for 1D series y[start..end].
 * Returns `{ xs: Float32Array, ys: Float32Array, length: number }`.
 * When the slice is small enough, emits points directly; otherwise emits up to
 * 4 points per pixel column (first, min, max, last) so spikes are never missed.
 */
export function decimateSeriesMinMax(yArr, startIdx, endIdx, pixelWidth, stride = 1, offset = 0) {
  const s = Math.max(0, startIdx | 0);
  const e = Math.min(Math.floor((yArr.length - offset) / stride) - 1, endIdx | 0);
  const count = e - s + 1;
  if (count <= 0) return { xs: new Float32Array(0), ys: new Float32Array(0), length: 0 };

  const buckets = Math.max(1, Math.floor(pixelWidth));
  if (count <= buckets * 4) {
    const xs = new Float32Array(count);
    const ys = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      xs[i] = s + i;
      ys[i] = yArr[(s + i) * stride + offset];
    }
    return { xs, ys, length: count };
  }

  const xs = new Float32Array(buckets * 4);
  const ys = new Float32Array(buckets * 4);
  let out = 0;
  const step = count / buckets;

  for (let b = 0; b < buckets; b++) {
    const bStart = s + Math.floor(b * step);
    const bEnd = Math.min(e, s + Math.floor((b + 1) * step) - 1);
    if (bEnd < bStart) continue;

    let firstIdx = bStart;
    let firstVal = yArr[bStart * stride + offset];
    let minIdx = bStart;
    let minVal = firstVal;
    let maxIdx = bStart;
    let maxVal = firstVal;
    let lastIdx = bEnd;
    let lastVal = yArr[bEnd * stride + offset];

    for (let i = bStart + 1; i <= bEnd; i++) {
      const v = yArr[i * stride + offset];
      if (!Number.isFinite(v)) continue;
      if (!Number.isFinite(minVal) || v < minVal) {
        minVal = v;
        minIdx = i;
      }
      if (!Number.isFinite(maxVal) || v > maxVal) {
        maxVal = v;
        maxIdx = i;
      }
    }

    // Emit in chronological x-order: first, then (min, max) sorted by index, then last
    xs[out] = firstIdx; ys[out] = firstVal; out++;
    if (minIdx < maxIdx) {
      if (minIdx !== firstIdx) { xs[out] = minIdx; ys[out] = minVal; out++; }
      if (maxIdx !== lastIdx) { xs[out] = maxIdx; ys[out] = maxVal; out++; }
    } else {
      if (maxIdx !== firstIdx) { xs[out] = maxIdx; ys[out] = maxVal; out++; }
      if (minIdx !== lastIdx && minIdx !== maxIdx) { xs[out] = minIdx; ys[out] = minVal; out++; }
    }
    if (lastIdx !== firstIdx) {
      xs[out] = lastIdx; ys[out] = lastVal; out++;
    }
  }
  return { xs, ys, length: out };
}

// ============================================================================
// Axis Ticks & Formatting
// ============================================================================

export function computeNiceTicks(min, max, targetCount = 6) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    const pad = Math.abs(min) * 0.1 || 1;
    min -= pad;
    max += pad;
  }
  if (min > max) { const t = min; min = max; max = t; }
  const range = max - min;
  const roughStep = range / Math.max(2, targetCount);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm < 1.5) step = 1 * mag;
  else if (norm < 3) step = 2 * mag;
  else if (norm < 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.ceil(min / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(10)));
    if (ticks.length > 50) break;
  }
  return ticks;
}

export function computeLogTicks(minPos, maxPos) {
  const eMin = Math.floor(Math.log10(Math.max(1e-12, minPos)));
  const eMax = Math.ceil(Math.log10(Math.max(1e-12, maxPos)));
  const ticks = [];
  for (let e = eMin; e <= eMax; e++) {
    const val = Math.pow(10, e);
    if (val >= minPos * 0.999 && val <= maxPos * 1.001) ticks.push(val);
  }
  if (ticks.length < 2) {
    for (let e = eMin; e <= eMax; e++) {
      for (const m of [1, 2, 5]) {
        const val = m * Math.pow(10, e);
        if (val >= minPos * 0.99 && val <= maxPos * 1.01) ticks.push(val);
      }
    }
  }
  return ticks;
}

export function formatTick(val) {
  if (!Number.isFinite(val)) return '';
  if (val === 0) return '0';
  const abs = Math.abs(val);
  if (abs >= 1e5 || (abs > 0 && abs < 1e-3)) {
    return val.toExponential(1).replace(/\.0e/, 'e');
  }
  if (Number.isInteger(val)) return String(val);
  return String(Number(val.toPrecision(4)));
}

// ============================================================================
// DOM / HiDPI Canvas & Shared UI Chrome
// ============================================================================

let _stylesInjected = false;

export function ensurePlotStyles() {
  if (_stylesInjected || typeof document === 'undefined') return;
  _stylesInjected = true;
  const style = document.createElement('style');
  style.textContent = `
    .bnp-card {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: #ffffff;
      color: #1f2937;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 14px 16px 16px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      box-sizing: border-box;
      margin-bottom: 16px;
    }
    .bnp-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }
    .bnp-title {
      font-size: 15px;
      font-weight: 600;
      color: #111827;
      margin: 0;
    }
    .bnp-controls {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      font-size: 12px;
    }
    .bnp-btn {
      appearance: none;
      border: 1px solid #d1d5db;
      background: #f9fafb;
      color: #374151;
      border-radius: 6px;
      padding: 4px 9px;
      font-size: 12px;
      cursor: pointer;
      transition: background 0.12s, border-color 0.12s;
    }
    .bnp-btn:hover { background: #f3f4f6; border-color: #9ca3af; }
    .bnp-btn.active { background: #1f2937; color: #ffffff; border-color: #1f2937; }
    .bnp-badge {
      font-size: 11px;
      color: #4b5563;
      background: #f3f4f6;
      border-radius: 999px;
      padding: 3px 8px;
      font-variant-numeric: tabular-nums;
    }
    .bnp-canvas-wrap {
      position: relative;
      width: 100%;
      user-select: none;
      -webkit-user-select: none;
    }
    .bnp-tooltip {
      position: absolute;
      pointer-events: none;
      background: rgba(17, 24, 39, 0.92);
      color: #f9fafb;
      padding: 6px 9px;
      border-radius: 6px;
      font-size: 11.5px;
      line-height: 1.45;
      white-space: pre;
      z-index: 20;
      display: none;
      font-variant-numeric: tabular-nums;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
    }
    .bnp-legend {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 8px 14px;
      margin-top: 8px;
      font-size: 12px;
      color: #374151;
    }
    .bnp-legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px 6px;
      border-radius: 4px;
    }
    .bnp-legend-item.clickable { cursor: pointer; user-select: none; }
    .bnp-legend-item.clickable:hover { background: #f3f4f6; }
    .bnp-legend-item.muted { opacity: 0.35; text-decoration: line-through; }
    .bnp-swatch {
      width: 14px;
      height: 10px;
      border-radius: 2px;
      display: inline-block;
      border: 1px solid rgba(0,0,0,0.12);
    }
    .bnp-line-swatch {
      width: 18px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }
    .bnp-slider-label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: #374151;
      font-variant-numeric: tabular-nums;
    }
  `;
  document.head.appendChild(style);
}

export function resolveContainer(container) {
  if (typeof container === 'string') {
    const el = document.querySelector(container);
    if (!el) throw new Error(`Container not found: ${container}`);
    return el;
  }
  return container;
}

export function createCard(container, title) {
  ensurePlotStyles();
  const root = resolveContainer(container);
  root.innerHTML = '';

  const card = document.createElement('div');
  card.className = 'bnp-card';

  const header = document.createElement('div');
  header.className = 'bnp-header';

  const titleEl = document.createElement('h3');
  titleEl.className = 'bnp-title';
  titleEl.textContent = title || '';

  const controls = document.createElement('div');
  controls.className = 'bnp-controls';

  const perfBadge = document.createElement('span');
  perfBadge.className = 'bnp-badge';
  perfBadge.textContent = '';

  header.appendChild(titleEl);
  header.appendChild(controls);
  card.appendChild(header);
  root.appendChild(card);

  return { card, header, titleEl, controls, perfBadge };
}

export function createHiDPICanvas(width, height) {
  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) ? Math.min(window.devicePixelRatio, 2) : 1;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  canvas.style.display = 'block';
  const ctx = canvas.getContext('2d', { alpha: false });
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { canvas, ctx, dpr, width, height };
}

export function exportCanvasPNG(canvasOrGetter, filename = 'plot.png') {
  const canvas = typeof canvasOrGetter === 'function' ? canvasOrGetter() : canvasOrGetter;
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

/**
 * Create an offscreen HTMLCanvasElement populated directly from a Uint32Array of packed RGBA pixels.
 */
export function createBufferCanvas(width, height, writePixels) {
  const off = document.createElement('canvas');
  off.width = width;
  off.height = height;
  const offCtx = off.getContext('2d');
  const imgData = offCtx.createImageData(width, height);
  const pixels32 = new Uint32Array(imgData.data.buffer);
  writePixels(pixels32, width, height);
  offCtx.putImageData(imgData, 0, 0);
  return off;
}

/**
 * Draw a vertical colorbar onto ctx at (x, y, w, h) using a 256-entry Uint32 LUT.
 */
export function drawColorbar(ctx, lut, x, y, w, h, vmin, vmax, label = '') {
  const bar = createBufferCanvas(1, 256, (pix) => {
    for (let row = 0; row < 256; row++) {
      pix[row] = lut[255 - row];
    }
  });
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bar, x, y, w, h);
  ctx.strokeStyle = '#9ca3af';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const ticks = computeNiceTicks(vmin, vmax, 5);
  ctx.fillStyle = '#374151';
  ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const span = vmax - vmin || 1;
  for (const t of ticks) {
    const frac = (t - vmin) / span;
    if (frac < -0.01 || frac > 1.01) continue;
    const py = y + h * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(x + w, py);
    ctx.lineTo(x + w + 4, py);
    ctx.stroke();
    ctx.fillText(formatTick(t), x + w + 7, py);
  }
  if (label) {
    ctx.save();
    ctx.translate(x + w + 46, y + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(label, 0, 0);
    ctx.restore();
  }
  ctx.restore();
}
