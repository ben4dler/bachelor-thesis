/**
 * Correctness tests & performance benchmarks for js_plots (Node.js >= 18).
 * Run with: node notebooks/BunDLe-Net/js_plots/benchmark.mjs
 */

import assert from 'node:assert/strict';
import {
  categoryColors,
  normalizeTensor,
  concatenateEpochs,
  quantileInPlace,
  absPercentile,
  decimateSeriesMinMax,
  buildTrajectoryBuffers,
  computeMeanTrajectories,
  computeRecurrence,
} from './index.js';

function bench(label, fn) {
  const t0 = performance.now();
  const res = fn();
  const dt = performance.now() - t0;
  console.log(`  [BENCH] ${label.padEnd(48)} ${dt.toFixed(2).padStart(8)} ms`);
  return { res, dt };
}

console.log('=== 1. Correctness Tests ===');

// 1) Color palette parity
const deep6 = categoryColors(6, false);
const pastel6 = categoryColors(6, true);
assert.equal(deep6.length, 6);
assert.equal(pastel6.length, 6);
assert.equal(deep6[0], '#4c72b0');
assert.equal(pastel6[0], '#a1c9f4');

// 2) Binary Base64 tensor roundtrip
const f32 = new Float32Array([1.5, -2.25, 3.0, 0.0, 4.5, -0.5]);
const b64 = Buffer.from(f32.buffer).toString('base64');
const decoded = normalizeTensor({ __typed__: 'float32', data: b64, shape: [2, 3] });
assert.deepEqual(decoded.shape, [2, 3]);
assert.deepEqual(Array.from(decoded.data), Array.from(f32));

// 3) Exact Quickselect quantile vs full Array.sort
{
  const N = 20001;
  const raw = new Float32Array(N);
  for (let i = 0; i < N; i++) raw[i] = Math.sin(i * 12.9898) * 43758.5453 % 100;
  const sorted = Float32Array.from(raw).sort((a, b) => a - b);
  for (const q of [0, 0.1, 0.25, 0.5, 0.9, 0.99, 1]) {
    const copy = Float32Array.from(raw);
    const got = quantileInPlace(copy, q);
    const pos = q * (N - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    const expected = sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    assert.ok(Math.abs(got - expected) < 1e-4, `quantile(${q}): got ${got} != ${expected}`);
  }
}

// 4) M4 min-max decimation preserves global min & max spikes
{
  const N = 50000;
  const series = new Float32Array(N);
  for (let i = 0; i < N; i++) series[i] = Math.sin(i * 0.01);
  series[12345] = 99.5;
  series[34567] = -88.25;
  const dec = decimateSeriesMinMax(series, 0, N - 1, 800);
  let minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < dec.length; i++) {
    if (dec.ys[i] < minV) minV = dec.ys[i];
    if (dec.ys[i] > maxV) maxV = dec.ys[i];
  }
  assert.equal(maxV, 99.5);
  assert.equal(minV, -88.25);
  assert.ok(dec.length <= 3200, `Expected <= 3200 decimated pts, got ${dec.length}`);
}

// 5) concatenateEpochs shape and boundaries
{
  const Y = new Float32Array(5 * 10 * 3);
  const B = new Int32Array(5 * 10);
  const res = concatenateEpochs({ data: Y, shape: [5, 10, 3] }, { data: B, shape: [5, 10] }, 3);
  assert.equal(res.timePoints, 30);
  assert.equal(res.dims, 3);
  assert.deepEqual(Array.from(res.boundaries), [9.5, 19.5]);
}

// 6) Mean trajectories accuracy
{
  const Y = new Float32Array([
    // epoch 0 (cat 1): t=0 (1,2,3), t=1 (3,4,5)
    1, 2, 3, 3, 4, 5,
    // epoch 1 (cat 2): t=0 (10,20,30), t=1 (30,40,50)
    10, 20, 30, 30, 40, 50,
    // epoch 2 (cat 1): t=0 (5,6,7), t=1 (7,8,9)
    5, 6, 7, 7, 8, 9,
  ]);
  const mean = computeMeanTrajectories({ data: Y, shape: [3, 2, 3] }, new Int32Array([1, 2, 1]));
  assert.deepEqual(mean.categories, [1, 2]);
  assert.deepEqual(mean.counts, [2, 1]);
  assert.deepEqual(Array.from(mean.trajectories.subarray(0, 6)), [3, 4, 5, 5, 6, 7]);
}

// 7) Recurrence computation symmetry & category matrix exact check
{
  const nEpochs = 12;
  const nTime = 20;
  const Y = new Float32Array(nEpochs * nTime * 3);
  const B = new Int32Array(nEpochs * nTime);
  const cats = new Int32Array(nEpochs);
  for (let e = 0; e < nEpochs; e++) {
    const c = 1 + (e % 3);
    cats[e] = c;
    for (let t = 0; t < nTime; t++) {
      B[e * nTime + t] = t >= 4 ? c : 0;
      const idx = (e * nTime + t) * 3;
      // Well-separated clusters by category after onset
      Y[idx] = (t >= 4 ? c * 10 : 0) + 0.05 * Math.sin(e + t);
      Y[idx + 1] = 0.05 * Math.cos(e - t);
      Y[idx + 2] = 0.02 * (t / nTime);
    }
  }
  const rec = computeRecurrence(
    { data: Y, shape: [nEpochs, nTime, 3] },
    { data: B, shape: [nEpochs, nTime] },
    cats,
    { epochsPerCategory: 4, timeStep: 2, recurrenceRate: 0.20, seed: 42 }
  );
  const N = rec.numberOfPoints;
  assert.equal(N, 120);
  // Matrix must be symmetric
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      assert.equal(rec.recurrence[i * N + j], rec.recurrence[j * N + i]);
    }
  }
  // Diagonal category recurrence must strongly exceed off-diagonal
  const C = rec.categories.length;
  assert.equal(C, 3);
  for (let r = 0; r < C; r++) {
    for (let c = 0; c < C; c++) {
      if (r === c) assert.ok(rec.categoryMatrix[r * C + c] > 0.5, 'Expected high within-category recurrence');
      else assert.equal(rec.categoryMatrix[r * C + c], 0, 'Expected zero cross-category recurrence for separated clusters');
    }
  }
}

console.log('All correctness assertions passed!\n');
console.log('=== 2. Performance Benchmarks ===');

// Benchmark A: 250,000 batch losses -> M4 decimation
{
  const losses = new Float32Array(250_000 * 3);
  for (let i = 0; i < losses.length; i++) losses[i] = 1.0 + Math.sin(i * 0.01) * 0.3;
  bench('M4 decimate 250k batch losses (3 curves)', () => {
    decimateSeriesMinMax(losses, 0, 249_999, 1000, 3, 0);
    decimateSeriesMinMax(losses, 0, 249_999, 1000, 3, 1);
    decimateSeriesMinMax(losses, 0, 249_999, 1000, 3, 2);
  });
}

// Benchmark B: 99th percentile on 20 epochs × 64 channels × 250 timepoints = 320,000 EEG values
{
  const eeg = new Float32Array(20 * 64 * 250);
  for (let i = 0; i < eeg.length; i++) eeg[i] = Math.sin(i * 0.17) * 2.5;
  bench('absPercentile(99) on 320k EEG samples', () => absPercentile(eeg, 99));
}

// Benchmark C: WebGL VBO packing for 200 epochs × 200 timepoints × 3D (39,800 segments)
{
  const Y = new Float32Array(200 * 200 * 3);
  const B = new Int32Array(200 * 200);
  for (let i = 0; i < Y.length; i++) Y[i] = Math.sin(i * 0.03);
  for (let i = 0; i < B.length; i++) B[i] = i % 6;
  bench('Pack 39,800 3D WebGL segments (200×200)', () =>
    buildTrajectoryBuffers({ data: Y, shape: [200, 200, 3] }, { data: B, shape: [200, 200] }, {
      stateNames: ['0', '1', '2', '3', '4', '5'],
      maxEpochs: 200,
    })
  );
}

// Benchmark D: Recurrence analysis on 1,200 points (719,400 pairs)
{
  const Y = new Float32Array(80 * 120 * 3);
  const B = new Int32Array(80 * 120);
  const cats = new Int32Array(80);
  for (let e = 0; e < 80; e++) {
    cats[e] = 1 + (e % 4);
    for (let t = 0; t < 120; t++) {
      B[e * 120 + t] = t >= 20 ? cats[e] : 0;
      const idx = (e * 120 + t) * 3;
      Y[idx] = Math.sin(t * 0.1 + cats[e]);
      Y[idx + 1] = Math.cos(t * 0.1 - e * 0.05);
      Y[idx + 2] = Math.sin(t * 0.05 + e * 0.02);
    }
  }
  bench('Recurrence N=1200 (719k dists + O(M) quantile)', () =>
    computeRecurrence(
      { data: Y, shape: [80, 120, 3] },
      { data: B, shape: [80, 120] },
      cats,
      { epochsPerCategory: 10, timeStep: 4, recurrenceRate: 0.1 }
    )
  );
}
