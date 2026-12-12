/**
 * Fast recurrence analysis & interactive Canvas 2D renderer:
 *   - `selectRecurrencePoints`: deterministic stratified sampling per category
 *   - `computeRecurrence`: unrolled 3D squared-distance loop + O(M) Quickselect quantile
 *     + single-pass symmetric category summary matrix (no temporary N×N boolean masks)
 *   - `plotRecurrence`: ImageData Uint32Array recurrence matrix + category/label strips +
 *     Viridis category summary heatmap + interactive recurrence-rate slider
 */

import {
  packRGBA,
  unpackRGB,
  categoryColors,
  buildCategoryLUT,
  getViridisLUT,
  normalizeTensor,
  createSeededRng,
  quantileInPlace,
  createCard,
  createHiDPICanvas,
  createBufferCanvas,
  drawColorbar,
  exportCanvasPNG,
} from './core.js';

/**
 * Select a category-sorted subsample of latent states (matching Python `select_recurrence_points`).
 */
export function selectRecurrencePoints(YInput, BInput, categoryPerEpochInput, options = {}) {
  const {
    epochsPerCategory = 10,
    timeStep = 4,
    seed = 0,
  } = options;

  const Yt = normalizeTensor(YInput, 'float32');
  const Bt = normalizeTensor(BInput, 'int32');
  const Ct = normalizeTensor(categoryPerEpochInput, 'int32');

  const totalEpochs = Yt.shape[0];
  const timePerEpoch = Yt.shape[1];
  const dims = Yt.shape[2] || 3;
  const rng = createSeededRng(seed);

  // Group epoch indices by sorted unique category
  const byCategory = new Map();
  for (let e = 0; e < totalEpochs; e++) {
    const c = Ct.data[e];
    let list = byCategory.get(c);
    if (!list) {
      list = [];
      byCategory.set(c, list);
    }
    list.push(e);
  }
  const uniqueCats = Array.from(byCategory.keys()).sort((a, b) => a - b);

  const selectedEpochs = [];
  for (const cat of uniqueCats) {
    const list = byCategory.get(cat).slice();
    const take = Math.min(epochsPerCategory, list.length);
    // Partial Fisher-Yates shuffle (O(take))
    for (let i = 0; i < take; i++) {
      const j = i + Math.floor(rng() * (list.length - i));
      const tmp = list[i];
      list[i] = list[j];
      list[j] = tmp;
    }
    const chosen = list.slice(0, take).sort((a, b) => a - b);
    for (let i = 0; i < chosen.length; i++) selectedEpochs.push(chosen[i]);
  }

  const nSelected = selectedEpochs.length;
  const pointsPerEpoch = Math.ceil(timePerEpoch / timeStep);
  const numberOfPoints = nSelected * pointsPerEpoch;

  const points = new Float32Array(numberOfPoints * dims);
  const pointLabels = new Int32Array(numberOfPoints);
  const pointCategories = new Int32Array(numberOfPoints);
  const pointEpochs = new Int32Array(numberOfPoints);

  const srcY = Yt.data;
  const srcB = Bt.data;

  let pIdx = 0;
  for (let ei = 0; ei < nSelected; ei++) {
    const ep = selectedEpochs[ei];
    const cat = Ct.data[ep];
    const yBase = ep * timePerEpoch * dims;
    const bBase = ep * timePerEpoch;
    for (let t = 0; t < timePerEpoch; t += timeStep) {
      const sOff = yBase + t * dims;
      const dOff = pIdx * dims;
      for (let d = 0; d < dims; d++) {
        points[dOff + d] = srcY[sOff + d];
      }
      pointLabels[pIdx] = srcB[bBase + t];
      pointCategories[pIdx] = cat;
      pointEpochs[pIdx] = ei;
      pIdx++;
    }
  }

  const epochBoundaries = new Float32Array(Math.max(0, nSelected - 1));
  for (let e = 1; e < nSelected; e++) {
    epochBoundaries[e - 1] = e * pointsPerEpoch - 0.5;
  }

  return {
    points,
    dims,
    numberOfPoints,
    pointLabels,
    pointCategories,
    pointEpochs,
    epochBoundaries,
  };
}

/**
 * Compute squared upper-triangle pairwise distances into a compact Float32Array(N*(N-1)/2).
 * Specialized unrolled path for D === 3 (BunDLe-Net default) avoids inner-loop overhead.
 */
export function computeUpperSquaredDistances(points, n, dims) {
  const m = (n * (n - 1)) / 2;
  const upperSq = new Float32Array(m);
  let k = 0;

  if (dims === 3) {
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const x0 = points[i3], y0 = points[i3 + 1], z0 = points[i3 + 2];
      for (let j = i + 1; j < n; j++) {
        const j3 = j * 3;
        const dx = x0 - points[j3];
        const dy = y0 - points[j3 + 1];
        const dz = z0 - points[j3 + 2];
        upperSq[k++] = dx * dx + dy * dy + dz * dz;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      const iBase = i * dims;
      for (let j = i + 1; j < n; j++) {
        const jBase = j * dims;
        let sum = 0;
        for (let d = 0; d < dims; d++) {
          const diff = points[iBase + d] - points[jBase + d];
          sum += diff * diff;
        }
        upperSq[k++] = sum;
      }
    }
  }
  return upperSq;
}

/**
 * Threshold upper-triangle squared distances at `recurrenceRate` and compute:
 *   - binary `recurrence` Uint8Array (N * N)
 *   - `categoryMatrix` Float64Array (C * C) over pairs from different epochs with label != 0
 *   - `epsilon` (Euclidean threshold)
 */
export function thresholdRecurrence(upperSq, n, pointLabels, pointCategories, pointEpochs, recurrenceRate = 0.1) {
  // Copy only for O(M) quickselect so caller can reuse upperSq for interactive slider updates!
  const scratch = new Float32Array(upperSq);
  const epsSq = quantileInPlace(scratch, recurrenceRate);
  const epsilon = Math.sqrt(Math.max(0, epsSq));

  // Map unique categories -> compact 0..C-1 indices
  const catSet = new Set();
  for (let i = 0; i < n; i++) catSet.add(pointCategories[i]);
  const categories = Array.from(catSet).sort((a, b) => a - b);
  const C = categories.length;
  const catLookup = new Map();
  categories.forEach((c, idx) => catLookup.set(c, idx));

  const ptCatIdx = new Int32Array(n);
  const afterOnset = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    ptCatIdx[i] = catLookup.get(pointCategories[i]);
    afterOnset[i] = pointLabels[i] !== 0 ? 1 : 0;
  }

  const recurrence = new Uint8Array(n * n);
  const hits = new Float64Array(C * C);
  const totals = new Float64Array(C * C);

  // Diagonal: distance 0 < epsSq
  const diagVal = epsSq > 0 ? 1 : 0;
  for (let i = 0; i < n; i++) {
    recurrence[i * n + i] = diagVal;
  }

  // Single symmetric pass over upper triangle (zero temporary boolean matrices)
  let k = 0;
  for (let i = 0; i < n; i++) {
    const rowOff = i * n;
    const epI = pointEpochs[i];
    const onI = afterOnset[i];
    const ci = ptCatIdx[i];
    const ciRow = ci * C;

    for (let j = i + 1; j < n; j++) {
      const isRec = upperSq[k++] < epsSq ? 1 : 0;
      if (isRec) {
        recurrence[rowOff + j] = 1;
        recurrence[j * n + i] = 1;
      }
      if (onI && afterOnset[j] && epI !== pointEpochs[j]) {
        const cj = ptCatIdx[j];
        if (ci === cj) {
          totals[ciRow + cj] += 2;
          if (isRec) hits[ciRow + cj] += 2;
        } else {
          totals[ciRow + cj] += 1;
          totals[cj * C + ci] += 1;
          if (isRec) {
            hits[ciRow + cj] += 1;
            hits[cj * C + ci] += 1;
          }
        }
      }
    }
  }

  const categoryMatrix = new Float64Array(C * C);
  for (let idx = 0; idx < C * C; idx++) {
    categoryMatrix[idx] = totals[idx] > 0 ? hits[idx] / totals[idx] : 0;
  }

  return { recurrence, categoryMatrix, categories, epsilon, epsSq };
}

/**
 * Full recurrence computation pipeline (Node-safe & testable).
 */
export function computeRecurrence(YInput, BInput, categoryPerEpochInput, options = {}) {
  const {
    epochsPerCategory = 10,
    timeStep = 4,
    recurrenceRate = 0.1,
    maxPoints = 5000,
    seed = 0,
  } = options;

  const sample = selectRecurrencePoints(YInput, BInput, categoryPerEpochInput, {
    epochsPerCategory,
    timeStep,
    seed,
  });
  const n = sample.numberOfPoints;
  if (n > maxPoints) {
    throw new Error(
      `${n} Punkte > maxPoints=${maxPoints}. epochsPerCategory verkleinern oder timeStep vergrößern.`
    );
  }
  const upperSq = computeUpperSquaredDistances(sample.points, n, sample.dims);
  const res = thresholdRecurrence(
    upperSq, n, sample.pointLabels, sample.pointCategories, sample.pointEpochs, recurrenceRate
  );
  return { ...sample, ...res, upperSq };
}

/**
 * Render interactive Recurrence Plot (left: N×N recurrence matrix + category/label strips,
 * right: Viridis category summary matrix + live recurrence-rate slider).
 *
 * Accepts either:
 *   A) Raw tensors `{ Y, B, categoryPerEpoch, stateNames, epochsPerCategory, timeStep, recurrenceRate, maxPoints, seed, title }`
 *   B) Precomputed tensors from Python `{ points, dims, pointLabels, pointCategories, pointEpochs, epochBoundaries, recurrence, categoryMatrix, categories, epsilon, recurrenceRate, timeStep, stateNames, title }`
 */
export function plotRecurrence(container, params) {
  const {
    stateNames = [],
    epochsPerCategory = 10,
    timeStep = 4,
    recurrenceRate: initialRate = 0.1,
    maxPoints = 5000,
    seed = 0,
    title = 'Rekurrenzanalyse des latenten Raums',
    width: explicitWidth,
  } = params;

  const t0 = performance.now();

  let n;
  let pointLabels;
  let pointCategories;
  let pointEpochs;
  let epochBoundaries;
  let recurrence;
  let categoryMatrix;
  let categories;
  let epsilon;
  let upperSq = null;
  let pointsData = null;
  let pointsDims = 3;

  if (params.precomputed) {
    const p = params.precomputed;
    pointLabels = normalizeTensor(p.pointLabels, 'int32').data;
    pointCategories = normalizeTensor(p.pointCategories, 'int32').data;
    pointEpochs = normalizeTensor(p.pointEpochs, 'int32').data;
    epochBoundaries = normalizeTensor(p.epochBoundaries || [], 'float32').data;
    recurrence = normalizeTensor(p.recurrence, 'uint8').data;
    const cmT = normalizeTensor(p.categoryMatrix, 'float32');
    categoryMatrix = cmT.data;
    categories = Array.from(normalizeTensor(p.categories, 'int32').data);
    epsilon = p.epsilon;
    n = pointLabels.length;
    if (p.points) {
      const ptT = normalizeTensor(p.points, 'float32');
      pointsData = ptT.data;
      pointsDims = ptT.shape[1] || 3;
    }
  } else {
    const computed = computeRecurrence(params.Y, params.B, params.categoryPerEpoch, {
      epochsPerCategory,
      timeStep,
      recurrenceRate: initialRate,
      maxPoints,
      seed,
    });
    n = computed.numberOfPoints;
    pointLabels = computed.pointLabels;
    pointCategories = computed.pointCategories;
    pointEpochs = computed.pointEpochs;
    epochBoundaries = computed.epochBoundaries;
    recurrence = computed.recurrence;
    categoryMatrix = computed.categoryMatrix;
    categories = computed.categories;
    epsilon = computed.epsilon;
    upperSq = computed.upperSq;
  }

  let currentRate = initialRate;
  const computeMs = performance.now() - t0;

  // Color LUTs
  const nCatTotal = Math.max(stateNames.length, (categories[categories.length - 1] || 0) + 1);
  const catLut = buildCategoryLUT(nCatTotal, true);
  const viridisLut = getViridisLUT();
  const WHITE = packRGBA(255, 255, 255, 255);
  const DARK = packRGBA(24, 24, 27, 255);

  function buildMatrixBuffer(recArr) {
    return createBufferCanvas(n, n, (pix) => {
      const len = n * n;
      for (let i = 0; i < len; i++) {
        pix[i] = recArr[i] ? DARK : WHITE;
      }
    });
  }

  let matrixBuf = buildMatrixBuffer(recurrence);
  const topStripBuf = createBufferCanvas(n, 1, (pix) => {
    for (let i = 0; i < n; i++) {
      const c = pointCategories[i];
      pix[i] = catLut[(c >= 0 && c < catLut.length) ? c : 0];
    }
  });
  const leftStripBuf = createBufferCanvas(1, n, (pix) => {
    for (let i = 0; i < n; i++) {
      const c = pointLabels[i];
      pix[i] = catLut[(c >= 0 && c < catLut.length) ? c : 0];
    }
  });

  // UI Layout
  const { card, controls, perfBadge } = createCard(container, title);
  const wrap = document.createElement('div');
  wrap.className = 'bnp-canvas-wrap';
  card.appendChild(wrap);

  const tooltip = document.createElement('div');
  tooltip.className = 'bnp-tooltip';
  wrap.appendChild(tooltip);

  const width = explicitWidth || Math.max(820, Math.min(1260, wrap.clientWidth || 1060));
  const matrixSize = Math.min(480, Math.floor(width * 0.48));
  const stripThick = 16;
  const stripGap = 4;
  const padL = 44;
  const padT = 36;
  const padB = 56;
  const gapMid = 104;
  const sumSize = Math.min(340, Math.max(210, width - padL - stripThick - stripGap - matrixSize - gapMid - 86));
  const totalHeight = Math.max(padT + stripThick + stripGap + matrixSize + padB, padT + sumSize + 120);

  const matBox = {
    x: padL + stripThick + stripGap,
    y: padT + stripThick + stripGap,
    w: matrixSize,
    h: matrixSize,
  };
  const topStripBox = { x: matBox.x, y: padT, w: matrixSize, h: stripThick };
  const leftStripBox = { x: padL, y: matBox.y, w: stripThick, h: matrixSize };
  const sumBox = {
    x: matBox.x + matBox.w + gapMid,
    y: matBox.y + Math.max(0, Math.floor((matrixSize - sumSize) / 2) - 18),
    w: sumSize,
    h: sumSize,
  };

  const { canvas, ctx } = createHiDPICanvas(width, totalHeight);
  wrap.appendChild(canvas);

  // Category legend below
  if (stateNames.length > 0) {
    const colors = categoryColors(stateNames.length, true);
    const leg = document.createElement('div');
    leg.className = 'bnp-legend';
    for (let i = 0; i < stateNames.length; i++) {
      const item = document.createElement('span');
      item.className = 'bnp-legend-item';
      const sw = document.createElement('span');
      sw.className = 'bnp-swatch';
      sw.style.background = colors[i];
      item.appendChild(sw);
      item.appendChild(document.createTextNode(stateNames[i]));
      leg.appendChild(item);
    }
    card.appendChild(leg);
  }

  // Interactive zoom window on recurrence matrix [vStart, vEnd]
  let vStart = 0;
  let vEnd = n;

  function render() {
    const f0 = performance.now();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, totalHeight);

    const span = Math.max(1, vEnd - vStart);

    // 1) Recurrence matrix & strips
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(matrixBuf, vStart, vStart, span, span, matBox.x, matBox.y, matBox.w, matBox.h);
    ctx.drawImage(topStripBuf, vStart, 0, span, 1, topStripBox.x, topStripBox.y, topStripBox.w, topStripBox.h);
    ctx.drawImage(leftStripBuf, 0, vStart, 1, span, leftStripBox.x, leftStripBox.y, leftStripBox.w, leftStripBox.h);
    ctx.restore();

    // Epoch boundaries on recurrence matrix
    if (epochBoundaries.length > 0) {
      ctx.save();
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.28)';
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      for (let i = 0; i < epochBoundaries.length; i++) {
        const b = epochBoundaries[i];
        if (b < vStart || b > vEnd) continue;
        const frac = (b - vStart) / span;
        const px = matBox.x + frac * matBox.w;
        const py = matBox.y + frac * matBox.h;
        ctx.moveTo(px, matBox.y); ctx.lineTo(px, matBox.y + matBox.h);
        ctx.moveTo(matBox.x, py); ctx.lineTo(matBox.x + matBox.w, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Borders
    ctx.strokeStyle = '#9ca3af';
    ctx.lineWidth = 1;
    ctx.strokeRect(matBox.x + 0.5, matBox.y + 0.5, matBox.w - 1, matBox.h - 1);
    ctx.strokeRect(topStripBox.x + 0.5, topStripBox.y + 0.5, topStripBox.w - 1, topStripBox.h - 1);
    ctx.strokeRect(leftStripBox.x + 0.5, leftStripBox.y + 0.5, leftStripBox.w - 1, leftStripBox.h - 1);

    // Left panel titles & axis labels
    ctx.fillStyle = '#111827';
    ctx.font = '600 12.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(
      `Rekurrenzmatrix, ε = ${epsilon.toFixed(3)} (Rate ${(currentRate * 100).toFixed(0)}%)`,
      matBox.x + matBox.w / 2,
      topStripBox.y - 7
    );

    ctx.fillStyle = '#374151';
    ctx.font = '11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textBaseline = 'top';
    ctx.fillText(
      `Zustand j (sortiert nach Kategorie, jeder ${timeStep}. Zeitpunkt)`,
      matBox.x + matBox.w / 2,
      matBox.y + matBox.h + 10
    );

    ctx.save();
    ctx.translate(16, matBox.y + matBox.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Zustand i', 0, 0);
    ctx.restore();

    // 2) Right panel: Category summary heatmap
    const C = categories.length;
    let cMin = Infinity, cMax = -Infinity;
    for (let i = 0; i < C * C; i++) {
      const v = categoryMatrix[i];
      if (v < cMin) cMin = v;
      if (v > cMax) cMax = v;
    }
    if (!Number.isFinite(cMin)) { cMin = 0; cMax = 1; }
    const cSpan = (cMax - cMin) || 1;
    const cellW = sumBox.w / Math.max(1, C);
    const cellH = sumBox.h / Math.max(1, C);

    ctx.font = '600 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let r = 0; r < C; r++) {
      for (let col = 0; col < C; col++) {
        const val = categoryMatrix[r * C + col];
        const lutIdx = Math.max(0, Math.min(255, Math.round(((val - cMin) / cSpan) * 255)));
        const [cr, cg, cb] = unpackRGB(viridisLut[lutIdx]);
        const cx = sumBox.x + col * cellW;
        const cy = sumBox.y + r * cellH;
        ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
        ctx.fillRect(cx, cy, cellW + 0.5, cellH + 0.5);

        // Perceptual luminance for contrast-aware cell annotation
        const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
        ctx.fillStyle = lum > 155 ? '#111827' : '#ffffff';
        ctx.fillText(val.toFixed(2), cx + cellW / 2, cy + cellH / 2);
      }
    }

    ctx.strokeStyle = '#9ca3af';
    ctx.lineWidth = 1;
    ctx.strokeRect(sumBox.x + 0.5, sumBox.y + 0.5, sumBox.w - 1, sumBox.h - 1);

    // Category axis labels on summary heatmap
    ctx.fillStyle = '#374151';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    for (let i = 0; i < C; i++) {
      const name = stateNames[categories[i]] || `Kat ${categories[i]}`;
      // Y labels (left of summary heatmap)
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(name, sumBox.x - 7, sumBox.y + (i + 0.5) * cellH);

      // X labels (rotated 45 deg below summary heatmap)
      ctx.save();
      ctx.translate(sumBox.x + (i + 0.5) * cellW, sumBox.y + sumBox.h + 8);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(name, 0, 0);
      ctx.restore();
    }

    ctx.fillStyle = '#111827';
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('Mittlere Rekurrenzrate zwischen Kategorien', sumBox.x + sumBox.w / 2, sumBox.y - 20);
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillStyle = '#6b7280';
    ctx.fillText('(verschiedene Epochen, nach Bildbeginn)', sumBox.x + sumBox.w / 2, sumBox.y - 6);

    drawColorbar(ctx, viridisLut, sumBox.x + sumBox.w + 12, sumBox.y, 14, sumBox.h, cMin, cMax);

    const drawMs = performance.now() - f0;
    perfBadge.textContent = `${n}×${n} Punkte · Calc ${computeMs.toFixed(1)} ms · Draw ${drawMs.toFixed(1)} ms`;
  }

  // Controls (including live recurrence-rate slider when distances are available/computable!)
  if (upperSq || pointsData) {
    const rateLabel = document.createElement('label');
    rateLabel.className = 'bnp-slider-label';
    const rateText = document.createElement('span');
    rateText.textContent = `Rate: ${(currentRate * 100).toFixed(0)}%`;
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '0.01';
    slider.max = '0.40';
    slider.step = '0.01';
    slider.value = String(currentRate);
    slider.style.width = '90px';
    slider.oninput = () => {
      currentRate = parseFloat(slider.value);
      rateText.textContent = `Rate: ${(currentRate * 100).toFixed(0)}%`;
      if (!upperSq && pointsData) {
        upperSq = computeUpperSquaredDistances(pointsData, n, pointsDims);
      }
      const updated = thresholdRecurrence(
        upperSq, n, pointLabels, pointCategories, pointEpochs, currentRate
      );
      recurrence = updated.recurrence;
      categoryMatrix = updated.categoryMatrix;
      epsilon = updated.epsilon;
      matrixBuf = buildMatrixBuffer(recurrence);
      render();
    };
    rateLabel.appendChild(rateText);
    rateLabel.appendChild(slider);
    controls.appendChild(rateLabel);
  }

  const resetBtn = document.createElement('button');
  resetBtn.className = 'bnp-btn';
  resetBtn.textContent = 'Reset Zoom';
  resetBtn.onclick = () => { vStart = 0; vEnd = n; render(); };

  const pngBtn = document.createElement('button');
  pngBtn.className = 'bnp-btn';
  pngBtn.textContent = 'PNG';
  pngBtn.onclick = () => exportCanvasPNG(canvas, 'recurrence_plot.png');

  controls.appendChild(perfBadge);
  controls.appendChild(resetBtn);
  controls.appendChild(pngBtn);

  // Hover & zoom on recurrence matrix and summary heatmap
  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (mx >= matBox.x && mx <= matBox.x + matBox.w && my >= matBox.y && my <= matBox.y + matBox.h) {
      const span = vEnd - vStart;
      const j = Math.max(0, Math.min(n - 1, Math.floor(vStart + ((mx - matBox.x) / matBox.w) * span)));
      const i = Math.max(0, Math.min(n - 1, Math.floor(vStart + ((my - matBox.y) / matBox.h) * span)));
      const rec = recurrence[i * n + j] ? 'Ja (rekurrent)' : 'Nein';
      const catI = stateNames[pointCategories[i]] || `Kat ${pointCategories[i]}`;
      const catJ = stateNames[pointCategories[j]] || `Kat ${pointCategories[j]}`;
      const lblI = stateNames[pointLabels[i]] || `Lbl ${pointLabels[i]}`;
      tooltip.textContent = `i=${i} (Ep ${pointEpochs[i]}, ${catI}, Label: ${lblI})\nj=${j} (Ep ${pointEpochs[j]}, ${catJ})\nRekurrent: ${rec}`;
      tooltip.style.display = 'block';
      tooltip.style.left = `${Math.min(width - 240, mx + 12)}px`;
      tooltip.style.top = `${Math.max(4, my - 12)}px`;
    } else if (mx >= sumBox.x && mx <= sumBox.x + sumBox.w && my >= sumBox.y && my <= sumBox.y + sumBox.h) {
      const C = categories.length;
      const col = Math.max(0, Math.min(C - 1, Math.floor(((mx - sumBox.x) / sumBox.w) * C)));
      const row = Math.max(0, Math.min(C - 1, Math.floor(((my - sumBox.y) / sumBox.h) * C)));
      const nameA = stateNames[categories[row]] || `Kat ${categories[row]}`;
      const nameB = stateNames[categories[col]] || `Kat ${categories[col]}`;
      const val = categoryMatrix[row * C + col];
      tooltip.textContent = `${nameA} ↔ ${nameB}\nMittlere Rekurrenzrate: ${(val * 100).toFixed(2)}%`;
      tooltip.style.display = 'block';
      tooltip.style.left = `${Math.min(width - 210, mx + 12)}px`;
      tooltip.style.top = `${Math.max(4, my - 12)}px`;
    } else {
      tooltip.style.display = 'none';
    }
  });

  canvas.addEventListener('mouseleave', () => {
    tooltip.style.display = 'none';
  });

  canvas.addEventListener('wheel', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < matBox.x || mx > matBox.x + matBox.w || my < matBox.y || my > matBox.y + matBox.h) return;
    e.preventDefault();
    const frac = ((mx - matBox.x) / matBox.w + (my - matBox.y) / matBox.h) * 0.5;
    const center = vStart + frac * (vEnd - vStart);
    const factor = e.deltaY < 0 ? 0.78 : 1.28;
    const newSpan = Math.max(20, Math.min(n, (vEnd - vStart) * factor));
    vStart = Math.max(0, center - frac * newSpan);
    vEnd = Math.min(n, vStart + newSpan);
    if (vEnd - vStart < newSpan) vStart = Math.max(0, vEnd - newSpan);
    render();
  }, { passive: false });

  render();

  return {
    canvas,
    render,
    recurrence,
    categoryMatrix,
    categories,
    epsilon,
    elapsedMs: performance.now() - t0,
  };
}
