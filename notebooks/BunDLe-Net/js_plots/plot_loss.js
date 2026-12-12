/**
 * Fast Canvas 2D implementation of `plot_loss`.
 * Renders:
 *   1. Training vs. Test L_Behavior + chance line
 *   2. Training vs. Test Accuracy + chance line
 *   3. Per-batch logarithmic loss (L_Markov, L_Behavior, Total) with M4 min-max
 *      decimation so 100k+ batches render in < 2 ms with interactive zoom/hover.
 */

import {
  SEABORN_DEEP,
  normalizeTensor,
  decimateSeriesMinMax,
  computeNiceTicks,
  computeLogTicks,
  formatTick,
  createCard,
  createHiDPICanvas,
  exportCanvasPNG,
} from './core.js';

function drawLinePanel(ctx, box, seriesList, options) {
  const { x, y, w, h } = box;
  const {
    xMin, xMax, yMin, yMax,
    logY = false,
    xLabel = '', yLabel = '',
    title = '',
    hline = null,
    xOffset = 0,
  } = options;

  const xSpan = (xMax - xMin) || 1;
  const logMin = logY ? Math.log10(Math.max(1e-12, yMin)) : 0;
  const logMax = logY ? Math.log10(Math.max(1e-12, yMax)) : 1;
  const ySpan = logY ? ((logMax - logMin) || 1) : ((yMax - yMin) || 1);

  const mapX = (vx) => x + ((vx - xMin) / xSpan) * w;
  const mapY = (vy) => {
    if (logY) {
      const lv = Math.log10(Math.max(1e-12, vy));
      return y + h - ((lv - logMin) / ySpan) * h;
    }
    return y + h - ((vy - yMin) / ySpan) * h;
  };

  // Panel background
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(x, y, w, h);

  // Grid & ticks
  const xTicks = computeNiceTicks(xMin, xMax, Math.max(3, Math.floor(w / 85)));
  const yTicks = logY
    ? computeLogTicks(yMin, yMax)
    : computeNiceTicks(yMin, yMax, Math.max(3, Math.floor(h / 45)));

  ctx.save();
  ctx.strokeStyle = '#e5e7eb';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const tx of xTicks) {
    const px = Math.round(mapX(tx)) + 0.5;
    if (px >= x && px <= x + w) {
      ctx.moveTo(px, y);
      ctx.lineTo(px, y + h);
    }
  }
  for (const ty of yTicks) {
    const py = Math.round(mapY(ty)) + 0.5;
    if (py >= y && py <= y + h) {
      ctx.moveTo(x, py);
      ctx.lineTo(x + w, py);
    }
  }
  ctx.stroke();

  // Clip plot area
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();

  // Optional horizontal reference line (chance level)
  if (hline && Number.isFinite(hline.value)) {
    const py = mapY(hline.value);
    ctx.save();
    ctx.strokeStyle = hline.color || '#6b7280';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(x, py);
    ctx.lineTo(x + w, py);
    ctx.stroke();
    ctx.restore();
  }

  // Series lines (M4 pixel-exact decimation)
  const iStart = Math.max(0, Math.floor(xMin - xOffset));
  const iEnd = Math.ceil(xMax - xOffset);
  for (const s of seriesList) {
    const dec = decimateSeriesMinMax(s.data, iStart, iEnd, w, s.stride || 1, s.offset || 0);
    if (dec.length === 0) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.lineWidth || 1.7;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < dec.length; i++) {
      const val = dec.ys[i];
      if (!Number.isFinite(val) || (logY && val <= 0)) {
        started = false;
        continue;
      }
      const px = mapX(dec.xs[i] + xOffset);
      const py = mapY(val);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }
  ctx.restore();

  // Axes border
  ctx.strokeStyle = '#9ca3af';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  // Tick labels
  ctx.fillStyle = '#4b5563';
  ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const tx of xTicks) {
    const px = mapX(tx);
    if (px >= x - 2 && px <= x + w + 2) {
      ctx.fillText(formatTick(tx), px, y + h + 5);
    }
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const ty of yTicks) {
    const py = mapY(ty);
    if (py >= y - 2 && py <= y + h + 2) {
      ctx.fillText(formatTick(ty), x - 6, py);
    }
  }

  // Axis labels & panel title
  ctx.fillStyle = '#1f2937';
  ctx.font = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  if (xLabel) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(xLabel, x + w / 2, y + h + 22);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(x - 46, y + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
  if (title) {
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(title, x, y - 6);
  }

  // In-panel legend (top-right or bottom-right)
  const legendItems = seriesList.map((s) => ({ label: s.label, color: s.color, dashed: false }));
  if (hline && hline.label) {
    legendItems.push({ label: hline.label, color: hline.color || '#6b7280', dashed: true });
  }
  ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  let maxTextW = 0;
  for (const item of legendItems) {
    maxTextW = Math.max(maxTextW, ctx.measureText(item.label).width);
  }
  const legW = maxTextW + 34;
  const legH = legendItems.length * 17 + 10;
  const legX = x + w - legW - 8;
  const legY = options.legendPos === 'bottom-right' ? (y + h - legH - 8) : (y + 8);

  ctx.fillStyle = 'rgba(255,255,255,0.88)';
  ctx.strokeStyle = '#e5e7eb';
  ctx.lineWidth = 1;
  ctx.fillRect(legX, legY, legW, legH);
  ctx.strokeRect(legX + 0.5, legY + 0.5, legW - 1, legH - 1);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (let i = 0; i < legendItems.length; i++) {
    const item = legendItems[i];
    const iy = legY + 13 + i * 17;
    ctx.save();
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 2;
    if (item.dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(legX + 7, iy);
    ctx.lineTo(legX + 23, iy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = '#1f2937';
    ctx.fillText(item.label, legX + 28, iy);
  }

  return { mapX, mapY };
}

function scanMinMax(arr, stride, offset, iStart, iEnd, positiveOnly = false) {
  let lo = Infinity;
  let hi = -Infinity;
  const n = Math.floor((arr.length - offset) / stride);
  const s = Math.max(0, iStart | 0);
  const e = Math.min(n - 1, iEnd | 0);
  for (let i = s; i <= e; i++) {
    const v = arr[i * stride + offset];
    if (!Number.isFinite(v)) continue;
    if (positiveOnly && v <= 0) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

/**
 * Plot training/test epoch curves (loss & accuracy) and logarithmic per-batch losses.
 *
 * @param {HTMLElement|string} container
 * @param {Object} params
 *   - historyPerEpoch: shape (N_epochs, 4) -> [trainLoss, trainAcc, testLoss, testAcc]
 *   - allLosses: shape (N_batches, 3) -> [markovLoss, behaviorLoss, totalLoss]
 *   - chanceLoss: number
 *   - numberOfTargetCategories: number
 *   - chanceAccuracy: number
 *   - gamma: number
 *   - title?: string
 *   - width?: number
 */
export function plotLoss(container, params) {
  const {
    historyPerEpoch,
    allLosses,
    chanceLoss,
    numberOfTargetCategories,
    chanceAccuracy,
    gamma = 0.9,
    title = 'Trainingsverlauf (Loss & Genauigkeit)',
    width: explicitWidth,
  } = params;

  const t0 = performance.now();
  const histT = normalizeTensor(historyPerEpoch, 'float32');
  const lossT = normalizeTensor(allLosses, 'float32');

  const nEpochs = histT.shape[0] || 0;
  const histCols = histT.shape[1] || 4;
  const nBatches = lossT.shape[0] || 0;
  const lossCols = lossT.shape[1] || 3;

  const { card, controls, perfBadge } = createCard(container, title);
  const wrap = document.createElement('div');
  wrap.className = 'bnp-canvas-wrap';
  card.appendChild(wrap);

  const tooltip = document.createElement('div');
  tooltip.className = 'bnp-tooltip';
  wrap.appendChild(tooltip);

  const width = explicitWidth || Math.max(760, Math.min(1200, (wrap.clientWidth || 980)));
  const topH = 260;
  const botH = 240;
  const gapY = 58;
  const padL = 64;
  const padR = 20;
  const padT = 26;
  const padB = 46;
  const gapX = 68;
  const totalHeight = padT + topH + gapY + botH + padB;

  const { canvas, ctx } = createHiDPICanvas(width, totalHeight);
  wrap.appendChild(canvas);

  const halfW = Math.floor((width - padL - padR - gapX) / 2);
  const lossBox = { x: padL, y: padT, w: halfW, h: topH };
  const accBox = { x: padL + halfW + gapX, y: padT, w: halfW, h: topH };
  const batchBox = { x: padL, y: padT + topH + gapY, w: width - padL - padR, h: botH };

  // Build batch series based on gamma (exact parity with plot.py)
  const batchSeries = [];
  if (gamma > 0 && lossCols >= 1) {
    batchSeries.push({
      data: lossT.data, stride: lossCols, offset: 0,
      color: SEABORN_DEEP[0], label: 'L_Markov (× γ)',
    });
  }
  if (gamma < 1 && lossCols >= 2) {
    batchSeries.push({
      data: lossT.data, stride: lossCols, offset: 1,
      color: SEABORN_DEEP[1], label: 'L_Behavior (× 1-γ)',
    });
  }
  if (gamma > 0 && gamma < 1 && lossCols >= 3) {
    batchSeries.push({
      data: lossT.data, stride: lossCols, offset: 2,
      color: SEABORN_DEEP[2], label: 'Total loss L',
    });
  }

  const lossSeries = [
    { data: histT.data, stride: histCols, offset: 0, color: SEABORN_DEEP[0], label: 'Training' },
    { data: histT.data, stride: histCols, offset: 2, color: SEABORN_DEEP[1], label: 'Test' },
  ];
  const accSeries = [
    { data: histT.data, stride: histCols, offset: 1, color: SEABORN_DEEP[0], label: 'Training' },
    { data: histT.data, stride: histCols, offset: 3, color: SEABORN_DEEP[1], label: 'Test' },
  ];

  // Interactive zoom state for batch panel
  let batchXMin = 0;
  let batchXMax = Math.max(1, nBatches - 1);
  let hoverState = null;

  function render() {
    const frameStart = performance.now();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, totalHeight);

    // 1) Epoch Loss panel
    const [lMin0, lMax0] = scanMinMax(histT.data, histCols, 0, 0, nEpochs - 1);
    const [lMin1, lMax1] = scanMinMax(histT.data, histCols, 2, 0, nEpochs - 1);
    let yMinL = Math.min(lMin0, lMin1, chanceLoss);
    let yMaxL = Math.max(lMax0, lMax1, chanceLoss);
    if (!Number.isFinite(yMinL)) { yMinL = 0; yMaxL = 1; }
    const padLRange = (yMaxL - yMinL) * 0.08 || 0.1;

    const lossMap = drawLinePanel(ctx, lossBox, lossSeries, {
      xMin: 1,
      xMax: Math.max(2, nEpochs),
      yMin: yMinL - padLRange,
      yMax: yMaxL + padLRange,
      xOffset: 1,
      xLabel: 'Trainingsepoche',
      yLabel: 'L_Behavior',
      title: 'Behavior Loss pro Epoche',
      hline: { value: chanceLoss, label: `Raten: ln(${numberOfTargetCategories})` },
    });

    // 2) Epoch Accuracy panel
    const [aMin0, aMax0] = scanMinMax(histT.data, histCols, 1, 0, nEpochs - 1);
    const [aMin1, aMax1] = scanMinMax(histT.data, histCols, 3, 0, nEpochs - 1);
    let yMinA = Math.min(aMin0, aMin1, chanceAccuracy);
    let yMaxA = Math.max(aMax0, aMax1, chanceAccuracy);
    if (!Number.isFinite(yMinA)) { yMinA = 0; yMaxA = 1; }
    const padARange = (yMaxA - yMinA) * 0.08 || 0.05;

    const accMap = drawLinePanel(ctx, accBox, accSeries, {
      xMin: 1,
      xMax: Math.max(2, nEpochs),
      yMin: Math.max(0, yMinA - padARange),
      yMax: Math.min(1, yMaxA + padARange),
      xOffset: 1,
      xLabel: 'Trainingsepoche',
      yLabel: 'Genauigkeit',
      title: 'Genauigkeit pro Epoche',
      legendPos: 'bottom-right',
      hline: { value: chanceAccuracy, label: `Raten: 1/${numberOfTargetCategories}` },
    });

    // 3) Batch Loss (log scale)
    let bLo = Infinity;
    let bHi = -Infinity;
    for (const s of batchSeries) {
      const [lo, hi] = scanMinMax(s.data, s.stride, s.offset, Math.floor(batchXMin), Math.ceil(batchXMax), true);
      if (lo < bLo) bLo = lo;
      if (hi > bHi) bHi = hi;
    }
    if (!Number.isFinite(bLo) || bLo <= 0) { bLo = 1e-3; bHi = 1; }
    const batchMap = drawLinePanel(ctx, batchBox, batchSeries, {
      xMin: batchXMin,
      xMax: batchXMax,
      yMin: bLo * 0.85,
      yMax: bHi * 1.15,
      logY: true,
      xOffset: 0,
      xLabel: 'Batch (Scroll zum Zoomen, Ziehen zum Verschieben)',
      yLabel: 'Loss (log)',
      title: `Loss pro Batch (${nBatches.toLocaleString()} Batches, γ = ${gamma})`,
    });

    // Crosshair overlay
    if (hoverState) {
      const { box, px } = hoverState;
      ctx.save();
      ctx.strokeStyle = 'rgba(17, 24, 39, 0.35)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, box.y);
      ctx.lineTo(px, box.y + box.h);
      ctx.stroke();
      ctx.restore();
    }

    const dt = performance.now() - frameStart;
    perfBadge.textContent = `${nBatches.toLocaleString()} Batches · ${dt.toFixed(1)} ms`;
    return { lossMap, accMap, batchMap };
  }

  // Controls
  const resetBtn = document.createElement('button');
  resetBtn.className = 'bnp-btn';
  resetBtn.textContent = 'Reset Zoom';
  resetBtn.onclick = () => {
    batchXMin = 0;
    batchXMax = Math.max(1, nBatches - 1);
    render();
  };

  const pngBtn = document.createElement('button');
  pngBtn.className = 'bnp-btn';
  pngBtn.textContent = 'PNG';
  pngBtn.onclick = () => exportCanvasPNG(canvas, 'plot_loss.png');

  controls.appendChild(perfBadge);
  controls.appendChild(resetBtn);
  controls.appendChild(pngBtn);

  // Interactions (drag pan & wheel zoom on batch plot, hover on all panels)
  let dragging = false;
  let dragStartX = 0;
  let dragStartMin = 0;
  let dragStartMax = 0;

  function inBox(mx, my, b) {
    return mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h;
  }

  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (inBox(mx, my, batchBox)) {
      dragging = true;
      dragStartX = mx;
      dragStartMin = batchXMin;
      dragStartMax = batchXMax;
      canvas.style.cursor = 'grabbing';
    }
  });

  window.addEventListener('mouseup', () => {
    if (dragging) {
      dragging = false;
      canvas.style.cursor = 'default';
    }
  });

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragging) {
      const span = dragStartMax - dragStartMin;
      const dx = ((mx - dragStartX) / batchBox.w) * span;
      let nextMin = dragStartMin - dx;
      let nextMax = dragStartMax - dx;
      if (nextMin < 0) { nextMax -= nextMin; nextMin = 0; }
      if (nextMax > nBatches - 1) { nextMin -= (nextMax - (nBatches - 1)); nextMax = nBatches - 1; }
      batchXMin = Math.max(0, nextMin);
      batchXMax = Math.min(Math.max(1, nBatches - 1), nextMax);
      render();
      return;
    }

    let text = '';
    let activeBox = null;
    if (inBox(mx, my, lossBox) && nEpochs > 0) {
      activeBox = lossBox;
      const idx = Math.max(0, Math.min(nEpochs - 1, Math.round(((mx - lossBox.x) / lossBox.w) * (nEpochs - 1))));
      text = `Epoche ${idx + 1}\nTraining: ${histT.data[idx * histCols].toFixed(4)}\nTest:     ${histT.data[idx * histCols + 2].toFixed(4)}`;
    } else if (inBox(mx, my, accBox) && nEpochs > 0) {
      activeBox = accBox;
      const idx = Math.max(0, Math.min(nEpochs - 1, Math.round(((mx - accBox.x) / accBox.w) * (nEpochs - 1))));
      text = `Epoche ${idx + 1}\nTraining: ${(histT.data[idx * histCols + 1] * 100).toFixed(2)}%\nTest:     ${(histT.data[idx * histCols + 3] * 100).toFixed(2)}%`;
    } else if (inBox(mx, my, batchBox) && nBatches > 0) {
      activeBox = batchBox;
      const idx = Math.max(0, Math.min(nBatches - 1, Math.round(batchXMin + ((mx - batchBox.x) / batchBox.w) * (batchXMax - batchXMin))));
      const lines = [`Batch ${idx}`];
      for (const s of batchSeries) {
        lines.push(`${s.label}: ${s.data[idx * s.stride + s.offset].toExponential(3)}`);
      }
      text = lines.join('\n');
    }

    if (activeBox) {
      hoverState = { box: activeBox, px: mx };
      tooltip.textContent = text;
      tooltip.style.display = 'block';
      const left = Math.min(width - 190, mx + 12);
      const top = Math.max(4, my - 12);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
      render();
    } else if (hoverState) {
      hoverState = null;
      tooltip.style.display = 'none';
      render();
    }
  });

  canvas.addEventListener('mouseleave', () => {
    hoverState = null;
    tooltip.style.display = 'none';
    render();
  });

  canvas.addEventListener('wheel', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (!inBox(mx, my, batchBox) || nBatches < 3) return;
    e.preventDefault();
    const frac = (mx - batchBox.x) / batchBox.w;
    const center = batchXMin + frac * (batchXMax - batchXMin);
    const factor = e.deltaY < 0 ? 0.78 : 1.28;
    const newSpan = Math.max(10, Math.min(nBatches - 1, (batchXMax - batchXMin) * factor));
    batchXMin = Math.max(0, center - frac * newSpan);
    batchXMax = Math.min(nBatches - 1, batchXMin + newSpan);
    if (batchXMax - batchXMin < newSpan) batchXMin = Math.max(0, batchXMax - newSpan);
    render();
  }, { passive: false });

  render();
  return {
    canvas,
    render,
    elapsedMs: performance.now() - t0,
  };
}
