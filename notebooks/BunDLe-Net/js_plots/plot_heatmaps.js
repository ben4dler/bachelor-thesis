/**
 * Fast Canvas 2D implementations of:
 *   - `plottingNeuronalBehavioural`: EEG activity heatmap + category color strip
 *   - `plotLatentTimeseries`: latent coordinate curves overlaid on category color bands
 *
 * Performance:
 * - Direct Uint32Array writes into offscreen ImageData via 256-entry RGB LUTs (zero fillRect loops)
 * - Blitted with hardware-accelerated drawImage + imageSmoothingEnabled = false
 * - O(N) Quickselect 99th-percentile auto-scaling
 * - Pixel-exact M4 min-max decimation for latent curves
 * - Interactive horizontal zoom/pan + exact hover readouts at 60 FPS
 */

import {
  categoryColors,
  buildCategoryLUT,
  getRdBuReversedLUT,
  normalizeTensor,
  concatenateEpochs,
  absPercentile,
  decimateSeriesMinMax,
  computeNiceTicks,
  formatTick,
  createCard,
  createHiDPICanvas,
  createBufferCanvas,
  drawColorbar,
  exportCanvasPNG,
} from './core.js';

function attachCategoryLegend(card, stateNames, light = true) {
  if (!stateNames || stateNames.length === 0) return;
  const colors = categoryColors(stateNames.length, light);
  const leg = document.createElement('div');
  leg.className = 'bnp-legend';
  for (let i = 0; i < stateNames.length; i++) {
    const item = document.createElement('span');
    item.className = 'bnp-legend-item';
    const swatch = document.createElement('span');
    swatch.className = 'bnp-swatch';
    swatch.style.background = colors[i];
    item.appendChild(swatch);
    item.appendChild(document.createTextNode(stateNames[i]));
    leg.appendChild(item);
  }
  card.appendChild(leg);
}

/**
 * EEG activity heatmap (top) + category strip (bottom), matching Python `plotting_neuronal_behavioural`.
 *
 * Accepts:
 *   - X: shape (epochs, channels, time) OR (time, channels)
 *   - B: shape (epochs, time) OR (time,)
 *   - stateNames?: string[]
 *   - vmin?, vmax?: number | null
 *   - maxEpochs?: number (default 20)
 *   - title?: string
 */
export function plottingNeuronalBehavioural(container, params) {
  const {
    X: XInput,
    B: BInput,
    stateNames = null,
    vmin: vminOpt = null,
    vmax: vmaxOpt = null,
    maxEpochs = 20,
    title = 'EEG-Aktivität & Kategorien',
    width: explicitWidth,
  } = params;

  const t0 = performance.now();
  const Xt = normalizeTensor(XInput, 'float32');
  const Bt = normalizeTensor(BInput, 'int32');

  let nChannels = 0;
  let totalTime = 0;
  let timePerEpoch = 0;
  let epochBoundaries = [];
  let flatX; // laid out as (channel, totalTime) for cache-linear ImageData row writes!
  let flatB;

  if (Xt.shape.length === 3) {
    const nEpochs = Math.min(Xt.shape[0], maxEpochs);
    nChannels = Xt.shape[1];
    timePerEpoch = Xt.shape[2];
    totalTime = nEpochs * timePerEpoch;
    flatX = new Float32Array(nChannels * totalTime);
    const src = Xt.data;
    const epochStride = nChannels * timePerEpoch;

    // Transpose (epoch, channel, t) -> (channel, epoch * timePerEpoch + t)
    for (let e = 0; e < nEpochs; e++) {
      const eBase = e * epochStride;
      const tOffset = e * timePerEpoch;
      for (let ch = 0; ch < nChannels; ch++) {
        const srcOff = eBase + ch * timePerEpoch;
        const dstOff = ch * totalTime + tOffset;
        flatX.set(src.subarray(srcOff, srcOff + timePerEpoch), dstOff);
      }
    }
    flatB = Bt.data.subarray(0, totalTime);
    epochBoundaries = new Float32Array(Math.max(0, nEpochs - 1));
    for (let e = 1; e < nEpochs; e++) {
      epochBoundaries[e - 1] = e * timePerEpoch - 0.5;
    }
  } else {
    // 2D input: (time, channels) -> transpose to (channels, time)
    totalTime = Xt.shape[0];
    nChannels = Xt.shape[1] || 1;
    flatX = new Float32Array(nChannels * totalTime);
    const src = Xt.data;
    for (let t = 0; t < totalTime; t++) {
      const tOff = t * nChannels;
      for (let ch = 0; ch < nChannels; ch++) {
        flatX[ch * totalTime + t] = src[tOff + ch];
      }
    }
    flatB = Bt.data.subarray(0, totalTime);
  }

  let vmin = vminOpt;
  let vmax = vmaxOpt;
  if (vmin == null || vmax == null) {
    const limit = absPercentile(flatX, 99) || 1.0;
    vmin = -limit;
    vmax = limit;
  }

  let numberOfCategories = stateNames ? stateNames.length : 1;
  if (!stateNames) {
    let maxB = 0;
    for (let i = 0; i < flatB.length; i++) {
      if (flatB[i] > maxB) maxB = flatB[i];
    }
    numberOfCategories = maxB + 1;
  }

  // Pre-render full-resolution heatmaps into offscreen ImageData buffers ONCE!
  const rdbuLut = getRdBuReversedLUT();
  const catLut = buildCategoryLUT(numberOfCategories, true);
  const invSpan = 255 / ((vmax - vmin) || 1);

  const eegBuffer = createBufferCanvas(totalTime, nChannels, (pix) => {
    const len = flatX.length;
    for (let i = 0; i < len; i++) {
      const idx = Math.max(0, Math.min(255, Math.round((flatX[i] - vmin) * invSpan)));
      pix[i] = rdbuLut[idx];
    }
  });

  const catBuffer = createBufferCanvas(totalTime, 1, (pix) => {
    const nCat = catLut.length;
    for (let t = 0; t < totalTime; t++) {
      const c = flatB[t];
      pix[t] = catLut[(c >= 0 && c < nCat) ? c : 0];
    }
  });

  const prepMs = performance.now() - t0;

  // Layout
  const { card, controls, perfBadge } = createCard(container, title);
  const wrap = document.createElement('div');
  wrap.className = 'bnp-canvas-wrap';
  card.appendChild(wrap);

  const tooltip = document.createElement('div');
  tooltip.className = 'bnp-tooltip';
  wrap.appendChild(tooltip);

  const width = explicitWidth || Math.max(760, Math.min(1200, wrap.clientWidth || 980));
  const padL = 62;
  const padR = 82; // room for colorbar
  const padT = 12;
  const padB = 46;
  const eegH = 260;
  const gapY = 12;
  const catH = 52;
  const totalHeight = padT + eegH + gapY + catH + padB;

  const plotW = width - padL - padR;
  const eegBox = { x: padL, y: padT, w: plotW, h: eegH };
  const catBox = { x: padL, y: padT + eegH + gapY, w: plotW, h: catH };

  const { canvas, ctx } = createHiDPICanvas(width, totalHeight);
  wrap.appendChild(canvas);

  attachCategoryLegend(card, stateNames, true);

  // Interactive horizontal view window [xStart, xEnd] in sample indices
  let xStart = 0;
  let xEnd = totalTime;
  let hoverX = null;

  function render() {
    const f0 = performance.now();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, totalHeight);

    const viewSpan = Math.max(1, xEnd - xStart);

    // 1) Blit visible slice of EEG heatmap
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      eegBuffer,
      xStart, 0, viewSpan, nChannels,
      eegBox.x, eegBox.y, eegBox.w, eegBox.h
    );
    // 2) Blit visible slice of Category strip
    ctx.drawImage(
      catBuffer,
      xStart, 0, viewSpan, 1,
      catBox.x, catBox.y, catBox.w, catBox.h
    );
    ctx.restore();

    // Epoch boundaries (single batched stroke per panel)
    if (epochBoundaries.length > 0) {
      ctx.save();
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      for (let i = 0; i < epochBoundaries.length; i++) {
        const b = epochBoundaries[i];
        if (b < xStart || b > xEnd) continue;
        const px = eegBox.x + ((b - xStart) / viewSpan) * eegBox.w;
        ctx.moveTo(px, eegBox.y);
        ctx.lineTo(px, eegBox.y + eegBox.h);
        ctx.moveTo(px, catBox.y);
        ctx.lineTo(px, catBox.y + catBox.h);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Borders
    ctx.strokeStyle = '#9ca3af';
    ctx.lineWidth = 1;
    ctx.strokeRect(eegBox.x + 0.5, eegBox.y + 0.5, eegBox.w - 1, eegBox.h - 1);
    ctx.strokeRect(catBox.x + 0.5, catBox.y + 0.5, catBox.w - 1, catBox.h - 1);

    // Y ticks for EEG channels
    const yTicks = computeNiceTicks(0, Math.max(1, nChannels - 1), 6);
    ctx.fillStyle = '#4b5563';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const ch of yTicks) {
      if (ch < 0 || ch > nChannels - 1) continue;
      const py = eegBox.y + ((ch + 0.5) / nChannels) * eegBox.h;
      ctx.fillText(String(Math.round(ch)), eegBox.x - 6, py);
    }

    // X ticks below category strip
    const xTicks = computeNiceTicks(xStart, xEnd - 1, Math.max(4, Math.floor(plotW / 100)));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const tx of xTicks) {
      const px = eegBox.x + ((tx - xStart) / viewSpan) * eegBox.w;
      if (px >= eegBox.x - 2 && px <= eegBox.x + eegBox.w + 2) {
        ctx.fillText(formatTick(tx), px, catBox.y + catBox.h + 5);
      }
    }

    // Axis labels
    ctx.fillStyle = '#1f2937';
    ctx.font = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Zeitpunkt (Epochen aneinandergereiht · Scroll zum Zoomen)', eegBox.x + eegBox.w / 2, catBox.y + catBox.h + 23);

    ctx.save();
    ctx.translate(18, eegBox.y + eegBox.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Kanal', 0, 0);
    ctx.restore();

    ctx.save();
    ctx.translate(18, catBox.y + catBox.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Kategorie', 0, 0);
    ctx.restore();

    // Colorbar for EEG
    drawColorbar(ctx, rdbuLut, eegBox.x + eegBox.w + 12, eegBox.y, 14, eegBox.h, vmin, vmax);

    // Crosshair
    if (hoverX !== null) {
      ctx.save();
      ctx.strokeStyle = 'rgba(17, 24, 39, 0.5)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverX, eegBox.y);
      ctx.lineTo(hoverX, catBox.y + catBox.h);
      ctx.stroke();
      ctx.restore();
    }

    const drawMs = performance.now() - f0;
    perfBadge.textContent = `${nChannels}×${totalTime.toLocaleString()} · Init ${prepMs.toFixed(1)} ms · Draw ${drawMs.toFixed(1)} ms`;
  }

  // Controls
  const resetBtn = document.createElement('button');
  resetBtn.className = 'bnp-btn';
  resetBtn.textContent = 'Reset Zoom';
  resetBtn.onclick = () => { xStart = 0; xEnd = totalTime; render(); };

  const pngBtn = document.createElement('button');
  pngBtn.className = 'bnp-btn';
  pngBtn.textContent = 'PNG';
  pngBtn.onclick = () => exportCanvasPNG(canvas, 'neuronal_behavioural.png');

  controls.appendChild(perfBadge);
  controls.appendChild(resetBtn);
  controls.appendChild(pngBtn);

  // Interactive pan & zoom + hover
  let dragging = false;
  let dragX0 = 0;
  let dragS0 = 0;
  let dragE0 = 0;

  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx >= eegBox.x && mx <= eegBox.x + eegBox.w) {
      dragging = true;
      dragX0 = mx;
      dragS0 = xStart;
      dragE0 = xEnd;
      canvas.style.cursor = 'grabbing';
    }
  });

  window.addEventListener('mouseup', () => {
    if (dragging) { dragging = false; canvas.style.cursor = 'default'; }
  });

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragging) {
      const span = dragE0 - dragS0;
      const dx = ((mx - dragX0) / eegBox.w) * span;
      let ns = dragS0 - dx;
      let ne = dragE0 - dx;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > totalTime) { ns -= (ne - totalTime); ne = totalTime; }
      xStart = Math.max(0, ns);
      xEnd = Math.min(totalTime, ne);
      render();
      return;
    }

    const inX = mx >= eegBox.x && mx <= eegBox.x + eegBox.w;
    const inEEG = inX && my >= eegBox.y && my <= eegBox.y + eegBox.h;
    const inCat = inX && my >= catBox.y && my <= catBox.y + catBox.h;
    if (inEEG || inCat) {
      const tIdx = Math.max(0, Math.min(totalTime - 1, Math.floor(xStart + ((mx - eegBox.x) / eegBox.w) * (xEnd - xStart))));
      const cat = flatB[tIdx];
      const catName = (stateNames && stateNames[cat]) ? stateNames[cat] : `Kategorie ${cat}`;
      const epLine = timePerEpoch > 0 ? `Epoche ${Math.floor(tIdx / timePerEpoch)} · t=${tIdx % timePerEpoch}\n` : '';
      let info = `${epLine}Index: ${tIdx}\nKategorie: ${catName}`;
      if (inEEG) {
        const ch = Math.max(0, Math.min(nChannels - 1, Math.floor(((my - eegBox.y) / eegBox.h) * nChannels)));
        const val = flatX[ch * totalTime + tIdx];
        info = `Kanal: ${ch}\nWert: ${val.toFixed(4)}\n${info}`;
      }
      hoverX = mx;
      tooltip.textContent = info;
      tooltip.style.display = 'block';
      tooltip.style.left = `${Math.min(width - 190, mx + 12)}px`;
      tooltip.style.top = `${Math.max(4, my - 12)}px`;
      render();
    } else if (hoverX !== null) {
      hoverX = null;
      tooltip.style.display = 'none';
      render();
    }
  });

  canvas.addEventListener('mouseleave', () => {
    hoverX = null;
    tooltip.style.display = 'none';
    render();
  });

  canvas.addEventListener('wheel', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < eegBox.x || mx > eegBox.x + eegBox.w) return;
    e.preventDefault();
    const frac = (mx - eegBox.x) / eegBox.w;
    const center = xStart + frac * (xEnd - xStart);
    const factor = e.deltaY < 0 ? 0.78 : 1.28;
    const newSpan = Math.max(20, Math.min(totalTime, (xEnd - xStart) * factor));
    xStart = Math.max(0, center - frac * newSpan);
    xEnd = Math.min(totalTime, xStart + newSpan);
    if (xEnd - xStart < newSpan) xStart = Math.max(0, xEnd - newSpan);
    render();
  }, { passive: false });

  render();
  return {
    canvas,
    render,
    vmin,
    vmax,
    elapsedMs: performance.now() - t0,
  };
}

/**
 * Plot latent coordinates over time backed by category pastel color bands.
 * Matches Python `plot_latent_timeseries(Y, B, state_names, max_epochs=20, title=None)`.
 */
export function plotLatentTimeseries(container, params) {
  const {
    Y: YInput,
    B: BInput,
    stateNames,
    maxEpochs = 20,
    title = 'Latenter Raum über die Zeit',
    width: explicitWidth,
  } = params;

  const t0 = performance.now();
  const { Y, B, timePoints, dims, boundaries } = concatenateEpochs(YInput, BInput, maxEpochs);
  const numberOfCategories = stateNames.length;

  let maxAbs = 0;
  for (let i = 0; i < Y.length; i++) {
    const a = Math.abs(Y[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const yLimit = 1.1 * (maxAbs || 1);

  // Pre-build 1px-tall category band image once (< 0.2 ms)
  const catLut = buildCategoryLUT(numberOfCategories, true);
  const bgBuffer = createBufferCanvas(Math.max(1, timePoints), 1, (pix) => {
    for (let t = 0; t < timePoints; t++) {
      const c = B[t];
      pix[t] = catLut[(c >= 0 && c < numberOfCategories) ? c : 0];
    }
  });

  const lineStyles = [
    { color: '#111111', dash: [] },
    { color: '#555555', dash: [6, 4] },
    { color: '#777777', dash: [2, 3] },
  ];

  const { card, controls, perfBadge } = createCard(container, title);
  const wrap = document.createElement('div');
  wrap.className = 'bnp-canvas-wrap';
  card.appendChild(wrap);

  const tooltip = document.createElement('div');
  tooltip.className = 'bnp-tooltip';
  wrap.appendChild(tooltip);

  const width = explicitWidth || Math.max(760, Math.min(1260, wrap.clientWidth || 1040));
  const padL = 62;
  const padR = 20;
  const padT = 14;
  const padB = 46;
  const plotH = 260;
  const totalHeight = padT + plotH + padB;
  const box = { x: padL, y: padT, w: width - padL - padR, h: plotH };

  const { canvas, ctx } = createHiDPICanvas(width, totalHeight);
  wrap.appendChild(canvas);

  attachCategoryLegend(card, stateNames, true);

  let xStart = 0;
  let xEnd = Math.max(1, timePoints);
  let hoverX = null;

  const timePerEpoch = boundaries.length > 0 ? Math.round(boundaries[0] + 0.5) : 0;

  function render() {
    const f0 = performance.now();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, totalHeight);

    const viewSpan = Math.max(1, xEnd - xStart);

    // Background category bands
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(bgBuffer, xStart, 0, viewSpan, 1, box.x, box.y, box.w, box.h);
    ctx.restore();

    // Epoch boundaries
    if (boundaries.length > 0) {
      ctx.save();
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.35)';
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      for (let i = 0; i < boundaries.length; i++) {
        const b = boundaries[i];
        if (b < xStart || b > xEnd) continue;
        const px = box.x + ((b - xStart) / viewSpan) * box.w;
        ctx.moveTo(px, box.y);
        ctx.lineTo(px, box.y + box.h);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Horizontal zero reference
    const zeroY = box.y + box.h / 2;
    ctx.save();
    ctx.strokeStyle = 'rgba(0,0,0,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(box.x, zeroY);
    ctx.lineTo(box.x + box.w, zeroY);
    ctx.stroke();

    // Clip to plot area for lines
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();

    const iStart = Math.max(0, Math.floor(xStart));
    const iEnd = Math.min(timePoints - 1, Math.ceil(xEnd));

    for (let d = 0; d < dims; d++) {
      const style = lineStyles[d % lineStyles.length];
      const dec = decimateSeriesMinMax(Y, iStart, iEnd, box.w, dims, d);
      if (dec.length === 0) continue;

      ctx.strokeStyle = style.color;
      ctx.lineWidth = 1.25;
      ctx.setLineDash(style.dash);
      ctx.beginPath();
      for (let i = 0; i < dec.length; i++) {
        const px = box.x + ((dec.xs[i] - xStart + 0.5) / viewSpan) * box.w;
        const py = box.y + box.h * (0.5 - dec.ys[i] / (2 * yLimit));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();

    // Border
    ctx.strokeStyle = '#9ca3af';
    ctx.lineWidth = 1;
    ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);

    // Ticks
    const xTicks = computeNiceTicks(xStart, xEnd - 1, Math.max(4, Math.floor(box.w / 100)));
    const yTicks = computeNiceTicks(-yLimit, yLimit, 5);

    ctx.fillStyle = '#4b5563';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const tx of xTicks) {
      const px = box.x + ((tx - xStart) / viewSpan) * box.w;
      if (px >= box.x - 2 && px <= box.x + box.w + 2) {
        ctx.fillText(formatTick(tx), px, box.y + box.h + 5);
      }
    }

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const ty of yTicks) {
      const py = box.y + box.h * (0.5 - ty / (2 * yLimit));
      if (py >= box.y - 2 && py <= box.y + box.h + 2) {
        ctx.fillText(formatTick(ty), box.x - 6, py);
      }
    }

    // Labels
    ctx.fillStyle = '#1f2937';
    ctx.font = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Zeitpunkt (Epochen aneinandergereiht · Scroll zum Zoomen)', box.x + box.w / 2, box.y + box.h + 23);

    ctx.save();
    ctx.translate(18, box.y + box.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('latente Koordinate', 0, 0);
    ctx.restore();

    // Dimension line legend (top-right inside plot)
    const legW = 68;
    const legH = dims * 17 + 10;
    const legX = box.x + box.w - legW - 8;
    const legY = box.y + 8;
    ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
    ctx.strokeStyle = '#d1d5db';
    ctx.fillRect(legX, legY, legW, legH);
    ctx.strokeRect(legX + 0.5, legY + 0.5, legW - 1, legH - 1);

    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let d = 0; d < dims; d++) {
      const st = lineStyles[d % lineStyles.length];
      const iy = legY + 13 + d * 17;
      ctx.save();
      ctx.strokeStyle = st.color;
      ctx.lineWidth = 1.6;
      ctx.setLineDash(st.dash);
      ctx.beginPath();
      ctx.moveTo(legX + 8, iy);
      ctx.lineTo(legX + 28, iy);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#1f2937';
      ctx.fillText(`y${d + 1}`, legX + 34, iy);
    }

    // Crosshair
    if (hoverX !== null) {
      ctx.save();
      ctx.strokeStyle = 'rgba(17, 24, 39, 0.45)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverX, box.y);
      ctx.lineTo(hoverX, box.y + box.h);
      ctx.stroke();
      ctx.restore();
    }

    const drawMs = performance.now() - f0;
    perfBadge.textContent = `${timePoints.toLocaleString()} Punkte × ${dims}D · ${drawMs.toFixed(1)} ms`;
  }

  // Controls
  const resetBtn = document.createElement('button');
  resetBtn.className = 'bnp-btn';
  resetBtn.textContent = 'Reset Zoom';
  resetBtn.onclick = () => { xStart = 0; xEnd = timePoints; render(); };

  const pngBtn = document.createElement('button');
  pngBtn.className = 'bnp-btn';
  pngBtn.textContent = 'PNG';
  pngBtn.onclick = () => exportCanvasPNG(canvas, 'latent_timeseries.png');

  controls.appendChild(perfBadge);
  controls.appendChild(resetBtn);
  controls.appendChild(pngBtn);

  // Pan/zoom + hover
  let dragging = false;
  let dragX0 = 0;
  let dragS0 = 0;
  let dragE0 = 0;

  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx >= box.x && mx <= box.x + box.w) {
      dragging = true;
      dragX0 = mx;
      dragS0 = xStart;
      dragE0 = xEnd;
      canvas.style.cursor = 'grabbing';
    }
  });
  window.addEventListener('mouseup', () => {
    if (dragging) { dragging = false; canvas.style.cursor = 'default'; }
  });
  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragging) {
      const span = dragE0 - dragS0;
      const dx = ((mx - dragX0) / box.w) * span;
      let ns = dragS0 - dx;
      let ne = dragE0 - dx;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > timePoints) { ns -= (ne - timePoints); ne = timePoints; }
      xStart = Math.max(0, ns);
      xEnd = Math.min(timePoints, ne);
      render();
      return;
    }

    if (mx >= box.x && mx <= box.x + box.w && my >= box.y && my <= box.y + box.h) {
      const tIdx = Math.max(0, Math.min(timePoints - 1, Math.floor(xStart + ((mx - box.x) / box.w) * (xEnd - xStart))));
      const cat = B[tIdx];
      const catName = stateNames[cat] || `Kategorie ${cat}`;
      const lines = [];
      if (timePerEpoch > 0) lines.push(`Epoche ${Math.floor(tIdx / timePerEpoch)} · t=${tIdx % timePerEpoch}`);
      lines.push(`Index: ${tIdx} · ${catName}`);
      for (let d = 0; d < dims; d++) {
        lines.push(`y${d + 1}: ${Y[tIdx * dims + d].toFixed(4)}`);
      }
      hoverX = mx;
      tooltip.textContent = lines.join('\n');
      tooltip.style.display = 'block';
      tooltip.style.left = `${Math.min(width - 190, mx + 12)}px`;
      tooltip.style.top = `${Math.max(4, my - 12)}px`;
      render();
    } else if (hoverX !== null) {
      hoverX = null;
      tooltip.style.display = 'none';
      render();
    }
  });
  canvas.addEventListener('mouseleave', () => {
    hoverX = null;
    tooltip.style.display = 'none';
    render();
  });
  canvas.addEventListener('wheel', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < box.x || mx > box.x + box.w) return;
    e.preventDefault();
    const frac = (mx - box.x) / box.w;
    const center = xStart + frac * (xEnd - xStart);
    const factor = e.deltaY < 0 ? 0.78 : 1.28;
    const newSpan = Math.max(15, Math.min(timePoints, (xEnd - xStart) * factor));
    xStart = Math.max(0, center - frac * newSpan);
    xEnd = Math.min(timePoints, xStart + newSpan);
    if (xEnd - xStart < newSpan) xStart = Math.max(0, xEnd - newSpan);
    render();
  }, { passive: false });

  render();
  return {
    canvas,
    render,
    elapsedMs: performance.now() - t0,
  };
}
