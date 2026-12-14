const DEEP_COLORS = [
  "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
  "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd",
];

const PASTEL_COLORS = [
  "#a1c9f4", "#ffb482", "#8de5a1", "#ff9f9b", "#d0bbff",
  "#debb9b", "#fab0e4", "#cfcfcf", "#fffea3", "#b9f2f0",
];

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
};

function categoryColors(count, light = false) {
  const palette = light ? PASTEL_COLORS : DEEP_COLORS;
  return Array.from({ length: count }, (_, i) => palette[i % palette.length]);
}

function discreteColorscale(colors) {
  const scale = [];
  const count = colors.length;
  for (let i = 0; i < count; i++) {
    scale.push([i / count, colors[i]]);
    scale.push([(i + 1) / count, colors[i]]);
  }
  return scale;
}

function epochBoundaryShapes(boundaries) {
  return (boundaries || []).map((x) => ({
    type: "line",
    x0: x,
    x1: x,
    y0: 0,
    y1: 1,
    yref: "paper",
    line: { color: "rgba(0, 0, 0, 0.4)", width: 1 },
  }));
}

function createLegendElement(stateNames, colors) {
  const legend = document.createElement("div");
  legend.style.cssText = "display:flex;flex-wrap:wrap;justify-content:center;gap:12px;margin:6px 0 12px;font-size:13px;";
  stateNames.forEach((name, i) => {
    const item = document.createElement("span");
    item.style.cssText = "display:inline-flex;align-items:center;gap:6px;";
    const swatch = document.createElement("span");
    swatch.style.cssText = `width:14px;height:12px;border-radius:2px;background:${colors[i]};border:1px solid rgba(0,0,0,0.15);`;
    item.appendChild(swatch);
    item.appendChild(document.createTextNode(name));
    legend.appendChild(item);
  });
  return legend;
}

function createDiv(parent, heightPx) {
  const div = document.createElement("div");
  div.style.width = "100%";
  if (heightPx) div.style.height = `${heightPx}px`;
  parent.appendChild(div);
  return div;
}

function plotLoss(container, data) {
  const epochs = data.history.map((_, i) => i + 1);
  const trainLoss = data.history.map((row) => row[0]);
  const trainAcc = data.history.map((row) => row[1]);
  const testLoss = data.history.map((row) => row[2]);
  const testAcc = data.history.map((row) => row[3]);

  const topDiv = createDiv(container, 340);
  const epochTraces = [
    { x: epochs, y: trainLoss, name: "Training", mode: "lines", line: { color: DEEP_COLORS[0] }, xaxis: "x", yaxis: "y" },
    { x: epochs, y: testLoss, name: "Test", mode: "lines", line: { color: DEEP_COLORS[1] }, xaxis: "x", yaxis: "y" },
    {
      x: [1, epochs.length],
      y: [data.chanceLoss, data.chanceLoss],
      name: `Raten: ln(${data.numberOfTargetCategories})`,
      mode: "lines",
      line: { color: "gray", dash: "dash" },
      xaxis: "x",
      yaxis: "y",
    },
    { x: epochs, y: trainAcc, name: "Training (Acc)", mode: "lines", line: { color: DEEP_COLORS[0] }, xaxis: "x2", yaxis: "y2", showlegend: false },
    { x: epochs, y: testAcc, name: "Test (Acc)", mode: "lines", line: { color: DEEP_COLORS[1] }, xaxis: "x2", yaxis: "y2", showlegend: false },
    {
      x: [1, epochs.length],
      y: [data.chanceAccuracy, data.chanceAccuracy],
      name: `Raten: 1/${data.numberOfTargetCategories}`,
      mode: "lines",
      line: { color: "gray", dash: "dot" },
      xaxis: "x2",
      yaxis: "y2",
    },
  ];

  Plotly.newPlot(topDiv, epochTraces, {
    title: data.title || "Trainingsverlauf",
    grid: { rows: 1, columns: 2, pattern: "independent" },
    xaxis: { title: "Trainingsepoche" },
    yaxis: { title: "L_Behavior" },
    xaxis2: { title: "Trainingsepoche" },
    yaxis2: { title: "Genauigkeit" },
    margin: { t: 48, b: 48, l: 60, r: 24 },
  }, PLOTLY_CONFIG);

  const batchDiv = createDiv(container, 320);
  const batchIndex = data.allLosses.map((_, i) => i);
  const batchTraces = [];

  if (data.gamma > 0) {
    batchTraces.push({
      type: "scattergl",
      mode: "lines",
      x: batchIndex,
      y: data.allLosses.map((row) => row[0]),
      name: "L_Markov (× GAMMA)",
      line: { color: DEEP_COLORS[0], width: 1.3 },
    });
  }
  if (data.gamma < 1) {
    batchTraces.push({
      type: "scattergl",
      mode: "lines",
      x: batchIndex,
      y: data.allLosses.map((row) => row[1]),
      name: "L_Behavior (× 1 - GAMMA)",
      line: { color: DEEP_COLORS[1], width: 1.3 },
    });
  }
  if (data.gamma > 0 && data.gamma < 1) {
    batchTraces.push({
      type: "scattergl",
      mode: "lines",
      x: batchIndex,
      y: data.allLosses.map((row) => row[2]),
      name: "Total loss L",
      line: { color: DEEP_COLORS[2], width: 1.3 },
    });
  }

  Plotly.newPlot(batchDiv, batchTraces, {
    title: "Loss pro Batch",
    xaxis: { title: "Batch" },
    yaxis: { title: "Loss (logarithmisch)", type: "log" },
    margin: { t: 40, b: 48, l: 68, r: 24 },
  }, PLOTLY_CONFIG);
}

function plottingNeuronalBehavioural(container, data) {
  const numberOfCategories = data.stateNames
    ? data.stateNames.length
    : Math.max(...data.labels) + 1;
  const pastelColors = categoryColors(numberOfCategories, true);
  const shapes = epochBoundaryShapes(data.epochBoundaries);

  const eegDiv = createDiv(container, 360);
  Plotly.newPlot(eegDiv, [{
    type: "heatmap",
    z: data.eeg,
    zmin: data.vmin,
    zmax: data.vmax,
    colorscale: "RdBu",
    reversescale: true,
    zsmooth: false,
  }], {
    title: data.title || "EEG-Aktivität & Kategorien",
    yaxis: { title: "Kanal", autorange: "reversed" },
    xaxis: { showticklabels: false },
    shapes,
    margin: { t: 44, b: 10, l: 60, r: 80 },
  }, PLOTLY_CONFIG);

  const labelDiv = createDiv(container, 130);
  Plotly.newPlot(labelDiv, [{
    type: "heatmap",
    z: [data.labels],
    zmin: -0.5,
    zmax: numberOfCategories - 0.5,
    colorscale: discreteColorscale(pastelColors),
    showscale: false,
    zsmooth: false,
  }], {
    xaxis: { title: "Zeitpunkt (Epochen aneinandergereiht)" },
    yaxis: { title: "Kategorie", showticklabels: false, ticks: "" },
    shapes,
    margin: { t: 4, b: 48, l: 60, r: 80 },
  }, PLOTLY_CONFIG);

  if (data.stateNames) {
    container.appendChild(createLegendElement(data.stateNames, pastelColors));
  }
}

function plotLatentTimeseries(container, data) {
  const numberOfCategories = data.stateNames.length;
  const pastelColors = categoryColors(numberOfCategories, true);
  const dimensions = data.dimensions;
  const lineStyles = [
    { color: "black", dash: "solid" },
    { color: "dimgray", dash: "dash" },
    { color: "gray", dash: "dot" },
  ];

  const traces = [{
    type: "heatmap",
    z: [data.labels],
    y0: 0,
    dy: 2 * data.yLimit,
    zmin: -0.5,
    zmax: numberOfCategories - 0.5,
    colorscale: discreteColorscale(pastelColors),
    showscale: false,
    zsmooth: false,
    hoverinfo: "skip",
  }];

  const timeAxis = data.labels.map((_, i) => i);
  for (let dim = 0; dim < dimensions.length; dim++) {
    const style = lineStyles[dim % lineStyles.length];
    traces.push({
      type: "scattergl",
      mode: "lines",
      x: timeAxis,
      y: dimensions[dim],
      name: `y_${dim + 1}`,
      line: { color: style.color, dash: style.dash, width: 1.4 },
    });
  }

  const div = createDiv(container, 400);
  Plotly.newPlot(div, traces, {
    title: data.title || "Latenter Raum",
    xaxis: { title: "Zeitpunkt (Epochen aneinandergereiht)", range: [-0.5, data.labels.length - 0.5] },
    yaxis: { title: "latente Koordinate", range: [-data.yLimit, data.yLimit] },
    shapes: epochBoundaryShapes(data.epochBoundaries),
    margin: { t: 44, b: 48, l: 60, r: 24 },
  }, PLOTLY_CONFIG);

  container.appendChild(createLegendElement(data.stateNames, pastelColors));
}

function buildCategorySegments(epochs, labels, categoryCount) {
  const grouped = Array.from({ length: categoryCount }, () => ({ x: [], y: [], z: [] }));

  for (let e = 0; e < epochs.length; e++) {
    const trajectory = epochs[e];
    const epochLabels = labels[e];
    for (let t = 0; t < trajectory.length - 1; t++) {
      const cat = epochLabels[t + 1];
      const bucket = grouped[cat] || grouped[0];
      const start = trajectory[t];
      const end = trajectory[t + 1];
      const lastIndex = bucket.x.length - 1;
      const continuesPrevious =
        lastIndex >= 0 &&
        bucket.x[lastIndex] === start[0] &&
        bucket.y[lastIndex] === start[1] &&
        bucket.z[lastIndex] === start[2];

      if (!continuesPrevious) {
        if (bucket.x.length > 0) {
          bucket.x.push(null);
          bucket.y.push(null);
          bucket.z.push(null);
        }
        bucket.x.push(start[0]);
        bucket.y.push(start[1]);
        bucket.z.push(start[2]);
      }
      bucket.x.push(end[0]);
      bucket.y.push(end[1]);
      bucket.z.push(end[2]);
    }
  }
  return grouped;
}

function cameraFromAngles(elevDeg, azimDeg) {
  const elev = (elevDeg * Math.PI) / 180;
  const azim = (azimDeg * Math.PI) / 180;
  const radius = 2.0;
  return {
    eye: {
      x: radius * Math.cos(elev) * Math.cos(azim),
      y: radius * Math.cos(elev) * Math.sin(azim),
      z: radius * Math.sin(elev),
    },
  };
}

function plotPhaseSpace(container, data) {
  const colors = data.colors || categoryColors(data.stateNames.length, false);
  const grouped = buildCategorySegments(data.epochs, data.labels, data.stateNames.length);
  const traces = [];

  for (let cat = 0; cat < grouped.length; cat++) {
    if (grouped[cat].x.length === 0) continue;
    traces.push({
      type: "scatter3d",
      mode: "lines",
      name: data.stateNames[cat],
      x: grouped[cat].x,
      y: grouped[cat].y,
      z: grouped[cat].z,
      opacity: data.alpha ?? 0.55,
      line: { color: colors[cat], width: Math.max(1.5, (data.linewidth ?? 0.6) * 3) },
    });
  }

  if (data.showPoints) {
    const px = [];
    const py = [];
    const pz = [];
    for (const epoch of data.epochs) {
      for (const point of epoch) {
        px.push(point[0]);
        py.push(point[1]);
        pz.push(point[2]);
      }
    }
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "Punkte",
      x: px,
      y: py,
      z: pz,
      marker: { color: "black", size: 1.8 },
    });
  }

  const div = createDiv(container, 620);
  Plotly.newPlot(div, traces, {
    title: data.title || "3D-Phasenraum",
    showlegend: data.legend !== false,
    scene: {
      xaxis: { title: "y₁" },
      yaxis: { title: "y₂" },
      zaxis: { title: "y₃" },
      camera: cameraFromAngles(data.elev ?? 28, data.azim ?? -58),
    },
    margin: { t: 44, b: 12, l: 12, r: 12 },
  }, PLOTLY_CONFIG);

  return div;
}

function plotMeanTrajectories(container, data) {
  const colors = categoryColors(data.stateNames.length, false);
  const traces = [];

  for (const item of data.trajectories) {
    const color = colors[item.category % colors.length];
    const x = item.points.map((p) => p[0]);
    const y = item.points.map((p) => p[1]);
    const z = item.points.map((p) => p[2]);
    const label = `${data.stateNames[item.category]} (n=${item.count})`;

    traces.push({
      type: "scatter3d",
      mode: "lines",
      name: label,
      x,
      y,
      z,
      line: { color, width: 5 },
    });
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: label,
      x: [x[0]],
      y: [y[0]],
      z: [z[0]],
      marker: { color, size: 6 },
      showlegend: false,
    });
  }

  const div = createDiv(container, 620);
  Plotly.newPlot(div, traces, {
    title: data.title || "Mittlere Trajektorie pro Kategorie",
    scene: {
      xaxis: { title: "y₁" },
      yaxis: { title: "y₂" },
      zaxis: { title: "y₃" },
      camera: cameraFromAngles(data.elev ?? 28, data.azim ?? -58),
    },
    margin: { t: 44, b: 12, l: 12, r: 12 },
  }, PLOTLY_CONFIG);
}

function rotatingPlot(container, data) {
  const button = document.createElement("button");
  button.textContent = "Pause";
  button.style.cssText = "margin:0 0 8px 12px;padding:4px 12px;cursor:pointer;";
  container.appendChild(button);

  const plotDiv = plotPhaseSpace(container, data);
  let angle = data.azim ?? -58;
  let running = true;

  button.onclick = () => {
    running = !running;
    button.textContent = running ? "Pause" : "Start";
    if (running) requestAnimationFrame(step);
  };

  function step() {
    if (!running) return;
    angle = (angle + 0.6) % 360;
    Plotly.relayout(plotDiv, { "scene.camera": cameraFromAngles(data.elev ?? 25, angle) });
    requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function plotRecurrence(container, data) {
  const numberOfCategories = data.stateNames.length;
  const pastelColors = categoryColors(numberOfCategories, true);
  const discreteScale = discreteColorscale(pastelColors);
  const n = data.pointCategories.length;

  const row = document.createElement("div");
  row.style.cssText = "display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;";
  container.appendChild(row);

  const leftDiv = document.createElement("div");
  leftDiv.style.cssText = "flex:1.4;min-width:460px;height:580px;";
  row.appendChild(leftDiv);

  const rightDiv = document.createElement("div");
  rightDiv.style.cssText = "flex:1;min-width:340px;height:520px;";
  row.appendChild(rightDiv);

  const boundaryShapes = [];
  for (const b of data.epochBoundaries) {
    boundaryShapes.push({
      type: "line", x0: b, x1: b, y0: -0.5, y1: n - 0.5,
      xref: "x", yref: "y", line: { color: "rgba(31,119,180,0.3)", width: 0.6 },
    });
    boundaryShapes.push({
      type: "line", x0: -0.5, x1: n - 0.5, y0: b, y1: b,
      xref: "x", yref: "y", line: { color: "rgba(31,119,180,0.3)", width: 0.6 },
    });
  }

  Plotly.newPlot(leftDiv, [
    {
      type: "heatmap",
      z: data.recurrence,
      colorscale: [[0, "#ffffff"], [1, "#111827"]],
      showscale: false,
      zsmooth: false,
      xaxis: "x",
      yaxis: "y",
    },
    {
      type: "heatmap",
      z: [data.pointCategories],
      zmin: -0.5,
      zmax: numberOfCategories - 0.5,
      colorscale: discreteScale,
      showscale: false,
      zsmooth: false,
      xaxis: "x",
      yaxis: "y2",
    },
    {
      type: "heatmap",
      z: data.pointLabels.map((label) => [label]),
      zmin: -0.5,
      zmax: numberOfCategories - 0.5,
      colorscale: discreteScale,
      showscale: false,
      zsmooth: false,
      xaxis: "x2",
      yaxis: "y",
    },
  ], {
    title: `${data.title ? data.title + " — " : ""}Rekurrenzmatrix, ε = ${data.epsilon.toFixed(3)} (${Math.round(data.recurrenceRate * 100)}%)`,
    xaxis: { domain: [0.06, 1], title: `Zustand j (jeder ${data.timeStep}. Zeitpunkt)`, showticklabels: false },
    yaxis: { domain: [0, 0.94], autorange: "reversed", title: "Zustand i", showticklabels: false },
    xaxis2: { domain: [0, 0.04], showticklabels: false, showgrid: false, zeroline: false },
    yaxis2: { domain: [0.96, 1], showticklabels: false, showgrid: false, zeroline: false },
    shapes: boundaryShapes,
    margin: { t: 48, b: 44, l: 48, r: 16 },
  }, PLOTLY_CONFIG);

  const categoryNames = data.categories.map((c) => data.stateNames[c]);
  Plotly.newPlot(rightDiv, [{
    type: "heatmap",
    z: data.categoryMatrix,
    x: categoryNames,
    y: categoryNames,
    colorscale: "Viridis",
    texttemplate: "%{z:.2f}",
    textfont: { size: 12 },
  }], {
    title: "Mittlere Rekurrenzrate zwischen Kategorien",
    yaxis: { autorange: "reversed" },
    xaxis: { tickangle: -40 },
    margin: { t: 48, b: 84, l: 84, r: 40 },
  }, PLOTLY_CONFIG);

  container.appendChild(createLegendElement(data.stateNames, pastelColors));
}

window.BunDLePlots = {
  categoryColors,
  plotLoss,
  plottingNeuronalBehavioural,
  plotLatentTimeseries,
  plotPhaseSpace,
  plotMeanTrajectories,
  rotatingPlot,
  plotRecurrence,
};
