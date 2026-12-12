# BunDLe-Net Fast JavaScript Plotting (`js_plots`)

Native **Canvas 2D + WebGL** Implementierung aller Plotting-Funktionen aus `plot.py` — ohne externe JavaScript-Bibliotheken, komplett offline-fähig und optimiert für große EEG- und Latent-Space-Datensätze.

## Module

| Datei | Funktionen | Performance-Optimierungen |
| --- | --- | --- |
| `core.js` | `categoryColors`, `normalizeTensor`, `concatenateEpochs`, `quantileInPlace`, `absPercentile`, `decimateSeriesMinMax` | Endian-sichere 256-Einträge `Uint32Array`-LUTs (Seaborn Deep/Pastel, `RdBu_r`, `Viridis`), O(N)-Quickselect statt O(N log N)-Sort, M4 Min-Max-Dezimierung, binärer Base64-TypedArray-Decoder |
| `plot_loss.js` | `plotLoss` | M4-Dezimierung für 100k+ Batches in < 2 ms, Log-Skala, Zoom/Pan & Fadenkreuz-Tooltip |
| `plot_heatmaps.js` | `plottingNeuronalBehavioural`, `plotLatentTimeseries` | Direktes Schreiben in `ImageData` über `Uint32Array` (keine `fillRect`-Schleifen), O(N)-99%-Perzentil, Hardware-Blitting |
| `plot_phase_space.js` | `plotPs_`, `plotPhaseSpace`, `plotMeanTrajectories`, `rotatingPlot` | Natives WebGL (`gl.LINES` in einem Draw-Call für 500k+ Segmente bei 60 FPS), GPU-Screen-Space-Ribbons für dicke mittlere Trajektorien, Shader-Kategorie-Filter ohne VBO-Rebuild, Canvas2D-Fallback |
| `plot_recurrence.js` | `selectRecurrencePoints`, `computeRecurrence`, `plotRecurrence` | Ausgerollte 3D-Quadratdistanz ohne `Math.sqrt`, O(M)-Quickselect-Quantil, symmetrische Einzelpass-Kategorie-Matrix, Live-`Rekurrenzrate`-Slider |
| `index.js` | Re-Export aller Funktionen | Standard-ES-Modul |

## Nutzung aus Python (`plot.py`)

Alle bestehenden Aufrufe aus `main.py` und Jupyter-Notebooks funktionieren ohne Anpassung weiter:

```python
from plot import (
    configure_plots,
    plot_loss,
    plotting_neuronal_behavioural,
    plot_latent_timeseries,
    plot_phase_space,
    plot_mean_trajectories,
    rotating_plot,
    plot_recurrence,
    save_dashboard,
)

# Optional: Ausgabeverzeichnis oder automatisches Öffnen im Browser konfigurieren
configure_plots(output_dir="figures/js_plots", open_browser=False)

# In Jupyter werden Plots direkt inline gerendert; in Skripten entstehen
# selbstständige HTML-Dateien inkl. kombiniertem dashboard.html.
```

## Direkte Nutzung in JavaScript (ES-Module)

```js
import { plotPhaseSpace, plotRecurrence } from './js_plots/index.js';

plotPhaseSpace('#container', {
  Y: { data: flatFloat32Y, shape: [200, 120, 3] },
  B: { data: flatInt32B, shape: [200, 120] },
  stateNames: ['keine Kategorie', 'Gesicht', 'Tier', 'Ort', 'Objekt', 'Catch'],
  maxEpochs: 200,
  title: 'Trajektorien (Training)',
});
```

## Tests & Benchmarks

```bash
node notebooks/BunDLe-Net/js_plots/benchmark.mjs
```
