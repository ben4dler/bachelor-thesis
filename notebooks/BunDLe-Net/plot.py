"""Schnelle interaktive JavaScript-/WebGL-Plotting-Brücke für BunDLe-Net.

Alle Zeichenfunktionen delegieren an die nativen Canvas-2D- und WebGL-Module
in ``js_plots/`` (zero-dependency, offline-fähig) und übertragen NumPy-Arrays
kompakt als Base64-kodierte binäre TypedArrays (Float32 / Int32 / Uint8).

Kompatibilität:
    Alle bisherigen Funktionssignaturen aus ``plot.py`` bleiben erhalten, sodass
    ``main.py``, Notebooks und Skripte unverändert weiterlaufen:
    - ``category_colors``
    - ``plot_loss``
    - ``plotting_neuronal_behavioural``
    - ``plot_latent_timeseries``
    - ``plot_ps_`` / ``plot_phase_space``
    - ``plot_mean_trajectories``
    - ``rotating_plot``
    - ``select_recurrence_points`` / ``plot_recurrence``

In Jupyter-Notebooks werden die Plots direkt inline angezeigt; in normalen
Python-Skripten (z. B. ``main.py``) werden selbstständige HTML-Dateien unter
``figures/js_plots/`` (inkl. kombiniertem ``dashboard.html``) erzeugt.
"""

from __future__ import annotations

import array as py_array
import base64
import html as html_lib
import json
import math
import os
import random as py_random
import re
import webbrowser
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback for pure-Python smoke tests
    np = None


# Exakte Seaborn-"deep"- und "pastel"-Farbreihenfolge (identisch zu js_plots/core.js)
_SEABORN_DEEP_HEX = (
    "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
    "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd",
)
_SEABORN_PASTEL_HEX = (
    "#a1c9f4", "#ffb482", "#8de5a1", "#ff9f9b", "#d0bbff",
    "#debb9b", "#fab0e4", "#cfcfcf", "#fffea3", "#b9f2f0",
)

_JS_PLOTS_DIR = Path(__file__).resolve().parent / "js_plots"
_JS_MODULE_ORDER = (
    "core.js",
    "plot_loss.js",
    "plot_heatmaps.js",
    "plot_phase_space.js",
    "plot_recurrence.js",
)
_BUNDLE_EXPORTS = (
    "SEABORN_DEEP",
    "SEABORN_PASTEL",
    "categoryColors",
    "plotLoss",
    "plottingNeuronalBehavioural",
    "plotLatentTimeseries",
    "plotPs_",
    "plotPhaseSpace",
    "plotMeanTrajectories",
    "rotatingPlot",
    "selectRecurrencePoints",
    "computeRecurrence",
    "plotRecurrence",
)

_IMPORT_RE = re.compile(r"^\s*import\s+[\s\S]*?from\s+['\"][^'\"]+['\"]\s*;?\s*$", re.MULTILINE)
_EXPORT_RE = re.compile(r"^\s*export\s+(?=(?:function|const|let|class)\b)", re.MULTILINE)

_CACHED_BUNDLE: str | None = None
_PLOT_CONFIG: dict[str, Any] = {
    "output_dir": Path(__file__).resolve().parent / "figures" / "js_plots",
    "open_browser": os.environ.get("BUNDLE_PLOTS_OPEN", "0") == "1",
    "inline_jupyter": True,
}
_SESSION_PLOTS: list[dict[str, Any]] = []
_PLOT_COUNTER = 0


def configure_plots(
    output_dir: str | Path | None = None,
    open_browser: bool | None = None,
    inline_jupyter: bool | None = None,
) -> None:
    """Konfiguriert Ausgabeverzeichnis und Anzeige-Verhalten der JS-Plots."""
    if output_dir is not None:
        _PLOT_CONFIG["output_dir"] = Path(output_dir)
    if open_browser is not None:
        _PLOT_CONFIG["open_browser"] = bool(open_browser)
    if inline_jupyter is not None:
        _PLOT_CONFIG["inline_jupyter"] = bool(inline_jupyter)


def reset_session() -> None:
    """Leert die Liste der gesammelten Dashboard-Plots für die aktuelle Sitzung."""
    global _PLOT_COUNTER
    _SESSION_PLOTS.clear()
    _PLOT_COUNTER = 0


def _hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def category_colors(number_of_categories: int, light: bool = False) -> list[tuple[float, float, float]]:
    """Feste Farbe pro Kategorie, in allen Plots gleich.

    "pastel" und "deep" haben dieselbe Farbreihenfolge, so passen helle
    Hintergrundbänder und kräftige Linien zueinander.
    """
    palette = _SEABORN_PASTEL_HEX if light else _SEABORN_DEEP_HEX
    return [_hex_to_rgb_unit(palette[i % len(palette)]) for i in range(number_of_categories)]


def _in_jupyter() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None:
            return False
        return shell.__class__.__name__ in {"ZMQInteractiveShell", "Shell"}
    except Exception:
        return False


def _load_js_bundle(force_reload: bool = False) -> str:
    """Bündelt die ES-Module aus ``js_plots/`` zu einem selbstständigen IIFE-Skript."""
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None and not force_reload:
        return _CACHED_BUNDLE

    parts = [
        "(function(global) {",
        "'use strict';",
    ]
    for filename in _JS_MODULE_ORDER:
        src = (_JS_PLOTS_DIR / filename).read_text(encoding="utf-8")
        src = _IMPORT_RE.sub("", src)
        src = _EXPORT_RE.sub("", src)
        parts.append(f"\n// ---- {filename} ----\n{src}")

    exports_obj = ", ".join(f"{name}: {name}" for name in _BUNDLE_EXPORTS)
    parts.append(f"\nglobal.BunDLePlots = {{ {exports_obj} }};")
    parts.append("})(typeof window !== 'undefined' ? window : globalThis);")
    _CACHED_BUNDLE = "\n".join(parts)
    return _CACHED_BUNDLE


def _infer_shape_and_flatten(seq: Any) -> tuple[list[int], list[Any]]:
    shape: list[int] = []
    cur = seq
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if len(cur) > 0 else None
    flat: list[Any] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        else:
            flat.append(node)

    _walk(seq)
    return shape, flat


def _encode_tensor(arr: Any, dtype: str = "float32") -> dict[str, Any]:
    """Kodiert ein NumPy-Array (oder eine Python-Liste) binär als Base64-TypedArray."""
    if np is not None:
        np_dtype = {
            "float32": np.dtype("<f4"),
            "int32": np.dtype("<i4"),
            "uint8": np.dtype("u1"),
        }[dtype]
        a = np.ascontiguousarray(arr, dtype=np_dtype)
        raw = a.tobytes()
        shape = list(a.shape)
    else:
        shape, flat = _infer_shape_and_flatten(arr)
        typecode = {"float32": "f", "int32": "i", "uint8": "B"}[dtype]
        if dtype == "float32":
            buf = py_array.array(typecode, (float(v) for v in flat))
        else:
            buf = py_array.array(typecode, (int(v) for v in flat))
        if dtype in ("float32", "int32") and py_array.array("H", [1]).tobytes()[0] != 1:
            buf.byteswap()
        raw = buf.tobytes()

    return {
        "__typed__": dtype,
        "shape": shape,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48] or "plot"


class JSPlotFigure:
    """Leichtgewichtiges Ergebnisobjekt für JS-Plots.

    Unterstützt:
    - Jupyter Rich-Display (``_repr_html_``)
    - Speichern als HTML (``save(path)``)
    - Rückwärtskompatibles Entpacken ``fig, ax = plot_phase_space(...)``
    """

    def __init__(self, html: str, path: Path | None, title: str, height_hint: int = 680) -> None:
        self.html = html
        self.path = path
        self.title = title
        self.height_hint = height_hint

    def save(self, filepath: str | Path) -> Path:
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.html, encoding="utf-8")
        self.path = target
        return target

    def _repr_html_(self) -> str:
        escaped = html_lib.escape(self.html, quote=True)
        return (
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:{self.height_hint}px;border:0;border-radius:10px;" '
            f'loading="lazy"></iframe>'
        )

    def __iter__(self):
        # Kompatibilität für Aufrufer, die `fig, ax = plot_...()` erwarten.
        yield self
        yield self


def _build_standalone_html(plot_entries: list[dict[str, Any]], page_title: str) -> str:
    bundle = _load_js_bundle()
    payload_json = _safe_json(plot_entries)
    safe_title = html_lib.escape(page_title)
    return f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  body {{
    margin: 0;
    padding: 16px;
    background: #f8fafc;
    color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  }}
  .bnp-page {{
    max-width: 1280px;
    margin: 0 auto;
  }}
</style>
</head>
<body>
<div id="bnp-root" class="bnp-page"></div>
<script>
{bundle}
</script>
<script>
(function() {{
  const entries = {payload_json};
  const root = document.getElementById('bnp-root');
  for (let i = 0; i < entries.length; i++) {{
    const entry = entries[i];
    const host = document.createElement('div');
    host.id = 'bnp-plot-' + i;
    root.appendChild(host);
    const fn = window.BunDLePlots[entry.fn];
    if (typeof fn === 'function') {{
      fn(host, entry.params);
    }}
  }}
}})();
</script>
</body>
</html>
"""


def save_dashboard(output_path: str | Path | None = None, open_browser: bool = False) -> Path:
    """Speichert alle bisher erzeugten Plots dieser Sitzung in einem kombinierten HTML-Dashboard."""
    out = Path(output_path) if output_path is not None else (_PLOT_CONFIG["output_dir"] / "dashboard.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _build_standalone_html(_SESSION_PLOTS, "BunDLe-Net Interaktives Plot-Dashboard")
    out.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return out


def _render_js_plot(
    fn_name: str,
    params: dict[str, Any],
    *,
    title: str,
    height_hint: int = 640,
    save_path: str | Path | None = None,
    show: bool = True,
) -> JSPlotFigure:
    global _PLOT_COUNTER
    _PLOT_COUNTER += 1
    entry = {"fn": fn_name, "params": params}
    _SESSION_PLOTS.append(entry)

    html = _build_standalone_html([entry], title)
    written_path: Path | None = None

    if save_path is not None:
        written_path = Path(save_path)
        written_path.parent.mkdir(parents=True, exist_ok=True)
        written_path.write_text(html, encoding="utf-8")
    elif not (_in_jupyter() and _PLOT_CONFIG["inline_jupyter"]):
        out_dir = Path(_PLOT_CONFIG["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        written_path = out_dir / f"{_PLOT_COUNTER:02d}_{_slugify(title)}.html"
        written_path.write_text(html, encoding="utf-8")
        # Kombiniertes Dashboard laufend aktualisieren
        save_dashboard(out_dir / "dashboard.html", open_browser=False)

    fig = JSPlotFigure(html=html, path=written_path, title=title, height_hint=height_hint)

    if show:
        if _in_jupyter() and _PLOT_CONFIG["inline_jupyter"]:
            from IPython.display import HTML, display

            display(HTML(fig._repr_html_()))
        elif written_path is not None:
            print(f"[JS-Plot] {title} -> {written_path}")
            if _PLOT_CONFIG["open_browser"]:
                webbrowser.open(written_path.resolve().as_uri())

    return fig


# ============================================================================
# Öffentliche Plotting-Funktionen (kompatibel zur bisherigen plot.py API)
# ============================================================================


def plot_loss(
    history_per_epoch,
    all_losses,
    chance_loss,
    number_of_target_categories,
    chance_accuracy,
    gamma,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> JSPlotFigure:
    """Interaktiver Canvas-2D-Verlauf von Trainings-/Test-Loss, Genauigkeit und Batch-Loss."""
    plot_title = title or "Trainingsverlauf (Loss & Genauigkeit)"
    params = {
        "historyPerEpoch": _encode_tensor(history_per_epoch, "float32"),
        "allLosses": _encode_tensor(all_losses, "float32"),
        "chanceLoss": float(chance_loss),
        "numberOfTargetCategories": int(number_of_target_categories),
        "chanceAccuracy": float(chance_accuracy),
        "gamma": float(gamma),
        "title": plot_title,
    }
    return _render_js_plot("plotLoss", params, title=plot_title, height_hint=680, save_path=save_path, show=show)


def plotting_neuronal_behavioural(
    X,
    B,
    state_names=None,
    vmin=None,
    vmax=None,
    max_epochs: int = 20,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> JSPlotFigure:
    """Zeigt EEG-Aktivität und Kategorie-Labels als schnelle Canvas-2D-Heatmaps."""
    if np is not None:
        X_arr = np.asarray(X)
        B_arr = np.asarray(B)
        if X_arr.ndim == 3:
            X_arr = X_arr[:max_epochs]
            B_arr = B_arr[:max_epochs]
    else:
        X_arr = X[:max_epochs] if (isinstance(X, (list, tuple)) and X and isinstance(X[0], (list, tuple)) and X[0] and isinstance(X[0][0], (list, tuple))) else X
        B_arr = B[:max_epochs] if (isinstance(B, (list, tuple)) and B and isinstance(B[0], (list, tuple))) else B

    plot_title = title or "EEG-Aktivität & Kategorien"
    params = {
        "X": _encode_tensor(X_arr, "float32"),
        "B": _encode_tensor(B_arr, "int32"),
        "stateNames": list(state_names) if state_names is not None else None,
        "vmin": None if vmin is None else float(vmin),
        "vmax": None if vmax is None else float(vmax),
        "maxEpochs": int(max_epochs),
        "title": plot_title,
    }
    return _render_js_plot(
        "plottingNeuronalBehavioural", params, title=plot_title, height_hint=480, save_path=save_path, show=show
    )


def plot_latent_timeseries(
    Y,
    B,
    state_names,
    max_epochs: int = 20,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> JSPlotFigure:
    """Latente Koordinaten über die Zeit, hinterlegt mit der Kategorie als Farbband."""
    if np is not None:
        Y_arr = np.asarray(Y)
        B_arr = np.asarray(B)
        if B_arr.ndim == 2:
            Y_arr = Y_arr[:max_epochs]
            B_arr = B_arr[:max_epochs]
    else:
        Y_arr, B_arr = Y, B

    plot_title = title or "Latenter Raum über die Zeit"
    params = {
        "Y": _encode_tensor(Y_arr, "float32"),
        "B": _encode_tensor(B_arr, "int32"),
        "stateNames": list(state_names),
        "maxEpochs": int(max_epochs),
        "title": plot_title,
    }
    return _render_js_plot(
        "plotLatentTimeseries", params, title=plot_title, height_hint=430, save_path=save_path, show=show
    )


def _normalize_colors_for_js(colors) -> list[str] | None:
    if colors is None:
        return None
    out: list[str] = []
    for c in colors:
        if isinstance(c, str):
            out.append(c)
        else:
            r, g, b = c[0], c[1], c[2]
            scale = 255.0 if (r <= 1.0 and g <= 1.0 and b <= 1.0) else 1.0
            out.append(f"#{int(round(r * scale)):02x}{int(round(g * scale)):02x}{int(round(b * scale)):02x}")
    return out


def plot_ps_(
    fig,
    ax,
    Y,
    B,
    state_names,
    show_points: bool = False,
    legend: bool = True,
    colors=None,
    max_epochs: int = 200,
    linewidth: float = 0.6,
    alpha: float = 0.5,
    title: str | None = None,
    elev: float = 28.0,
    azim: float = -58.0,
    save_path: str | Path | None = None,
    show: bool = True,
) -> JSPlotFigure:
    """Zeichnet 3D-Trajektorien im WebGL-Phasenraum, Segmente gefärbt nach Kategorie."""
    if np is not None:
        Y_arr = np.asarray(Y)
        B_arr = np.asarray(B)
        if Y_arr.ndim == 3:
            Y_arr = Y_arr[:max_epochs, :, :3]
            B_arr = B_arr[:max_epochs]
        elif Y_arr.ndim == 2:
            Y_arr = Y_arr[:, :3]
    else:
        Y_arr, B_arr = Y, B

    plot_title = title or "3D-Phasenraum (Latente Trajektorien)"
    params = {
        "Y": _encode_tensor(Y_arr, "float32"),
        "B": _encode_tensor(B_arr, "int32"),
        "stateNames": list(state_names),
        "showPoints": bool(show_points),
        "legend": bool(legend),
        "colors": _normalize_colors_for_js(colors),
        "maxEpochs": int(max_epochs),
        "linewidth": float(linewidth),
        "alpha": float(alpha),
        "elev": float(elev),
        "azim": float(azim),
        "title": plot_title,
    }
    return _render_js_plot(
        "plotPhaseSpace", params, title=plot_title, height_hint=690, save_path=save_path, show=show
    )


def plot_phase_space(
    Y,
    B,
    state_names,
    show_points: bool = False,
    legend: bool = True,
    title: str | None = None,
    **kwargs,
) -> JSPlotFigure:
    """Interaktiver 3D-WebGL-Phasenraum-Plot (60 FPS Orbit, Zoom, Kategorie-Filter)."""
    return plot_ps_(
        None,
        None,
        Y=Y,
        B=B,
        state_names=state_names,
        show_points=show_points,
        legend=legend,
        title=title,
        **kwargs,
    )


def plot_mean_trajectories(
    Y,
    category_per_epoch,
    state_names,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
    **kwargs,
) -> JSPlotFigure:
    """Mittlere latente 3D-Trajektorie pro Bildkategorie mit Startpunkt-Markierung."""
    if np is not None:
        Y_arr = np.asarray(Y)
        if Y_arr.ndim == 3:
            Y_arr = Y_arr[:, :, :3]
        cat_arr = np.asarray(category_per_epoch)
    else:
        Y_arr, cat_arr = Y, category_per_epoch

    plot_title = title or "Mittlere Trajektorie pro Kategorie"
    params = {
        "Y": _encode_tensor(Y_arr, "float32"),
        "categoryPerEpoch": _encode_tensor(cat_arr, "int32"),
        "stateNames": list(state_names),
        "title": plot_title,
        "linewidth": float(kwargs.get("linewidth", 2.6)),
        "alpha": float(kwargs.get("alpha", 0.95)),
        "elev": float(kwargs.get("elev", 28.0)),
        "azim": float(kwargs.get("azim", -58.0)),
    }
    return _render_js_plot(
        "plotMeanTrajectories", params, title=plot_title, height_hint=690, save_path=save_path, show=show
    )


def rotating_plot(
    Y,
    B,
    state_names,
    show_points: bool = False,
    legend: bool = True,
    filename: str = "rotation.html",
    title: str | None = None,
    show: bool = True,
    **kwargs,
) -> JSPlotFigure:
    """Echtzeit-rotierender 3D-WebGL-Plot (ersetzt langsames Pillow-GIF-Rendering)."""
    if np is not None:
        Y_arr = np.asarray(Y)
        B_arr = np.asarray(B)
        max_epochs = int(kwargs.get("max_epochs", 200))
        if Y_arr.ndim == 3:
            Y_arr = Y_arr[:max_epochs, :, :3]
            B_arr = B_arr[:max_epochs]
    else:
        Y_arr, B_arr = Y, B
        max_epochs = int(kwargs.get("max_epochs", 200))

    target_path = Path(filename)
    if target_path.suffix.lower() != ".html":
        target_path = target_path.with_suffix(".html")

    plot_title = title or "3D-Phasenraum (Rotation)"
    params = {
        "Y": _encode_tensor(Y_arr, "float32"),
        "B": _encode_tensor(B_arr, "int32"),
        "stateNames": list(state_names),
        "showPoints": bool(show_points),
        "legend": bool(legend),
        "colors": _normalize_colors_for_js(kwargs.get("colors")),
        "maxEpochs": max_epochs,
        "linewidth": float(kwargs.get("linewidth", 0.6)),
        "alpha": float(kwargs.get("alpha", 0.5)),
        "filename": str(filename),
        "title": plot_title,
    }
    return _render_js_plot(
        "rotatingPlot", params, title=plot_title, height_hint=690, save_path=target_path, show=show
    )


def select_recurrence_points(
    Y,
    B,
    category_per_epoch,
    epochs_per_category: int = 10,
    time_step: int = 4,
    seed: int = 0,
):
    """Wählt eine kleine, nach Kategorie sortierte Stichprobe latenter Zustände aus."""
    if np is not None:
        random_generator = np.random.default_rng(seed)
        cat_arr = np.asarray(category_per_epoch).astype(int)

        selected_epochs: list[int] = []
        for category in np.unique(cat_arr):
            epochs_of_category = np.flatnonzero(cat_arr == category)
            number_to_take = min(epochs_per_category, len(epochs_of_category))
            chosen = random_generator.choice(epochs_of_category, size=number_to_take, replace=False)
            selected_epochs.extend(np.sort(chosen).tolist())
        selected_arr = np.array(selected_epochs, dtype=int)

        Y_selected = np.asarray(Y, dtype=np.float32)[selected_arr, ::time_step]
        B_selected = np.asarray(B)[selected_arr, ::time_step].astype(np.int32)
        number_of_epochs, points_per_epoch = B_selected.shape

        points = Y_selected.reshape(number_of_epochs * points_per_epoch, -1)
        point_labels = B_selected.reshape(-1)
        point_categories = np.repeat(cat_arr[selected_arr], points_per_epoch).astype(np.int32)
        point_epochs = np.repeat(np.arange(number_of_epochs, dtype=np.int32), points_per_epoch)
        epoch_boundaries = (np.arange(1, number_of_epochs, dtype=np.float32) * points_per_epoch) - 0.5
        return points, point_labels, point_categories, point_epochs, epoch_boundaries

    # Pure-Python fallback
    rng = py_random.Random(seed)
    by_cat: dict[int, list[int]] = {}
    for idx, c in enumerate(category_per_epoch):
        by_cat.setdefault(int(c), []).append(idx)
    selected_epochs = []
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        chosen = sorted(rng.sample(pool, min(epochs_per_category, len(pool))))
        selected_epochs.extend(chosen)

    points_list = []
    point_labels_list = []
    point_categories_list = []
    point_epochs_list = []
    points_per_epoch = 0
    for ep_i, ep in enumerate(selected_epochs):
        ys = Y[ep][::time_step]
        bs = B[ep][::time_step]
        points_per_epoch = len(bs)
        cat = int(category_per_epoch[ep])
        for pt, lbl in zip(ys, bs):
            points_list.append([float(v) for v in pt])
            point_labels_list.append(int(lbl))
            point_categories_list.append(cat)
            point_epochs_list.append(ep_i)
    epoch_boundaries = [e * points_per_epoch - 0.5 for e in range(1, len(selected_epochs))]
    return points_list, point_labels_list, point_categories_list, point_epochs_list, epoch_boundaries


def plot_recurrence(
    Y,
    B,
    category_per_epoch,
    state_names,
    epochs_per_category: int = 10,
    time_step: int = 4,
    recurrence_rate: float = 0.1,
    max_points: int = 5000,
    seed: int = 0,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Rekurrenzplot des latenten Raums (schnelle Berechnung + interaktive JS-Visualisierung).

    Gibt wie bisher ``(recurrence, category_matrix, epsilon)`` zurück.
    """
    points, point_labels, point_categories, point_epochs, epoch_boundaries = select_recurrence_points(
        Y, B, category_per_epoch, epochs_per_category, time_step, seed
    )
    number_of_points = len(points)
    memory_in_megabytes = number_of_points ** 2 * 4 / 1e6
    print(f"Rekurrenzplot: {number_of_points} Punkte, Distanzmatrix ca. {memory_in_megabytes:.1f} MB (float32)")
    if number_of_points > max_points:
        raise ValueError(
            f"{number_of_points} Punkte > max_points={max_points} "
            f"({memory_in_megabytes / 1e3:.1f} GB). epochs_per_category verkleinern "
            f"oder time_step vergrößern."
        )

    if np is not None:
        # Schnelle BLAS-basierte quadrierte euklidische Distanzmatrix ohne SciPy-Abhängigkeit
        pts = np.asarray(points, dtype=np.float32)
        sq_norms = np.einsum("ij,ij->i", pts, pts)
        sq_dists = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (pts @ pts.T))
        tri_i, tri_j = np.triu_indices(number_of_points, k=1)
        upper_sq = sq_dists[tri_i, tri_j]

        # O(M) Quantil per np.partition statt komplettem Sortieren
        m = len(upper_sq)
        pos = max(0.0, min(1.0, float(recurrence_rate))) * (m - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        kth = [lo] if lo == hi else [lo, hi]
        part = np.partition(upper_sq, kth)
        eps_sq = float(part[lo] if lo == hi else (part[lo] + (part[hi] - part[lo]) * (pos - lo)))
        epsilon = float(math.sqrt(max(0.0, eps_sq)))
        recurrence = sq_dists < eps_sq

        categories = np.unique(point_categories)
        after_onset = point_labels != 0
        category_matrix = np.zeros((len(categories), len(categories)), dtype=np.float64)
        for row, category_a in enumerate(categories):
            rows = np.flatnonzero(after_onset & (point_categories == category_a))
            ep_r = point_epochs[rows]
            for col in range(row, len(categories)):
                category_b = categories[col]
                cols = np.flatnonzero(after_onset & (point_categories == category_b))
                ep_c = point_epochs[cols]
                diff_mask = ep_r[:, None] != ep_c[None, :]
                denom = int(np.count_nonzero(diff_mask))
                val = float(recurrence[np.ix_(rows, cols)][diff_mask].mean()) if denom > 0 else 0.0
                category_matrix[row, col] = val
                category_matrix[col, row] = val

        rec_u8 = recurrence.astype(np.uint8)
        cats_i32 = categories.astype(np.int32)
    else:
        # Pure-Python fallback
        upper_sq_list = []
        sq_mat = [[0.0] * number_of_points for _ in range(number_of_points)]
        for i in range(number_of_points):
            pi = points[i]
            for j in range(i + 1, number_of_points):
                pj = points[j]
                d2 = sum((a - b) ** 2 for a, b in zip(pi, pj))
                sq_mat[i][j] = d2
                sq_mat[j][i] = d2
                upper_sq_list.append(d2)
        upper_sq_list.sort()
        pos = max(0.0, min(1.0, float(recurrence_rate))) * (len(upper_sq_list) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        eps_sq = upper_sq_list[lo] + (upper_sq_list[hi] - upper_sq_list[lo]) * (pos - lo)
        epsilon = math.sqrt(max(0.0, eps_sq))
        recurrence = [[sq_mat[i][j] < eps_sq for j in range(number_of_points)] for i in range(number_of_points)]
        rec_u8 = [[1 if v else 0 for v in row] for row in recurrence]
        cats_i32 = sorted(set(point_categories))
        c_idx = {c: idx for idx, c in enumerate(cats_i32)}
        C = len(cats_i32)
        hits = [[0] * C for _ in range(C)]
        tots = [[0] * C for _ in range(C)]
        for i in range(number_of_points):
            if point_labels[i] == 0:
                continue
            ci = c_idx[point_categories[i]]
            for j in range(number_of_points):
                if point_labels[j] == 0 or point_epochs[i] == point_epochs[j]:
                    continue
                cj = c_idx[point_categories[j]]
                tots[ci][cj] += 1
                if recurrence[i][j]:
                    hits[ci][cj] += 1
        category_matrix = [[(hits[r][c] / tots[r][c]) if tots[r][c] else 0.0 for c in range(C)] for r in range(C)]

    plot_title = title or "Rekurrenzanalyse des latenten Raums"
    params = {
        "stateNames": list(state_names),
        "timeStep": int(time_step),
        "recurrenceRate": float(recurrence_rate),
        "title": plot_title,
        "precomputed": {
            "points": _encode_tensor(points, "float32"),
            "pointLabels": _encode_tensor(point_labels, "int32"),
            "pointCategories": _encode_tensor(point_categories, "int32"),
            "pointEpochs": _encode_tensor(point_epochs, "int32"),
            "epochBoundaries": _encode_tensor(epoch_boundaries, "float32"),
            "recurrence": _encode_tensor(rec_u8, "uint8"),
            "categoryMatrix": _encode_tensor(category_matrix, "float32"),
            "categories": _encode_tensor(cats_i32, "int32"),
            "epsilon": float(epsilon),
        },
    }
    _render_js_plot("plotRecurrence", params, title=plot_title, height_hint=680, save_path=save_path, show=show)
    return recurrence, category_matrix, epsilon
