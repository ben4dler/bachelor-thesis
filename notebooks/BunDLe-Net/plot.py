import html
import json
import math
import os
import shutil
import subprocess
import tempfile
import webbrowser
from pathlib import Path

import numpy as np


DEEP_HEX = (
    "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
    "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd",
)

PASTEL_HEX = (
    "#a1c9f4", "#ffb482", "#8de5a1", "#ff9f9b", "#d0bbff",
    "#debb9b", "#fab0e4", "#cfcfcf", "#fffea3", "#b9f2f0",
)

PLOTS_JS_PATH = Path(__file__).resolve().parent / "plots.js"
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def category_colors(number_of_categories, light=False):
    palette = PASTEL_HEX if light else DEEP_HEX
    colors = []
    for i in range(number_of_categories):
        code = palette[i % len(palette)].lstrip("#")
        colors.append((
            int(code[0:2], 16) / 255.0,
            int(code[2:4], 16) / 255.0,
            int(code[4:6], 16) / 255.0,
        ))
    return colors


def _to_hex_colors(colors):
    if colors is None:
        return None
    result = []
    for color in colors:
        if isinstance(color, str):
            result.append(color)
        else:
            scale = 255.0 if max(color[:3]) <= 1.0 else 1.0
            r, g, b = (int(round(v * scale)) for v in color[:3])
            result.append(f"#{r:02x}{g:02x}{b:02x}")
    return result


def _in_jupyter():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ in {"ZMQInteractiveShell", "Shell"}
    except Exception:
        return False


def _find_app_browser():
    candidates = [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "msedge",
        "brave-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
        if Path(candidate).is_file():
            return candidate
    return None


def _open_window(html_path, title):
    uri = html_path.resolve().as_uri()
    try:
        import webview
        webview.create_window(title, url=uri, width=1120, height=760)
        webview.start()
        return
    except Exception:
        pass

    browser = _find_app_browser()
    if browser:
        subprocess.Popen(
            [browser, f"--app={uri}", "--window-size=1120,760"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    webbrowser.open(uri)


def _build_html(function_name, data, title):
    plots_js = PLOTS_JS_PATH.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    safe_title = html.escape(title)
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"de\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        f"<title>{safe_title}</title>\n"
        f"<script src=\"{PLOTLY_CDN}\"></script>\n"
        "<style>"
        "body{margin:0;padding:12px;background:#ffffff;font-family:sans-serif;}"
        "#plot-root{max-width:1280px;margin:0 auto;}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<div id=\"plot-root\"></div>\n"
        f"<script>\n{plots_js}\n</script>\n"
        "<script>\n"
        f"window.BunDLePlots.{function_name}(document.getElementById('plot-root'), {payload});\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


class PlotResult:
    def __init__(self, html_content, path, height=680):
        self.html = html_content
        self.path = path
        self.height = height

    def _repr_html_(self):
        escaped = html.escape(self.html, quote=True)
        return f'<iframe srcdoc="{escaped}" style="width:100%;height:{self.height}px;border:0;"></iframe>'

    def __iter__(self):
        yield self
        yield self


def _show_plot(function_name, data, title, height=680, save_path=None, show=True):
    html_content = _build_html(function_name, data, title)

    if save_path is not None:
        target_path = Path(save_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(html_content, encoding="utf-8")
    elif _in_jupyter():
        target_path = None
    else:
        temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", prefix="bundle_plot_", encoding="utf-8", delete=False
        )
        with temp_file:
            temp_file.write(html_content)
        target_path = Path(temp_file.name)

    result = PlotResult(html_content, target_path, height=height)

    if show and os.environ.get("PLOT_NO_WINDOW") != "1":
        if _in_jupyter():
            from IPython.display import HTML, display
            display(HTML(result._repr_html_()))
        elif target_path is not None:
            _open_window(target_path, title)

    return result


def _concatenate_epochs(Y, B, max_epochs):
    Y = np.asarray(Y)
    B = np.asarray(B)
    if B.ndim == 1:
        return Y, B.astype(int), []
    Y = Y[:max_epochs]
    B = B[:max_epochs]
    number_of_epochs, number_of_time_points = B.shape
    boundaries = (np.arange(1, number_of_epochs) * number_of_time_points - 0.5).tolist()
    return (
        Y.reshape(number_of_epochs * number_of_time_points, *Y.shape[2:]),
        B.reshape(-1).astype(int),
        boundaries,
    )


def plot_loss(
    history_per_epoch,
    all_losses,
    chance_loss,
    number_of_target_categories,
    chance_accuracy,
    gamma,
    title="Trainingsverlauf",
    save_path=None,
    show=True,
):
    data = {
        "history": np.round(np.asarray(history_per_epoch, dtype=np.float64), 5).tolist(),
        "allLosses": np.round(np.asarray(all_losses, dtype=np.float64), 5).tolist(),
        "chanceLoss": float(chance_loss),
        "numberOfTargetCategories": int(number_of_target_categories),
        "chanceAccuracy": float(chance_accuracy),
        "gamma": float(gamma),
        "title": title,
    }
    return _show_plot("plotLoss", data, title, height=700, save_path=save_path, show=show)


def plotting_neuronal_behavioural(
    X,
    B,
    state_names=None,
    vmin=None,
    vmax=None,
    max_epochs=20,
    title="EEG-Aktivität & Kategorien",
    save_path=None,
    show=True,
):
    X = np.asarray(X)
    B = np.asarray(B)
    epoch_boundaries = []

    if X.ndim == 3:
        X = X[:max_epochs]
        B = B[:max_epochs]
        number_of_epochs, number_of_channels, number_of_time_points = X.shape
        eeg = X.transpose(1, 0, 2).reshape(number_of_channels, -1)
        labels = B.reshape(-1).astype(int)
        epoch_boundaries = (np.arange(1, number_of_epochs) * number_of_time_points - 0.5).tolist()
    else:
        eeg = X.T
        labels = B.astype(int)

    if vmin is None or vmax is None:
        limit = float(np.percentile(np.abs(eeg), 99))
        vmin, vmax = -limit, limit

    data = {
        "eeg": np.round(eeg, 4).tolist(),
        "labels": labels.tolist(),
        "stateNames": list(state_names) if state_names is not None else None,
        "vmin": float(vmin),
        "vmax": float(vmax),
        "epochBoundaries": epoch_boundaries,
        "title": title,
    }
    return _show_plot("plottingNeuronalBehavioural", data, title, height=560, save_path=save_path, show=show)


def plot_latent_timeseries(Y, B, state_names, max_epochs=20, title=None, save_path=None, show=True):
    Y_flat, B_flat, boundaries = _concatenate_epochs(Y, B, max_epochs)
    y_limit = float(1.1 * np.max(np.abs(Y_flat)))
    plot_title = title or "Latenter Raum"
    data = {
        "dimensions": np.round(Y_flat.T, 5).tolist(),
        "labels": B_flat.tolist(),
        "stateNames": list(state_names),
        "yLimit": y_limit or 1.0,
        "epochBoundaries": boundaries,
        "title": plot_title,
    }
    return _show_plot("plotLatentTimeseries", data, plot_title, height=480, save_path=save_path, show=show)


def _prepare_3d_epochs(Y, B, max_epochs):
    Y = np.asarray(Y)
    B = np.asarray(B).astype(int)
    if Y.ndim == 2:
        Y = Y[np.newaxis]
        B = B[np.newaxis]
    Y = Y[:max_epochs, :, :3]
    B = B[:max_epochs]
    return np.round(Y, 4).tolist(), B.tolist()


def plot_ps_(
    fig,
    ax,
    Y,
    B,
    state_names,
    show_points=False,
    legend=True,
    colors=None,
    max_epochs=200,
    linewidth=0.6,
    alpha=0.5,
    title=None,
    elev=28.0,
    azim=-58.0,
    save_path=None,
    show=True,
):
    epochs, labels = _prepare_3d_epochs(Y, B, max_epochs)
    plot_title = title or "3D-Phasenraum"
    data = {
        "epochs": epochs,
        "labels": labels,
        "stateNames": list(state_names),
        "showPoints": bool(show_points),
        "legend": bool(legend),
        "colors": _to_hex_colors(colors),
        "linewidth": float(linewidth),
        "alpha": float(alpha),
        "elev": float(elev),
        "azim": float(azim),
        "title": plot_title,
    }
    return _show_plot("plotPhaseSpace", data, plot_title, height=660, save_path=save_path, show=show)


def plot_phase_space(Y, B, state_names, show_points=False, legend=True, title=None, **kwargs):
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


def plot_mean_trajectories(Y, category_per_epoch, state_names, title=None, save_path=None, show=True, **kwargs):
    Y_arr = np.asarray(Y)
    categories = np.asarray(category_per_epoch).astype(int)
    trajectories = []
    for category in np.unique(categories):
        mask = categories == category
        mean_trajectory = Y_arr[mask, :, :3].mean(axis=0)
        trajectories.append({
            "category": int(category),
            "count": int(np.sum(mask)),
            "points": np.round(mean_trajectory, 4).tolist(),
        })

    plot_title = title or "Mittlere Trajektorie pro Kategorie"
    data = {
        "trajectories": trajectories,
        "stateNames": list(state_names),
        "elev": float(kwargs.get("elev", 28.0)),
        "azim": float(kwargs.get("azim", -58.0)),
        "title": plot_title,
    }
    return _show_plot("plotMeanTrajectories", data, plot_title, height=660, save_path=save_path, show=show)


def rotating_plot(Y, B, state_names, show_points=False, legend=True, filename="rotation.html", title=None, show=True, **kwargs):
    max_epochs = int(kwargs.get("max_epochs", 200))
    epochs, labels = _prepare_3d_epochs(Y, B, max_epochs)
    target = Path(filename)
    if target.suffix.lower() != ".html":
        target = target.with_suffix(".html")

    plot_title = title or "3D-Phasenraum (Rotation)"
    data = {
        "epochs": epochs,
        "labels": labels,
        "stateNames": list(state_names),
        "showPoints": bool(show_points),
        "legend": bool(legend),
        "colors": _to_hex_colors(kwargs.get("colors")),
        "linewidth": float(kwargs.get("linewidth", 0.6)),
        "alpha": float(kwargs.get("alpha", 0.5)),
        "elev": float(kwargs.get("elev", 25.0)),
        "azim": float(kwargs.get("azim", -58.0)),
        "title": plot_title,
    }
    return _show_plot("rotatingPlot", data, plot_title, height=700, save_path=target, show=show)


def select_recurrence_points(Y, B, category_per_epoch, epochs_per_category=10, time_step=4, seed=0):
    rng = np.random.default_rng(seed)
    categories = np.asarray(category_per_epoch).astype(int)
    selected_epochs = []
    for category in np.unique(categories):
        matching = np.flatnonzero(categories == category)
        take = min(epochs_per_category, len(matching))
        chosen = rng.choice(matching, size=take, replace=False)
        selected_epochs.extend(np.sort(chosen).tolist())
    selected = np.array(selected_epochs, dtype=int)

    Y_selected = np.asarray(Y, dtype=np.float32)[selected, ::time_step]
    B_selected = np.asarray(B)[selected, ::time_step].astype(int)
    n_epochs, points_per_epoch = B_selected.shape
    return (
        Y_selected.reshape(n_epochs * points_per_epoch, -1),
        B_selected.reshape(-1),
        np.repeat(categories[selected], points_per_epoch),
        np.repeat(np.arange(n_epochs), points_per_epoch),
        np.arange(1, n_epochs) * points_per_epoch - 0.5,
    )


def plot_recurrence(
    Y,
    B,
    category_per_epoch,
    state_names,
    epochs_per_category=10,
    time_step=4,
    recurrence_rate=0.1,
    max_points=5000,
    seed=0,
    title=None,
    save_path=None,
    show=True,
):
    points, point_labels, point_categories, point_epochs, epoch_boundaries = select_recurrence_points(
        Y, B, category_per_epoch, epochs_per_category, time_step, seed
    )
    number_of_points = len(points)
    if number_of_points > max_points:
        raise ValueError(f"{number_of_points} Punkte > max_points={max_points}")

    pts = np.asarray(points, dtype=np.float64)
    norms = np.einsum("ij,ij->i", pts, pts)
    sq_dists = np.maximum(0.0, norms[:, None] + norms[None, :] - 2.0 * (pts @ pts.T))
    upper_sq = sq_dists[np.triu_indices(number_of_points, k=1)]

    pos = max(0.0, min(1.0, float(recurrence_rate))) * (len(upper_sq) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    part = np.partition(upper_sq, [lo] if lo == hi else [lo, hi])
    eps_sq = float(part[lo] if lo == hi else part[lo] + (part[hi] - part[lo]) * (pos - lo))
    epsilon = float(math.sqrt(max(0.0, eps_sq)))
    recurrence = sq_dists < eps_sq

    categories = np.unique(point_categories)
    after_onset = point_labels != 0
    category_matrix = np.zeros((len(categories), len(categories)), dtype=np.float64)
    for row, cat_a in enumerate(categories):
        rows = np.flatnonzero(after_onset & (point_categories == cat_a))
        ep_r = point_epochs[rows]
        for col in range(row, len(categories)):
            cat_b = categories[col]
            cols = np.flatnonzero(after_onset & (point_categories == cat_b))
            diff_epoch = ep_r[:, None] != point_epochs[cols][None, :]
            val = float(recurrence[np.ix_(rows, cols)][diff_epoch].mean()) if np.any(diff_epoch) else 0.0
            category_matrix[row, col] = val
            category_matrix[col, row] = val

    plot_title = title or "Rekurrenzanalyse"
    data = {
        "recurrence": recurrence.astype(int).tolist(),
        "categoryMatrix": np.round(category_matrix, 4).tolist(),
        "categories": categories.astype(int).tolist(),
        "pointLabels": point_labels.tolist(),
        "pointCategories": point_categories.tolist(),
        "epochBoundaries": epoch_boundaries.tolist(),
        "stateNames": list(state_names),
        "epsilon": epsilon,
        "recurrenceRate": float(recurrence_rate),
        "timeStep": int(time_step),
        "title": plot_title,
    }
    _show_plot("plotRecurrence", data, plot_title, height=660, save_path=save_path, show=show)
    return recurrence, category_matrix, epsilon
