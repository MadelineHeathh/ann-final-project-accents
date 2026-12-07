
#we used ai to generate nice figures

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("blog_figures")

N_REGIONS = 7  # DR1-DR7 (DR8 is dropped). Same as len(src.data.REGIONS), hardcoded so this file doesn't import torch.
CHANCE = 1.0 / N_REGIONS
DEFAULT_EPOCHS = 30  # x-axis length when there's no neural history to take it from
DPI = 200

# One colorblind-safe color per model (Okabe-Ito palette), used in every figure.
# Grey is kept for the chance line.
MODELS = {
    "majority":        {"label": "Majority class",               "color": "#CC79A7", "kind": "baseline"},
    "mfcc_logreg":     {"label": "MFCC + Logistic Regression",   "color": "#E69F00", "kind": "baseline"},
    "mfcc_svm":        {"label": "MFCC + SVM",                   "color": "#009E73", "kind": "baseline"},
    "cnn_meanpool":    {"label": "CNN only",                     "color": "#0072B2", "kind": "neural"},
    "cnn_transformer": {"label": "CNN + Transformer",            "color": "#D55E00", "kind": "neural"},
}
NEURAL = [m for m, info in MODELS.items() if info["kind"] == "neural"]
BASELINES = [m for m, info in MODELS.items() if info["kind"] == "baseline"]

CHANCE_STYLE = dict(color="grey", linestyle="--", linewidth=1.2)
BAND_ALPHA = 0.2


# ---------------------------------------------------------------------------
# Loading results
# ---------------------------------------------------------------------------

def find_history_files(results_dir: Path, model: str, sentences: str = "all") -> list:
    """All training runs of one model: {model}_{sentences}_history.json and
    {model}_{sentences}_seed<N>_history.json. Other names (different
    hyperparameters, checkpoints, metrics files) are deliberately not matched."""
    pattern = re.compile(rf"^{re.escape(model)}_{re.escape(sentences)}(_seed\d+)?_history\.json$")
    return sorted(p for p in Path(results_dir).glob("*_history.json") if pattern.match(p.name))


def load_histories(results_dir: Path, model: str, sentences: str = "all") -> list:
    """List of runs; each run is the list of per-epoch dicts train.py saves."""
    runs = []
    for path in find_history_files(results_dir, model, sentences):
        try:
            history = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARNING: could not read {path} ({e}); skipping it.")
            continue
        if history:
            runs.append(history)
    lengths = {len(r) for r in runs}
    if len(lengths) > 1:
        print(f"NOTE: {model} runs have different lengths {sorted(lengths)} (early stopping?). "
              f"Later epochs average only the runs that reached them.")
    return runs


def load_baseline_val(results_dir: Path, baseline: str):
    """The baseline's *_val_metrics.json, or None if it doesn't exist yet."""
    path = Path(results_dir) / f"{baseline}_val_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_results(results_dir: Path, sentences: str = "all") -> dict:
    """{"neural": {model: [runs]}, "baselines": {name: metrics}}. A model with
    no result files is left out, with a printed warning."""
    out = {"neural": {}, "baselines": {}}
    for model in NEURAL:
        runs = load_histories(results_dir, model, sentences)
        if runs:
            out["neural"][model] = runs
        else:
            print(f"WARNING: no {model}_{sentences}[_seed<N>]_history.json in {results_dir}; "
                  f"skipping {MODELS[model]['label']}.")
    for baseline in BASELINES:
        metrics = load_baseline_val(results_dir, baseline)
        if metrics is not None:
            out["baselines"][baseline] = metrics
        else:
            print(f"WARNING: no {baseline}_val_metrics.json in {results_dir}; "
                  f"skipping {MODELS[baseline]['label']}.")
    return out


# ---------------------------------------------------------------------------
# Placeholder data (--demo)
# ---------------------------------------------------------------------------

def make_demo_results(n_runs: int = 3, n_epochs: int = 30, seed: int = 0) -> dict:
    """Fake but plausible results, in the same shape load_results returns.
    Kept in memory only: nothing is written to results/."""
    rng = np.random.default_rng(seed)
    epochs = np.arange(1, n_epochs + 1)
    # (final val balanced accuracy, final train loss) for each fake neural model
    targets = {"cnn_meanpool": (0.42, 0.95), "cnn_transformer": (0.52, 0.70)}
    neural = {}
    for model, (acc_end, loss_end) in targets.items():
        runs = []
        for _ in range(n_runs):
            rise = 1 - np.exp(-epochs / rng.uniform(5, 8))
            acc = CHANCE + (acc_end + rng.normal(0, 0.02) - CHANCE) * rise + rng.normal(0, 0.02, n_epochs)
            loss = loss_end + (np.log(N_REGIONS) - loss_end) * np.exp(-epochs / rng.uniform(6, 9))
            loss = loss + rng.normal(0, 0.03, n_epochs)
            runs.append([
                {"epoch": int(e), "train_loss": float(l),
                 "val_balanced_accuracy": float(np.clip(a, 0, 1)),
                 "val_clip_accuracy": float(np.clip(a + 0.02, 0, 1)),
                 "epoch_time_sec": 60.0}
                for e, l, a in zip(epochs, loss, acc)
            ])
        neural[model] = runs
    # Majority class always predicts one region, so its balanced accuracy is exactly chance.
    baseline_scores = {"majority": (CHANCE, 0.005), "mfcc_logreg": (0.29, 0.06), "mfcc_svm": (0.34, 0.06)}
    baselines = {
        name: {"balanced_accuracy": score,
               "ci_95": {"balanced_accuracy": {"low": score - half, "high": score + half}}}
        for name, (score, half) in baseline_scores.items()
    }
    return {"neural": neural, "baselines": baselines}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def mean_std_by_epoch(runs: list, key: str):
    """Mean and sample standard deviation of `key` across runs, per epoch.
    Runs may have different lengths (early stopping): each epoch uses the runs
    that reached it. std is NaN where fewer than two runs exist, so no band
    is drawn there."""
    epochs = sorted({row["epoch"] for run in runs for row in run})
    by_run = [{row["epoch"]: row[key] for row in run} for run in runs]
    mean, std = [], []
    for e in epochs:
        values = [r[e] for r in by_run if e in r]
        mean.append(np.mean(values))
        std.append(np.std(values, ddof=1) if len(values) > 1 else np.nan)
    return np.array(epochs), np.array(mean), np.array(std)


def max_epoch(results: dict) -> int:
    epochs = [row["epoch"] for runs in results["neural"].values() for run in runs for row in run]
    return max(epochs) if epochs else DEFAULT_EPOCHS


def draw_neural_curve(ax, model: str, runs: list, key: str, label=None):
    color = MODELS[model]["color"]
    epochs, mean, std = mean_std_by_epoch(runs, key)
    ax.plot(epochs, mean, color=color, linewidth=2, label=label)
    if len(runs) > 1:
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=BAND_ALPHA, linewidth=0)


def draw_baseline_line(ax, baseline: str, metrics: dict, x_max: int, label=None):
    color = MODELS[baseline]["color"]
    score = metrics["balanced_accuracy"]
    ax.plot([1, x_max], [score, score], color=color, linewidth=2, label=label)
    ci = metrics.get("ci_95", {}).get("balanced_accuracy")
    if ci is not None:
        ax.fill_between([1, x_max], ci["low"], ci["high"], color=color, alpha=BAND_ALPHA, linewidth=0)
    else:
        print(f"NOTE: {baseline}_val_metrics.json has no ci_95; drawing the line without a band.")


def add_watermark(fig):
    fig.text(0.5, 0.5, "PLACEHOLDER DATA", fontsize=72, color="red", alpha=0.25,
             rotation=25, ha="center", va="center", fontweight="bold", zorder=1000)


def save(fig, out_dir: Path, name: str, demo: bool) -> Path:
    if demo:
        add_watermark(fig)
        name = f"{name}_demo"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
    return path


def get_results(results_dir: Path, demo: bool, sentences: str) -> dict:
    return make_demo_results() if demo else load_results(results_dir, sentences)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_speakers_per_region(out_dir: Path = FIGURES_DIR) -> Path:
    """Bar chart of the number of speakers in each dialect region (DR1-DR7),
    split by TRAIN/VAL/TEST and gender. Built from the dataset manifest
    (src.data.build_manifest / make_splits)."""
    raise NotImplementedError


def plot_example_spectrograms(out_dir: Path = FIGURES_DIR) -> Path:
    """Example log-mel spectrograms (the model input) for one speaker per
    region, produced with the same pipeline as training (src.data)."""
    raise NotImplementedError


def plot_architecture_diagram(out_dir: Path = FIGURES_DIR) -> Path:
    """Diagram of the CNN + Transformer model (and the CNN + mean-pool
    baseline) as defined in src.models."""
    raise NotImplementedError


def plot_model_comparison(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                          demo: bool = False, sentences: str = "all"):
    """All five models on one panel: validation balanced accuracy per epoch.

    Neural models (cnn_meanpool, cnn_transformer): mean across runs from
    their *_history.json files, shaded +-1 standard deviation across runs.
    Baselines (majority, mfcc_logreg, mfcc_svm): a flat line at the
    balanced accuracy in *_val_metrics.json, shaded with its ci_95 interval.
    Dashed grey line = chance (1/7). Writes model_comparison.png
    (model_comparison_demo.png with demo=True). Returns the path, or None if
    there is no data to plot.
    """
    results = get_results(results_dir, demo, sentences)
    if not results["neural"] and not results["baselines"]:
        print("WARNING: no results found; model_comparison not made.")
        return None
    x_max = max_epoch(results)

    fig, ax = plt.subplots(figsize=(12, 6))
    for model in MODELS:
        if model in results["neural"]:
            draw_neural_curve(ax, model, results["neural"][model], "val_balanced_accuracy",
                              label=MODELS[model]["label"])
        elif model in results["baselines"]:
            draw_baseline_line(ax, model, results["baselines"][model], x_max,
                               label=f"{MODELS[model]['label']} (single score)")
    ax.axhline(CHANCE, label="Random guessing (1 in 7)", **CHANCE_STYLE)

    ax.set_xlim(1, x_max)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training epoch (one pass through the training data)")
    ax.set_ylabel("Balanced accuracy on held-out speakers\n(each region counts equally)")
    ax.set_title("Do the neural networks beat the simpler methods?", fontsize=15, loc="left")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color="grey", alpha=BAND_ALPHA)]
    labels += ["Shaded: spread across training runs (neural)\nor 95% confidence interval (others)"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return save(fig, out_dir, "model_comparison", demo)


def plot_confusion_matrix(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Normalized test-set confusion matrix for the CNN + Transformer model,
    from the "confusion_matrix" counts in its *_test_metrics.json."""
    raise NotImplementedError


def plot_training_curves(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                         demo: bool = False, sentences: str = "all"):
    """Small multiples, one panel per model on identical axes: validation
    balanced accuracy per epoch.

    Panel order: majority, MFCC + LogReg, MFCC + SVM, CNN only
    (cnn_meanpool), CNN + Transformer. Neural panels: mean across runs from
    the *_history.json files, shaded +-1 standard deviation (line only for a
    single run). Baseline panels: flat line at the balanced accuracy in
    *_val_metrics.json, shaded with its ci_95 interval. Every panel has a
    dashed grey chance line (1/7). A model with no results is skipped with a
    warning. Writes training_curves.png (training_curves_demo.png with
    demo=True). Returns the path, or None if there is no data to plot.
    """
    results = get_results(results_dir, demo, sentences)
    panels = [m for m in MODELS if m in results["neural"] or m in results["baselines"]]
    if not panels:
        print("WARNING: no results found; training_curves not made.")
        return None
    x_max = max_epoch(results)

    ncols = 3
    nrows = int(np.ceil((len(panels) + 1) / ncols))  # +1 cell for the legend
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    for ax, model in zip(axes, panels):
        if model in results["neural"]:
            runs = results["neural"][model]
            draw_neural_curve(ax, model, runs, "val_balanced_accuracy")
            note = f"{len(runs)} training run{'s' if len(runs) != 1 else ''}"
        else:
            metrics = results["baselines"][model]
            draw_baseline_line(ax, model, metrics, x_max)
            note = "doesn't train in epochs"
            if abs(metrics["balanced_accuracy"] - CHANCE) < 0.005:
                note += "\n(scores the same as random guessing)"
        ax.axhline(CHANCE, **CHANCE_STYLE)
        ax.set_title(MODELS[model]["label"], color=MODELS[model]["color"], fontweight="bold", loc="left")
        ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=8, color="dimgrey")
        ax.set_xlim(1, x_max)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelbottom=True, labelleft=True)

    legend_ax = axes[len(panels)]
    legend_ax.axis("off")
    for ax in axes[len(panels) + 1:]:
        ax.set_visible(False)
    legend_ax.legend(
        handles=[
            Line2D([], [], color="black", linewidth=2),
            Patch(color="black", alpha=BAND_ALPHA),
            Line2D([], [], **CHANCE_STYLE),
        ],
        labels=[
            "Neural nets: average over training runs\nOthers: their single score",
            "Neural nets: spread across runs (±1 SD)\nOthers: 95% confidence interval",
            "Random guessing (1 in 7)",
        ],
        loc="center", frameon=False, fontsize=10, handlelength=2.5, labelspacing=1.2,
    )

    fig.supxlabel("Training epoch (one pass through the training data)")
    fig.supylabel("Balanced accuracy on held-out speakers\n(each region counts equally)")
    fig.suptitle("How accurate is each model as it trains?", fontsize=15, x=0.02, ha="left")
    fig.tight_layout()
    return save(fig, out_dir, "training_curves", demo)


def plot_loss_curves(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                     demo: bool = False, sentences: str = "all"):
    """Training loss per epoch for the two neural models (cnn_meanpool,
    cnn_transformer) on one panel: mean across runs from their
    *_history.json files, shaded +-1 standard deviation (line only for a
    single run). Training loss only: the histories don't record validation
    loss. Writes loss_curves.png (loss_curves_demo.png with demo=True).
    Returns the path, or None if there is no neural history.
    """
    results = get_results(results_dir, demo, sentences)
    if not results["neural"]:
        print("WARNING: no neural training histories found; loss_curves not made.")
        return None

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for model in NEURAL:
        if model in results["neural"]:
            runs = results["neural"][model]
            draw_neural_curve(ax, model, runs, "train_loss",
                              label=f"{MODELS[model]['label']} ({len(runs)} run{'s' if len(runs) != 1 else ''})")
    ax.set_xlim(1, max_epoch(results))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training epoch (one pass through the training data)")
    ax.set_ylabel("Training loss (lower = fewer mistakes\non the training recordings)")
    ax.set_title("How quickly do the neural networks learn?", fontsize=15, loc="left")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color="grey", alpha=BAND_ALPHA))
    labels.append("Shaded: spread across runs (±1 SD)")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return save(fig, out_dir, "loss_curves", demo)


def plot_gender_accuracy(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Male vs. female test accuracy for each model, from the
    "gender_accuracy" field of the *_test_metrics.json files in results/."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# FINAL runs (the four runs reported in the blog)
# ---------------------------------------------------------------------------
# train.py runs named {model}_{sentences}_FINAL, and baselines run with
# --results-dir results/baselines_{sentences}_FINAL. Made by:
#   python -m src.train --model <model> --sentences <all|sa> --epochs 50 --patience 50 \
#       --run-name <model>_<sentences>_FINAL
#   python -m src.baselines --which all --sentences <all|sa> --results-dir results/baselines_<all|sa>_FINAL

REGION_LABELS = [  # DR1-DR7, same order as src.data.REGIONS
    "DR1\nNew England", "DR2\nNorthern", "DR3\nNorth Midland", "DR4\nSouth Midland",
    "DR5\nSouthern", "DR6\nNew York City", "DR7\nWestern",
]
SENTENCE_LABELS = {"all": "all sentences", "sa": "SA sentences only", "nosa": "SI + SX sentences"}
# One line style per metric; color stays the model's color (identity = model).
FINAL_METRICS = [
    ("train_accuracy", "Training accuracy", ":"),
    ("val_balanced_accuracy", "Validation balanced accuracy", "-"),
    ("val_macro_f1", "Validation macro F1", "--"),
]
TEXT_COLOR = "#222222"
LABEL_BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)  # keeps labels legible over bands


def final_run_name(model: str, sentences: str) -> str:
    return f"{model}_{sentences}_FINAL"


def load_json_or_warn(path: Path):
    path = Path(path)
    if not path.exists():
        print(f"WARNING: {path} not found.")
        return None
    return json.loads(path.read_text())


def plot_final_confusion_matrices(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                                  demo: bool = False, sentences: str = "all"):
    """Test-set confusion matrices of the FINAL CNN only and CNN + Transformer
    runs, side by side. Rows = true region, columns = predicted region; each row
    is normalized to the share of that region's test clips, so the diagonal is
    each region's recall. Read from {model}_{sentences}_FINAL_test_metrics.json.
    Writes final_confusion_matrices_{sentences}.png."""
    if demo:
        print("NOTE: final_confusion_matrices has no demo mode; skipped.")
        return None
    metrics = {m: load_json_or_warn(Path(results_dir) / f"{final_run_name(m, sentences)}_test_metrics.json")
               for m in NEURAL}
    metrics = {m: v for m, v in metrics.items() if v is not None}
    if not metrics:
        print("WARNING: no FINAL test metrics found; final_confusion_matrices not made.")
        return None

    fig, axes = plt.subplots(1, len(metrics), figsize=(6.5 * len(metrics), 6.6),
                             squeeze=False, constrained_layout=True)
    for ax, (model, m) in zip(axes[0], metrics.items()):
        cm = np.array(m["confusion_matrix"], dtype=float)
        cm_pct = 100 * cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(N_REGIONS):
            for j in range(N_REGIONS):
                ax.text(j, i, f"{cm_pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm_pct[i, j] > 50 else TEXT_COLOR)
        ax.set_xticks(range(N_REGIONS), REGION_LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(N_REGIONS), REGION_LABELS, fontsize=8)
        ax.set_xlabel("Predicted region")
        ax.set_ylabel("True region")
        ci = m["ci_95"]["balanced_accuracy"]
        ax.set_title(
            f"{MODELS[model]['label']}\n"
            f"test balanced accuracy {m['balanced_accuracy']:.1%} (95% CI {ci['low']:.1%}–{ci['high']:.1%})",
            loc="left", fontsize=11, color=TEXT_COLOR,
        )
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.75, label="% of the true region's test clips")
    fig.suptitle(f"Which regions get confused? Held-out test speakers, {SENTENCE_LABELS[sentences]}",
                 fontsize=14, x=0.01, ha="left")
    return save(fig, out_dir, f"final_confusion_matrices_{sentences}", demo)


def plot_final_training_metrics(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                                demo: bool = False, sentences: str = "all"):
    """The memorization story. One panel per neural model (FINAL run): training
    accuracy, validation balanced accuracy and validation macro F1 per epoch, from
    {model}_{sentences}_FINAL_history.json, with the gap between training accuracy
    and validation balanced accuracy shaded. Training accuracy is measured on the
    augmented training batches during the epoch. Chance (1/7) is the only
    reference line: the baselines are compared on the test set in
    final_test_comparison. A ring marks the epoch whose weights were kept (best
    validation balanced accuracy). Writes final_training_metrics_{sentences}.png."""
    if demo:
        print("NOTE: final_training_metrics has no demo mode; skipped.")
        return None
    histories = {m: load_json_or_warn(Path(results_dir) / f"{final_run_name(m, sentences)}_history.json")
                 for m in NEURAL}
    histories = {m: h for m, h in histories.items() if h}
    if not histories:
        print("WARNING: no FINAL histories found; final_training_metrics not made.")
        return None

    fig, axes = plt.subplots(1, len(histories), figsize=(6.5 * len(histories), 5.0), sharey=True,
                             squeeze=False, constrained_layout=True)
    for ax, (model, history) in zip(axes[0], histories.items()):
        color = MODELS[model]["color"]
        epochs = [row["epoch"] for row in history]
        x_max = max(epochs)
        train = np.array([row["train_accuracy"] for row in history])
        val = np.array([row["val_balanced_accuracy"] for row in history])
        ax.fill_between(epochs, val, train, where=train >= val, interpolate=True, color=color,
                        alpha=0.10, linewidth=0)
        ax.axhline(CHANCE, **CHANCE_STYLE)
        for key, _label, style in FINAL_METRICS:
            ax.plot(epochs, [row[key] for row in history], color=color, linestyle=style, linewidth=2)
        # name the shaded gap where it is widest
        widest = int(np.argmax(train - val))
        ax.text(epochs[widest] - 0.5, (train[widest] + val[widest]) / 2, "memorization\ngap", ha="right",
                va="center", fontsize=9, color=TEXT_COLOR, style="italic")
        best = max(history, key=lambda row: row["val_balanced_accuracy"])
        ax.plot(best["epoch"], best["val_balanced_accuracy"], "o", markersize=9, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=2, zorder=5)
        where = best["epoch"] / x_max  # keep the label inside the panel near either edge
        ha = "left" if where < 0.15 else "right" if where > 0.85 else "center"
        ax.annotate(f"kept: epoch {best['epoch']}", (best["epoch"], best["val_balanced_accuracy"]),
                    xytext=(0, 12), textcoords="offset points", ha=ha, fontsize=8,
                    color=TEXT_COLOR, bbox=LABEL_BOX)
        ax.set_title(MODELS[model]["label"], loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlim(1, x_max)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Training epoch")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelleft=True)
    axes[0][0].set_ylabel("Score (0–1)")

    handles = [Line2D([], [], color=TEXT_COLOR, linestyle=style, linewidth=2) for _k, _l, style in FINAL_METRICS]
    labels = [label for _k, label, _s in FINAL_METRICS]
    handles += [Line2D([], [], **CHANCE_STYLE),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=TEXT_COLOR,
                       markeredgewidth=2, markersize=8)]
    labels += ["Chance (1 in 7)", "Epoch whose weights were kept"]
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Training accuracy climbs; accuracy on new speakers barely moves ({SENTENCE_LABELS[sentences]})",
                 fontsize=14, x=0.01, ha="left")
    return save(fig, out_dir, f"final_training_metrics_{sentences}", demo)


BASELINE_GREY = "#8C8C8C"  # baselines recede so the two neural models stand out


def plot_final_test_comparison(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                               demo: bool = False, sentences: str = "all"):
    """The comparison with the baselines. Test-set balanced accuracy of every
    model (dot) with its 95% speaker-bootstrap CI (bar), all sentences and SA
    only side by side, from the same FINAL *_test_metrics.json files as
    final_results_table. Neural models in their colors, baselines in grey, chance
    as a dashed line. Covers both settings, so --sentences is ignored. Writes
    final_test_comparison.png."""
    if demo:
        print("NOTE: final_test_comparison has no demo mode; skipped.")
        return None
    order = NEURAL[::-1] + ["mfcc_logreg", "mfcc_svm", "majority"]  # top to bottom
    data = {(m, s): load_final_test_metrics(results_dir, m, s) for m in order for s in TABLE_SETTINGS}
    rows = [m for m in order if any(data[m, s] for s in TABLE_SETTINGS)]
    if not rows:
        print("WARNING: no FINAL test metrics found; final_test_comparison not made.")
        return None
    # leave a half-row gap between the neural models and the baselines
    y_of, y = {}, 0.0
    for i, m in enumerate(rows):
        if i > 0 and MODELS[m]["kind"] != MODELS[rows[i - 1]]["kind"]:
            y += 0.5
        y_of[m] = y
        y += 1

    fig, axes = plt.subplots(1, len(TABLE_SETTINGS), figsize=(12, 1.0 + 0.62 * y), sharey=True,
                             squeeze=False, constrained_layout=True)
    for ax, s in zip(axes[0], TABLE_SETTINGS):
        ax.axvline(100 * CHANCE, **CHANCE_STYLE)
        ax.text(100 * CHANCE, -0.75, " chance", fontsize=8, color="dimgrey", va="center")
        for m in rows:
            if not data[m, s]:
                continue
            color = MODELS[m]["color"] if MODELS[m]["kind"] == "neural" else BASELINE_GREY
            score = 100 * data[m, s]["balanced_accuracy"]
            ci = data[m, s]["ci_95"]["balanced_accuracy"]
            lo, hi = 100 * ci["low"], 100 * ci["high"]
            ax.plot([lo, hi], [y_of[m]] * 2, color=color, linewidth=2.5, solid_capstyle="round")
            ax.plot(score, y_of[m], "o", markersize=10, color=color, markeredgecolor="white",
                    markeredgewidth=2, zorder=5)
            ax.text(max(hi, score + 0.4) + 0.6, y_of[m], f"{score:.1f}%", va="center", fontsize=9.5,
                    color=TEXT_COLOR, fontweight="bold" if MODELS[m]["kind"] == "neural" else "normal")
        ax.set_title(heading(s), loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
        ax.set_xlim(5, 32)
        ax.set_ylim(y - 0.4, -1.1)
        ax.set_xlabel("Test balanced accuracy (%)")
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0][0].set_yticks([y_of[m] for m in rows], [MODELS[m]["label"] for m in rows], fontsize=10.5)
    fig.suptitle("How each model does on held-out test speakers", fontsize=14, x=0.01, ha="left")
    fig.text(0.01, -0.02,
             "Dot: test balanced accuracy. Bar: 95% CI from a speaker-level bootstrap (157 test speakers). "
             "The majority class always guesses one region, so it scores exactly chance.",
             fontsize=8.5, color="dimgrey", ha="left", va="top")
    return save(fig, out_dir, "final_test_comparison", demo)


TABLE_METRICS = [  # (key in the metrics JSON, column header)
    ("balanced_accuracy", "Balanced accuracy"),
    ("speaker_accuracy", "Speaker-level accuracy"),
    ("macro_f1", "Macro F1"),
]
TABLE_SETTINGS = ["all", "sa"]


def heading(sentences: str) -> str:
    """SENTENCE_LABELS with a capital first letter (str.capitalize would lower 'SA')."""
    label = SENTENCE_LABELS[sentences]
    return label[0].upper() + label[1:]


def load_final_test_metrics(results_dir: Path, model: str, sentences: str):
    """Test metrics of one model's FINAL run (baselines live in their own folder)."""
    if MODELS[model]["kind"] == "baseline":
        path = Path(results_dir) / f"baselines_{sentences}_FINAL" / f"{model}_test_metrics.json"
    else:
        path = Path(results_dir) / f"{final_run_name(model, sentences)}_test_metrics.json"
    return load_json_or_warn(path)


def make_final_results_table(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR,
                             demo: bool = False, sentences: str = "all"):
    """Test-set balanced accuracy, speaker-level accuracy and macro F1 (with
    95% speaker-bootstrap CIs) for every model, all sentences and SA only side
    by side, from the FINAL runs. Covers both settings, so --sentences is
    ignored. Writes final_results_table.png (for the blog),
    final_results_table.md (to paste into Markdown) and final_results_table.csv
    (raw numbers). The best score in each column is bold."""
    if demo:
        print("NOTE: final_results_table has no demo mode; skipped.")
        return None
    data = {(m, s): load_final_test_metrics(results_dir, m, s) for m in MODELS for s in TABLE_SETTINGS}
    rows = [m for m in MODELS if any(data[m, s] for s in TABLE_SETTINGS)]
    if not rows:
        print("WARNING: no FINAL test metrics found; final_results_table not made.")
        return None
    columns = [(s, key, header) for s in TABLE_SETTINGS for key, header in TABLE_METRICS]
    best = {(s, key): max((data[m, s][key] for m in rows if data[m, s]), default=None)
            for s, key, _h in columns}

    def cell(m, s, key):
        """(score, ci low, ci high) in percent, or None if the run is missing."""
        if not data[m, s]:
            return None
        ci = data[m, s]["ci_95"][key]
        return 100 * data[m, s][key], 100 * ci["low"], 100 * ci["high"]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV: one row per model, setting and metric, raw fractions
    lines = ["model,sentences,metric,score,ci95_low,ci95_high"]
    for m in rows:
        for s, key, _h in columns:
            if data[m, s]:
                ci = data[m, s]["ci_95"][key]
                lines.append(f"{MODELS[m]['label']},{s},{key},{data[m, s][key]:.4f},{ci['low']:.4f},{ci['high']:.4f}")
    (out_dir / "final_results_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Markdown
    head = ["Model"] + [f"{heading(s)}: {h}" for s, _k, h in columns]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" + "--:|" * len(columns)]
    for m in rows:
        cells = [MODELS[m]["label"]]
        for s, key, _h in columns:
            c = cell(m, s, key)
            if c is None:
                cells.append("n/a")
                continue
            text = f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"
            cells.append(f"**{text}**" if data[m, s][key] == best[s, key] else text)
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
    md.append(f"Test set, percent, 95% speaker-bootstrap CI in brackets; best per column in bold. "
              f"Chance balanced accuracy is {100 * CHANCE:.1f}%.")
    (out_dir / "final_results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # PNG, drawn cell by cell for full control of the layout
    n_rows = len(rows)
    row_h, head_h = 0.62, 0.5  # inches
    fig_h = 0.75 + 2 * head_h + n_rows * row_h + 0.55
    fig = plt.figure(figsize=(13, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13)
    ax.set_ylim(fig_h, 0)  # y grows downward, in inches
    ax.axis("off")
    name_w = 2.9
    col_w = (12.7 - 0.3 - name_w) / len(columns)
    x0 = 0.3 + name_w
    col_x = [x0 + (i + 0.5) * col_w for i in range(len(columns))]

    ax.text(0.3, 0.35, "Test-set results for every model", fontsize=15, color=TEXT_COLOR, va="center")
    y = 0.75
    for g, s in enumerate(TABLE_SETTINGS):  # group headers
        left = x0 + g * len(TABLE_METRICS) * col_w
        ax.text(left + len(TABLE_METRICS) * col_w / 2, y + head_h / 2, heading(s),
                ha="center", va="center", fontsize=11, fontweight="bold", color=TEXT_COLOR)
        ax.plot([left + 0.12, left + len(TABLE_METRICS) * col_w - 0.12], [y + head_h - 0.04] * 2,
                color=TEXT_COLOR, linewidth=1)
    y += head_h
    ax.text(0.3, y + head_h / 2, "Model", va="center", fontsize=10, color="dimgrey")
    for x, (_s, _k, h) in zip(col_x, columns):
        ax.text(x, y + head_h / 2, h, ha="center", va="center", fontsize=10, color="dimgrey")
    y += head_h
    ax.plot([0.3, 12.7], [y, y], color=TEXT_COLOR, linewidth=1.2)
    for r, m in enumerate(rows):
        if r > 0 and MODELS[m]["kind"] != MODELS[rows[r - 1]]["kind"]:
            ax.plot([0.3, 12.7], [y, y], color=TEXT_COLOR, linewidth=0.8)  # baselines | neural
        elif r > 0:
            ax.plot([0.3, 12.7], [y, y], color="#dddddd", linewidth=0.6)
        mid = y + row_h / 2
        ax.add_patch(Rectangle((0.3, mid - 0.09), 0.18, 0.18, color=MODELS[m]["color"]))
        ax.text(0.6, mid, MODELS[m]["label"], va="center", fontsize=10.5, color=TEXT_COLOR)
        for x, (s, key, _h) in zip(col_x, columns):
            c = cell(m, s, key)
            if c is None:
                ax.text(x, mid, "n/a", ha="center", va="center", fontsize=10, color="dimgrey")
                continue
            is_best = data[m, s][key] == best[s, key]
            ax.text(x, mid - 0.1, f"{c[0]:.1f}%", ha="center", va="center", fontsize=11.5,
                    fontweight="bold" if is_best else "normal", color=TEXT_COLOR)
            ax.text(x, mid + 0.16, f"[{c[1]:.1f}, {c[2]:.1f}]", ha="center", va="center", fontsize=8,
                    color="dimgrey")
        y += row_h
    ax.plot([0.3, 12.7], [y, y], color=TEXT_COLOR, linewidth=1.2)
    ax.text(0.3, y + 0.3,
            f"Test set (157 unseen speakers). Brackets: 95% CI from a speaker-level bootstrap. Bold: best in column. "
            f"Chance balanced accuracy = {100 * CHANCE:.1f}% (1 in 7).",
            va="center", fontsize=8.5, color="dimgrey")
    return save(fig, out_dir, "final_results_table", demo)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

FIGURES = {
    "training_curves": plot_training_curves,
    "model_comparison": plot_model_comparison,
    "loss_curves": plot_loss_curves,
    "final_confusion_matrices": plot_final_confusion_matrices,
    "final_training_metrics": plot_final_training_metrics,
    "final_results_table": make_final_results_table,
    "final_test_comparison": plot_final_test_comparison,
}


def main():
    p = argparse.ArgumentParser(description="Make the blog figures")
    p.add_argument("--only", choices=sorted(FIGURES), help="make just this figure (default: all)")
    p.add_argument("--demo", action="store_true",
                   help="use fake placeholder data (watermarked, saved as *_demo.png)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    p.add_argument("--sentences", choices=["all", "sa", "nosa"], default="all",
                   help="which training runs to read ({model}_{sentences}_history.json)")
    args = p.parse_args()

    names = [args.only] if args.only else list(FIGURES)
    for name in names:
        FIGURES[name](args.results_dir, args.out_dir, demo=args.demo, sentences=args.sentences)


if __name__ == "__main__":
    main()
