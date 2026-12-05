"""Shared evaluation protocol for every model: neural or non-neural.

All of clip accuracy, balanced accuracy, macro F1, speaker-level accuracy,
per-gender accuracy, chance level, confusion matrix PNG and metrics JSON
go through the same functions here so results are directly comparable.
The four headline metrics also get 95% confidence intervals from a
speaker-level bootstrap (see speaker_bootstrap_ci).
"""
import json
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

from .data import REGIONS, REGION_NAMES

N_BOOTSTRAP = 1000  # resamples used for each confidence interval
BOOTSTRAP_SEED = 0  # fixed so the intervals are reproducible


@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    all_probs, all_labels, all_speakers, all_genders = [], [], [], []
    for mel, label, speaker, gender in loader:
        mel = mel.to(device)
        logits = model(mel)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(np.asarray(label))
        all_speakers.extend(speaker)
        all_genders.extend(gender)
    return (
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        np.asarray(all_speakers),
        np.asarray(all_genders),
    )


def speaker_level_accuracy(probs, labels, speakers):
    """Average each speaker's clip probabilities, then predict once per speaker."""
    by_speaker = defaultdict(list)
    label_by_speaker = {}
    for p, y, s in zip(probs, labels, speakers):
        by_speaker[s].append(p)
        label_by_speaker[s] = y
    correct, total = 0, 0
    for s, plist in by_speaker.items():
        mean_prob = np.mean(plist, axis=0)
        pred = int(np.argmax(mean_prob))
        correct += int(pred == label_by_speaker[s])
        total += 1
    return correct / total if total else float("nan")


def gender_accuracies(preds, labels, genders):
    out = {}
    for g, name in [("M", "male"), ("F", "female")]:
        mask = genders == g
        if mask.sum() > 0:
            out[name] = float(accuracy_score(labels[mask], preds[mask]))
        else:
            out[name] = None
    return out


def headline_metrics(probs, labels, speakers):
    """The four main metrics. Shared by compute_metrics and the bootstrap so
    the point estimates and their confidence intervals use one definition."""
    preds = np.argmax(probs, axis=1)
    return {
        "clip_accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "speaker_accuracy": float(speaker_level_accuracy(probs, labels, speakers)),
    }


def speaker_bootstrap_ci(probs, labels, speakers, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """95% confidence intervals for the headline metrics, resampling speakers.

    A speaker's clips are not independent (same voice, accent and recording
    session), so we resample whole speakers rather than single clips: draw as
    many speakers as there are, with replacement, keep all of each drawn
    speaker's clips, and recompute the metrics. The 2.5th and 97.5th
    percentiles over n_boot resamples give the interval.
    """
    rng = np.random.default_rng(seed)
    unique_speakers = np.unique(speakers)
    clips_of = {s: np.flatnonzero(speakers == s) for s in unique_speakers}

    samples = defaultdict(list)
    # A rare resample can miss a region entirely; sklearn warns about that
    # (and about undefined F1 for a region never predicted). Silence those
    # warnings here only, so 1000 resamples don't flood the output.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        for _ in range(n_boot):
            drawn = rng.choice(unique_speakers, size=len(unique_speakers), replace=True)
            idx = np.concatenate([clips_of[s] for s in drawn])
            # A new ID per draw, so a speaker drawn twice counts as two
            # speakers in speaker_level_accuracy (which groups clips by ID).
            boot_ids = np.repeat(np.arange(len(drawn)), [len(clips_of[s]) for s in drawn])
            for name, value in headline_metrics(probs[idx], labels[idx], boot_ids).items():
                samples[name].append(value)

    ci = {"method": "speaker-level bootstrap", "n_bootstrap": n_boot}
    for name, values in samples.items():
        low, high = np.percentile(values, [2.5, 97.5])
        ci[name] = {"low": float(low), "high": float(high)}
    return ci


def compute_metrics(probs, labels, speakers, genders, num_classes=len(REGIONS)):
    preds = np.argmax(probs, axis=1)
    metrics = {
        **headline_metrics(probs, labels, speakers),
        "gender_accuracy": gender_accuracies(preds, labels, genders),
        "chance_level": 1.0 / num_classes,
        "n_clips": int(len(labels)),
        "n_speakers": int(len(set(speakers.tolist()))),
    }
    return metrics, preds


def save_confusion_matrix(labels, preds, path: Path, title: str):
    cm = confusion_matrix(labels, preds, labels=list(range(len(REGIONS))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(REGIONS)))
    ax.set_yticks(range(len(REGIONS)))
    labels_txt = [f"{r}\n{REGION_NAMES[r]}" for r in REGIONS]
    ax.set_xticklabels(labels_txt, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels_txt, fontsize=8)
    ax.set_xlabel("Predicted region")
    ax.set_ylabel("True region")
    ax.set_title(title)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=7,
            )
    fig.colorbar(im, ax=ax, label="fraction of true class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def save_metrics_json(metrics: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def evaluate_and_save(probs, labels, speakers, genders, name: str, results_dir: Path):
    metrics, preds = compute_metrics(probs, labels, speakers, genders)
    # Only here, not in compute_metrics: train.py calls compute_metrics every
    # epoch, and the bootstrap is only worth its cost on the final evaluation.
    metrics["ci_95"] = speaker_bootstrap_ci(probs, labels, speakers)
    cm = save_confusion_matrix(labels, preds, results_dir / f"{name}_confusion_matrix.png", name)
    # raw counts (rows = true region, cols = predicted, in REGIONS order) so the
    # matrix can be re-plotted later without rerunning the model
    save_metrics_json({**metrics, "confusion_matrix": cm.tolist()}, results_dir / f"{name}_metrics.json")
    return metrics
