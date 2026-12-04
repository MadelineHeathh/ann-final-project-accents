"""Shared evaluation protocol for every model: neural or non-neural.

All of clip accuracy, balanced accuracy, macro F1, speaker-level accuracy,
per-gender accuracy, chance level, confusion matrix PNG and metrics JSON
go through the same functions here so results are directly comparable.
"""
import json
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


def compute_metrics(probs, labels, speakers, genders, num_classes=len(REGIONS)):
    preds = np.argmax(probs, axis=1)
    metrics = {
        "clip_accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "speaker_accuracy": float(speaker_level_accuracy(probs, labels, speakers)),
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
    cm = save_confusion_matrix(labels, preds, results_dir / f"{name}_confusion_matrix.png", name)
    # raw counts (rows = true region, cols = predicted, in REGIONS order) so the
    # matrix can be re-plotted later without rerunning the model
    save_metrics_json({**metrics, "confusion_matrix": cm.tolist()}, results_dir / f"{name}_metrics.json")
    return metrics
