"""Generate every figure in blog_figures/ (placeholder, not yet implemented).

Once implemented, this module will produce each figure used in the blog post.
Result figures are built from the saved outputs in results/ (metrics JSONs
with confusion matrix counts, training histories); dataset figures are built
from the TIMIT data via src.data; the architecture diagram follows src.models.
Each figure has exactly one function below, and the README's "Figures" table
links each file in blog_figures/ to the function that created it.

Usage (once implemented):
    python -m src.make_figures
"""
from pathlib import Path

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("blog_figures")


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


def plot_model_comparison(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Bar chart comparing all models (majority, MFCC + LogReg, MFCC + SVM,
    CNN + mean-pool, CNN + Transformer) on test metrics from the
    *_test_metrics.json files in results/, with the chance level marked."""
    raise NotImplementedError


def plot_confusion_matrix(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Normalized test-set confusion matrix for the CNN + Transformer model,
    from the "confusion_matrix" counts in its *_test_metrics.json."""
    raise NotImplementedError


def plot_training_curves(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Training loss and validation balanced accuracy per epoch for the
    neural models, read from their *_history.json files in results/."""
    raise NotImplementedError


def plot_gender_accuracy(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> Path:
    """Male vs. female test accuracy for each model, from the
    "gender_accuracy" field of the *_test_metrics.json files in results/."""
    raise NotImplementedError
