# TIMIT Dialect Region Classification

Can a neural network tell which US dialect region a speaker is from? We
classify speech from the DARPA TIMIT corpus into **7 dialect regions** using
a CNN + Transformer trained from scratch on log-mel spectrograms, and compare
it against a CNN-only model (same CNN, mean pooling instead of the
transformer) and non-neural baselines (majority class, MFCC features with
logistic regression or an SVM).

**Blog post:** https://docs.google.com/document/d/1o8-sThRMyaaJ4LDXNum43DJnjWPonvRtmGcRpMPSzzI/edit?usp=sharing

## Dataset

**DARPA TIMIT Acoustic-Phonetic Continuous Speech Corpus**, Kaggle mirror:
https://www.kaggle.com/datasets/mfekadu/darpa-timit-acousticphonetic-continuous-speech

630 speakers, 6,300 recordings, 8 dialect regions in the raw data (DR1-DR8).
DR8 ("Army Brat": speakers who moved around growing up, not a real region)
is dropped by default, leaving **7 classes**:

| Code | Region |
|------|--------|
| DR1 | New England |
| DR2 | Northern |
| DR3 | North Midland |
| DR4 | South Midland |
| DR5 | Southern |
| DR6 | New York City |
| DR7 | Western |

You don't need to download anything by hand. On first run, `src/data.py`
(`get_data_root`) downloads the dataset with `kagglehub` (no Kaggle login
needed, since the dataset is public) and caches it under
`~/.cache/kagglehub/...`. It is never copied into this repo. To use a copy
you already have, pass `--data-root /path/to/timit/data` to any script.

### Data details

- Labels come from the folder path: `TRAIN|TEST / DR1-DR8 / speaker ID / sentence file`.
- Gender is the first letter of the speaker ID (`M`/`F`).
- Each recording ships as both a NIST-SPHERE `.WAV` and a real RIFF `.WAV.wav`;
  `src/data.py` always prefers `.WAV.wav` (the one `soundfile` can actually read).
- Sentences: `SA1`/`SA2` (the two dialect sentences every speaker reads, identical
  text across speakers), `SI*` (5 per speaker, unique), `SX*` (5 per speaker, shared
  across a subset of speakers).
- Splits are speaker-independent: TIMIT's official TRAIN/TEST speaker sets, with
  ~15% of TRAIN speakers (stratified by region) carved out as validation.

## Preprocessing

All preprocessing happens on the fly in `src/data.py`; there is no separate
preprocessing step to run.

16 kHz audio, peak-normalized, padded/cropped to 4 seconds, converted to an
80-band log-mel spectrogram (25 ms window, 10 ms hop, ~400 frames), with
per-utterance mean/std normalization. During training only: the 4s window is
randomly positioned (instead of centered) and SpecAugment (frequency + time
masking) is applied. The non-neural baselines use the same load /
normalize / pad-or-crop steps, then compute MFCC summary statistics instead
of a spectrogram.

## Models

1. **`cnn_transformer`** (proposed): 4 conv blocks (32/64/128/128 channels,
   conv3x3 + BN + ReLU + maxpool), pooling frequency 16x and time 4x overall,
   reshaped to a sequence, projected to 128-d, learned positional encoding,
   2-layer transformer encoder (4 heads, dropout 0.2), attention pooling over
   time, linear classifier.
2. **`cnn_meanpool`** (baseline): identical CNN frontend, mean pooling over
   time instead of the transformer.
3. **Non-neural baselines** (`src/baselines.py`): majority class, and MFCC
   summary statistics (mean/std of 13 MFCCs + delta + delta-delta = 78 dims)
   with logistic regression and with an SVM.

All models are trained from scratch, with no pretrained weights.

## Reproducing our results

Run everything from the repo root. Python 3.10+ is required (tested with
3.10.5); `requirements.txt` pins the exact package versions we used.

**1. Set up the environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run the non-neural baselines** (downloads the dataset on first run)

```bash
python -m src.baselines --which all --sentences all
```

**3. Train the neural models**

```bash
python -m src.train --model cnn_transformer --epochs 30 --sentences all
python -m src.train --model cnn_meanpool --epochs 30 --sentences all
```

**4. Make the figures** (*not implemented yet*: `src/make_figures.py` is
currently a placeholder)

```bash
python -m src.make_figures
```

Steps 2 and 3 write their outputs to `results/`. Best model weights go to
`checkpoints/`, which is gitignored.

### Training details

Key `src.train` flags: `--model {cnn_transformer,cnn_meanpool}`, `--epochs`,
`--sentences {all,sa,nosa}`, `--batch-size`, `--lr` (OneCycle max LR),
`--patience` (early stopping on validation balanced accuracy), `--seed`
(default 42). The device (CUDA / Apple MPS / CPU) is selected automatically.
Loss is class-weighted cross-entropy; the optimizer is AdamW with OneCycle LR
(warmup + cosine decay) and gradient clipping.

## Running tests

Shape tests in `tests/test_shapes.py` check that the audio pipeline and both
models produce tensors of the expected dimensions. They generate synthetic
audio, so they don't need the TIMIT dataset. From the repo root:

```bash
python -m pytest tests/
```

## Evaluation

Every model (neural and non-neural) is scored the same way
(`src/evaluate.py`): clip accuracy, balanced accuracy, macro F1,
speaker-level accuracy (average a speaker's recording probabilities, then
predict once per speaker), male/female accuracy, and chance level.

Clip accuracy, balanced accuracy, macro F1 and speaker-level accuracy also
get **95% confidence intervals** (`ci_95` in the metrics JSON). They come from
a speaker-level bootstrap: 1,000 times, draw the evaluation speakers with
replacement, keep all clips of each drawn speaker, and recompute the metric;
the interval is the 2.5th-97.5th percentile of those scores. Whole speakers
are resampled, not single clips, because one speaker's clips are not
independent: the test set is ~157 speakers, not ~1,570 independent samples.

Each run
writes a normalized confusion matrix PNG (`<run>_confusion_matrix.png`) and a
metrics JSON (`<run>_metrics.json`, which also stores the raw confusion
matrix counts) to `results/`, for both the validation and test sets. Neural
training runs also write a per-epoch history (`<run>_history.json`: train
loss, train accuracy and balanced accuracy (measured on the augmented training
batches), validation balanced/clip accuracy and macro F1, epoch time) to
`results/`.

## Figures

Every figure in the blog post is in `blog_figures/` and is generated by
`src/make_figures.py`. Result figures (model comparison, confusion matrix,
training curves, gender accuracy) are built from the outputs in `results/`;
dataset figures (speakers per region, example spectrograms) are built from the
TIMIT data via `src/data.py`; the architecture diagram follows `src/models.py`.

| Figure file | What it shows | Code that generated it |
|-------------|---------------|------------------------|
| [`training_curves.png`](blog_figures/training_curves.png) | One panel per model, on identical axes: validation balanced accuracy per epoch. Neural models: mean over runs ± 1 SD; baselines: flat line with 95% CI; dashed line = chance (1/7) | [`plot_training_curves`](src/make_figures.py) |
| [`model_comparison.png`](blog_figures/model_comparison.png) | The same data as `training_curves.png`, with all models overlaid on one panel | [`plot_model_comparison`](src/make_figures.py) |
| [`loss_curves.png`](blog_figures/loss_curves.png) | Training loss per epoch for both neural models (mean over runs ± 1 SD) | [`plot_loss_curves`](src/make_figures.py) |
| [`final_confusion_matrices_all.png`](blog_figures/final_confusion_matrices_all.png), [`final_confusion_matrices_sa.png`](blog_figures/final_confusion_matrices_sa.png) | Test-set confusion matrices (row-normalized, %) of the FINAL CNN only and CNN + Transformer runs, all sentences / SA only | [`plot_final_confusion_matrices`](src/make_figures.py) |
| [`final_training_metrics_all.png`](blog_figures/final_training_metrics_all.png), [`final_training_metrics_sa.png`](blog_figures/final_training_metrics_sa.png) | The memorization story. Per model: training accuracy, validation balanced accuracy and validation macro F1 per epoch, the gap between training and validation shaded, chance (1/7), and the kept epoch marked | [`plot_final_training_metrics`](src/make_figures.py) |
| [`final_results_table.png`](blog_figures/final_results_table.png) (also [`.md`](blog_figures/final_results_table.md) and [`.csv`](blog_figures/final_results_table.csv)) | Test-set balanced accuracy, speaker-level accuracy and macro F1 with 95% CIs for every model (three baselines, both FINAL neural runs), all sentences and SA only side by side; best per column in bold | [`make_final_results_table`](src/make_figures.py) |
| [`final_test_comparison.png`](blog_figures/final_test_comparison.png) | The comparison with the baselines: test balanced accuracy (dot) and 95% CI (bar) for every model, all sentences and SA only side by side; baselines in grey, chance as a dashed line | [`plot_final_test_comparison`](src/make_figures.py) |

```bash
python -m src.make_figures                          # every implemented figure
python -m src.make_figures --only training_curves   # one figure
python -m src.make_figures --demo                   # placeholder data, for layout only
```

`--demo` draws fake data, adds a "PLACEHOLDER DATA" watermark and saves as
`<name>_demo.png`; `blog_figures/.gitignore` keeps those files out of git.
Without `--demo`, models whose results are missing are skipped with a
warning. The script reads, from `results/`:

- neural runs: `{model}_{sentences}_history.json` and
  `{model}_{sentences}_seed<N>_history.json` (every matching file counts as
  one run; `--sentences` defaults to `all`)
- baselines: `{majority,mfcc_logreg,mfcc_svm}_val_metrics.json` (score and `ci_95`)
- the `final_*` figures instead read the FINAL runs:
  `{model}_{sentences}_FINAL_history.json` / `_test_metrics.json` and
  `baselines_{sentences}_FINAL/{majority,mfcc_logreg,mfcc_svm}_test_metrics.json`. They were made with
  `python -m src.train --model <cnn_meanpool|cnn_transformer> --sentences <all|sa> --epochs 50 --patience 50 --run-name <model>_<sentences>_FINAL`
  and `python -m src.baselines --which all --sentences <all|sa> --results-dir results/baselines_<sentences>_FINAL`;
  draw them with `python -m src.make_figures --only final_training_metrics --sentences <all|sa>`
  (likewise `final_confusion_matrices`).
- `python -m src.make_figures --only final_results_table` and
  `--only final_test_comparison` read the FINAL `*_test_metrics.json` files
  (neural runs and all three baselines) for both sentence settings at once.

## Repo layout

```
blog_figures/   final figures used in the blog post (committed)
results/        metrics JSONs, training histories, confusion matrices (committed)
notebooks/      exploration notebooks
src/
  data.py          dataset download/indexing, splits, audio/feature pipeline
  models.py        CNN+Transformer and CNN+mean-pool architectures
  train.py         training loop, CLI
  baselines.py     majority class and MFCC+LogReg/SVM baselines
  evaluate.py      shared evaluation protocol
  make_figures.py  generates every figure in blog_figures/ (placeholder)
tests/
  test_shapes.py   shape tests for the feature pipeline and models (no dataset needed)
checkpoints/    model weights (created by train.py, gitignored)
requirements.txt
```
