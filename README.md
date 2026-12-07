# Can a neural network hear where you're from?

This is our final project for Artificial Neural Networks (DIS, Fall 2026). We
trained neural networks to guess which US dialect region a speaker comes from
using only a short clip of them reading a sentence. The data is the DARPA
TIMIT speech corpus, which sorts its speakers into 7 dialect regions (plus one
"moved around a lot" group that we drop).

Our main model is a small CNN with a Transformer on top, trained from scratch
on log-mel spectrograms. To check whether the Transformer actually earns its
place, we compare it with the same CNN using plain mean pooling, and with
some simpler non-neural baselines (majority class, and MFCC features fed to
logistic regression or an SVM).

This repo has the code side of the project. The non-technical write-up,
which covers motivation, results and discussion, is the blog post:

**Blog post:** https://docs.google.com/document/d/1o8-sThRMyaaJ4LDXNum43DJnjWPonvRtmGcRpMPSzzI/edit?usp=sharing

## Contents

- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Results in short](#results-in-short)
- [Reproducing our results](#reproducing-our-results)
- [Blog figures and the code that makes them](#blog-figures-and-the-code-that-makes-them)
- [Evaluation](#evaluation)
- [Tests](#tests)
- [Repo layout](#repo-layout)

## Dataset

We used the **DARPA TIMIT Acoustic-Phonetic Continuous Speech Corpus**, from
this Kaggle mirror:

https://www.kaggle.com/datasets/mfekadu/darpa-timit-acousticphonetic-continuous-speech

You don't have to download it yourself. The first time any script runs,
[`get_data_root`](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/data.py#L40-L53)
in `src/data.py` pulls it with `kagglehub` (no Kaggle account needed, since
it's public) and caches it in `~/.cache/kagglehub/`. The audio never gets
copied into this repo. If you already have a copy, pass
`--data-root /path/to/timit/data` to any script.

TIMIT has 630 speakers and 6,300 recordings. Speakers are grouped into 8
dialect regions. DR8 ("Army Brat") is people who moved around a lot growing
up, so it isn't really a region and we leave it out. That gives 7 classes:

| Code | Region |
|------|--------|
| DR1 | New England |
| DR2 | Northern |
| DR3 | North Midland |
| DR4 | South Midland |
| DR5 | Southern |
| DR6 | New York City |
| DR7 | Western |

A few things about the data that tripped us up or are worth knowing:

- The labels come from the folder structure:
  `TRAIN|TEST / DR1-DR8 / speaker ID / sentence file`. Gender is the first
  letter of the speaker ID (`M` or `F`).
- Every recording is in there twice: as a NIST-SPHERE `.WAV` and as a normal
  RIFF `.WAV.wav`. `soundfile` can only read the second one, so that's the one
  we load.
- There are three kinds of sentences. `SA1`/`SA2` are the two "dialect
  sentences" that every speaker reads. `SX*` sentences are shared by a subset
  of speakers, and `SI*` sentences are unique to each speaker. The
  `--sentences {all,sa,nosa}` flag picks which ones to use.
- Splits are by speaker, so nobody appears in both training and testing. We
  use TIMIT's official TRAIN/TEST speaker lists and hold out about 15% of the
  TRAIN speakers (stratified by region) for validation
  ([`make_splits`](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/data.py#L115-L136)).

## How it works

### Preprocessing

Preprocessing runs on the fly inside the dataset class in `src/data.py`, so
there's no separate step to run. For each clip we:

1. load the 16 kHz audio and peak-normalize it,
2. pad or crop it to 4 seconds,
3. turn it into an 80-band log-mel spectrogram (25 ms window, 10 ms hop, about
   400 frames),
4. normalize each spectrogram to zero mean and unit variance.

During training only, the 4-second window is placed at a random spot instead
of the center, and we apply SpecAugment (random frequency and time masks) so
the model can't memorize exact clips. The code is in
[`src/data.py` lines 148-225](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/data.py#L148-L225).

The MFCC baselines share steps 1 and 2, but then compute summary statistics
of 13 MFCCs plus their deltas and delta-deltas (mean and std of each, 78
numbers per clip) instead of a spectrogram.

### Models

All models are trained from scratch with no pretrained weights. The neural
ones are in [`src/models.py`](src/models.py).

1. **CNN + Transformer** (`cnn_transformer`, our main model): 4 conv blocks
   (32/64/128/128 channels, each conv3x3 + batchnorm + ReLU + maxpool), which
   shrink the spectrogram 16x in frequency and 4x in time. The result is
   reshaped into a sequence over time, projected to 128 dimensions, given a
   learned positional encoding, and passed through a 2-layer Transformer
   encoder (4 heads, dropout 0.2). Attention pooling squashes the sequence
   down to one vector, and a linear layer classifies it.
2. **CNN only** (`cnn_meanpool`): the exact same CNN, but it averages over
   time instead of using the Transformer. Comparing this with model 1 tells
   us what the Transformer adds.
3. **Non-neural baselines** (`src/baselines.py`): a majority-class guesser,
   and the 78-dim MFCC features with logistic regression and with an RBF
   SVM. Their `C` value is picked from {0.1, 1, 10} using validation
   log-loss only, never the test set.

### Training

We use class-weighted cross-entropy (the regions aren't balanced), AdamW,
a OneCycle learning rate schedule (warmup, then cosine decay) and gradient
clipping. After every epoch we score the validation set. The checkpoint with
the best validation balanced accuracy is kept, and training stops early if
it hasn't improved in `--patience` epochs. The device (CUDA, Apple MPS or
CPU) is picked automatically.

Useful `src.train` flags: `--model {cnn_transformer,cnn_meanpool}`,
`--epochs`, `--sentences {all,sa,nosa}`, `--batch-size`, `--lr` (OneCycle
max LR), `--patience`, `--seed` (default 42) and `--run-name`.

## Results in short

Honestly, this turned out to be a much harder problem than we expected. Every
model ends up close to chance (14.3% balanced accuracy for 7 regions) on the
157 test speakers. The neural networks quickly get good at the training
speakers but barely improve on new ones, so they're mostly memorizing voices
rather than learning accents. The best result was the CNN + Transformer
trained only on the two SA sentences (the ones every speaker reads), which
got 20.9% balanced accuracy with a 95% CI of [15.9, 26.5]. That's above
chance, but the intervals of all the models overlap a lot. The full table is
in [`blog_figures/final_results_table.md`](blog_figures/final_results_table.md),
and the blog post goes through what we think is going on.

## Reproducing our results

Run everything from the repo root. You need Python 3.10 or newer (we used
3.10.5). `requirements.txt` pins the exact package versions.

**1. Set up an environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The results in the blog come from what we call the "FINAL" runs: both neural
models and all three baselines, each trained twice, once on all sentences
and once on the SA sentences only. These are the exact commands.

**2. Run the baselines** (this also downloads the dataset the first time)

```bash
python -m src.baselines --which all --sentences all --results-dir results/baselines_all_FINAL
python -m src.baselines --which all --sentences sa  --results-dir results/baselines_sa_FINAL
```

**3. Train the neural models** (50 epochs, with early stopping effectively
turned off so the curves show the whole run)

```bash
for model in cnn_meanpool cnn_transformer; do
  for s in all sa; do
    python -m src.train --model $model --sentences $s --epochs 50 --patience 50 \
        --run-name ${model}_${s}_FINAL
  done
done
```

**4. Make the figures**

```bash
python -m src.make_figures --only final_training_metrics   --sentences all
python -m src.make_figures --only final_training_metrics   --sentences sa
python -m src.make_figures --only final_confusion_matrices --sentences all
python -m src.make_figures --only final_confusion_matrices --sentences sa
python -m src.make_figures --only final_test_comparison
python -m src.make_figures --only final_results_table
```

Steps 2 and 3 write metrics, training histories and confusion matrices to
`results/`. Everything from our FINAL runs is committed there, so you can
skip straight to step 4 to redraw the figures without training anything.
Model weights go to `checkpoints/`, which is gitignored because the files
are big. You can regenerate them with step 3.

## Blog figures and the code that makes them

Every figure in the blog post is saved in [`blog_figures/`](blog_figures/).
All of them come from [`src/make_figures.py`](src/make_figures.py), with one
function per figure. None of them need the model or the audio. They only
read the saved JSON files in `results/`, so redrawing them takes a few
seconds (see step 4 above).

| Figure | What it shows | Code that made it |
|--------|---------------|-------------------|
| [`final_training_metrics_all.png`](blog_figures/final_training_metrics_all.png)<br>[`final_training_metrics_sa.png`](blog_figures/final_training_metrics_sa.png) | The memorization story. One panel per neural model shows training accuracy, validation balanced accuracy and validation macro F1 after every epoch. The gap between training and validation accuracy is shaded, the dashed line is chance, and a ring marks the epoch whose weights we kept. There is one version for all sentences and one for SA only. | [`plot_final_training_metrics`, L463-L526](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L463-L526) |
| [`final_test_comparison.png`](blog_figures/final_test_comparison.png) | How every model (both neural nets and all three baselines) does on the test speakers: balanced accuracy as a dot with its 95% confidence interval as a bar, all sentences and SA only side by side. | [`plot_final_test_comparison`, L532-L587](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L532-L587) |
| [`final_results_table.png`](blog_figures/final_results_table.png)<br>(also [`.md`](blog_figures/final_results_table.md) and [`.csv`](blog_figures/final_results_table.csv)) | The full numbers: test balanced accuracy, speaker-level accuracy and macro F1, each with a 95% CI, for every model and both sentence settings. The best score in each column is bold. | [`make_final_results_table`, L613-L722](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L613-L722) |
| [`final_confusion_matrices_all.png`](blog_figures/final_confusion_matrices_all.png)<br>[`final_confusion_matrices_sa.png`](blog_figures/final_confusion_matrices_sa.png) | Which regions get mixed up with which. Test-set confusion matrices for the CNN only and CNN + Transformer models, where each row is the percentage of that region's clips. | [`plot_final_confusion_matrices`, L420-L460](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L420-L460) |

The links above go to the exact lines of each function in
`src/make_figures.py`. These functions share some code:

- [L385-L417](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L385-L417): region names, line styles and the helpers that find and load the FINAL result files
- [L590-L611](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L590-L611): the metric list and loader used by both the results table and the test comparison
- [L184-L195](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L184-L195): `save()`, which writes every PNG at 200 dpi
- [L26-L37](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/make_figures.py#L26-L37): one colorblind-safe (Okabe-Ito) color per model, the same in every figure

### Where the numbers in the figures come from

- **Training curves** read `results/{model}_{sentences}_FINAL_history.json`,
  which has one row per epoch with train loss, train accuracy, and validation
  balanced accuracy, clip accuracy and macro F1.
  [`src/train.py` L168-L180](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/train.py#L168-L180) writes it.
- **Test scores and confusion matrices** read
  `results/{model}_{sentences}_FINAL_test_metrics.json` for the neural models and
  `results/baselines_{sentences}_FINAL/{majority,mfcc_logreg,mfcc_svm}_test_metrics.json`
  for the baselines. Both are written by
  [`evaluate_and_save` in `src/evaluate.py` L174-L183](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/evaluate.py#L174-L183).
  The confusion matrix is stored as raw counts inside that file, and the
  confidence intervals are the `ci_95` field (see [Evaluation](#evaluation)).

### Older exploration plots

`make_figures.py` also still has `plot_training_curves`, `plot_model_comparison`
and `plot_loss_curves`. We wrote those earlier in the project for comparing
several training runs per model, but they aren't in the blog. You can try them with
`python -m src.make_figures --only training_curves --demo`. The `--demo` flag
fills them with made-up numbers, stamps "PLACEHOLDER DATA" across them and
saves them as `*_demo.png`, which is gitignored so it can't end up anywhere
by accident.

## Evaluation

All models, neural or not, are scored by the same code in
[`src/evaluate.py`](src/evaluate.py) so the comparison is fair. We report:

- **clip accuracy**: share of recordings classified correctly
- **balanced accuracy**: accuracy averaged over regions, so the big regions
  don't dominate. This is our main metric.
- **macro F1**
- **speaker-level accuracy**: average all of a speaker's clip predictions,
  then make one guess per speaker
- **male / female accuracy** separately
- **chance level** (1/7) for reference

Clip accuracy, balanced accuracy, macro F1 and speaker-level accuracy also
get 95% confidence intervals from a speaker-level bootstrap
([`speaker_bootstrap_ci`](https://github.com/MadelineHeathh/ann-final-project-accents/blob/main/src/evaluate.py#L91-L123)).
We resample whole speakers 1,000 times (with replacement, keeping all their
clips), recompute the metric each time, and take the 2.5th to 97.5th
percentile. We resample speakers rather than single clips because one
person's ten clips aren't independent. The test set is really about 157
speakers, not 1,570 separate data points, and resampling clips would make the
intervals look narrower than they should be.

For every run and split (validation and test), `results/` gets:

- `<run>_metrics.json`: all of the metrics above, plus raw confusion matrix counts
- `<run>_confusion_matrix.png`: the normalized confusion matrix
- `<run>_history.json`: per-epoch training log (neural models only)
- `mfcc_*_tuning.json`: which `C` the baseline picked and why

## Tests

`tests/test_shapes.py` checks that the audio pipeline and both models produce
tensors of the right shape. It uses synthetic audio, so it runs without the
dataset:

```bash
python -m pytest tests/
```

## Repo layout

```
blog_figures/      every figure used in the blog post
results/           metrics, training histories and confusion matrices
notebooks/         exploration notebooks
src/
  data.py          dataset download, indexing, splits, audio -> spectrogram
  models.py        CNN + Transformer and CNN + mean-pool models
  train.py         training loop and CLI
  baselines.py     majority class and MFCC + LogReg / SVM baselines
  evaluate.py      shared evaluation code (metrics, bootstrap CIs, confusion matrices)
  make_figures.py  makes every figure in blog_figures/
tests/
  test_shapes.py   shape tests (no dataset needed)
checkpoints/       model weights (created by train.py, gitignored)
requirements.txt   pinned package versions
```
