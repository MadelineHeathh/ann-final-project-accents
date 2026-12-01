# TIMIT Dialect Region Classification

Predict which US dialect region a speaker is from, using the DARPA TIMIT
corpus. 630 speakers, 6,300 recordings, 8 dialect regions in the raw data
(DR1-DR8); DR8 ("Army Brat" - speakers who moved around growing up, not a
real region) is dropped by default, leaving **7 classes**:

| Code | Region |
|------|--------|
| DR1 | New England |
| DR2 | Northern |
| DR3 | North Midland |
| DR4 | South Midland |
| DR5 | Southern |
| DR6 | New York City |
| DR7 | Western |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data is downloaded automatically on first run via `kagglehub` (no Kaggle
login needed - the dataset is public) and cached under
`~/.cache/kagglehub/...`. It is never copied into this repo.

## Data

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

16 kHz audio, peak-normalized, padded/cropped to 4 seconds, converted to an
80-band log-mel spectrogram (25 ms window, 10 ms hop, ~400 frames), with
per-utterance mean/std normalization. During training only: the 4s window is
randomly positioned (instead of centered) and SpecAugment (frequency + time
masking) is applied.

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

All models are trained from scratch - no pretrained weights.

## Training

```bash
python -m src.train --model cnn_transformer --epochs 30 --sentences all
python -m src.train --model cnn_meanpool --epochs 30 --sentences all
```

Key flags: `--model {cnn_transformer,cnn_meanpool}`, `--epochs`,
`--sentences {all,sa,nosa}`, `--batch-size`, `--lr` (OneCycle max LR),
`--patience` (early stopping on validation balanced accuracy). Device
(CUDA / Apple MPS / CPU) is selected automatically. Loss is class-weighted
cross-entropy; optimizer is AdamW with OneCycle LR (warmup + cosine decay)
and gradient clipping.

```bash
python -m src.baselines --which all --sentences all
```

## Evaluation

Every model (neural and non-neural) is scored the same way
(`src/evaluate.py`): clip accuracy, balanced accuracy, macro F1,
speaker-level accuracy (average a speaker's recording probabilities, then
predict once per speaker), male/female accuracy, and chance level. Each run
writes a normalized confusion matrix PNG and a metrics JSON to `results/`.

## Repo layout

```
src/
  data.py       dataset indexing, splits, audio/feature pipeline
  models.py     CNN+Transformer and CNN+mean-pool architectures
  train.py      training loop, CLI
  baselines.py  majority class and MFCC+LogReg/SVM baselines
  evaluate.py   shared evaluation protocol
results/        confusion matrices + metrics JSON (per run)
checkpoints/    model weights (gitignored)
```
