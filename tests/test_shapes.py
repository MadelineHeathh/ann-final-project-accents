"""Shape tests for the audio/feature pipeline and the models.

These use synthetic audio only, so they run without the TIMIT dataset.
Run from the repo root with:  python -m pytest tests/
"""
import random

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from src.data import (
    HOP_LENGTH,
    N_MELS,
    NUM_SAMPLES,
    REGIONS,
    SAMPLE_RATE,
    TimitDataset,
    log_mel_spectrogram,
    pad_or_crop,
    spec_augment,
)
from src.models import build_model

# librosa's melspectrogram uses center=True by default, which pads the signal
# by n_fft // 2 on both sides, giving 1 + NUM_SAMPLES // HOP_LENGTH frames.
EXPECTED_FRAMES = 1 + NUM_SAMPLES // HOP_LENGTH


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def random_audio(seconds: float) -> np.ndarray:
    n = int(SAMPLE_RATE * seconds)
    return (np.random.randn(n) * 0.1).astype(np.float32)


# 1. pad_or_crop ------------------------------------------------------------

@pytest.mark.parametrize("seconds", [2.0, 4.0, 6.0])
@pytest.mark.parametrize("random_crop", [True, False])
def test_pad_or_crop_length(seconds, random_crop):
    out = pad_or_crop(random_audio(seconds), NUM_SAMPLES, random_crop=random_crop)
    assert out.shape == (NUM_SAMPLES,)


# 2. log_mel_spectrogram ----------------------------------------------------

def test_log_mel_shape_and_normalization():
    mel = log_mel_spectrogram(random_audio(4.0))
    assert mel.shape == (N_MELS, EXPECTED_FRAMES)
    assert np.all(np.isfinite(mel))
    assert abs(mel.mean()) < 1e-3
    assert abs(mel.std() - 1.0) < 1e-3


# 3. Silence edge case -------------------------------------------------------

def test_log_mel_silence():
    silent = np.zeros(NUM_SAMPLES, dtype=np.float32)
    mel = log_mel_spectrogram(silent)
    assert mel.shape == (N_MELS, EXPECTED_FRAMES)
    assert not np.any(np.isnan(mel))
    assert np.all(np.isfinite(mel))


# 4. spec_augment -----------------------------------------------------------

def test_spec_augment():
    mel = log_mel_spectrogram(random_audio(4.0))
    original = mel.copy()
    out = spec_augment(mel)
    assert out.shape == mel.shape
    np.testing.assert_array_equal(mel, original)  # input not modified in place
    newly_zeroed = (out == 0.0) & (original != 0.0)
    assert newly_zeroed.any()


# 5. TimitDataset.__getitem__ -------------------------------------------------

@pytest.fixture
def synthetic_df(tmp_path):
    rows = []
    specs = [(2.0, "DR1", "MABC0"), (4.0, "DR4", "FDEF0"), (6.0, "DR7", "MGHI0")]
    for i, (seconds, region, speaker) in enumerate(specs):
        path = tmp_path / f"clip{i}.wav"
        sf.write(path, random_audio(seconds), SAMPLE_RATE)
        rows.append(
            {
                "path": str(path),
                "split": "TRAIN",
                "region": region,
                "speaker": speaker,
                "gender": speaker[0],
                "sentence_id": f"SX{i}",
                "sentence_type": "SX",
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("train", [True, False])
def test_timit_dataset_items(synthetic_df, train):
    ds = TimitDataset(synthetic_df, train=train)
    assert len(ds) == len(synthetic_df)
    for idx in range(len(ds)):
        mel, label, speaker, gender = ds[idx]
        row = synthetic_df.iloc[idx]
        assert isinstance(mel, torch.Tensor)
        assert mel.shape == (1, N_MELS, EXPECTED_FRAMES)
        assert isinstance(label, int)
        assert label in range(len(REGIONS))
        assert speaker == row.speaker
        assert gender == row.gender


# 6. Models -----------------------------------------------------------------

@pytest.mark.parametrize("name", ["cnn_transformer", "cnn_meanpool"])
def test_model_output_shape(name):
    model = build_model(name, num_classes=len(REGIONS)).eval()
    x = torch.randn(4, 1, N_MELS, EXPECTED_FRAMES)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, len(REGIONS))


def test_cnn_encoder_shape_fits_positional_embedding():
    model = build_model("cnn_transformer", num_classes=len(REGIONS)).eval()
    x = torch.randn(4, 1, N_MELS, EXPECTED_FRAMES)
    with torch.no_grad():
        feat = model.cnn(x)
    assert feat.shape == (4, 128, N_MELS // 16, EXPECTED_FRAMES // 4)
    max_len = model.pos_embedding.shape[1]
    assert feat.shape[-1] <= max_len
