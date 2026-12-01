"""TIMIT dataset indexing, splits, audio loading, and feature extraction."""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

SAMPLE_RATE = 16000
DURATION_SEC = 4.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)
N_MELS = 80
WIN_MS = 25
HOP_MS = 10
WIN_LENGTH = int(SAMPLE_RATE * WIN_MS / 1000)   # 400 samples
HOP_LENGTH = int(SAMPLE_RATE * HOP_MS / 1000)   # 160 samples
N_FFT = 512

REGION_NAMES = {
    "DR1": "New England",
    "DR2": "Northern",
    "DR3": "North Midland",
    "DR4": "South Midland",
    "DR5": "Southern",
    "DR6": "New York City",
    "DR7": "Western",
    "DR8": "Army Brat",
}
# DR8 is dropped by default: it is not a real dialect region (speakers who
# moved around growing up), leaving the 7 real US dialect regions.
REGIONS = ["DR1", "DR2", "DR3", "DR4", "DR5", "DR6", "DR7"]
REGION_TO_IDX = {r: i for i, r in enumerate(REGIONS)}


def get_data_root(data_root: str | None = None) -> Path:
    """Return the path to the extracted TIMIT `data/` directory.

    If `data_root` is given, use it directly. Otherwise download (or reuse
    the kagglehub cache for) mfekadu/darpa-timit-acousticphonetic-continuous-speech.
    """
    if data_root is not None:
        return Path(data_root)
    import kagglehub

    path = kagglehub.dataset_download(
        "mfekadu/darpa-timit-acousticphonetic-continuous-speech"
    )
    return Path(path) / "data"


def build_manifest(data_root: Path, regions=REGIONS) -> pd.DataFrame:
    """Walk TRAIN/TEST x DRx x speaker dirs and build one row per recording.

    Keeps a single file per recording, preferring `<SENT>.WAV.wav` (a real
    RIFF/PCM wav) over the NIST-SPHERE `<SENT>.WAV` that soundfile can't read.
    """
    rows = []
    for split in ["TRAIN", "TEST"]:
        split_dir = data_root / split
        if not split_dir.is_dir():
            continue
        for region in sorted(os.listdir(split_dir)):
            if region not in regions:
                continue
            region_dir = split_dir / region
            if not region_dir.is_dir():
                continue
            for speaker in sorted(os.listdir(region_dir)):
                speaker_dir = region_dir / speaker
                if not speaker_dir.is_dir():
                    continue
                files = os.listdir(speaker_dir)
                bases = {}
                for f in files:
                    upper = f.upper()
                    if upper.endswith(".WAV.WAV"):
                        base = f[: -len(".WAV.wav")]
                        bases[base] = speaker_dir / f  # preferred
                    elif upper.endswith(".WAV") and f[:-4] not in bases:
                        base = f[:-4]
                        bases.setdefault(base, speaker_dir / f)
                for base, wav_path in bases.items():
                    sentence_type = "SA" if base.startswith("SA") else (
                        "SI" if base.startswith("SI") else "SX"
                    )
                    rows.append(
                        {
                            "path": str(wav_path),
                            "split": split,
                            "region": region,
                            "speaker": speaker,
                            "gender": speaker[0],
                            "sentence_id": base,
                            "sentence_type": sentence_type,
                        }
                    )
    return pd.DataFrame(rows)


def filter_sentences(df: pd.DataFrame, sentences: str) -> pd.DataFrame:
    if sentences == "all":
        return df
    if sentences == "sa":
        return df[df.sentence_type == "SA"].reset_index(drop=True)
    if sentences == "nosa":
        return df[df.sentence_type != "SA"].reset_index(drop=True)
    raise ValueError(f"Unknown sentence filter: {sentences}")


def make_splits(manifest: pd.DataFrame, val_fraction=0.15, seed=42):
    """Speaker-independent TRAIN/VAL/TEST split.

    TEST speakers are TIMIT's official held-out test speakers. VAL speakers
    are carved out of TRAIN speakers only, stratified by region, so no
    speaker ever appears in more than one split.
    """
    train_df = manifest[manifest.split == "TRAIN"].reset_index(drop=True)
    test_df = manifest[manifest.split == "TEST"].reset_index(drop=True)

    speakers = train_df[["speaker", "region"]].drop_duplicates().reset_index(drop=True)
    train_spk, val_spk = train_test_split(
        speakers["speaker"],
        test_size=val_fraction,
        stratify=speakers["region"],
        random_state=seed,
    )
    train_spk, val_spk = set(train_spk), set(val_spk)

    new_train_df = train_df[train_df.speaker.isin(train_spk)].reset_index(drop=True)
    val_df = train_df[train_df.speaker.isin(val_spk)].reset_index(drop=True)
    return new_train_df, val_df, test_df


def class_weights(df: pd.DataFrame, regions=REGIONS) -> torch.Tensor:
    """Inverse-frequency class weights (sklearn 'balanced' style) for CE loss."""
    counts = df.region.value_counts()
    n = len(df)
    k = len(regions)
    weights = [n / (k * counts.get(r, 1)) for r in regions]
    return torch.tensor(weights, dtype=torch.float32)


def load_audio(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wav


def normalize_volume(wav: np.ndarray) -> np.ndarray:
    peak = np.abs(wav).max()
    if peak < 1e-8:
        return wav
    return wav * (0.9 / peak)


def pad_or_crop(wav: np.ndarray, target_len=NUM_SAMPLES, random_crop=False) -> np.ndarray:
    n = len(wav)
    if n >= target_len:
        start = random.randint(0, n - target_len) if random_crop else (n - target_len) // 2
        return wav[start : start + target_len]
    pad_total = target_len - n
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(wav, (pad_left, pad_right), mode="constant")


def log_mel_spectrogram(wav: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0)
    # per-utterance mean/var normalization (cheap, no dataset-wide stats to persist)
    mean, std = log_mel.mean(), log_mel.std()
    return (log_mel - mean) / (std + 1e-6)


def spec_augment(mel: np.ndarray, freq_mask_param=8, time_mask_param=40, num_masks=2) -> np.ndarray:
    mel = mel.copy()
    n_mels, n_frames = mel.shape
    for _ in range(num_masks):
        f = random.randint(0, freq_mask_param)
        if f > 0 and f < n_mels:
            f0 = random.randint(0, n_mels - f)
            mel[f0 : f0 + f, :] = 0.0
        t = random.randint(0, time_mask_param)
        if t > 0 and t < n_frames:
            t0 = random.randint(0, n_frames - t)
            mel[:, t0 : t0 + t] = 0.0
    return mel


class TimitDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, specaugment: bool = True):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.specaugment = specaugment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_audio(row.path)
        wav = normalize_volume(wav)
        wav = pad_or_crop(wav, NUM_SAMPLES, random_crop=self.train)
        mel = log_mel_spectrogram(wav)
        if self.train and self.specaugment:
            mel = spec_augment(mel)
        label = REGION_TO_IDX[row.region]
        mel_t = torch.from_numpy(mel).unsqueeze(0).float()  # [1, n_mels, T]
        return mel_t, label, row.speaker, row.gender
