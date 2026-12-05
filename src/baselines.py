"""

Non-neural baselines: majority class, and MFCC summary stats + LogReg/SVM.

Uses the exact same preprocessing (pad/crop to 4s, volume normalize) and the
exact same evaluation protocol (src/evaluate.py) as the neural models, so
results are directly comparable.

"""
import argparse
from pathlib import Path

import numpy as np
import librosa
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from .data import (
    REGIONS,
    REGION_TO_IDX,
    SAMPLE_RATE,
    NUM_SAMPLES,
    N_FFT,
    HOP_LENGTH,
    WIN_LENGTH,
    get_data_root,
    build_manifest,
    filter_sentences,
    make_splits,
    load_audio,
    normalize_volume,
    pad_or_crop,
)
from .evaluate import evaluate_and_save

N_MFCC = 13

def extract_mfcc_summary(path: str) -> np.ndarray:
    wav = load_audio(path)
    wav = normalize_volume(wav) #rescales so a recording made quietly isn't treated differently from one made loudly
    wav = pad_or_crop(wav, NUM_SAMPLES, random_crop=False)
    mfcc = librosa.feature.mfcc(
        y=wav, sr=SAMPLE_RATE, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
    )
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    return np.concatenate(
        [mfcc.mean(1), mfcc.std(1), delta1.mean(1), delta1.std(1), delta2.mean(1), delta2.std(1)]
    )

def build_feature_matrix(df):
    feats = [extract_mfcc_summary(p) for p in tqdm(df.path, desc="MFCC features")]
    X = np.stack(feats)
    y = df.region.map(REGION_TO_IDX).to_numpy()
    speakers = df.speaker.to_numpy()
    genders = df.gender.to_numpy()
    return X, y, speakers, genders


# majority baseline does not use MFCC
def majority_baseline(train_df, eval_df, results_dir: Path, split_name: str):
    majority_region = train_df.region.value_counts().idxmax() #counts how many times each region appears, stores highest value region
    majority_idx = REGION_TO_IDX[majority_region] # turns name to column number
    labels = eval_df.region.map(REGION_TO_IDX).to_numpy() #answer key of true region of every recording 
    probs = np.zeros((len(eval_df), len(REGIONS)))
    probs[:, majority_idx] = 1.0 # returns same majority region everytime
    speakers = eval_df.speaker.to_numpy()
    genders = eval_df.gender.to_numpy()
    return evaluate_and_save(probs, labels, speakers, genders, f"majority_{split_name}", results_dir)


def run_mfcc_baseline(train_df, val_df, test_df, results_dir: Path, classifier: str):
    X_train, y_train, _, _ = build_feature_matrix(train_df)
    X_val, y_val, spk_val, gen_val = build_feature_matrix(val_df)
    X_test, y_test, spk_test, gen_test = build_feature_matrix(test_df)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    if classifier == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif classifier == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced")
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    clf.fit(X_train_s, y_train)

    name = f"mfcc_{classifier}"
    val_metrics = evaluate_and_save(
        clf.predict_proba(X_val_s), y_val, spk_val, gen_val, f"{name}_val", results_dir
    )
    test_metrics = evaluate_and_save(
        clf.predict_proba(X_test_s), y_test, spk_test, gen_test, f"{name}_test", results_dir
    )
    return val_metrics, test_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Run non-neural baselines")
    p.add_argument("--which", choices=["majority", "mfcc_logreg", "mfcc_svm", "all"], default="all")
    p.add_argument("--sentences", choices=["all", "sa", "nosa"], default="all")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()
    data_root = get_data_root(args.data_root)
    manifest = build_manifest(data_root)
    manifest = filter_sentences(manifest, args.sentences)
    train_df, val_df, test_df = make_splits(manifest, val_fraction=args.val_fraction, seed=args.seed)
    results_dir = Path(args.results_dir)

    if args.which in ("majority", "all"):
        print("Majority class baseline (val):", majority_baseline(train_df, val_df, results_dir, "val"))
        print("Majority class baseline (test):", majority_baseline(train_df, test_df, results_dir, "test"))

    if args.which in ("mfcc_logreg", "all"):
        val_m, test_m = run_mfcc_baseline(train_df, val_df, test_df, results_dir, "logreg")
        print("MFCC + LogisticRegression (val):", val_m)
        print("MFCC + LogisticRegression (test):", test_m)

    if args.which in ("mfcc_svm", "all"):
        val_m, test_m = run_mfcc_baseline(train_df, val_df, test_df, results_dir, "svm")
        print("MFCC + SVM (val):", val_m)
        print("MFCC + SVM (test):", test_m)


if __name__ == "__main__":
    main()
