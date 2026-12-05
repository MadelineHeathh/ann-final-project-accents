"""

Non-neural baselines: majority class, and MFCC summary stats + LogReg/SVM.

Preprocessing for the MFCC baselines: volume-normalize, then center-crop clips
that are longer than 4s. Shorter clips are NOT padded with silence (padding
would distort the mean/std summaries and leak clip length). Uses the exact
same evaluation protocol (src/evaluate.py) as the neural models, so results
are directly comparable.

"""
import argparse
from pathlib import Path

import numpy as np
import librosa
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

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
)
from .evaluate import evaluate_and_save, save_metrics_json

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

N_MFCC = 13
N_MELS_MFCC = 40  # standard number of mel bands for MFCCs (librosa's default of 128 is too many for n_fft=512)
C_GRID = [0.1, 1, 10]  # candidate values for the classifier's "C" setting; the best one is chosen on VALIDATION only

def extract_mfcc_summary(path: str) -> np.ndarray:
    wav = load_audio(path)
    wav = normalize_volume(wav) #rescales so a recording made quietly isn't treated differently from one made loudly
    if len(wav) > NUM_SAMPLES:  # crop long clips to the middle 4s, but never pad short ones with fake silence
        start = (len(wav) - NUM_SAMPLES) // 2
        wav = wav[start : start + NUM_SAMPLES]
    mfcc = librosa.feature.mfcc(
        y=wav, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_mels=N_MELS_MFCC,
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


def build_all_features(train_df, val_df, test_df):
    """Extract MFCC features ONCE for all three splits so every classifier reuses them."""
    return {
        "train": build_feature_matrix(train_df),
        "val": build_feature_matrix(val_df),
        "test": build_feature_matrix(test_df),
    }


def run_mfcc_baseline(feats, results_dir: Path, classifier: str):
    X_train, y_train, _, _ = feats["train"]
    X_val, y_val, spk_val, gen_val = feats["val"]
    X_test, y_test, spk_test, gen_test = feats["test"]

    scaler = StandardScaler().fit(X_train)  # fit on TRAIN only so no test information leaks in
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    if classifier == "logreg":
        make_clf = lambda C: LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=0)
    elif classifier == "svm":
        make_clf = lambda C: SVC(C=C, kernel="rbf", probability=True, class_weight="balanced", random_state=0)
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    # try each C, train on TRAIN, score on VALIDATION (log-loss, lower is better); the test set is never used to choose
    best = None
    for C in C_GRID:
        clf = make_clf(C)
        clf.fit(X_train_s, y_train)
        val_loss = log_loss(y_val, clf.predict_proba(X_val_s), labels=list(range(len(REGIONS))))
        print(f"mfcc_{classifier}: C={C} -> validation log-loss {val_loss:.4f}")
        if best is None or val_loss < best[0]:
            best = (val_loss, C, clf)
    best_loss, best_C, clf = best
    print(f"mfcc_{classifier}: chosen C = {best_C}")

    name = f"mfcc_{classifier}"
    save_metrics_json({"best_C": best_C, "val_log_loss": best_loss, "C_grid": C_GRID}, results_dir / f"{name}_tuning.json")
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

    feats = None
    if args.which in ("mfcc_logreg", "mfcc_svm", "all"):
        feats = build_all_features(train_df, val_df, test_df)  # computed once, shared by both classifiers

    if args.which in ("mfcc_logreg", "all"):
        val_m, test_m = run_mfcc_baseline(feats, results_dir, "logreg")
        print("MFCC + LogisticRegression (val):", val_m)
        print("MFCC + LogisticRegression (test):", test_m)

    if args.which in ("mfcc_svm", "all"):
        val_m, test_m = run_mfcc_baseline(feats, results_dir, "svm")
        print("MFCC + SVM (val):", val_m)
        print("MFCC + SVM (test):", test_m)


if __name__ == "__main__":
    main()
