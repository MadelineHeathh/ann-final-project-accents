"""Train the CNN+Transformer model or the CNN+mean-pool baseline.

Example:
    python -m src.train --model cnn_transformer --epochs 30 --sentences all
"""
import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import (
    REGIONS,
    get_data_root,
    build_manifest,
    filter_sentences,
    make_splits,
    class_weights,
    TimitDataset,
)
from .models import build_model
from .evaluate import run_inference, evaluate_and_save, compute_metrics, save_metrics_json


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(description="Train a TIMIT dialect classifier")
    p.add_argument("--model", choices=["cnn_transformer", "cnn_meanpool"], default="cnn_transformer")
    p.add_argument("--sentences", choices=["all", "sa", "nosa"], default="all")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4, help="OneCycle max LR")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-pct", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--patience", type=int, default=8, help="early stopping patience (epochs)")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def set_seed(seed):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_loaders(args):
    data_root = get_data_root(args.data_root)
    manifest = build_manifest(data_root)
    manifest = filter_sentences(manifest, args.sentences)
    train_df, val_df, test_df = make_splits(manifest, val_fraction=args.val_fraction, seed=args.seed)

    train_ds = TimitDataset(train_df, train=True, specaugment=True)
    val_ds = TimitDataset(val_df, train=False, specaugment=False)
    test_ds = TimitDataset(test_df, train=False, specaugment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    weights = class_weights(train_df)
    return train_loader, val_loader, test_loader, weights


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, grad_clip):
    model.train()
    total_loss, n = 0.0, 0
    for mel, label, _speaker, _gender in loader:
        mel = mel.to(device)
        label = torch.as_tensor(label).to(device)
        optimizer.zero_grad()
        logits = model(mel)
        loss = criterion(logits, label)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * mel.size(0)
        n += mel.size(0)
    return total_loss / n


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, weights = build_loaders(args)
    print(f"Train clips: {len(train_loader.dataset)}  Val clips: {len(val_loader.dataset)}  "
          f"Test clips: {len(test_loader.dataset)}")

    model = build_model(args.model, num_classes=len(REGIONS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.epochs * steps_per_epoch,
        pct_start=args.warmup_pct,
        anneal_strategy="cos",
    )

    run_name = args.run_name or f"{args.model}_{args.sentences}"
    results_dir = Path(args.results_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_bal_acc = -1.0
    best_state = None
    epochs_since_improve = 0
    epoch_times = []
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, args.grad_clip)
        epoch_time = time.time() - t0
        epoch_times.append(epoch_time)

        probs, labels, speakers, genders = run_inference(model, val_loader, device)
        val_metrics, _ = compute_metrics(probs, labels, speakers, genders)
        val_bal_acc = val_metrics["balanced_accuracy"]

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
            f"val_balanced_acc={val_bal_acc:.4f} | val_clip_acc={val_metrics['clip_accuracy']:.4f} | "
            f"time={epoch_time:.1f}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_balanced_accuracy": val_bal_acc,
                "val_clip_accuracy": val_metrics["clip_accuracy"],
                "epoch_time_sec": epoch_time,
            }
        )
        save_metrics_json(history, results_dir / f"{run_name}_history.json")

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improve = 0
            torch.save(best_state, ckpt_dir / f"{run_name}_best.pt")
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
                break

    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    print(f"Average epoch time: {avg_epoch_time:.1f}s over {len(epoch_times)} epochs.")

    if best_state is not None:
        model.load_state_dict(best_state)

    val_probs, val_labels, val_speakers, val_genders = run_inference(model, val_loader, device)
    val_metrics = evaluate_and_save(val_probs, val_labels, val_speakers, val_genders, f"{run_name}_val", results_dir)
    print("Validation metrics:", val_metrics)

    test_probs, test_labels, test_speakers, test_genders = run_inference(model, test_loader, device)
    test_metrics = evaluate_and_save(test_probs, test_labels, test_speakers, test_genders, f"{run_name}_test", results_dir)
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
