# ============================================================
#  train.py  –  Training pipeline for Waste CNN
# ============================================================
#
#  Usage (basic):
#    python train.py
#
#  Usage (override config values):
#    python train.py --epochs 50 --batch 64 --backbone resnet50 --lr 5e-4
#
#  Resumes from last checkpoint automatically if it exists.
# ============================================================

import argparse, json, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, StepLR, ReduceLROnPlateau
)

import config
from dataset import build_loaders
from model   import build_model
from evaluate import evaluate_loader   # reuse eval logic


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def resolve_device() -> torch.device:
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


def get_scheduler(optimizer, epochs: int, loader_len: int):
    name = config.LR_SCHEDULER.lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    if name == "step":
        return StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.3)
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                 patience=3, verbose=True)
    raise ValueError(f"Unknown scheduler: {name}")


def save_checkpoint(state: dict, path: Path):
    torch.save(state, path)


def load_checkpoint(path: Path, model, optimizer=None, device=None):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_acc", 0.0)


# ─────────────────────────────────────────────────────────────
# One epoch of training
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer,
                    scaler, device, epoch, use_mixup=True):
    from dataset import mixup_batch, mixup_criterion
    model.train()
    total_loss = total_correct = total_samples = 0
    alpha = getattr(config, "MIXUP_ALPHA", 0.3)

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # Mixup: blend pairs of images + labels
        if use_mixup and alpha > 0 and epoch > 5:
            images, labels_a, labels_b, lam = mixup_batch(images, labels, alpha)
        else:
            labels_a = labels_b = labels
            lam = 1.0

        optimizer.zero_grad()
        with autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(images)
            loss    = mixup_criterion(criterion, outputs,
                                      labels_a, labels_b, lam)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        preds          = outputs.argmax(dim=1)
        total_correct += (preds == labels_a).sum().item()
        total_samples += labels.size(0)
        total_loss    += loss.item() * labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            running_acc = total_correct / total_samples * 100
            print(f"  [Epoch {epoch}] "
                  f"step {batch_idx+1}/{len(loader)}  "
                  f"loss={total_loss/total_samples:.4f}  "
                  f"acc={running_acc:.2f}%")

    return total_loss / total_samples, total_correct / total_samples * 100


# ─────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────
def train(args):
    device = resolve_device()
    print(f"\n{'='*60}")
    print(f"  Waste-CNN Training")
    print(f"  Device   : {device}")
    print(f"  Backbone : {args.backbone}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_names = build_loaders(
        batch_size=args.batch
    )
    num_classes = len(class_names)

    # Save class names for inference
    meta_path = config.WEIGHTS_DIR / "class_names.json"
    with open(meta_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Class names saved → {meta_path}")

    # ── Model ─────────────────────────────────────────────────
    model = build_model(num_classes, backbone=args.backbone).to(device)

    # ── Class-weighted loss (handles oil_spill vs no_spill imbalance) ──
    from collections import Counter
    label_counts = Counter(train_loader.dataset.targets)
    total        = sum(label_counts.values())
    weights = torch.tensor([
        total / (num_classes * max(label_counts.get(i, 1), 1))
        for i in range(num_classes)
    ], dtype=torch.float32).to(device)
    print("Class weights: "
          + "  ".join(f"{class_names[i]}={weights[i]:.3f}"
                      for i in range(num_classes)))

    # ── Loss, Optimizer, Scheduler ────────────────────────────
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = get_scheduler(optimizer, args.epochs, len(train_loader))
    scaler    = GradScaler("cuda", enabled=(device.type == "cuda"))

    # ── Resume? ───────────────────────────────────────────────
    start_epoch   = 1
    best_val_acc  = 0.0
    no_improve    = 0
    history       = {"train_loss": [], "train_acc": [],
                     "val_loss":   [], "val_acc":   [], "lr": []}

    if args.resume and config.LAST_WEIGHTS.exists():
        start_epoch, best_val_acc = load_checkpoint(
            config.LAST_WEIGHTS, model, optimizer, device
        )
        start_epoch += 1
        print(f"Resumed from epoch {start_epoch - 1}  "
              f"(best val acc so far: {best_val_acc:.2f}%)")

    # ── Training loop ─────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch,
            use_mixup=True
        )
        val_loss, val_acc = evaluate_loader(
            model, val_loader, criterion, device
        )

        # Log branch attention weights every 5 epochs (WasteNet only)
        if hasattr(model, "get_branch_weights") and epoch % 5 == 0:
            try:
                sample_imgs, _ = next(iter(val_loader))
                gates = model.get_branch_weights(
                    sample_imgs[:4].to(device))
                print(f"  Branch weights → "
                      + " | ".join(f"{k}: {v:.3f}"
                                   for k, v in gates.items()))
            except Exception:
                pass

        # Scheduler step
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        # Log
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc,   2))
        history["val_loss"].append(round(val_loss,     4))
        history["val_acc"].append(round(val_acc,       2))
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(f"\nEpoch [{epoch:>3}/{args.epochs}]  "
              f"time={elapsed:.0f}s  lr={current_lr:.2e}  "
              f"train loss={train_loss:.4f}  train acc={train_acc:.2f}%  "
              f"val loss={val_loss:.4f}  val acc={val_acc:.2f}%")

        # Save last checkpoint
        save_checkpoint({
            "epoch":          epoch,
            "model_state":    model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_acc":   best_val_acc,
            "class_names":    class_names,
            "backbone":       args.backbone,
        }, config.LAST_WEIGHTS)

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve   = 0
            save_checkpoint({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "best_val_acc": best_val_acc,
                "class_names":  class_names,
                "backbone":     args.backbone,
            }, config.BEST_WEIGHTS)
            print(f"  ★ New best val acc: {best_val_acc:.2f}%  "
                  f"→ saved {config.BEST_WEIGHTS.name}")
        else:
            no_improve += 1
            print(f"  No improvement for {no_improve} epoch(s)  "
                  f"(best: {best_val_acc:.2f}%)")

        # Early stopping
        if no_improve >= config.EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs.")
            break

    # ── Final evaluation on test set ──────────────────────────
    print(f"\n{'='*60}")
    print(f"Training complete. Best val acc: {best_val_acc:.2f}%")

    if test_loader:
        print("\nRunning evaluation on test set …")
        model.load_state_dict(
            torch.load(config.BEST_WEIGHTS,
                       map_location=device)["model_state"]
        )
        test_loss, test_acc = evaluate_loader(
            model, test_loader, criterion, device
        )
        print(f"Test Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.2f}%")

    # Save training history
    hist_path = config.RESULTS_DIR / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory saved → {hist_path}")

    # Plot
    _plot_history(history)


# ─────────────────────────────────────────────────────────────
# Plot training curves
# ─────────────────────────────────────────────────────────────
def _plot_history(history: dict):
    try:
        import matplotlib.pyplot as plt
        epochs = range(1, len(history["train_loss"]) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Waste-CNN Training History", fontsize=14)

        axes[0].plot(epochs, history["train_loss"], label="Train Loss")
        axes[0].plot(epochs, history["val_loss"],   label="Val Loss")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, history["train_acc"], label="Train Acc")
        axes[1].plot(epochs, history["val_acc"],   label="Val Acc")
        axes[1].set_title("Accuracy (%)"); axes[1].set_xlabel("Epoch")
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        out = config.RESULTS_DIR / "training_curves.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Training curves saved → {out}")
    except ImportError:
        print("matplotlib not found; skipping plot.")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Required on Windows to prevent recursive subprocess spawning
    import multiprocessing
    multiprocessing.freeze_support()

    ap = argparse.ArgumentParser(description="Train Waste CNN")
    ap.add_argument("--epochs",   type=int,   default=config.NUM_EPOCHS)
    ap.add_argument("--batch",    type=int,   default=config.BATCH_SIZE)
    ap.add_argument("--lr",       type=float, default=config.LEARNING_RATE)
    ap.add_argument("--backbone", type=str,   default=config.BACKBONE,
                    choices=["custom", "resnet50", "efficientnet_b0"])
    ap.add_argument("--resume",   action="store_true",
                    help="Resume from last checkpoint")
    args = ap.parse_args()

    train(args)