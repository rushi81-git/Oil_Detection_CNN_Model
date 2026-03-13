# ============================================================
#  evaluate.py  –  Model evaluation & reporting
# ============================================================
#
#  Usage:
#    python evaluate.py                          # uses test/ split
#    python evaluate.py --split val              # evaluate on val/
#    python evaluate.py --weights weights/my.pth
# ============================================================

import argparse, json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

import config
from dataset import build_loaders
from model   import build_model


# ─────────────────────────────────────────────────────────────
# Core eval function (reused by train.py)
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    """
    Returns (avg_loss, accuracy_percent).
    """
    model.eval()
    total_loss = total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        preds          = outputs.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        total_loss    += loss.item() * labels.size(0)

    return total_loss / total_samples, total_correct / total_samples * 100


# ─────────────────────────────────────────────────────────────
# Full report: classification metrics + confusion matrix
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def full_evaluation(model, loader, class_names: list, device,
                    save_dir: Path = config.RESULTS_DIR):
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1)
        preds   = outputs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # ── Classification report ─────────────────────────────────
    try:
        from sklearn.metrics import (classification_report,
                                      confusion_matrix,
                                      ConfusionMatrixDisplay)
        report = classification_report(all_labels, all_preds,
                                       target_names=class_names,
                                       digits=4)
        print("\n" + "="*60)
        print("Classification Report")
        print("="*60)
        print(report)

        rpt_path = save_dir / "classification_report.txt"
        rpt_path.write_text(report)
        print(f"Report saved → {rpt_path}")

        # ── Confusion matrix ──────────────────────────────────
        cm = confusion_matrix(all_labels, all_preds)
        _plot_confusion_matrix(cm, class_names, save_dir)

    except ImportError:
        print("[eval] scikit-learn not found; skipping detailed report.")
        acc = (all_preds == all_labels).mean() * 100
        print(f"Accuracy: {acc:.2f}%")

    # ── Per-class accuracy ────────────────────────────────────
    print("\nPer-class accuracy:")
    for idx, name in enumerate(class_names):
        mask  = all_labels == idx
        if mask.sum() == 0:
            print(f"  {name:30s} — no samples")
            continue
        acc_c = (all_preds[mask] == idx).mean() * 100
        print(f"  {name:30s} {acc_c:6.2f}%  ({mask.sum()} samples)")

    return all_preds, all_labels, all_probs


def _plot_confusion_matrix(cm, class_names, save_dir):
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
        from sklearn.metrics import ConfusionMatrixDisplay

        fig_w = max(8, len(class_names) * 1.2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_w * 0.9))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False,
                  xticks_rotation=45)
        ax.set_title("Confusion Matrix", fontsize=13)
        plt.tight_layout()
        out = save_dir / "confusion_matrix.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Confusion matrix saved → {out}")
    except Exception as e:
        print(f"Could not plot confusion matrix: {e}")


# ─────────────────────────────────────────────────────────────
# Grad-CAM visualisation (optional, requires opencv + matplotlib)
# ─────────────────────────────────────────────────────────────
def grad_cam_demo(model, loader, class_names, device, n=8,
                  save_dir=config.RESULTS_DIR):
    """
    Saves n sample images with Grad-CAM heatmaps overlaid.
    Works with ResNet-50 (targets layer4) or CustomCNN (features[-1]).
    """
    try:
        import cv2, matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[eval] opencv/matplotlib not installed; skipping Grad-CAM.")
        return

    model.eval()
    images_all, labels_all = next(iter(loader))
    images_all = images_all[:n].to(device)
    labels_all = labels_all[:n]

    # pick target layer
    target_layer = _get_target_layer(model)
    if target_layer is None:
        print("[eval] Grad-CAM: target layer not found; skipping.")
        return

    grads  = []
    acts   = []

    def fwd_hook(_, __, output): acts.append(output.detach())
    def bwd_hook(_, __, grad_out): grads.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_backward_hook(bwd_hook)

    fig, axes = plt.subplots(2, n, figsize=(n * 2.5, 5))

    mean = torch.tensor(config.MEAN).view(3, 1, 1)
    std  = torch.tensor(config.STD ).view(3, 1, 1)

    for i in range(n):
        img_t  = images_all[i:i+1]
        output = model(img_t)
        cls_id = output.argmax(dim=1).item()

        model.zero_grad()
        output[0, cls_id].backward(retain_graph=(i < n-1))

        # weight activations by global-average-pooled gradients
        weights = grads[-1][0].mean(dim=(1, 2), keepdim=True)
        cam     = (weights * acts[-1][0]).sum(0).relu()
        cam     = cam.cpu().numpy()
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # denorm image for display
        img_np  = (img_t.squeeze().cpu() * std + mean).clamp(0, 1)
        img_np  = img_np.permute(1, 2, 0).numpy()

        cam_resized = cv2.resize(cam, (config.IMG_SIZE, config.IMG_SIZE))
        heatmap = cv2.applyColorMap(
            (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = heatmap[..., ::-1] / 255.0   # BGR→RGB, 0-1

        overlay = 0.6 * img_np + 0.4 * heatmap
        overlay = np.clip(overlay, 0, 1)

        axes[0, i].imshow(img_np)
        axes[0, i].set_title(class_names[labels_all[i].item()], fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"pred:{class_names[cls_id]}", fontsize=8)
        axes[1, i].axis("off")

        grads.clear(); acts.clear()

    fh.remove(); bh.remove()

    out = save_dir / "gradcam.png"
    plt.suptitle("Grad-CAM: original (top) vs heatmap (bottom)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM saved → {out}")


def _get_target_layer(model):
    # ResNetWaste
    if hasattr(model, "model") and hasattr(model.model, "layer4"):
        return model.model.layer4[-1]
    # EfficientNetWaste
    if hasattr(model, "model") and hasattr(model.model, "features"):
        return model.model.features[-1]
    # CustomCNN
    if hasattr(model, "features"):
        for layer in reversed(list(model.features.children())):
            if isinstance(layer, nn.Sequential):
                return layer
    return None


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load class names
    meta_path = config.WEIGHTS_DIR / "class_names.json"
    if meta_path.exists():
        class_names = json.load(open(meta_path))
    else:
        # infer from folder
        split_dir = config.VAL_DIR if args.split == "val" else (
            config.TEST_DIR if (config.TEST_DIR.exists()) else config.VAL_DIR
        )
        class_names = sorted([d.name for d in split_dir.iterdir()
                               if d.is_dir()])

    num_classes = len(class_names)

    # Load checkpoint
    weights_path = Path(args.weights) if args.weights else config.BEST_WEIGHTS
    ckpt = torch.load(weights_path, map_location=device)
    backbone = ckpt.get("backbone", config.BACKBONE)
    model = build_model(num_classes, backbone=backbone).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded weights: {weights_path}")

    # Build loader
    split_dir = config.VAL_DIR if args.split == "val" else config.TEST_DIR
    if not split_dir.exists():
        print(f"[warn] {split_dir} not found; falling back to val/")
        split_dir = config.VAL_DIR

    _, val_loader, test_loader, _ = build_loaders()
    loader = val_loader if args.split == "val" else (test_loader or val_loader)

    full_evaluation(model, loader, class_names, device)

    if args.gradcam:
        grad_cam_demo(model, loader, class_names, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate Waste CNN")
    ap.add_argument("--split",   default="test", choices=["val", "test"])
    ap.add_argument("--weights", default=None,
                    help="Path to .pth file (default: best checkpoint)")
    ap.add_argument("--gradcam", action="store_true",
                    help="Generate Grad-CAM visualisations")
    args = ap.parse_args()
    main(args)
