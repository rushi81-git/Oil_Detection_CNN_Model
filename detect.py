# ============================================================
#  detect.py  –  Real-time Waste Detection  (v2)
#
#  Changes from v1:
#   • Grad-CAM bounding box  – draws a square around the region
#     the model actually activated on
#   • "No waste detected" fallback when confidence < threshold
#   • Default confidence raised to 0.75 to reduce false positives
#   • Cleaner HUD: banner + detection box + top-3 sidebar + FPS
#
#  Usage:
#    python detect.py                        # webcam
#    python detect.py --source 0
#    python detect.py --source video.mp4
#    python detect.py --source image.jpg
#    python detect.py --conf 0.80            # stricter threshold
#    python detect.py --save
# ============================================================

import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

import config
from dataset import preprocess_frame
from model   import build_model


# ─────────────────────────────────────────────────────────────
# Fixed colour palette per class
# ─────────────────────────────────────────────────────────────
CLASS_COLORS = {
    "oil_spill"      : (0,   140, 255),   # orange
    "plastic_bottle" : (60,  80,  220),   # red-blue
    "plastic_bag"    : (30,  200, 230),   # yellow
    "ocean_trash"    : (50,  180, 80),    # green
    "no_spill"       : (100, 220, 100),   # light green
    "unknown"        : (160, 160, 160),   # grey
}
UNCERTAIN_COLOR = (70, 70, 70)


def get_color(cls_name, palette, class_names):
    if cls_name in CLASS_COLORS:
        return CLASS_COLORS[cls_name]
    try:
        return palette[class_names.index(cls_name)]
    except (ValueError, IndexError):
        return UNCERTAIN_COLOR


def make_palette(n):
    rng = np.random.RandomState(42)
    return [tuple(int(c) for c in rng.randint(80, 220, 3)) for _ in range(n)]


# ─────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────
def load_model(weights_path: Path, device: torch.device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names")
    if class_names is None:
        meta = weights_path.parent / "class_names.json"
        if meta.exists():
            class_names = json.load(open(meta))
        else:
            raise FileNotFoundError("class_names.json not found next to weights.")
    backbone = ckpt.get("backbone", config.BACKBONE)
    model    = build_model(len(class_names), backbone=backbone).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, class_names


# ─────────────────────────────────────────────────────────────
# Grad-CAM engine  →  produces bounding box
# ─────────────────────────────────────────────────────────────
def _get_target_layer(model):
    if hasattr(model, "model") and hasattr(model.model, "layer4"):
        return model.model.layer4[-1]
    if hasattr(model, "model") and hasattr(model.model, "features"):
        return model.model.features[-1]
    if hasattr(model, "features"):
        for layer in reversed(list(model.features.children())):
            if isinstance(layer, nn.Sequential):
                return layer
    return None


class GradCAMBox:
    """
    Wraps a model to run inference + Grad-CAM in one call,
    returning (cls_id, confidence, probs, box_xyxy or None).
    """
    def __init__(self, model, device):
        self.model  = model
        self.device = device
        self._acts  = []
        self._grads = []
        self._layer = _get_target_layer(model)
        self._hooks = []
        if self._layer is not None:
            self._hooks.append(
                self._layer.register_forward_hook(
                    lambda _, __, out: self._acts.append(out)))
            self._hooks.append(
                self._layer.register_full_backward_hook(
                    lambda _, __, gout: self._grads.append(gout[0])))

    def __call__(self, tensor, frame_hw):
        self._acts.clear()
        self._grads.clear()
        tensor = tensor.requires_grad_(True)

        logits = self.model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze(0)
        conf, cls_id = probs.max(0)

        box = None
        if self._layer is not None and len(self._acts) > 0:
            self.model.zero_grad()
            logits[0, cls_id].backward(retain_graph=False)
            if self._grads:
                acts    = self._acts[-1][0].detach()
                grads   = self._grads[-1][0].detach()
                weights = grads.mean(dim=(1, 2), keepdim=True)
                cam     = (weights * acts).sum(0).relu().cpu().numpy()
                if cam.max() > 1e-6:
                    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                    box = _cam_to_square_box(cam, frame_hw)

        return cls_id.item(), conf.item(), probs.detach(), box

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


def _cam_to_square_box(cam: np.ndarray, frame_hw: tuple,
                       threshold: float = 0.45):
    """
    Threshold Grad-CAM heatmap → bounding rect → square → frame coords.
    Returns (x1, y1, x2, y2) or None.
    """
    fh, fw = frame_hw
    mask = (cam >= threshold).astype(np.uint8)
    k    = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)

    coords = cv2.findNonZero(mask)
    if coords is None:
        return None

    x, y, bw, bh = cv2.boundingRect(coords)
    cam_h, cam_w  = cam.shape
    sx, sy        = fw / cam_w, fh / cam_h

    # Pad 15 %
    px = int(bw * sx * 0.15)
    py = int(bh * sy * 0.15)
    x1 = max(0,  int(x  * sx) - px)
    y1 = max(0,  int(y  * sy) - py)
    x2 = min(fw, int((x + bw) * sx) + px)
    y2 = min(fh, int((y + bh) * sy) + py)

    # Force square (take the larger side, keep centre)
    side = max(x2 - x1, y2 - y1)
    cx   = (x1 + x2) // 2
    cy   = (y1 + y2) // 2
    half = side // 2
    x1   = max(0,  cx - half)
    y1   = max(0,  cy - half)
    x2   = min(fw, cx + half)
    y2   = min(fh, cy + half)

    # Discard tiny/huge boxes
    box_frac = ((x2 - x1) * (y2 - y1)) / (fw * fh)
    if (x2 - x1) < fw * 0.05 or box_frac > 0.92:
        return None

    return (x1, y1, x2, y2)


# ─────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────
def draw_detection_box(frame, box, label, confidence, color):
    """Square detection box with L-shaped corner accents and label tag."""
    if box is None:
        return
    x1, y1, x2, y2 = box
    thick = 3

    # Main rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

    # L-shaped corner highlights
    arm = min(28, (x2 - x1) // 5, (y2 - y1) // 5)
    for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                            (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, thick + 2)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, thick + 2)

    # Label pill above the box
    text = f"{label}  {confidence * 100:.1f}%"
    sc, th = 0.65, 2
    (tw, txh), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, th)
    lx = max(0, x1)
    ly = max(0, y1 - txh - bl - 8)
    cv2.rectangle(frame, (lx, ly), (lx + tw + 10, ly + txh + bl + 8),
                  color, -1)
    cv2.putText(frame, text, (lx + 5, ly + txh + 3),
                cv2.FONT_HERSHEY_DUPLEX, sc, (255, 255, 255), th, cv2.LINE_AA)


def draw_banner(frame, label, confidence, color, detected):
    """Slim top status bar."""
    h, w = frame.shape[:2]
    banner_h = 52
    overlay  = frame.copy()
    bg = color if detected else (45, 45, 45)
    cv2.rectangle(overlay, (0, 0), (w, banner_h), bg, -1)
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)
    icon = "DETECTED" if detected else "SCANNING..."
    text = f"  {icon}  |  {label}  {confidence * 100:.1f}%"
    cv2.putText(frame, text, (8, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def draw_topk_sidebar(frame, probs, class_names, palette, k=3):
    """Bottom-right probability bars."""
    h, w      = frame.shape[:2]
    bar_w     = w // 4
    k         = min(k, len(class_names))
    topk      = torch.topk(probs, k=k)

    for rank, (idx, prob) in enumerate(
            zip(topk.indices.tolist(), topk.values.tolist())):
        y_bot  = h - 14 - rank * 34
        color  = get_color(class_names[idx], palette, class_names)
        filled = int(bar_w * prob)

        cv2.rectangle(frame,
                      (w - bar_w - 14, y_bot - 22),
                      (w - 8,          y_bot + 2),
                      (25, 25, 25), -1)
        cv2.rectangle(frame,
                      (w - bar_w - 14, y_bot - 22),
                      (w - bar_w - 14 + filled, y_bot + 2),
                      color, -1)
        cv2.putText(frame,
                    f"{class_names[idx][:16]}  {prob * 100:.0f}%",
                    (w - bar_w - 10, y_bot - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 120), 2, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────
# Webcam / video loop
# ─────────────────────────────────────────────────────────────
def run_webcam(model, class_names, palette, device, args):
    source = args.source
    try:
        source = int(source)
    except ValueError:
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.WEBCAM_DISPLAY_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_DISPLAY_SIZE[1])

    writer = None
    if args.save:
        out_path = str(config.RESULTS_DIR / "output.avi")
        fourcc   = cv2.VideoWriter_fourcc(*"XVID")
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, fourcc, 30, (W, H))
        print(f"Saving → {out_path}")

    gradcam = GradCAMBox(model, device)
    print(f"\n[detect] source={source}  conf_threshold={args.conf}")
    print(f"[detect] classes={class_names}")
    print("[detect] Press Q or ESC to quit\n")

    fps_count, fps_val = 0, 0.0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fh, fw    = frame.shape[:2]
        tensor    = preprocess_frame(frame).to(device)
        cls_id, conf, probs, box = gradcam(tensor, (fh, fw))

        detected = conf >= args.conf
        cls_name = class_names[cls_id]
        color    = get_color(cls_name, palette, class_names) if detected else UNCERTAIN_COLOR
        label    = cls_name if detected else "No waste detected"

        draw_banner(frame, label, conf, color, detected)
        if detected:
            draw_detection_box(frame, box, cls_name, conf, color)
        draw_topk_sidebar(frame, probs, class_names, palette)

        fps_count += 1
        if (elapsed := time.time() - t0) >= 1.0:
            fps_val   = fps_count / elapsed
            fps_count = 0
            t0        = time.time()
        draw_fps(frame, fps_val)

        cv2.imshow("Waste Detection  –  Q to quit", frame)
        if writer:
            writer.write(frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    gradcam.remove_hooks()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("Stopped.")


# ─────────────────────────────────────────────────────────────
# Single image
# ─────────────────────────────────────────────────────────────
def run_image(model, class_names, palette, device, args):
    frame = cv2.imread(args.source)
    if frame is None:
        raise FileNotFoundError(f"Image not found: {args.source}")

    gradcam         = GradCAMBox(model, device)
    tensor          = preprocess_frame(frame).to(device)
    fh, fw          = frame.shape[:2]
    cls_id, conf, probs, box = gradcam(tensor, (fh, fw))
    detected        = conf >= args.conf
    cls_name        = class_names[cls_id]
    color           = get_color(cls_name, palette, class_names) if detected else UNCERTAIN_COLOR

    print(f"\nPrediction : {cls_name}  ({conf*100:.1f}%)")
    print(f"Detected   : {detected}  (threshold={args.conf})")
    topk = torch.topk(probs, k=min(5, len(class_names)))
    for idx, prob in zip(topk.indices.tolist(), topk.values.tolist()):
        print(f"  {class_names[idx]:20s}  {prob*100:.2f}%")

    draw_banner(frame, cls_name if detected else "No waste detected",
                conf, color, detected)
    if detected:
        draw_detection_box(frame, box, cls_name, conf, color)
    draw_topk_sidebar(frame, probs, class_names, palette)

    if args.save:
        out = str(config.RESULTS_DIR / "output_image.jpg")
        cv2.imwrite(out, frame)
        print(f"Saved → {out}")

    cv2.imshow("Waste Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    gradcam.remove_hooks()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",  default=str(config.WEBCAM_SOURCE))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf",    type=float, default=0.75,
                    help="Confidence threshold 0-1 (default 0.75)")
    ap.add_argument("--save",    action="store_true")
    ap.add_argument("--device",  default=config.DEVICE)
    args = ap.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"Device: {device}")

    weights_path = Path(args.weights) if args.weights else config.BEST_WEIGHTS
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Train first:  python train.py")

    model, class_names = load_model(weights_path, device)
    palette = make_palette(len(class_names))
    print(f"Loaded {len(class_names)} classes: {class_names}")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    if Path(args.source).suffix.lower() in img_exts:
        run_image(model, class_names, palette, device, args)
    else:
        run_webcam(model, class_names, palette, device, args)


if __name__ == "__main__":
    main()
