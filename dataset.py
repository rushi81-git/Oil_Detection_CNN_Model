# ============================================================
#  dataset.py  –  Feature-Aware Dataset & Augmentation
# ============================================================
#
#  Augmentation strategy: preserve + stress-test each visual
#  property the model studies.
#
#  ┌────────────┬────────────────────────────────────────────┐
#  │ Property   │ Augmentations applied                      │
#  ├────────────┼────────────────────────────────────────────┤
#  │ COLOUR     │ ColorJitter, channel shuffle, HSV shift,   │
#  │            │ grayscale, random channel drop             │
#  ├────────────┼────────────────────────────────────────────┤
#  │ TEXTURE    │ GaussianBlur, sharpening, JPEG noise,      │
#  │            │ random brightness patches, GridDistortion  │
#  ├────────────┼────────────────────────────────────────────┤
#  │ SHAPE      │ HFlip, VFlip, Rotation, Perspective,       │
#  │            │ Affine, Elastic (water ripples)            │
#  ├────────────┼────────────────────────────────────────────┤
#  │ APPEARANCE │ RandomErasing, Mixup (in train.py),        │
#  │            │ CutOut, scale jitter                       │
#  └────────────┴────────────────────────────────────────────┘
# ============================================================

import os, shutil, random, io
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image, ImageFilter, ImageEnhance

import config

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

random.seed(config.SEED)
torch.manual_seed(config.SEED)


# ═══════════════════════════════════════════════════════════════
# SAFE DATASET
# ═══════════════════════════════════════════════════════════════
def _is_valid_image(path: str) -> bool:
    p = Path(path)
    return (p.suffix.lower() in VALID_EXTENSIONS
            and p.exists() and p.stat().st_size > 0)


class SafeImageFolder(ImageFolder):
    """ImageFolder that skips non-image files and corrupt images."""
    def __init__(self, root, transform=None, **kwargs):
        super().__init__(root, transform=transform,
                         is_valid_file=_is_valid_image, **kwargs)
        print(f"  [{Path(root).name}]  {len(self)} images  "
              f"| classes: {self.classes}")

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        path, target = self.samples[index]
        try:
            sample = self.loader(path)
        except Exception as e:
            return self.__getitem__((index + 1) % len(self))
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target


# ═══════════════════════════════════════════════════════════════
# CUSTOM AUGMENTATION PRIMITIVES
# ═══════════════════════════════════════════════════════════════

class RandomSharpen:
    """Randomly apply unsharp-mask (enhances texture detail)."""
    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            factor = random.uniform(1.5, 3.0)
            enhancer = ImageEnhance.Sharpness(img)
            return enhancer.enhance(factor)
        return img


class RandomGaussianNoise:
    """Add Gaussian noise (simulates sensor noise / murky water)."""
    def __init__(self, p: float = 0.3, std_range=(5, 25)):
        self.p         = p
        self.std_range = std_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr = np.array(img, dtype=np.float32)
            std = random.uniform(*self.std_range)
            noise = np.random.normal(0, std, arr.shape).astype(np.float32)
            arr   = np.clip(arr + noise, 0, 255).astype(np.uint8)
            return Image.fromarray(arr)
        return img


class RandomJPEGCompression:
    """Simulate JPEG artefacts (common in real-world footage)."""
    def __init__(self, p: float = 0.2, quality_range=(40, 85)):
        self.p             = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            q   = random.randint(*self.quality_range)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).copy()
        return img


class RandomChannelShuffle:
    """Randomly permute RGB channels (teaches colour-invariant features)."""
    def __init__(self, p: float = 0.15):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr  = np.array(img)
            perm = np.random.permutation(3)
            return Image.fromarray(arr[:, :, perm])
        return img


class RandomChannelDrop:
    """Zero out one RGB channel (teaches model to not rely on single colour)."""
    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr  = np.array(img, dtype=np.uint8).copy()
            ch   = random.randint(0, 2)
            arr[:, :, ch] = 0
            return Image.fromarray(arr)
        return img


class RandomSunGlare:
    """
    Simulate specular highlight / sun glare on water surface.
    Creates a bright elliptical patch (common real-world artefact).
    """
    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr = np.array(img, dtype=np.float32)
            h, w = arr.shape[:2]
            cx   = random.randint(w // 4, 3 * w // 4)
            cy   = random.randint(h // 6, h // 2)
            rx   = random.randint(w // 10, w // 4)
            ry   = random.randint(h // 10, h // 4)
            Y, X = np.ogrid[:h, :w]
            mask = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
            intensity = random.uniform(60, 150)
            arr[mask] = np.clip(arr[mask] + intensity, 0, 255)
            return Image.fromarray(arr.astype(np.uint8))
        return img


class RandomWaterRipple:
    """
    Simulate water surface wave distortion using sinusoidal warp.
    Teaches the model that water objects may appear distorted.
    """
    def __init__(self, p: float = 0.2, amplitude_range=(3, 10)):
        self.p               = p
        self.amplitude_range = amplitude_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr = np.array(img, dtype=np.float32)
            h, w = arr.shape[:2]
            A    = random.uniform(*self.amplitude_range)
            freq = random.uniform(0.03, 0.12)
            phase = random.uniform(0, 2 * np.pi)

            xs   = np.arange(w)
            ys   = np.arange(h)
            X, Y = np.meshgrid(xs, ys)

            map_x = (X + A * np.sin(2 * np.pi * freq * Y + phase)).astype(np.float32)
            map_y = (Y + A * np.cos(2 * np.pi * freq * X + phase)).astype(np.float32)

            import cv2
            warped = cv2.remap(arr.astype(np.uint8), map_x, map_y,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            return Image.fromarray(warped)
        return img


class RandomCutOut:
    """
    CutOut: erase random rectangular patches.
    Forces model to look at the WHOLE image, not just one spot.
    """
    def __init__(self, p: float = 0.3, max_holes: int = 3,
                 hole_size_range=(0.05, 0.20)):
        self.p               = p
        self.max_holes       = max_holes
        self.hole_size_range = hole_size_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            arr = np.array(img, dtype=np.uint8).copy()
            h, w = arr.shape[:2]
            n_holes = random.randint(1, self.max_holes)
            for _ in range(n_holes):
                frac_h = random.uniform(*self.hole_size_range)
                frac_w = random.uniform(*self.hole_size_range)
                bh = int(h * frac_h)
                bw = int(w * frac_w)
                y1 = random.randint(0, h - bh)
                x1 = random.randint(0, w - bw)
                fill = random.choice([0, 128, 255,
                                      random.randint(0, 255)])
                arr[y1:y1+bh, x1:x1+bw] = fill
            return Image.fromarray(arr)
        return img


# ═══════════════════════════════════════════════════════════════
# TRANSFORM PIPELINES
# ═══════════════════════════════════════════════════════════════

def get_transforms(mode: str = "train"):
    """
    Returns a transform pipeline tailored for each split.

    Training pipeline targets all 4 visual properties:
      colour, texture, shape, appearance
    """
    resize = transforms.Resize((config.IMG_SIZE, config.IMG_SIZE))

    if mode == "train":
        return transforms.Compose([
            resize,

            # ── SHAPE augmentations ───────────────────────────
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.85, 1.15),
                shear=10,
            ),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.3),

            # ── COLOUR augmentations ──────────────────────────
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.15,
            ),
            transforms.RandomGrayscale(p=0.05),
            RandomChannelShuffle(p=0.1),
            RandomChannelDrop(p=0.08),

            # ── TEXTURE augmentations ─────────────────────────
            RandomSharpen(p=0.3),
            RandomGaussianNoise(p=0.3, std_range=(5, 20)),
            RandomJPEGCompression(p=0.2),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.5)),

            # ── WATER / REAL-WORLD CONDITIONS ─────────────────
            RandomSunGlare(p=0.2),
            RandomWaterRipple(p=0.25),

            # ── APPEARANCE / OCCLUSION ─────────────────────────
            RandomCutOut(p=0.3, max_holes=3, hole_size_range=(0.05, 0.18)),

            # ── To tensor + normalise ─────────────────────────
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),

            # ── RandomErasing (tensor-level cutout) ───────────
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15),
                                     ratio=(0.3, 3.3), value="random"),
        ])

    else:   # val / test / inference
        return transforms.Compose([
            resize,
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])


# ═══════════════════════════════════════════════════════════════
# MIXUP  (blends two images + labels → teaches interpolation)
# ═══════════════════════════════════════════════════════════════
def mixup_batch(images: torch.Tensor, labels: torch.Tensor,
                alpha: float = 0.3):
    """
    Mixup data augmentation.
    Returns mixed images and (label_a, label_b, lambda) for loss.
    """
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    B     = images.size(0)
    idx   = torch.randperm(B, device=images.device)
    mixed = lam * images + (1 - lam) * images[idx]
    return mixed, labels, labels[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ═══════════════════════════════════════════════════════════════
# DATALOADER BUILDER
# ═══════════════════════════════════════════════════════════════
def build_loaders(train_dir=config.TRAIN_DIR,
                  val_dir=config.VAL_DIR,
                  test_dir=None,
                  batch_size=config.BATCH_SIZE):

    train_ds = SafeImageFolder(str(train_dir),
                               transform=get_transforms("train"))
    val_ds   = SafeImageFolder(str(val_dir),
                               transform=get_transforms("val"))

    class_names = train_ds.classes
    print(f"\n  Total training samples : {len(train_ds)}")
    print(f"  Total val     samples : {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = None
    if test_dir and Path(test_dir).exists():
        test_ds = SafeImageFolder(str(test_dir),
                                  transform=get_transforms("test"))
        test_loader = DataLoader(test_ds, batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=config.NUM_WORKERS)
        print(f"  Total test    samples : {len(test_ds)}")

    return train_loader, val_loader, test_loader, class_names


# ═══════════════════════════════════════════════════════════════
# INFERENCE PREPROCESSOR
# ═══════════════════════════════════════════════════════════════
def preprocess_frame(frame_bgr):
    """OpenCV BGR frame → normalised tensor (1, 3, H, W)."""
    from PIL import Image
    rgb    = frame_bgr[:, :, ::-1]
    img    = Image.fromarray(rgb.astype(np.uint8))
    tensor = get_transforms("val")(img).unsqueeze(0)
    return tensor
