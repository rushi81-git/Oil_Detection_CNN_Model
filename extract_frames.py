# ============================================================
#  extract_frames.py  –  Extract video frames + rebuild dataset
# ============================================================
#
#  Run this from waste_cnn/ folder:
#    python extract_frames.py
#
#  What it does:
#    1. Finds the .mp4 in dataset/raw/
#    2. Extracts evenly-spaced frames into dataset/raw/no_spill/
#    3. Renames dataset/raw/waste/ → dataset/raw/oil_spill/
#    4. Clears old train/val/test splits
#    5. Re-runs the dataset split automatically
#    6. Validates everything is ready for training
# ============================================================

import shutil, random, sys
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "dataset"
RAW_DIR   = DATA_DIR / "raw"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
SPLIT_RATIOS     = (0.70, 0.15, 0.15)
SEED             = 42

# How many frames to extract from the video.
# ~3000-5000 is ideal to balance against your 19k oil spill images.
TARGET_FRAMES = 4000


# ─────────────────────────────────────────────────────────────
# 1. Extract frames from MP4
# ─────────────────────────────────────────────────────────────
def extract_frames(video_path: Path, out_dir: Path,
                   target: int = TARGET_FRAMES) -> int:
    try:
        import cv2
    except ImportError:
        print("  ✗ opencv-python not installed.")
        print("    Run:  pip install opencv-python")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ✗ Cannot open video: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    duration_s   = total_frames / fps if fps > 0 else 0

    print(f"  Video    : {video_path.name}")
    print(f"  Duration : {duration_s:.1f}s  |  "
          f"Total frames: {total_frames}  |  FPS: {fps:.1f}")
    print(f"  Target   : {target} frames")

    # Clamp target to available frames
    target = min(target, total_frames)

    # Calculate evenly-spaced frame indices to grab
    step   = max(1, total_frames // target)
    saved  = 0

    print(f"  Extracting every {step}th frame …")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0 and saved < target:
            out_path = out_dir / f"frame_{frame_idx:07d}.jpg"
            cv2.imwrite(str(out_path), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1

            if saved % 500 == 0:
                print(f"    Extracted {saved}/{target} frames …")

        frame_idx += 1

    cap.release()
    print(f"  ✓ Extracted {saved} frames → {out_dir.relative_to(BASE_DIR)}")
    return saved


# ─────────────────────────────────────────────────────────────
# 2. Rename waste/ → oil_spill/
# ─────────────────────────────────────────────────────────────
def rename_waste_to_oil_spill():
    waste_dir     = RAW_DIR / "waste"
    oil_spill_dir = RAW_DIR / "oil_spill"

    if oil_spill_dir.exists():
        imgs = [f for f in oil_spill_dir.iterdir()
                if f.suffix.lower() in VALID_EXTENSIONS]
        print(f"  raw/oil_spill/ already exists ({len(imgs)} images) — skipping rename.")
        return

    if waste_dir.exists():
        waste_dir.rename(oil_spill_dir)
        imgs = [f for f in oil_spill_dir.iterdir()
                if f.suffix.lower() in VALID_EXTENSIONS]
        print(f"  Renamed raw/waste/ → raw/oil_spill/  ({len(imgs)} images)")
    else:
        # Images are still flat in raw/ — move them into oil_spill/
        flat_imgs = [f for f in RAW_DIR.iterdir()
                     if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
        if flat_imgs:
            oil_spill_dir.mkdir(exist_ok=True)
            for f in flat_imgs:
                shutil.move(str(f), oil_spill_dir / f.name)
            print(f"  Moved {len(flat_imgs)} flat images → raw/oil_spill/")


# ─────────────────────────────────────────────────────────────
# 3. Clear old train/val/test splits
# ─────────────────────────────────────────────────────────────
def clear_splits():
    cleared = False
    for split in ("train", "val", "test"):
        split_dir = DATA_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
            split_dir.mkdir()
            cleared = True
    if cleared:
        print("  Cleared old train/ val/ test/ splits.")


# ─────────────────────────────────────────────────────────────
# 4. Re-split dataset
# ─────────────────────────────────────────────────────────────
def is_image(p: Path) -> bool:
    return p.suffix.lower() in VALID_EXTENSIONS and p.stat().st_size > 0


def split_dataset():
    rng = random.Random(SEED)
    tr_r, va_r, _ = SPLIT_RATIOS
    summary = {"train": 0, "val": 0, "test": 0}

    class_dirs = [d for d in RAW_DIR.iterdir() if d.is_dir()]
    if not class_dirs:
        print("  ✗ No class subfolders found in raw/")
        sys.exit(1)

    print(f"\n  Classes found: {[d.name for d in class_dirs]}")

    for cls_dir in sorted(class_dirs):
        images = [f for f in sorted(cls_dir.iterdir()) if is_image(f)]
        rng.shuffle(images)

        n    = len(images)
        n_tr = int(n * tr_r)
        n_va = int(n * va_r)

        splits = {
            "train": images[:n_tr],
            "val":   images[n_tr: n_tr + n_va],
            "test":  images[n_tr + n_va:],
        }
        for split_name, files in splits.items():
            dst = DATA_DIR / split_name / cls_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst / f.name)
            summary[split_name] += len(files)

        print(f"  {cls_dir.name:20s}  "
              f"train={len(splits['train'])}  "
              f"val={len(splits['val'])}  "
              f"test={len(splits['test'])}")

    print(f"\n  Total → train={summary['train']}  "
          f"val={summary['val']}  test={summary['test']}")


# ─────────────────────────────────────────────────────────────
# 5. Validate
# ─────────────────────────────────────────────────────────────
def validate():
    print("\n[Validation]")
    ok = True
    for split_name in ("train", "val", "test"):
        split_dir = DATA_DIR / split_name
        classes   = {d.name: len([f for f in d.iterdir() if is_image(f)])
                     for d in split_dir.iterdir() if d.is_dir()}
        total     = sum(classes.values())

        if not classes or total == 0:
            print(f"  ✗ {split_name}/ is empty — something went wrong")
            ok = False
        else:
            cls_summary = "  |  ".join(
                f"{cls}: {cnt}" for cls, cnt in sorted(classes.items())
            )
            print(f"  ✓ {split_name:6s}  {total:>6} images   [{cls_summary}]")
    return ok


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Frame Extractor + Dataset Rebuilder")
    print("=" * 60)

    # ── Find the MP4 ──────────────────────────────────────────
    mp4_files = list(RAW_DIR.glob("*.mp4")) + list(RAW_DIR.glob("*.MP4"))
    if not mp4_files:
        print("\n✗ No .mp4 file found in dataset/raw/")
        print("  Place your video file there and re-run.")
        sys.exit(1)

    video_path = mp4_files[0]
    if len(mp4_files) > 1:
        print(f"  Multiple MP4s found, using: {video_path.name}")

    # ── Step 1: Extract frames → no_spill/ ───────────────────
    no_spill_dir = RAW_DIR / "no_spill"
    existing_frames = list(no_spill_dir.glob("*.jpg")) if no_spill_dir.exists() else []

    if len(existing_frames) >= TARGET_FRAMES * 0.9:
        print(f"\n[Step 1] raw/no_spill/ already has "
              f"{len(existing_frames)} frames — skipping extraction.")
    else:
        print(f"\n[Step 1] Extracting frames from video …")
        extract_frames(video_path, no_spill_dir, TARGET_FRAMES)

    # ── Step 2: Rename waste → oil_spill ─────────────────────
    print("\n[Step 2] Setting up oil_spill class …")
    rename_waste_to_oil_spill()

    # Verify oil_spill exists and has images
    oil_dir = RAW_DIR / "oil_spill"
    if not oil_dir.exists() or not any(is_image(f) for f in oil_dir.iterdir()):
        print("  ✗ raw/oil_spill/ is missing or empty.")
        sys.exit(1)

    oil_count    = len([f for f in oil_dir.iterdir() if is_image(f)])
    spill_count  = len([f for f in no_spill_dir.iterdir() if is_image(f)])
    print(f"\n  Class balance:")
    print(f"    oil_spill : {oil_count:>6} images")
    print(f"    no_spill  : {spill_count:>6} images")

    ratio = max(oil_count, spill_count) / max(min(oil_count, spill_count), 1)
    if ratio > 5:
        print(f"\n  ⚠  Imbalance ratio is {ratio:.1f}x — consider:")
        print(f"     - Extracting more frames (increase TARGET_FRAMES in this script)")
        print(f"     - Or use weighted loss (already configured in train.py)")

    # ── Step 3: Clear and re-split ────────────────────────────
    print("\n[Step 3] Rebuilding train / val / test splits …")
    clear_splits()
    split_dataset()

    # ── Step 4: Validate ──────────────────────────────────────
    all_ok = validate()

    if all_ok:
        print("\n" + "=" * 60)
        print("  ✓ Dataset is ready with 2 classes:")
        print("      oil_spill  — water surface WITH oil/waste")
        print("      no_spill   — water surface WITHOUT oil/waste")
        print()
        print("  Next step:  python train.py")
        print("=" * 60)
    else:
        print("\n✗ Validation failed. Check output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
