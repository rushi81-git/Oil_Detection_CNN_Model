# ============================================================
#  fix_dataset.py  –  Diagnose & fix dataset structure issues
# ============================================================
#
#  Run this ONCE before training:
#    python fix_dataset.py
#
#  What it does:
#    1. Scans dataset/ and prints a full diagnosis
#    2. Removes all .gitkeep files
#    3. Detects whether raw/ has class subfolders or is flat
#    4. If flat → wraps images into a "waste" class folder
#    5. Splits raw/<class>/ → train/<class>/  val/<class>/  test/<class>/
#    6. Validates train/ val/ test/ are ready for ImageFolder
# ============================================================

import shutil, random, sys
from pathlib import Path

# ── Config (mirrors config.py values) ────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "dataset"
RAW_DIR     = DATA_DIR / "raw"
TRAIN_DIR   = DATA_DIR / "train"
VAL_DIR     = DATA_DIR / "val"
TEST_DIR    = DATA_DIR / "test"

SPLIT_RATIOS = (0.70, 0.15, 0.15)
SEED         = 42

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def is_image(path: Path) -> bool:
    return path.suffix.lower() in VALID_EXTENSIONS and path.stat().st_size > 0


def remove_gitkeep(root: Path):
    removed = 0
    for gk in root.rglob(".gitkeep"):
        gk.unlink()
        print(f"  Removed: {gk.relative_to(BASE_DIR)}")
        removed += 1
    if removed == 0:
        print("  No .gitkeep files found.")
    else:
        print(f"  Total removed: {removed}")


def scan_dir(directory: Path):
    """Return dict: {subdir_name: [image_paths]}. Empty subdir → {}."""
    result = {}
    if not directory.exists():
        return result
    for item in sorted(directory.iterdir()):
        if item.is_dir():
            imgs = [f for f in sorted(item.iterdir()) if is_image(f)]
            result[item.name] = imgs
    return result


def diagnose():
    print("\n" + "="*60)
    print("  DATASET DIAGNOSIS")
    print("="*60)

    # raw/
    print(f"\n[raw/]  {RAW_DIR}")
    if not RAW_DIR.exists():
        print("  ✗ raw/ directory does NOT exist")
    else:
        subdirs = [d for d in RAW_DIR.iterdir() if d.is_dir()]
        flat_imgs = [f for f in RAW_DIR.iterdir() if is_image(f)]
        non_imgs  = [f for f in RAW_DIR.iterdir()
                     if f.is_file() and not is_image(f)]

        print(f"  Class subfolders : {len(subdirs)}")
        print(f"  Flat images      : {len(flat_imgs)}")
        if non_imgs:
            print(f"  Non-image files  : {[f.name for f in non_imgs]}")

        if subdirs:
            for d in subdirs:
                imgs = [f for f in d.iterdir() if is_image(f)]
                print(f"    └─ {d.name}/  ({len(imgs)} images)")

    # train/ val/ test/
    for split_name, split_dir in [("train", TRAIN_DIR),
                                   ("val",   VAL_DIR),
                                   ("test",  TEST_DIR)]:
        classes = scan_dir(split_dir)
        total   = sum(len(v) for v in classes.values())
        print(f"\n[{split_name}/]  {split_dir}")
        if not split_dir.exists():
            print(f"  ✗ Does not exist")
        elif not classes:
            print(f"  ✗ No class subfolders found (ImageFolder will crash!)")
        else:
            print(f"  ✓ {len(classes)} classes  |  {total} images")
            for cls, imgs in classes.items():
                print(f"    └─ {cls}/  ({len(imgs)} images)")

    print()


def split_into_train_val_test(class_images: dict, rng: random.Random):
    """Copy class_images → train/ val/ test/ class subfolders."""
    tr_r, va_r, _ = SPLIT_RATIOS
    summary = {"train": 0, "val": 0, "test": 0}

    for cls_name, images in sorted(class_images.items()):
        rng.shuffle(images)
        n     = len(images)
        n_tr  = int(n * tr_r)
        n_va  = int(n * va_r)
        splits = {
            "train": images[:n_tr],
            "val":   images[n_tr: n_tr + n_va],
            "test":  images[n_tr + n_va:],
        }
        for split_name, files in splits.items():
            dst = DATA_DIR / split_name / cls_name
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst / f.name)
            summary[split_name] += len(files)

        print(f"  {cls_name:35s} "
              f"train={len(splits['train'])}  "
              f"val={len(splits['val'])}  "
              f"test={len(splits['test'])}")

    print(f"\n  Total → train={summary['train']}  "
          f"val={summary['val']}  test={summary['test']}")
    return summary


def fix():
    rng = random.Random(SEED)

    # ── Step 1: Remove .gitkeep everywhere ───────────────────
    print("\n[Step 1] Removing .gitkeep files …")
    remove_gitkeep(DATA_DIR)

    # ── Step 2: Check if train/val/test already populated ────
    train_classes = scan_dir(TRAIN_DIR)
    val_classes   = scan_dir(VAL_DIR)

    train_total = sum(len(v) for v in train_classes.values())
    val_total   = sum(len(v) for v in val_classes.values())

    if train_total > 0 and val_total > 0:
        print(f"\n[Step 2] train/ and val/ are already populated "
              f"({train_total} / {val_total} images). Skipping split.")
        print("  If you want to re-split, delete train/ val/ test/ first.")
        return True

    # ── Step 3: Read from raw/ ────────────────────────────────
    print("\n[Step 2] Inspecting dataset/raw/ …")
    if not RAW_DIR.exists():
        print("  ✗ dataset/raw/ does not exist.")
        print("  → Create it and place your images inside.")
        return False

    # Check for class subfolders
    subdirs = [d for d in RAW_DIR.iterdir() if d.is_dir()]
    class_images = {}

    if subdirs:
        # Already has class subfolders → use them
        print(f"  Found {len(subdirs)} class subfolders in raw/:")
        for d in subdirs:
            imgs = [f for f in sorted(d.iterdir()) if is_image(f)]
            if imgs:
                class_images[d.name] = imgs
                print(f"    {d.name}/  →  {len(imgs)} images")
            else:
                print(f"    {d.name}/  →  0 images (skipped)")
    else:
        # Flat folder – all images are one class
        flat_imgs = [f for f in sorted(RAW_DIR.iterdir()) if is_image(f)]
        if not flat_imgs:
            print("  ✗ No images found in dataset/raw/")
            print("  → Place your images there (jpg/png) and re-run.")
            return False

        print(f"  Flat folder detected: {len(flat_imgs)} images, no class subfolders.")
        print("  → Treating all images as a single class: 'waste'")
        print()
        print("  ⚠  If you have MULTIPLE waste types (plastic, paper, organic…),")
        print("     organise them into subfolders first:")
        print("       dataset/raw/plastic/   (all plastic images)")
        print("       dataset/raw/paper/     (all paper images)")
        print("     Then re-run this script.")
        print()

        # Stage into raw/waste/ so the split loop works uniformly
        stage_dir = RAW_DIR / "waste"
        stage_dir.mkdir(exist_ok=True)
        for f in flat_imgs:
            dst = stage_dir / f.name
            if not dst.exists():
                shutil.copy2(f, dst)

        class_images["waste"] = [f for f in sorted(stage_dir.iterdir())
                                  if is_image(f)]
        print(f"  Staged {len(class_images['waste'])} images → raw/waste/")

    if not class_images:
        print("  ✗ No valid images found anywhere. Aborting.")
        return False

    # ── Step 4: Split into train / val / test ─────────────────
    print("\n[Step 3] Splitting into train / val / test …")
    print(f"  Ratios: train={SPLIT_RATIOS[0]}  "
          f"val={SPLIT_RATIOS[1]}  test={SPLIT_RATIOS[2]}")
    split_into_train_val_test(class_images, rng)

    return True


def validate():
    """Final check that ImageFolder will work."""
    print("\n[Validation] Checking ImageFolder compatibility …")
    ok = True
    for split_name, split_dir in [("train", TRAIN_DIR),
                                   ("val",   VAL_DIR),
                                   ("test",  TEST_DIR)]:
        classes = scan_dir(split_dir)
        total   = sum(len(v) for v in classes.values())

        if not classes:
            print(f"  ✗ {split_name}/ has no class subfolders → will crash")
            ok = False
        elif total == 0:
            print(f"  ✗ {split_name}/ class folders are empty → will crash")
            ok = False
        else:
            names = list(classes.keys())
            print(f"  ✓ {split_name}/  classes={names}  images={total}")

    return ok


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*60)
    print("  Waste-CNN Dataset Fixer")
    print("="*60)

    diagnose()

    print("\n" + "="*60)
    print("  APPLYING FIXES")
    print("="*60)

    success = fix()

    if success:
        all_ok = validate()
        if all_ok:
            print("\n" + "="*60)
            print("  ✓ Dataset is ready.  Run:  python train.py")
            print("="*60)
        else:
            print("\n✗ Some issues remain. Check the output above.")
            sys.exit(1)
    else:
        sys.exit(1)
