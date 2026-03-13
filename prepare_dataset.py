# ============================================================
#  prepare_dataset.py  –  Flexible dataset preparation helper
# ============================================================
#
#  Run this BEFORE training if your dataset isn't already in
#  the expected class-folder structure.
#
#  Supported input formats
#  ────────────────────────
#  1. Flat class folders (most common):
#       raw_data/
#         plastic/  img1.jpg ...
#         paper/    img2.jpg ...
#     → python prepare_dataset.py --format class_folders
#
#  2. YOLO annotation format (for migrating from your YOLO project):
#       raw_data/
#         images/  img1.jpg img2.jpg ...
#         labels/  img1.txt img2.txt ...  (class_id x y w h per line)
#       classes.txt  (one class name per line)
#     → python prepare_dataset.py --format yolo --classes classes.txt
#
#  3. CSV manifest:
#       manifest.csv  (columns: filepath, label)
#     → python prepare_dataset.py --format csv --csv manifest.csv
#
#  After running, the script produces the standard layout:
#       dataset/train/<class>/...
#       dataset/val/<class>/...
#       dataset/test/<class>/...
# ============================================================

import argparse, csv, random, shutil
from pathlib import Path

import config


def setup_splits(class_images: dict[str, list[Path]],
                 out_dir: Path,
                 ratios: tuple = config.SPLIT_RATIOS,
                 seed: int = config.SEED):
    """Copy images into train/val/test sub-folders."""
    rng = random.Random(seed)
    tr, va, _ = ratios
    summary   = {"train": 0, "val": 0, "test": 0}

    for cls_name, images in sorted(class_images.items()):
        rng.shuffle(images)
        n    = len(images)
        n_tr = int(n * tr)
        n_va = int(n * va)

        splits = {
            "train": images[:n_tr],
            "val":   images[n_tr: n_tr + n_va],
            "test":  images[n_tr + n_va:],
        }
        for split, files in splits.items():
            dst = out_dir / split / cls_name
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst / f.name)
            summary[split] += len(files)

        print(f"  {cls_name:30s} "
              f"train={len(splits['train'])}  "
              f"val={len(splits['val'])}  "
              f"test={len(splits['test'])}")

    print(f"\nTotal → train={summary['train']}  "
          f"val={summary['val']}  test={summary['test']}")


# ── Format handlers ──────────────────────────────────────────

def from_class_folders(src: Path, dst: Path):
    print(f"Reading class folders from {src} …")
    class_images: dict[str, list[Path]] = {}
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    for cls_dir in sorted(src.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = [f for f in cls_dir.iterdir()
                if f.suffix.lower() in IMG_EXTS]
        if imgs:
            class_images[cls_dir.name] = imgs
            print(f"  {cls_dir.name}: {len(imgs)} images")
    setup_splits(class_images, dst)


def from_yolo(src: Path, dst: Path, classes_file: Path):
    print(f"Reading YOLO dataset from {src} …")
    class_names = [l.strip() for l in classes_file.read_text().splitlines()
                   if l.strip()]
    print(f"  Classes: {class_names}")

    images_dir = src / "images"
    labels_dir = src / "labels"

    class_images: dict[str, list[Path]] = {c: [] for c in class_names}
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        # Use majority class in the label file
        cls_counts: dict[int, int] = {}
        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                c = int(parts[0])
                cls_counts[c] = cls_counts.get(c, 0) + 1
        if not cls_counts:
            continue
        main_cls = max(cls_counts, key=cls_counts.get)
        if main_cls < len(class_names):
            class_images[class_names[main_cls]].append(img_path)

    for cls, imgs in class_images.items():
        print(f"  {cls}: {len(imgs)} images")

    setup_splits(class_images, dst)


def from_csv(csv_path: Path, dst: Path):
    print(f"Reading CSV manifest from {csv_path} …")
    class_images: dict[str, list[Path]] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filepath = Path(row["filepath"])
            label    = row["label"].strip()
            if not filepath.exists():
                print(f"  [warn] missing: {filepath}")
                continue
            class_images.setdefault(label, []).append(filepath)

    for cls, imgs in class_images.items():
        print(f"  {cls}: {len(imgs)} images")

    setup_splits(class_images, dst)


# ── CLI ──────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Prepare dataset for Waste CNN")
    ap.add_argument("--source",  default=str(config.DATA_DIR / "raw"),
                    help="Source data directory")
    ap.add_argument("--output",  default=str(config.DATA_DIR),
                    help="Output root (will contain train/ val/ test/)")
    ap.add_argument("--format",  default="class_folders",
                    choices=["class_folders", "yolo", "csv"],
                    help="Input dataset format")
    ap.add_argument("--classes", default=None,
                    help="Path to classes.txt (required for YOLO format)")
    ap.add_argument("--csv",     default=None,
                    help="Path to CSV manifest (required for csv format)")
    ap.add_argument("--train",   type=float, default=config.SPLIT_RATIOS[0])
    ap.add_argument("--val",     type=float, default=config.SPLIT_RATIOS[1])
    args = ap.parse_args()

    src = Path(args.source)
    dst = Path(args.output)
    te  = round(1.0 - args.train - args.val, 4)
    config.SPLIT_RATIOS = (args.train, args.val, te)

    print(f"\nDataset preparation")
    print(f"  Source : {src}")
    print(f"  Output : {dst}")
    print(f"  Split  : train={args.train} val={args.val} test={te}")
    print()

    if args.format == "class_folders":
        from_class_folders(src, dst)
    elif args.format == "yolo":
        if not args.classes:
            ap.error("--classes is required for YOLO format")
        from_yolo(src, dst, Path(args.classes))
    elif args.format == "csv":
        if not args.csv:
            ap.error("--csv is required for csv format")
        from_csv(Path(args.csv), dst)

    print(f"\nDone! Dataset is ready in {dst}")
    print("Next step:  python train.py")


if __name__ == "__main__":
    main()
