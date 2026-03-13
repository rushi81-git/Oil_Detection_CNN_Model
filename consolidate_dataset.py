# ============================================================
#  consolidate_dataset.py
#  Merges ALL Roboflow datasets into a unified multi-class CNN layout.
#
#  Run from:  waste_cnn_project/waste_cnn/
#    python consolidate_dataset.py
#
#  Output classes:
#    oil_spill      - oil / chemical spill on water
#    plastic_bottle - plastic bottles / containers / cans / cups
#    plastic_bag    - plastic bags / film / foil / flexible plastic
#    ocean_trash    - general ocean waste (rope, nets, mixed debris)
#    no_spill       - clean water, no visible waste
#    unknown        - anything that doesn't match the above
#
#  Handles all three Roboflow formats automatically:
#    - Flat named folders  (oil_spill/, no_oil_spill/)
#    - Multiclass layout   (dataset.v1i.multiclass/train/classname/)
#    - YOLO layout         (Dataset.v1i.yolo26/train/images/ + labels/)
#    - Archive folders     (archive (4)/)
# ============================================================

import shutil, random, sys, hashlib
from pathlib import Path
from collections import defaultdict, Counter

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATASET   = BASE_DIR / "dataset"
OUT_DIR   = DATASET  / "consolidated"   # staging area

TRAIN_DIR = DATASET / "train"
VAL_DIR   = DATASET / "val"
TEST_DIR  = DATASET / "test"

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
SPLIT     = (0.70, 0.15, 0.15)
SEED      = 42

# ── Class definitions ─────────────────────────────────────────
# Maps lowercase keywords found in folder/file/YOLO class names
# to our target class.  Priority order matters (more specific first).
KEYWORD_PRIORITY = [
    # clean water  ← check FIRST so "no_oil" beats "oil"
    ("no_oil",      "no_spill"),
    ("no_spill",    "no_spill"),
    ("nospill",     "no_spill"),
    ("clean",       "no_spill"),
    ("clear",       "no_spill"),
    ("background",  "background"),
    ("picsum",       "background"),
    ("unsplash",     "background"),
    ("webcam_",      "background"),
    ("indoor",       "background"),
    ("person",       "background"),
    ("negative",    "no_spill"),

    # oil / chemical spill
    ("oil",         "oil_spill"),
    ("spill",       "oil_spill"),
    ("slick",       "oil_spill"),
    ("chemical",    "oil_spill"),
    ("pollut",      "oil_spill"),

    # plastic bottles / rigid containers
    ("bottle",      "plastic_bottle"),
    ("container",   "plastic_bottle"),
    ("cup",         "plastic_bottle"),
    ("can",         "plastic_bottle"),
    ("rigid",       "plastic_bottle"),

    # plastic bags / flexible film
    ("bag",         "plastic_bag"),
    ("foil",        "plastic_bag"),
    ("wrap",        "plastic_bag"),
    ("film",        "plastic_bag"),
    ("polythene",   "plastic_bag"),
    ("polybag",     "plastic_bag"),
    ("sachet",      "plastic_bag"),
    ("sheet",       "plastic_bag"),

    # general ocean / water trash
    ("trash",       "ocean_trash"),
    ("debris",      "ocean_trash"),
    ("litter",      "ocean_trash"),
    ("garbage",     "ocean_trash"),
    ("marine",      "ocean_trash"),
    ("ocean",       "ocean_trash"),
    ("floating",    "ocean_trash"),
    ("net",         "ocean_trash"),
    ("rope",        "ocean_trash"),
    ("tyre",        "ocean_trash"),
    ("tire",        "ocean_trash"),
    ("plastic",     "ocean_trash"),  # generic "plastic" without bottle/bag
    ("waste",       "ocean_trash"),
    ("rubbish",     "ocean_trash"),
    ("water",       "no_spill"),     # folder just named "water" = clean
]

ALL_CLASSES = [
    "oil_spill",
    "plastic_bottle",
    "plastic_bag",
    "ocean_trash",
    "no_spill",
    "background",
    "unknown",
]


def keyword_to_class(text: str) -> str:
    t = text.lower().replace("-", "_").replace(" ", "_")
    for kw, cls in KEYWORD_PRIORITY:
        if kw in t:
            return cls
    return "unknown"


# ─────────────────────────────────────────────────────────────
# File helpers
# ─────────────────────────────────────────────────────────────
def is_image(p: Path) -> bool:
    return (p.is_file()
            and p.suffix.lower() in VALID_EXT
            and p.stat().st_size > 0)


def file_md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_copy(src: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        dst = dst_dir / f"{src.parent.name}__{src.name}"
    shutil.copy2(src, dst)


# ─────────────────────────────────────────────────────────────
# Scanners
# ─────────────────────────────────────────────────────────────
def scan_flat_folder(folder: Path, forced_class: str = None):
    cls  = forced_class or keyword_to_class(folder.name)
    imgs = [f for f in folder.rglob("*") if is_image(f)]
    _log("flat ", folder.name, cls, len(imgs))
    return [(img, cls) for img in imgs]


def scan_multiclass_roboflow(root: Path):
    """root/train(valid/test)/classname/images"""
    results = []
    for split in ("train", "valid", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            mapped = keyword_to_class(cls_dir.name)
            imgs   = [f for f in cls_dir.iterdir() if is_image(f)]
            if imgs:
                _log("multi", f"{root.name}/{split}/{cls_dir.name}",
                     mapped, len(imgs))
                results.extend((img, mapped) for img in imgs)
    return results


def scan_yolo_dataset(root: Path):
    """root/train(valid/test)/images + labels + data.yaml"""
    # Try to load class names from yaml
    class_names = []
    for yaml_candidate in (root / "data.yaml", DATASET / "data.yaml"):
        if yaml_candidate.exists():
            try:
                import yaml as _yaml
                with open(yaml_candidate) as f:
                    ydata = _yaml.safe_load(f)
                names = ydata.get("names", [])
                if names:
                    class_names = names
                    break
            except Exception:
                pass

    results = []
    for split in ("train", "valid", "val", "test"):
        img_dir   = root / split / "images"
        label_dir = root / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not is_image(img_path):
                continue
            label_path = label_dir / (img_path.stem + ".txt")
            mapped = "unknown"
            if label_path.exists() and class_names:
                ids = []
                for line in label_path.read_text().splitlines():
                    p = line.strip().split()
                    if p:
                        try:
                            ids.append(int(p[0]))
                        except ValueError:
                            pass
                if ids:
                    majority = Counter(ids).most_common(1)[0][0]
                    if majority < len(class_names):
                        mapped = keyword_to_class(class_names[majority])
            if mapped == "unknown":
                mapped = keyword_to_class(root.name)
            results.append((img_path, mapped))

    if results:
        for cls, n in sorted(Counter(c for _, c in results).items()):
            _log("yolo ", root.name, cls, n)
    return results


def scan_archive(folder: Path):
    """Walk all subdirs; classify by subfolder name."""
    results = []
    visited_dirs = set()
    for sub in sorted(folder.rglob("*")):
        if sub.is_dir() and sub not in visited_dirs:
            imgs = [f for f in sub.iterdir() if is_image(f)]
            if imgs:
                visited_dirs.add(sub)
                mapped = keyword_to_class(sub.name)
                _log("arch ", str(sub.relative_to(DATASET)), mapped, len(imgs))
                results.extend((img, mapped) for img in imgs)
    flat = [f for f in folder.iterdir() if is_image(f)]
    if flat:
        mapped = keyword_to_class(folder.name)
        _log("arch ", folder.name, mapped, len(flat))
        results.extend((img, mapped) for img in flat)
    return results


def _log(fmt, name, cls, n):
    print(f"  [{fmt}]  {str(name)[:45]:45s} → {cls:15s} ({n})")


# ─────────────────────────────────────────────────────────────
# Deduplication
# ─────────────────────────────────────────────────────────────
def deduplicate(pairs):
    seen, unique, dups = {}, [], 0
    for img, cls in pairs:
        h = file_md5(img)
        if h not in seen:
            seen[h] = img
            unique.append((img, cls))
        else:
            dups += 1
    print(f"  Duplicates removed: {dups}  →  Unique: {len(unique)}")
    return unique


# ─────────────────────────────────────────────────────────────
# Stage + split
# ─────────────────────────────────────────────────────────────
def stage(pairs):
    counts = defaultdict(int)
    for img, cls in pairs:
        safe_copy(img, OUT_DIR / cls)
        counts[cls] += 1

    print("\n  Staged class counts:")
    total = 0
    for cls in ALL_CLASSES:
        n   = counts.get(cls, 0)
        bar = "█" * min(40, n // 150)
        print(f"    {cls:16s}  {n:>6}  {bar}")
        total += n
    print(f"    {'TOTAL':16s}  {total:>6}")
    return dict(counts)


def split_and_copy(counts):
    rng      = random.Random(SEED)
    tr, va, _ = SPLIT
    summary  = defaultdict(int)

    for d in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()

    for cls in ALL_CLASSES:
        cls_dir = OUT_DIR / cls
        if not cls_dir.exists() or counts.get(cls, 0) == 0:
            continue
        images = [f for f in cls_dir.iterdir() if is_image(f)]
        if not images:
            continue
        rng.shuffle(images)
        n    = len(images)
        n_tr = int(n * tr)
        n_va = int(n * va)
        splits = {
            "train": images[:n_tr],
            "val":   images[n_tr: n_tr + n_va],
            "test":  images[n_tr + n_va:],
        }
        for sname, files in splits.items():
            dst = DATASET / sname / cls
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst / f.name)
            summary[sname] += len(files)

        print(f"    {cls:16s}  "
              f"train={len(splits['train'])}  "
              f"val={len(splits['val'])}  "
              f"test={len(splits['test'])}")

    print(f"\n    {'TOTAL':16s}  "
          f"train={summary['train']}  "
          f"val={summary['val']}  "
          f"test={summary['test']}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    try:
        import yaml
    except ImportError:
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "pyyaml", "-q"])

    print("=" * 60)
    print("  Waste-CNN  –  Dataset Consolidator")
    print("  Target classes:")
    for c in ALL_CLASSES:
        print(f"    • {c}")
    print("=" * 60)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    all_pairs = []

    # ── Phase 1: Collect ──────────────────────────────────────
    print("\n[Phase 1]  Scanning sources …\n")

    # Flat named folders
    for name, forced in [("oil_spill", "oil_spill"),
                          ("no_oil_spill", "no_spill")]:
        d = DATASET / name
        if d.exists():
            all_pairs.extend(scan_flat_folder(d, forced))

    # Multiclass Roboflow
    for d in sorted(DATASET.iterdir()):
        if d.is_dir() and "multiclass" in d.name.lower():
            all_pairs.extend(scan_multiclass_roboflow(d))

    # YOLO Roboflow
    for d in sorted(DATASET.iterdir()):
        if d.is_dir() and "yolo" in d.name.lower():
            all_pairs.extend(scan_yolo_dataset(d))

    # Archive folders
    for d in sorted(DATASET.iterdir()):
        if d.is_dir() and "archive" in d.name.lower():
            all_pairs.extend(scan_archive(d))

    # Background class (collected by collect_background.py)
    bg_dir = DATASET / "raw" / "background"
    if bg_dir.exists():
        imgs = [f for f in bg_dir.iterdir() if is_image(f)]
        if imgs:
            _log("bg  ", "raw/background", "background", len(imgs))
            all_pairs.extend((img, "background") for img in imgs)
    else:
        print("  [bg] dataset/raw/background/ not found.")
        print("       Run: python collect_background.py  to create it.")

    print(f"\n  Collected {len(all_pairs)} images total")

    if not all_pairs:
        print("\n✗  No images found. Check dataset/ folder.")
        sys.exit(1)

    # ── Phase 2: Deduplicate ──────────────────────────────────
    print("\n[Phase 2]  Deduplicating …")
    all_pairs = deduplicate(all_pairs)

    # ── Phase 3: Stage ────────────────────────────────────────
    print("\n[Phase 3]  Staging into classes …")
    counts = stage(all_pairs)

    # ── Phase 4: Balance report ───────────────────────────────
    print("\n[Phase 4]  Class balance …")
    max_n = max(counts.values()) if counts else 1
    for cls in ALL_CLASSES:
        n     = counts.get(cls, 0)
        pct   = n / max_n * 100
        flag  = "  ⚠ LOW" if 0 < pct < 10 else (
                "  ✗ EMPTY – skipped" if n == 0 else "")
        print(f"  {cls:16s}  {n:>6}  ({pct:4.0f}%){flag}")

    # ── Phase 5: Split ────────────────────────────────────────
    print("\n[Phase 5]  Splitting train / val / test …")
    split_and_copy(counts)

    # ── Phase 6: Validate ─────────────────────────────────────
    print("\n[Phase 6]  Validating …")
    ok = True
    for sname, sdir in [("train", TRAIN_DIR),
                         ("val",   VAL_DIR),
                         ("test",  TEST_DIR)]:
        cls_dirs = [d for d in sdir.iterdir() if d.is_dir()]
        total    = sum(len([f for f in d.iterdir() if is_image(f)])
                       for d in cls_dirs)
        if total == 0:
            print(f"  ✗ {sname}/ is empty"); ok = False
        else:
            names = [d.name for d in sorted(cls_dirs)]
            print(f"  ✓ {sname:6s}  {total:>6} images  {names}")

    if ok:
        active = [c for c in ALL_CLASSES if counts.get(c, 0) > 0]
        print("\n" + "=" * 60)
        print(f"  ✓  Ready to train with {len(active)} classes:")
        for c in active:
            print(f"       {c}  ({counts[c]} images)")
        print()
        print("  Run:  python train.py")
        print("=" * 60)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()