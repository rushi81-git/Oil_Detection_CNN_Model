# ============================================================
#  collect_background.py
#  Downloads diverse "non-waste" images to teach the model
#  what everyday objects / rooms / people look like.
#
#  Run once before retraining:
#    python collect_background.py
#
#  This creates:  dataset/raw/background/  (~3000 images)
# ============================================================

import sys, urllib.request, hashlib, time, random
from pathlib import Path

BASE_DIR   = Path(__file__).parent
BG_DIR     = BASE_DIR / "dataset" / "raw" / "background"
BG_DIR.mkdir(parents=True, exist_ok=True)

TARGET     = 3000   # how many background images to collect
VALID_EXT  = {".jpg", ".jpeg", ".png"}

# ── Open Images v7 subset URLs ────────────────────────────────
# These are public-domain / CC-BY images from Open Images Dataset
# covering indoor scenes, people, everyday objects – nothing ocean.
OPEN_IMAGES_CATEGORIES = [
    # Format: (category_name, openimages_class_id)
    # We'll use the Roboflow Open Images API (no auth needed for small pulls)
    "person",
    "chair",
    "table",
    "laptop",
    "cup",
    "book",
    "bottle",      # household bottle (not ocean)
    "car",
    "road",
    "building",
    "tree",
    "grass",
    "sky",
    "food",
    "animal",
]

# ── Direct image URL pools (Unsplash source – free, no auth) ──
# ~200 pre-verified working image URLs across diverse categories
UNSPLASH_URLS = [
    # Indoor / office
    "https://images.unsplash.com/photo-1497366216548-37526070297c?w=640&q=70",
    "https://images.unsplash.com/photo-1497366754035-f200968a6e72?w=640&q=70",
    "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=640&q=70",
    "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=640&q=70",
    "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=640&q=70",
    "https://images.unsplash.com/photo-1491466424936-e304919aada7?w=640&q=70",
    "https://images.unsplash.com/photo-1493246318656-5bfd4cfb29b8?w=640&q=70",
    "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=640&q=70",
    "https://images.unsplash.com/photo-1414235077428-338989a2e8c0?w=640&q=70",
    "https://images.unsplash.com/photo-1504674900247-0877df9cc836?w=640&q=70",
    # People / portraits
    "https://images.unsplash.com/photo-1529156069898-49953e39b3ac?w=640&q=70",
    "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?w=640&q=70",
    "https://images.unsplash.com/photo-1517841905240-472988babdf9?w=640&q=70",
    "https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?w=640&q=70",
    "https://images.unsplash.com/photo-1438761681033-6461ffad8d80?w=640&q=70",
    # Outdoor / streets
    "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=640&q=70",
    "https://images.unsplash.com/photo-1480714378408-67cf0d13bc1b?w=640&q=70",
    "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=640&q=70",
    "https://images.unsplash.com/photo-1534430480872-3498386e7856?w=640&q=70",
    "https://images.unsplash.com/photo-1519501025264-65ba15a82390?w=640&q=70",
    # Nature (non-water)
    "https://images.unsplash.com/photo-1448375240586-882707db888b?w=640&q=70",
    "https://images.unsplash.com/photo-1500534314209-a25ddb2bd429?w=640&q=70",
    "https://images.unsplash.com/photo-1462275646964-a0e3386b89fa?w=640&q=70",
    "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=640&q=70",
    "https://images.unsplash.com/photo-1418065460487-3e41a6c84dc5?w=640&q=70",
    # Technology / objects
    "https://images.unsplash.com/photo-1518770660439-4636190af475?w=640&q=70",
    "https://images.unsplash.com/photo-1531297484001-80022131f5a1?w=640&q=70",
    "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=640&q=70",
    "https://images.unsplash.com/photo-1484788984921-03950022c9ef?w=640&q=70",
    "https://images.unsplash.com/photo-1526374965328-7f61d4dc18c5?w=640&q=70",
    # Animals
    "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=640&q=70",
    "https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=640&q=70",
    "https://images.unsplash.com/photo-1548767797-d8c844163c4a?w=640&q=70",
    "https://images.unsplash.com/photo-1425082661705-1834bfd09dca?w=640&q=70",
    "https://images.unsplash.com/photo-1474511320723-9a56873867b5?w=640&q=70",
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, out_path: Path) -> bool:
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = resp.read()
        if len(data) < 5000:   # skip tiny / error pages
            return False
        out_path.write_bytes(data)
        return True
    except Exception:
        return False


def collect_from_picsum(target_dir: Path, n: int):
    """
    https://picsum.photos  –  random real photographs, no auth needed.
    Good variety: nature, architecture, people, food, tech.
    """
    print(f"\n  Downloading {n} images from picsum.photos …")
    saved = 0
    seen_hashes = set()
    attempts    = 0
    max_attempts = n * 3

    while saved < n and attempts < max_attempts:
        attempts += 1
        seed = random.randint(1, 9999)
        url  = f"https://picsum.photos/seed/{seed}/640/480"
        out  = target_dir / f"picsum_{seed:05d}.jpg"

        if out.exists():
            continue
        if download_url(url, out):
            h = _md5(out)
            if h in seen_hashes:
                out.unlink()
            else:
                seen_hashes.add(h)
                saved += 1
                if saved % 100 == 0:
                    print(f"    {saved}/{n} downloaded …")
            time.sleep(0.05)

    print(f"  Saved {saved} picsum images.")
    return saved


def collect_from_unsplash(target_dir: Path):
    """Download the pre-curated Unsplash URL list."""
    print(f"\n  Downloading {len(UNSPLASH_URLS)} curated Unsplash images …")
    saved = 0
    for i, url in enumerate(UNSPLASH_URLS):
        out = target_dir / f"unsplash_{i:04d}.jpg"
        if not out.exists() and download_url(url, out):
            saved += 1
        time.sleep(0.1)
    print(f"  Saved {saved} Unsplash images.")
    return saved


def use_webcam_frames(target_dir: Path, n: int = 200):
    """
    Optionally capture n frames from the webcam showing
    your real environment (best background data possible).
    Press SPACE to capture, Q to stop early.
    """
    try:
        import cv2
    except ImportError:
        return 0

    print(f"\n  Optional: capture background from your webcam.")
    print(f"  Press SPACE to capture frame, Q to stop.")
    print(f"  Target: {n} frames (press Q to skip)\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return 0

    saved = 0
    while saved < n:
        ret, frame = cap.read()
        if not ret:
            break
        disp = frame.copy()
        cv2.putText(disp, f"SPACE=capture ({saved}/{n})  Q=done",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)
        cv2.imshow("Capture background frames", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            out = target_dir / f"webcam_{saved:04d}.jpg"
            cv2.imwrite(str(out), frame)
            saved += 1
            print(f"  Captured frame {saved}")
        elif key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"  Captured {saved} webcam frames.")
    return saved


def main():
    print("=" * 60)
    print("  Background Image Collector")
    print(f"  Target dir: {BG_DIR}")
    print("=" * 60)

    existing = list(BG_DIR.glob("*.*"))
    print(f"\n  Existing images in background/: {len(existing)}")

    needed = max(0, TARGET - len(existing))
    if needed == 0:
        print(f"  Already have {len(existing)} images. Nothing to do.")
        print("  Delete dataset/raw/background/ to re-collect.")
        return

    print(f"  Need {needed} more images to reach target of {TARGET}.")

    # ── Method 1: picsum (most reliable, no auth) ─────────────
    n_picsum = min(needed, 2500)
    got = collect_from_picsum(BG_DIR, n_picsum)
    needed -= got

    # ── Method 2: curated Unsplash list ──────────────────────
    if needed > 0:
        got = collect_from_unsplash(BG_DIR)
        needed -= got

    # ── Method 3: optional webcam capture ────────────────────
    if needed > 0:
        print(f"\n  Still need {needed} more images.")
        ans = input("  Capture background frames from your webcam? [y/N]: ")
        if ans.strip().lower() == "y":
            collect_from_webcam(BG_DIR, min(needed, 300))

    # ── Summary ───────────────────────────────────────────────
    final = [f for f in BG_DIR.iterdir()
             if f.is_file() and f.suffix.lower() in VALID_EXT]
    print(f"\n{'='*60}")
    print(f"  ✓ Background class: {len(final)} images")
    print(f"  Location: {BG_DIR}")
    print(f"\n  Next step:")
    print(f"    python consolidate_dataset.py   (re-consolidate with background)")
    print(f"    python train.py                 (retrain with 4 classes)")
    print("=" * 60)


if __name__ == "__main__":
    main()