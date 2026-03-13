# ================================================================
#  server.py  —  SamudraManthan Detection Server
# ================================================================

import sys, os, threading, time, cv2, torch
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory, Response
from flask_cors import CORS

# ================================================================
#  CONFIGURATION  — only edit this section
# ================================================================

# ✏️  Path to your trained CNN weights file
WEIGHTS_PATH = r"C:\Users\Rushikesh\OneDrive\문서\Desktop\samudraManthan\waste_cnn_project\waste_cnn\weights\WasteNet_best.pth"

# ✏️  Folder containing boat_controller.py  (and model.py, dataset.py, config.py)
BOAT_CONTROLLER_DIR = r"C:\Users\Rushikesh\OneDrive\문서\Desktop\samudraManthan\waste_cnn_project\waste_cnn"

# ✏️  Folder containing boat.html
HTML_DIR = r"C:\Users\Rushikesh\OneDrive\문서\Desktop\samudraManthan\waste_cnn_project\waste_cnn"

# ✏️  Arduino serial port  (set to None if not connected)
ARDUINO_PORT = "COM9"
ARDUINO_BAUD = 115200

# ✏️  Webcam index  (0 = laptop camera, 1 = first USB camera)
WEBCAM_SOURCE = 0

# Detection confidence threshold  (0.0 – 1.0)
CONF_THRESHOLD = 0.55


# ================================================================
#  SERVER INIT
# ================================================================

sys.path.insert(0, BOAT_CONTROLLER_DIR)

# Try to import WasteDetector from boat_controller.py
try:
    from boat_controller import WasteDetector
    USING_BOAT_CONTROLLER = True
    print("[Server] ✓ boat_controller.py loaded")
except ImportError as e:
    print(f"[Server] WARNING: Could not import boat_controller.py — {e}")
    print("[Server] Will use built-in fallback detector")
    USING_BOAT_CONTROLLER = False

app = Flask(__name__)
CORS(app)

latest_frame  = None
frame_lock    = threading.Lock()
serial_conn   = None
arduino_lock  = threading.Lock()
engine        = None

WASTE_CLASSES = {
    "oil_spill", "ocean_trash",
    "plastic_bottle", "plastic_bag", "floating_debris"
}

sensor_data = {
    "turbidity": 0.0,
    "temperature": 0.0,
    "objects": 0,
    "oil": False,
    "lat": 0.0,
    "lon": 0.0,
}


# ================================================================
#  FALLBACK DETECTOR
#  Used when boat_controller.py cannot be imported.
#  Loads WasteCNN_best.pth directly using model.py
# ================================================================

class FallbackDetector:
    def __init__(self, weights_path, device):
        self.device = device
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)

        # Get class names from checkpoint or use defaults
        self.class_names = (
            ckpt.get("class_names") or
            ckpt.get("names") or
            sorted(list(WASTE_CLASSES))
        )

        # Load model architecture + weights
        if "model_state" in ckpt:
            try:
                from model import build_model
                backbone = ckpt.get("backbone", "resnet18")
                self.model = build_model(
                    len(self.class_names), backbone=backbone
                ).to(device)
                self.model.load_state_dict(ckpt["model_state"])
                self.model.eval()
                print(f"[Detector] ✓ WasteCNN loaded | classes: {self.class_names}")
            except Exception as e:
                print(f"[Detector] ❌ Could not build model: {e}")
                self.model = None

        elif hasattr(ckpt, "eval"):
            # YOLO-style — checkpoint is the model object
            self.model = ckpt.to(device)
            self.model.eval()
            print("[Detector] ✓ YOLO-style model loaded")

        else:
            self.model = None
            print("[Detector] ❌ Unknown checkpoint format")

    @torch.no_grad()
    def _predict_crop(self, crop_bgr):
        import torchvision.transforms as T
        transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
        ])
        rgb    = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = transform(rgb).unsqueeze(0).to(self.device)
        probs  = torch.softmax(self.model(tensor), dim=1).squeeze(0)
        conf, idx = probs.max(0)
        return self.class_names[idx.item()], conf.item()

    def detect(self, frame_bgr):
        if self.model is None:
            return []

        fh, fw = frame_bgr.shape[:2]

        # Scan 5 overlapping regions of the frame
        regions = [
            (0,        0,       fw,      fh      ),  # full frame
            (0,        fh//4,   fw//3,   3*fh//4 ),  # left column
            (fw//4,    fh//4,   3*fw//4, 3*fh//4 ),  # centre
            (2*fw//3,  fh//4,   fw,      3*fh//4 ),  # right column
            (0,        fh//2,   fw,      fh      ),  # bottom half
        ]

        targets, seen = [], set()

        for (x1, y1, x2, y2) in regions:
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                cls, conf = self._predict_crop(crop)
            except Exception:
                continue

            key = (cls, x1, y1)
            if cls in WASTE_CLASSES and conf >= CONF_THRESHOLD and key not in seen:
                seen.add(key)
                targets.append({
                    "classname":  cls,
                    "confidence": round(conf, 3),
                    "x1": x1, "y1": y1,
                    "x2": x2, "y2": y2,
                })

        # Sort by (area × confidence) — largest/most confident first
        targets.sort(
            key=lambda t: (t["x2"]-t["x1"]) * (t["y2"]-t["y1"]) * t["confidence"],
            reverse=True
        )
        return targets


# ================================================================
#  LOAD DETECTION ENGINE
# ================================================================

def load_engine():
    weights = Path(WEIGHTS_PATH)

    if not weights.exists():
        print(f"\n[Server] ❌  Weights not found:\n  {WEIGHTS_PATH}")
        print("[Server] Check WEIGHTS_PATH at the top of server.py\n")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Server] Device: {device}")

    # Try boat_controller.WasteDetector first
    if USING_BOAT_CONTROLLER:
        try:
            det = WasteDetector(str(weights), device=str(device))
            print("[Server] ✓ Using boat_controller.WasteDetector")
            return det
        except Exception as e:
            print(f"[Server] WasteDetector init failed: {e}")
            print("[Server] Falling back to built-in detector")

    return FallbackDetector(weights, device)


# ================================================================
#  WEBCAM THREAD
# ================================================================

def webcam_thread():
    global latest_frame
    cap = cv2.VideoCapture(WEBCAM_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print(f"[Webcam] Source {WEBCAM_SOURCE} opened")
    while True:
        ret, frame = cap.read()
        if ret:
            with frame_lock:
                latest_frame = frame.copy()
        time.sleep(0.03)


# ================================================================
#  ARDUINO SERIAL THREAD
# ================================================================

def serial_thread():
    global serial_conn
    try:
        import serial
        serial_conn = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
        print(f"[Serial] ✓ Connected to {ARDUINO_PORT}")
    except Exception as e:
        print(f"[Serial] ❌ Could not open {ARDUINO_PORT}: {e}")
        return

    while True:
        try:
            line = serial_conn.readline().decode("utf-8", errors="ignore").strip()
            # Expected format from Arduino: STATUS:L=0,R=0,V=3.7,D=42
            if line.startswith("STATUS:"):
                parts = dict(
                    p.split("=") for p in line[7:].split(",") if "=" in p
                )
                sensor_data["objects"] = int(parts.get("D", -1))
        except Exception:
            time.sleep(0.1)


def _send_serial(cmd: str):
    if serial_conn and serial_conn.is_open:
        with arduino_lock:
            try:
                serial_conn.write(cmd.encode())
                serial_conn.flush()
            except Exception as e:
                print(f"[Serial] Write error: {e}")
    else:
        print(f"[Serial SIM] {cmd.strip()}")


# ================================================================
#  MJPEG STREAM GENERATOR
# ================================================================

def generate_frames():
    """Continuously yields JPEG frames as MJPEG for /video_feed."""
    while True:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            time.sleep(0.05)
            continue

        ret, buffer = cv2.imencode(
            '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            buffer.tobytes() +
            b'\r\n'
        )
        time.sleep(0.033)   # ~30 fps


# ================================================================
#  ROUTES
# ================================================================

@app.route("/")
def index():
    html = Path(HTML_DIR) / "boat.html"
    if not html.exists():
        return (
            f"<h2>❌ HTML not found</h2>"
            f"<p>Expected: {html}</p>"
            "<p>Update HTML_DIR at the top of server.py</p>"
        ), 404
    return send_from_directory(HTML_DIR, "boat.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(HTML_DIR, filename)


@app.route("/video_feed")
def video_feed():
    """Live MJPEG stream — use <img src='/video_feed'> in HTML."""
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/detect/<boat_id>")
def detect(boat_id):
    """
    Run CNN on latest frame, return detected targets as JSON.

    Response format:
    {
      "frame_w": 640, "frame_h": 480,
      "targets": [
        {"classname": "plastic_bottle", "confidence": 0.91,
         "x1": 120, "y1": 80, "x2": 280, "y2": 240}
      ]
    }
    """
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None

    if frame is None:
        return jsonify({"frame_w": 640, "frame_h": 480, "targets": []})

    fh, fw = frame.shape[:2]

    try:
        raw = engine.detect(frame)
        targets = []
        for t in raw:
            targets.append({
                "classname":  t.get("classname") or t.get("class", "unknown"),
                "confidence": round(float(t.get("confidence") or t.get("conf", 0)), 3),
                "x1": int(t.get("x1", 0)),
                "y1": int(t.get("y1", 0)),
                "x2": int(t.get("x2", fw)),
                "y2": int(t.get("y2", fh)),
            })
    except Exception as e:
        print(f"[Detect] Error: {e}")
        targets = []

    return jsonify({"frame_w": fw, "frame_h": fh, "targets": targets})


@app.route("/motor", methods=["POST"])
def motor():
    d = request.get_json(force=True)
    L = int(d.get("left",  0))
    R = int(d.get("right", 0))
    _send_serial(f"SPD:L{L:03d}:R{R:03d}\n")
    return jsonify({"ok": True})


@app.route("/serial", methods=["POST"])
def serial_cmd():
    cmd = request.get_json(force=True).get("cmd", "")
    _send_serial(cmd + "\n")
    return jsonify({"ok": True})


@app.route("/collect", methods=["POST"])
def collect():
    _send_serial("COLLECT\n")
    return jsonify({"ok": True})


@app.route("/status/<boat_id>")
def status(boat_id):
    return jsonify(sensor_data)


@app.route("/shutdown/<boat_id>")
def shutdown(boat_id):
    _send_serial("SPD:L000:R000\n")
    return jsonify({"ok": True})


# ================================================================
#  MAIN
# ================================================================

if __name__ == "__main__":
    print("\n" + "="*56)
    print("  SamudraManthan Detection Server")
    print("="*56)
    print(f"  Weights  : {WEIGHTS_PATH}")
    print(f"  HTML dir : {HTML_DIR}")
    print(f"  Arduino  : {ARDUINO_PORT}")
    print(f"  Webcam   : source {WEBCAM_SOURCE}")
    print("="*56 + "\n")

    # Load detection model
    engine = load_engine()
    if engine is None:
        print("[Server] ❌ Could not load model — fix WEIGHTS_PATH and retry")
        sys.exit(1)

    # Start webcam capture thread
    threading.Thread(target=webcam_thread, daemon=True).start()

    # Start Arduino serial thread if port is configured
    if ARDUINO_PORT:
        threading.Thread(target=serial_thread, daemon=True).start()

    print(f"  ✅  Dashboard: http://localhost:5000")
    print(f"  📷  Video feed: http://localhost:5000/video_feed\n")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)