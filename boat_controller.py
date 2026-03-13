# ============================================================
#  boat_controller.py  –  Autonomous Waste-Collection Boat
# ============================================================
#
#  Full pipeline:
#    Camera → WasteNet CNN → Target selection → Distance estimate
#    → PID speed controller → Motor commands → Serial to Arduino
#
#  System behaviour:
#    • No target detected   → IDLE / slow patrol
#    • Target detected far  → APPROACH at full speed
#    • Target detected near → SLOW DOWN (proportional)
#    • Target in collection zone → STOP + trigger collector
#    • Multiple targets     → picks nearest / highest confidence
#
#  Hardware interface (via Serial to Arduino):
#    Commands sent as simple strings:
#      "SPD:L080:R080\n"  →  left motor 80%, right motor 80%
#      "SPD:L040:R120\n"  →  turn right
#      "SPD:L000:R000\n"  →  stop
#      "COLLECT\n"        →  trigger collector mechanism
#      "STATUS\n"         →  request sensor feedback
#
#  Run:
#    python boat_controller.py --source 0
#    python boat_controller.py --source 0 --port COM3   (with Arduino)
#    python boat_controller.py --source 0 --simulate    (no hardware)
# ============================================================

import argparse, json, math, time, threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple
from collections import deque
from enum import Enum, auto

import cv2
import numpy as np
import torch

import config
from dataset import preprocess_frame
from model   import build_model


# ═══════════════════════════════════════════════════════════════
# ENUMS & CONSTANTS
# ═══════════════════════════════════════════════════════════════

class BoatState(Enum):
    IDLE        = auto()   # no target, drifting / patrolling
    APPROACHING = auto()   # moving toward target at speed
    SLOWING     = auto()   # target close, decelerating
    COLLECTING  = auto()   # in collection range, stopped
    AVOIDING    = auto()   # obstacle avoidance

# Distance zones (estimated from bounding box size as % of frame)
# Tune these after mounting the camera on the actual boat
ZONE_FAR      = 0.05   # box area < 5% of frame  → far away
ZONE_MID      = 0.15   # box area 5–15%          → medium
ZONE_NEAR     = 0.30   # box area 15–30%         → close
ZONE_COLLECT  = 0.40   # box area > 40%          → collect now

# Speed limits (0–100%)
SPEED_MAX       = 90
SPEED_APPROACH  = 75
SPEED_SLOW      = 40
SPEED_CREEP     = 15
SPEED_STOP      = 0

# ── Waste category groups ─────────────────────────────────────
# OIL  : liquid surface contamination  → careful slow approach
# SOLID: discrete floating objects     → normal approach
OIL_CLASSES     = {"oil_spill"}
SOLID_CLASSES   = {"plastic_bottle", "plastic_bag", "ocean_trash"}
WASTE_CLASSES   = OIL_CLASSES | SOLID_CLASSES
IGNORE_CLASSES  = {"no_spill", "background", "unknown"}

# Priority score bonus per category
# (oil spill is more dangerous → higher base priority)
OIL_PRIORITY_BONUS   = 0.30
SOLID_PRIORITY_BONUS = 0.0

# Speed override for oil spill (approach slower, avoid scattering it)
OIL_SPEED_MAX      = 55
OIL_SPEED_APPROACH = 40
OIL_SPEED_SLOW     = 20
OIL_SPEED_CREEP    = 10

# Horizontal dead-zone: if target centre is within ±DEADZONE_X
# fraction of frame centre, go straight
DEADZONE_X      = 0.08

# PID constants for steering
KP_STEER = 1.4
KI_STEER = 0.02
KD_STEER = 0.08


# ═══════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════

@dataclass
class Target:
    """A detected waste object with position info."""
    class_name : str
    confidence : float
    x1: int; y1: int; x2: int; y2: int
    frame_w: int; frame_h: int

    @property
    def cx(self) -> float:
        """Centre x, normalised to [-1, +1] (neg=left, pos=right)."""
        return ((self.x1 + self.x2) / 2 / self.frame_w) * 2 - 1

    @property
    def cy(self) -> float:
        """Centre y, normalised [0=top, 1=bottom]."""
        return (self.y1 + self.y2) / 2 / self.frame_h

    @property
    def area_frac(self) -> float:
        """Bounding box area as fraction of full frame."""
        box_area   = (self.x2 - self.x1) * (self.y2 - self.y1)
        frame_area = self.frame_w * self.frame_h
        return box_area / max(frame_area, 1)

    @property
    def distance_zone(self) -> str:
        a = self.area_frac
        if a < ZONE_FAR:     return "FAR"
        if a < ZONE_MID:     return "MID"
        if a < ZONE_NEAR:    return "NEAR"
        if a < ZONE_COLLECT: return "CLOSE"
        return "COLLECT"

    @property
    def category(self) -> str:
        """Returns 'oil', 'solid', or 'unknown'."""
        if self.class_name in OIL_CLASSES:   return "oil"
        if self.class_name in SOLID_CLASSES: return "solid"
        return "unknown"

    @property
    def priority_score(self) -> float:
        """Higher = more important. Oil gets bonus for danger level."""
        bonus = OIL_PRIORITY_BONUS if self.category == "oil" else SOLID_PRIORITY_BONUS
        return self.area_frac * self.confidence + bonus


@dataclass
class MotorCommand:
    """Speed command for left and right motors."""
    left:  int = 0    # 0–100
    right: int = 0    # 0–100
    note:  str = ""

    def to_serial(self) -> str:
        return f"SPD:L{self.left:03d}:R{self.right:03d}\n"

    def __str__(self):
        arrow = self._arrow()
        return (f"Motors  L:{self.left:3d}%  R:{self.right:3d}%  "
                f"{arrow}  [{self.note}]")

    def _arrow(self):
        diff = self.left - self.right
        if self.left == 0 and self.right == 0: return "■ STOP"
        if abs(diff) < 8:   return "▲ STRAIGHT"
        if diff > 0:        return "► TURN RIGHT"
        return              "◄ TURN LEFT"


# ═══════════════════════════════════════════════════════════════
# PID CONTROLLER  (for smooth steering)
# ═══════════════════════════════════════════════════════════════

class PIDController:
    def __init__(self, kp, ki, kd, output_limit=100):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = output_limit
        self._integral  = 0.0
        self._prev_error = 0.0
        self._last_t     = None

    def update(self, error: float) -> float:
        now = time.time()
        dt  = (now - self._last_t) if self._last_t else 0.033
        dt  = max(dt, 1e-6)
        self._last_t = now

        self._integral  += error * dt
        # Anti-windup
        self._integral   = max(-50, min(50, self._integral))
        derivative       = (error - self._prev_error) / dt
        self._prev_error = error

        output = (self.kp * error
                  + self.ki * self._integral
                  + self.kd * derivative)
        return max(-self.limit, min(self.limit, output))

    def reset(self):
        self._integral   = 0.0
        self._prev_error = 0.0
        self._last_t     = None

# ═══════════════════════════════════════════════════════════════
# DUAL TARGET LOCK SYSTEM
# ═══════════════════════════════════════════════════════════════
#
#  Two independent locks run in parallel:
#    • OilLock   – tracks oil_spill only
#    • SolidLock – tracks plastic_bottle / plastic_bag / ocean_trash
#
#  Priority arbiter (DualTargetLock.active_target):
#    1. If BOTH locked → pick the one in the closer zone,
#       tie-break: oil wins (more dangerous)
#    2. If only one locked → use that one
#    3. If neither locked → None (IDLE)
#
#  Each lock independently:
#    SEARCHING  → CONFIRMING (seen N frames) → LOCKED
#    LOCKED     → HOLDING (lost < 2.5s)     → RELEASED
# ═══════════════════════════════════════════════════════════════

CONFIRM_FRAMES  = 3
HOLD_SECONDS    = 2.5
LOCK_SWITCH_MIN = 0.25

# Zone order for distance comparison
ZONE_ORDER = {"FAR": 0, "MID": 1, "NEAR": 2, "CLOSE": 3, "COLLECT": 4}


class LockState(Enum):
    SEARCHING  = auto()
    CONFIRMING = auto()
    LOCKED     = auto()
    HOLDING    = auto()
    RELEASED   = auto()


class SingleLock:
    """
    Independent lock for ONE waste category (oil OR solid).
    Accepts only targets whose category matches self.category.
    """
    def __init__(self, category: str, label: str):
        self.category      = category   # "oil" or "solid"
        self.label         = label      # display label
        self.state         = LockState.SEARCHING
        self.locked_target : Optional[Target] = None
        self.locked_cx     : float = 0.0
        self.locked_class  : str   = ""
        self.confirm_count : int   = 0
        self.candidate     : Optional[Target] = None
        self.lost_since    : float = 0.0
        self.locked_since  : float = 0.0

    def update(self, detections: list) -> Optional[Target]:
        """Feed full detection list — filters to own category."""
        now      = time.time()
        # Filter to only this lock's category
        mine     = [d for d in detections if d.category == self.category]
        primary  = mine[0] if mine else None

        if self.state == LockState.SEARCHING:
            if primary:
                self.candidate     = primary
                self.confirm_count = 1
                self.state         = LockState.CONFIRMING
            return None

        if self.state == LockState.CONFIRMING:
            if primary:
                self.confirm_count += 1
                self.candidate      = primary
                if self.confirm_count >= CONFIRM_FRAMES:
                    self._acquire(primary, now)
            else:
                self.confirm_count = 0
                self.candidate     = None
                self.state         = LockState.SEARCHING
            return self.candidate

        if self.state == LockState.LOCKED:
            if primary:
                self.lost_since    = 0.0
                self.locked_target = primary
                self.locked_cx     = primary.cx
                # Switch within category if better target
                if (primary.class_name != self.locked_class
                        and primary.priority_score >
                        self.locked_target.priority_score + LOCK_SWITCH_MIN):
                    self._acquire(primary, now)
                return self.locked_target
            else:
                self.lost_since = now
                self.state      = LockState.HOLDING
                print(f"[{self.label}] Lost — holding cx={self.locked_cx:+.2f}")
                return self._ghost()

        if self.state == LockState.HOLDING:
            if primary:
                self.state         = LockState.LOCKED
                self.locked_target = primary
                self.locked_cx     = primary.cx
                self.lost_since    = 0.0
                print(f"[{self.label}] Reacquired")
                return primary
            if (now - self.lost_since) > HOLD_SECONDS:
                self._release()
                return None
            return self._ghost()

        if self.state == LockState.RELEASED:
            self.state = LockState.SEARCHING
            return None

        return None

    def release_now(self):
        """Force release (called after collection)."""
        self._release()

    def _acquire(self, target: Target, now: float):
        self.state         = LockState.LOCKED
        self.locked_target = target
        self.locked_cx     = target.cx
        self.locked_class  = target.class_name
        self.locked_since  = now
        self.lost_since    = 0.0
        print(f"[{self.label}] *** LOCKED on {target.class_name} "
              f"cx={target.cx:+.2f}  zone={target.distance_zone} ***")

    def _release(self):
        self.state         = LockState.RELEASED
        self.locked_target = None
        self.confirm_count = 0
        self.candidate     = None
        print(f"[{self.label}] Lock released")

    def _ghost(self) -> Optional[Target]:
        if self.locked_target is None:
            return None
        return Target(
            class_name = self.locked_target.class_name,
            confidence = self.locked_target.confidence * 0.7,
            x1=self.locked_target.x1, y1=self.locked_target.y1,
            x2=self.locked_target.x2, y2=self.locked_target.y2,
            frame_w=self.locked_target.frame_w,
            frame_h=self.locked_target.frame_h,
        )

    @property
    def is_locked(self) -> bool:
        return self.state in (LockState.LOCKED, LockState.HOLDING)

    @property
    def zone_rank(self) -> int:
        if self.locked_target:
            return ZONE_ORDER.get(self.locked_target.distance_zone, 0)
        return -1

    @property
    def status_text(self) -> str:
        if self.state == LockState.CONFIRMING:
            return f"CONFIRMING ({self.confirm_count}/{CONFIRM_FRAMES})"
        if self.state == LockState.HOLDING:
            remain = max(0, HOLD_SECONDS - (time.time() - self.lost_since))
            return f"HOLDING {remain:.1f}s"
        if self.state == LockState.LOCKED:
            return f"LOCKED cx={self.locked_cx:+.2f}"
        return self.state.name

    @property
    def lock_color(self) -> tuple:
        colors = {
            LockState.SEARCHING  : (80,  80,  80),
            LockState.CONFIRMING : (0,   200, 255),
            LockState.LOCKED     : (0,   255, 80),
            LockState.HOLDING    : (0,   165, 255),
            LockState.RELEASED   : (60,  60,  60),
        }
        return colors.get(self.state, (120, 120, 120))


class DualTargetLock:
    """
    Runs OilLock + SolidLock in parallel.
    Priority arbiter picks the active target each frame.

    Priority rules:
      1. Collecting already → finish that first
      2. Closest zone wins (COLLECT > CLOSE > NEAR > MID > FAR)
      3. Tie: oil wins (higher environmental priority)
      4. Only one locked → use that one
    """
    def __init__(self):
        self.oil_lock   = SingleLock("oil",   "OilLock  ")
        self.solid_lock = SingleLock("solid", "SolidLock")
        self._active    : Optional[str] = None   # "oil" or "solid"

    def update(self, detections: list) -> Optional[Target]:
        oil_target   = self.oil_lock.update(detections)
        solid_target = self.solid_lock.update(detections)
        chosen       = self._arbitrate(oil_target, solid_target)
        self._active = chosen.category if chosen else None
        return chosen

    def release_active(self):
        """Release whichever lock just completed collection."""
        if self._active == "oil":
            self.oil_lock.release_now()
        elif self._active == "solid":
            self.solid_lock.release_now()

    def _arbitrate(self, oil: Optional[Target],
                   solid: Optional[Target]) -> Optional[Target]:
        if oil is None and solid is None:
            return None
        if oil is None:
            return solid
        if solid is None:
            return oil

        # Both present → compare zone (closer wins)
        oil_zone   = ZONE_ORDER.get(oil.distance_zone,   0)
        solid_zone = ZONE_ORDER.get(solid.distance_zone, 0)

        if oil_zone > solid_zone:
            return oil        # oil is closer
        if solid_zone > oil_zone:
            return solid      # solid is closer
        # Same zone → oil wins (higher priority)
        return oil

    @property
    def is_locked(self) -> bool:
        return self.oil_lock.is_locked or self.solid_lock.is_locked

    @property
    def active_category(self) -> str:
        return self._active or "none"

    # Expose individual locks for HUD
    @property
    def locked_target(self) -> Optional[Target]:
        if self._active == "oil":   return self.oil_lock.locked_target
        if self._active == "solid": return self.solid_lock.locked_target
        return None

    @property
    def locked_cx(self) -> float:
        if self._active == "oil":   return self.oil_lock.locked_cx
        if self._active == "solid": return self.solid_lock.locked_cx
        return 0.0

    @property
    def lock_color(self) -> tuple:
        # Active lock colour
        if self._active == "oil":
            return self.oil_lock.lock_color
        if self._active == "solid":
            return self.solid_lock.lock_color
        return (80, 80, 80)



# ═══════════════════════════════════════════════════════════════
# SERIAL INTERFACE  (to Arduino motor controller)
# ═══════════════════════════════════════════════════════════════

class SerialInterface:
    """
    Sends motor commands to Arduino over serial.
    If port is None or simulate=True, just prints commands.
    """
    def __init__(self, port: Optional[str] = None,
                 baud: int = 9600, simulate: bool = False):
        self.simulate = simulate
        self.serial   = None
        self._lock    = threading.Lock()

        if not simulate and port:
            try:
                import serial as pyserial
                self.serial = pyserial.Serial(port, baud, timeout=1)
                time.sleep(2)   # let Arduino reset
                print(f"[Serial] Connected to {port} @ {baud} baud")
            except ImportError:
                print("[Serial] pyserial not installed. "
                      "Run: pip install pyserial")
                self.simulate = True
            except Exception as e:
                print(f"[Serial] Could not open {port}: {e}")
                print("[Serial] Running in simulation mode.")
                self.simulate = True
        else:
            if not simulate:
                print("[Serial] No port specified → simulation mode")
            self.simulate = True

    def send(self, cmd: str):
        with self._lock:
            if self.simulate:
                pass   # shown on HUD instead
            elif self.serial:
                try:
                    self.serial.write(cmd.encode())
                    self.serial.flush()
                except Exception as e:
                    print(f"[Serial] Write error: {e}")

    def send_motor(self, cmd: MotorCommand):
        self.send(cmd.to_serial())

    def send_collect(self):
        self.send("COLLECT\n")

    def close(self):
        if self.serial:
            self.send(MotorCommand(0, 0, "shutdown").to_serial())
            time.sleep(0.1)
            self.serial.close()


# ═══════════════════════════════════════════════════════════════
# SPEED / STEERING CALCULATOR
# ═══════════════════════════════════════════════════════════════

class SpeedController:
    """
    Converts a Target into left/right motor speeds.

    Logic:
      1. Determine base speed from distance zone
      2. Calculate steering correction from horizontal offset (PID)
      3. Mix speed + steering → left/right motor values
    """
    def __init__(self):
        self.pid = PIDController(KP_STEER, KI_STEER, KD_STEER,
                                 output_limit=50)
        self.state = BoatState.IDLE

    def compute(self, target: Optional[Target]) -> Tuple[MotorCommand, BoatState]:
        if target is None:
            self.pid.reset()
            return MotorCommand(0, 0, "no target"), BoatState.IDLE

        zone = target.distance_zone

        # ── Base speed from distance (category-aware) ────────
        # Oil spill → slower approach (avoid scattering it)
        # Solid waste → normal approach speed
        is_oil = (target.category == "oil")
        spd_max      = OIL_SPEED_MAX      if is_oil else SPEED_MAX
        spd_approach = OIL_SPEED_APPROACH if is_oil else SPEED_APPROACH
        spd_slow     = OIL_SPEED_SLOW     if is_oil else SPEED_SLOW
        spd_creep    = OIL_SPEED_CREEP    if is_oil else SPEED_CREEP

        if zone == "COLLECT":
            base_speed = SPEED_STOP
            state      = BoatState.COLLECTING
        elif zone == "CLOSE":
            base_speed = spd_creep
            state      = BoatState.SLOWING
        elif zone == "NEAR":
            base_speed = spd_slow
            state      = BoatState.SLOWING
        elif zone == "MID":
            base_speed = spd_approach
            state      = BoatState.APPROACHING
        else:   # FAR
            base_speed = spd_max
            state      = BoatState.APPROACHING

        # ── Steering correction ───────────────────────────────
        # cx: -1 = far left, 0 = centre, +1 = far right
        error = target.cx
        if abs(error) < DEADZONE_X:
            error = 0.0   # dead zone → go straight
            self.pid.reset()

        steer = self.pid.update(error)   # + = turn right, - = turn left

        # ── Mix speed + steer into L/R motors ─────────────────
        # Differential drive:
        #   right error (steer > 0) → reduce left, boost right
        #   left  error (steer < 0) → boost left,  reduce right
        left  = int(np.clip(base_speed - steer, 0, SPEED_MAX))
        right = int(np.clip(base_speed + steer, 0, SPEED_MAX))

        self.state = state
        note = f"{zone} | cx={target.cx:+.2f} | steer={steer:+.1f}"
        return MotorCommand(left, right, note), state


# ═══════════════════════════════════════════════════════════════
# DETECTION ENGINE  –  Speed-optimised WasteNet CNN
#
#  Optimisations applied:
#   1. BATCHED inference  – all region crops in ONE forward pass
#   2. FP16 (half)        – 2× faster on CUDA GPU
#   3. torch.compile      – JIT fusion (PyTorch 2.0+)
#   4. Threaded detection – camera runs at full FPS, detection
#                           runs in background thread
#   5. Frame skip + cache – reuse last result for N frames
#   6. Smaller crop size  – 160px instead of 224px
#   7. 3 regions only     – left / centre / right (was 5)
# ═══════════════════════════════════════════════════════════════

INFER_SIZE   = 160    # px – smaller = faster (was 224)
FRAME_SKIP   = 2      # run detection every N frames, cache rest
INFER_MEAN   = torch.tensor([0.485, 0.456, 0.406])
INFER_STD    = torch.tensor([0.229, 0.224, 0.225])


class DetectionEngine:
    def __init__(self, weights_path: Path, device: torch.device):
        ckpt        = torch.load(weights_path, map_location=device,
                                 weights_only=False)
        class_names = ckpt.get("class_names")
        if not class_names:
            meta        = weights_path.parent / "class_names.json"
            class_names = json.load(open(meta))

        backbone = ckpt.get("backbone", config.BACKBONE)
        model    = build_model(len(class_names),
                               backbone=backbone).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        # ── FP16 on CUDA ──────────────────────────────────────
        self.use_fp16 = (device.type == "cuda")
        if self.use_fp16:
            model = model.half()
            print("[Engine] FP16 inference ENABLED")

        # ── torch.compile (Linux/Mac only – skip on Windows) ────
        import platform
        if platform.system() != "Windows":
            try:
                model = torch.compile(model, mode="reduce-overhead")
                print("[Engine] torch.compile ENABLED")
            except Exception:
                print("[Engine] torch.compile skipped")
        else:
            print("[Engine] torch.compile skipped (Windows)")

        self.model       = model
        self.class_names = class_names
        self.device      = device
        self.n_classes   = len(class_names)

        # ── Threading ─────────────────────────────────────────
        self._lock          = threading.Lock()
        self._cached_result : List[Target] = []
        self._frame_count   = 0
        self._det_thread    : Optional[threading.Thread] = None
        self._pending_frame : Optional[np.ndarray] = None
        self._running       = True
        self._det_thread    = threading.Thread(
            target=self._detection_worker, daemon=True)
        self._det_thread.start()

        print(f"[Engine] Loaded : {weights_path.name}")
        print(f"[Engine] Classes: {class_names}")
        print(f"[Engine] Mode   : batched + threaded + skip={FRAME_SKIP}")

    # ── Public API ────────────────────────────────────────────
    def get_targets(self, frame_bgr: np.ndarray,
                    conf_threshold: float = 0.70) -> List[Target]:
        """
        Non-blocking: submits frame to background thread.
        Returns cached result immediately (previous frame's result).
        """
        self._frame_count += 1

        # Submit new frame every FRAME_SKIP frames
        if self._frame_count % FRAME_SKIP == 0:
            with self._lock:
                self._pending_frame = frame_bgr.copy()

        # Return cached result (zero wait)
        with self._lock:
            return list(self._cached_result)

    def stop(self):
        self._running = False

    # ── Background detection worker ───────────────────────────
    def _detection_worker(self):
        while self._running:
            frame = None
            with self._lock:
                if self._pending_frame is not None:
                    frame = self._pending_frame
                    self._pending_frame = None

            if frame is None:
                time.sleep(0.005)
                continue

            try:
                results = self._detect(frame)
                with self._lock:
                    self._cached_result = results
            except Exception as e:
                print(f"[Engine] Detection error: {e}")

    # ── Core batched inference ────────────────────────────────
    @torch.no_grad()
    def _detect(self, frame_bgr: np.ndarray,
                conf_threshold: float = 0.70) -> List[Target]:
        fh, fw   = frame_bgr.shape[:2]
        regions  = self._get_regions(fw, fh)

        # ── Build batch of all crops in one go ────────────────
        batch_tensors = []
        valid_regions = []
        for (x1, y1, x2, y2) in regions:
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            t = self._preprocess(crop)
            batch_tensors.append(t)
            valid_regions.append((x1, y1, x2, y2))

        if not batch_tensors:
            return []

        # Stack → single batch → ONE forward pass
        batch  = torch.cat(batch_tensors, dim=0).to(self.device)
        if self.use_fp16:
            batch = batch.half()

        logits = self.model(batch)                    # (N, C)
        probs  = torch.softmax(logits.float(), dim=1) # back to fp32

        # ── Parse results ─────────────────────────────────────
        targets = []
        for i, (x1, y1, x2, y2) in enumerate(valid_regions):
            conf, cls_id = probs[i].max(0)
            cls_name     = self.class_names[cls_id.item()]
            conf_val     = conf.item()

            if cls_name in WASTE_CLASSES and conf_val >= conf_threshold:
                targets.append(Target(
                    class_name=cls_name,
                    confidence=conf_val,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    frame_w=fw, frame_h=fh,
                ))

        targets.sort(key=lambda t: t.priority_score, reverse=True)
        return targets

    # ── Fast preprocessing (no PIL, pure numpy+torch) ─────────
    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        # Resize to INFER_SIZE
        resized = cv2.resize(crop_bgr, (INFER_SIZE, INFER_SIZE),
                             interpolation=cv2.INTER_LINEAR)
        # BGR → RGB → float32 [0,1]
        rgb  = resized[:, :, ::-1].astype(np.float32) / 255.0
        t    = torch.from_numpy(rgb).permute(2, 0, 1)  # HWC→CHW
        # Normalise
        t    = (t - INFER_MEAN.view(3,1,1)) / INFER_STD.view(3,1,1)
        return t.unsqueeze(0)   # (1, 3, H, W)

    # ── 3 scan regions (left / centre / right) ────────────────
    def _get_regions(self, fw: int, fh: int):
        h4  = fh // 4
        h34 = 3 * fh // 4
        return [
            (0,       h4, fw,       h34),   # full width centre strip
            (0,       h4, fw // 3,  h34),   # left third
            (fw // 3, h4, 2*fw//3,  h34),   # centre third
            (2*fw//3, h4, fw,       h34),   # right third
        ]


# ═══════════════════════════════════════════════════════════════
# HUD RENDERER
# ═══════════════════════════════════════════════════════════════

STATE_COLORS = {
    BoatState.IDLE:        (100, 100, 100),
    BoatState.APPROACHING: (0,   200, 255),
    BoatState.SLOWING:     (0,   165, 255),
    BoatState.COLLECTING:  (0,   200, 80),
    BoatState.AVOIDING:    (0,   80,  255),
}

STATE_LABELS = {
    BoatState.IDLE:        "IDLE – scanning",
    BoatState.APPROACHING: "APPROACHING target",
    BoatState.SLOWING:     "SLOWING – target close",
    BoatState.COLLECTING:  "COLLECTING waste",
    BoatState.AVOIDING:    "AVOIDING obstacle",
}


def draw_hud(frame, targets, cmd: MotorCommand,
             state: BoatState, fps: float, sim: bool,
             lock=None):
    fh, fw = frame.shape[:2]
    color  = STATE_COLORS.get(state, (150, 150, 150))

    # ── Top status banner ─────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, 60), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    label = STATE_LABELS.get(state, str(state))
    if sim:
        label = "[SIM] " + label
    cv2.putText(frame, label, (12, 38),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.0f}", (fw - 90, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160),
                1, cv2.LINE_AA)

    # ── Dual lock status bars (below main banner) ───────────
    if lock is not None and hasattr(lock, 'oil_lock'):
        ol = lock.oil_lock
        sl = lock.solid_lock

        # Row 1: Oil lock
        cv2.rectangle(frame, (0, 60), (fw, 82), (18, 18, 18), -1)
        oil_txt = f"  OIL   : {ol.status_text}"
        cv2.putText(frame, oil_txt, (8, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    ol.lock_color, 2, cv2.LINE_AA)

        # Row 2: Solid/plastic lock
        cv2.rectangle(frame, (0, 82), (fw, 104), (15, 15, 15), -1)
        sol_txt = f"  SOLID : {sl.status_text}"
        cv2.putText(frame, sol_txt, (8, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    sl.lock_color, 2, cv2.LINE_AA)

        # Active target label top-right
        if lock.active_category != "none":
            act_col = (0, 80, 255) if lock.active_category == "oil" else (0, 200, 255)
            act_txt = f"ACTIVE: {lock.active_category.upper()}"
            cv2.putText(frame, act_txt, (fw - 220, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, act_col, 2, cv2.LINE_AA)

        # Draw locked heading arrow + highlight box
        if lock.is_locked and lock.locked_target is not None:
            lcolor = lock.lock_color
            cx_r   = fw // 2
            cy_r   = int(fh * 0.55)
            tx     = int(cx_r + lock.locked_cx * fw * 0.35)
            ty     = int(cy_r - fh * 0.20)
            cv2.arrowedLine(frame, (cx_r, cy_r), (tx, ty),
                            lcolor, 3, tipLength=0.25)
            lt = lock.locked_target
            cv2.rectangle(frame,
                          (lt.x1 - 6, lt.y1 - 6),
                          (lt.x2 + 6, lt.y2 + 6), lcolor, 3)
            label_cat = "OIL LOCKED" if lt.category == "oil" else "WASTE LOCKED"
            cv2.putText(frame, label_cat,
                        (lt.x1, lt.y1 - 32),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65,
                        lcolor, 2, cv2.LINE_AA)
    # Detection thread indicator
    det_txt = "DET:async" if len(targets) >= 0 else ""
    cv2.putText(frame, det_txt, (fw - 140, fh - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100),
                1, cv2.LINE_AA)

    # ── Motor speed gauges (bottom left) ─────────────────────
    _draw_motor_gauges(frame, cmd, fw, fh, color)

    # ── Compass / direction arrow (bottom centre) ─────────────
    _draw_direction_arrow(frame, cmd, fw, fh, color)

    # ── Target boxes ─────────────────────────────────────────
    for i, t in enumerate(targets):
        tc = (0, 200, 80) if i == 0 else (100, 180, 100)
        cv2.rectangle(frame, (t.x1, t.y1), (t.x2, t.y2), tc, 3)

        # Distance zone tag
        zone_text = f"{t.class_name}  {t.confidence*100:.0f}%  [{t.distance_zone}]"
        cv2.rectangle(frame,
                      (t.x1, t.y1 - 28), (t.x1 + 300, t.y1),
                      tc, -1)
        cv2.putText(frame, zone_text, (t.x1 + 4, t.y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)

        # Distance bar
        bar_len = int(fw * 0.3 * t.area_frac / ZONE_COLLECT)
        bar_len = min(bar_len, int(fw * 0.3))
        cv2.rectangle(frame,
                      (t.x1, t.y2 + 4), (t.x1 + bar_len, t.y2 + 14),
                      tc, -1)

    # ── Centre reticle ────────────────────────────────────────
    cx_frame = fw // 2
    cy_frame = int(fh * 0.55)
    cv2.circle(frame, (cx_frame, cy_frame), 20, (0, 255, 200), 1)
    cv2.line(frame, (cx_frame - 28, cy_frame),
             (cx_frame + 28, cy_frame), (0, 255, 200), 1)
    cv2.line(frame, (cx_frame, cy_frame - 28),
             (cx_frame, cy_frame + 28), (0, 255, 200), 1)

    # ── Serial command preview (bottom right) ─────────────────
    serial_txt = cmd.to_serial().strip()
    cv2.putText(frame, serial_txt,
                (fw - 260, fh - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180),
                1, cv2.LINE_AA)


def _draw_motor_gauges(frame, cmd: MotorCommand,
                       fw: int, fh: int, color: tuple):
    """Left and right motor bars on the bottom-left."""
    x0, y0 = 14, fh - 110
    bar_h   = 90
    bar_w   = 28
    gap     = 14

    for i, (label, speed) in enumerate(
            [("L", cmd.left), ("R", cmd.right)]):
        x = x0 + i * (bar_w + gap)
        # Background
        cv2.rectangle(frame, (x, y0), (x + bar_w, y0 + bar_h),
                      (40, 40, 40), -1)
        # Fill
        fill_h = int(bar_h * speed / 100)
        fill_y = y0 + bar_h - fill_h
        cv2.rectangle(frame, (x, fill_y),
                      (x + bar_w, y0 + bar_h), color, -1)
        # Label
        cv2.putText(frame, f"{label}", (x + 8, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)
        cv2.putText(frame, f"{speed}%",
                    (x - 2, y0 + bar_h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 200, 200), 1)


def _draw_direction_arrow(frame, cmd: MotorCommand,
                          fw: int, fh: int, color: tuple):
    """Arrow showing boat heading direction."""
    cx = fw // 2
    cy = fh - 55
    r  = 40

    cv2.circle(frame, (cx, cy), r + 4, (30, 30, 30), -1)
    cv2.circle(frame, (cx, cy), r + 4, (60, 60, 60), 2)

    avg   = (cmd.left + cmd.right) / 2
    diff  = cmd.right - cmd.left   # positive = turn right
    angle = math.atan2(diff, avg)  # radians from vertical

    # Arrow tip
    tip_x = int(cx + (r - 6) * math.sin(angle))
    tip_y = int(cy - (r - 6) * math.cos(angle))

    if avg > 5:
        cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y),
                        color, 3, tipLength=0.35)
    else:
        cv2.putText(frame, "■", (cx - 8, cy + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (80, 80, 80), 2)


# ═══════════════════════════════════════════════════════════════
# MAIN BOAT CONTROLLER
# ═══════════════════════════════════════════════════════════════

class BoatController:
    def __init__(self, args):
        # Device
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto" else torch.device(args.device))
        print(f"[Boat] Device: {self.device}")

        # Detection engine
        weights = (Path(args.weights) if args.weights
                   else config.BEST_WEIGHTS)
        self.engine = DetectionEngine(weights, self.device)

        # Speed controller
        self.speed_ctrl = SpeedController()

        # Serial interface
        self.serial = SerialInterface(
            port     = args.port,
            baud     = args.baud,
            simulate = args.simulate,
        )

        # State
        self.state            = BoatState.IDLE
        self.current_target   : Optional[Target] = None
        self.conf_threshold   = args.conf
        self.collecting_timer = 0.0

        # Dual target lock (oil + solid/plastic independent channels)
        self.lock = DualTargetLock()

        # Log
        self._log: deque = deque(maxlen=200)

    def run(self, source):
        try:
            src = int(source)
        except ValueError:
            src = source

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {source}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        writer = None
        if hasattr(self, '_save') and self._save:
            out_p  = str(config.RESULTS_DIR / "boat_output.avi")
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(
                out_p, cv2.VideoWriter_fourcc(*"XVID"), 30, (W, H))

        print("\n[Boat] System active. Press Q to quit.\n")
        fps_cnt, fps_val = 0, 0.0
        t0 = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ── Detection ─────────────────────────────────────
            targets = self.engine.get_targets(
                frame, self.conf_threshold)

            # ── Target lock update ───────────────────────
            primary = self.lock.update(targets)

            # ── State machine ─────────────────────────────────
            cmd, self.state = self._state_machine(primary, frame)

            # ── Send to motors ────────────────────────────────
            self.serial.send_motor(cmd)

            # ── Log ───────────────────────────────────────────
            self._log.append({
                "t"     : time.time(),
                "state" : self.state.name,
                "target": primary.class_name if primary else None,
                "zone"  : primary.distance_zone if primary else None,
                "L"     : cmd.left,
                "R"     : cmd.right,
            })

            # ── HUD ───────────────────────────────────────────
            fps_cnt += 1
            if (el := time.time() - t0) >= 1.0:
                fps_val = fps_cnt / el
                fps_cnt = 0; t0 = time.time()

            draw_hud(frame, targets, cmd,
                     self.state, fps_val,
                     self.serial.simulate,
                     lock=self.lock)

            cv2.imshow("Autonomous Boat Controller  –  Q to quit", frame)
            if writer:
                writer.write(frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

        # ── Shutdown ──────────────────────────────────────────
        self.engine.stop()
        self.serial.send_motor(MotorCommand(0, 0, "shutdown"))
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        self.serial.close()
        self._save_log()
        print("[Boat] Shutdown complete.")

    def _state_machine(self, target: Optional[Target],
                       frame: np.ndarray
                       ) -> Tuple[MotorCommand, BoatState]:
        """
        State machine logic:

        IDLE        → APPROACHING   (target detected)
        APPROACHING → SLOWING       (target gets close)
        SLOWING     → COLLECTING    (target in range)
        COLLECTING  → IDLE          (after collect timer)
        """
        if target is None:
            self.speed_ctrl.pid.reset()
            return MotorCommand(0, 0, "idle"), BoatState.IDLE

        zone = target.distance_zone

        # Trigger collection
        if zone == "COLLECT":
            if self.collecting_timer == 0:
                self.collecting_timer = time.time()
                print(f"[Boat] COLLECTING: {target.class_name} "
                      f"(category: {target.category})")
            elif time.time() - self.collecting_timer > 3.0:
                self.collecting_timer = 0.0
                # Release this lock → boat searches for remaining targets
                if hasattr(self.lock, 'release_active'):
                    self.lock.release_active()
                    print(f"[Boat] Collection done → searching next target")
            return MotorCommand(0, 0, "in collection range"), BoatState.COLLECTING

        self.collecting_timer = 0.0
        cmd, state = self.speed_ctrl.compute(target)
        return cmd, state

    def _save_log(self):
        log_path = config.RESULTS_DIR / "boat_log.json"
        with open(log_path, "w") as f:
            json.dump(list(self._log), f, indent=2)
        print(f"[Boat] Log saved → {log_path}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description="Autonomous Waste-Collection Boat Controller")
    ap.add_argument("--source",   default="0",
                    help="Camera source: 0=webcam, or video path")
    ap.add_argument("--weights",  default=None,
                    help="CNN weights .pth (default: best checkpoint)")
    ap.add_argument("--conf",     type=float, default=0.72,
                    help="Detection confidence threshold")
    ap.add_argument("--port",     default=None,
                    help="Serial port for Arduino e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baud",     type=int, default=115200)
    ap.add_argument("--simulate", action="store_true",
                    help="Simulate motors (no serial hardware needed)")
    ap.add_argument("--save",     action="store_true")
    ap.add_argument("--device",   default="auto")
    args = ap.parse_args()

    print("=" * 60)
    print("  Autonomous Waste-Collection Boat")
    print(f"  Source   : {args.source}")
    print(f"  Port     : {args.port or 'simulation'}")
    print(f"  Simulate : {args.simulate or args.port is None}")
    print("=" * 60)

    controller = BoatController(args)
    controller._save = args.save
    controller.run(args.source)


if __name__ == "__main__":
    main()