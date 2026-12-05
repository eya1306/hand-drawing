"""
Air Draw — draw on screen with your hand using your webcam.

Gestures
--------
  Index finger up             -> DRAW
  Index + middle finger up    -> MOVE / SELECT (hover a toolbar button to pick it)
  Anything else (fist, palm)  -> pause (pen lifted)

Keyboard
--------
  c  clear canvas        s  save drawing (PNG)
  w  toggle whiteboard   +/-  brush size
  q / Esc  quit

Requires: opencv-python, mediapipe (Tasks API, 0.10.x)
"""

import argparse
import os
import time
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

TOOLBAR_HEIGHT = 90
DWELL_SECONDS = 0.35        # how long to hover a button before it triggers
SMOOTHING = 0.5             # 0 = no smoothing, closer to 1 = smoother but laggier
ERASER_SCALE = 4            # eraser is this many times thicker than the brush

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class Button:
    label: str
    x1: int
    x2: int
    color: tuple  # BGR; None for action buttons
    action: str   # "color", "eraser", "clear", "save"


# ---------------------------------------------------------------------------
# Gesture helpers
# ---------------------------------------------------------------------------
def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def fingers_up(lm):
    """Return [thumb, index, middle, ring, pinky] as booleans.

    Fingers count as 'up' when the tip is above the middle (PIP) joint.
    The thumb is 'up' when its tip is further from the pinky base than
    its IP joint — this works for both left and right hands.
    """
    thumb = _dist(lm[THUMB_TIP], lm[PINKY_MCP]) > _dist(lm[THUMB_IP], lm[PINKY_MCP]) * 1.15
    index = lm[INDEX_TIP].y < lm[INDEX_PIP].y
    middle = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring = lm[RING_TIP].y < lm[RING_PIP].y
    pinky = lm[PINKY_TIP].y < lm[PINKY_PIP].y
    return [thumb, index, middle, ring, pinky]


def detect_mode(lm):
    _, index, middle, ring, pinky = fingers_up(lm)
    if index and not middle and not ring and not pinky:
        return "draw"
    if index and middle and not ring and not pinky:
        return "select"
    return "idle"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class AirDraw:
    PALETTE = [
        ("Red", (60, 60, 255)),
        ("Orange", (0, 150, 255)),
        ("Yellow", (0, 230, 255)),
        ("Green", (80, 220, 80)),
        ("Blue", (255, 140, 40)),
        ("Purple", (220, 80, 180)),
        ("White", (255, 255, 255)),
    ]

    def __init__(self, width, height, save_dir="drawings"):
        self.w, self.h = width, height
        self.canvas = np.zeros((height, width, 3), np.uint8)
        self.color = self.PALETTE[0][1]
        self.tool = "brush"          # "brush" or "eraser"
        self.brush = 8
        self.whiteboard = False
        self.save_dir = save_dir

        self.prev_pt = None          # last drawn point (for continuous lines)
        self.last_mode = "none"
        self.smooth_pt = None        # smoothed fingertip position
        self.hover_btn = None
        self.hover_start = 0.0
        self.flash_msg, self.flash_until = "", 0.0

        self.buttons = self._layout_buttons()

    # ---- toolbar ---------------------------------------------------------
    def _layout_buttons(self):
        items = [(n, c, "color") for n, c in self.PALETTE]
        items += [("Eraser", None, "eraser"), ("Clear", None, "clear"), ("Save", None, "save")]
        gap = 8
        bw = (self.w - gap * (len(items) + 1)) // len(items)
        buttons, x = [], gap
        for label, color, action in items:
            buttons.append(Button(label, x, x + bw, color, action))
            x += bw + gap
        return buttons

    def _button_at(self, x, y):
        if y > TOOLBAR_HEIGHT:
            return None
        for b in self.buttons:
            if b.x1 <= x <= b.x2:
                return b
        return None

    def _trigger(self, b):
        if b.action == "color":
            self.color, self.tool = b.color, "brush"
        elif b.action == "eraser":
            self.tool = "eraser"
        elif b.action == "clear":
            self.clear()
        elif b.action == "save":
            self.save()

    # ---- actions ---------------------------------------------------------
    def clear(self):
        self.canvas[:] = 0
        self.flash("Canvas cleared")

    def save(self):
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, time.strftime("drawing_%Y%m%d_%H%M%S.png"))
        img = self.canvas.copy()
        img[~self.canvas.any(axis=2)] = 255   # empty pixels -> white paper
        cv2.imwrite(path, img)
        self.flash(f"Saved {path}")
        return path

    def flash(self, msg, secs=1.5):
        self.flash_msg, self.flash_until = msg, time.time() + secs

    # ---- per-frame update ------------------------------------------------
    def update(self, landmarks, now=None):
        """Update drawing state from one hand's landmarks (or None)."""
        now = time.time() if now is None else now
        if landmarks is None:
            self.prev_pt = self.smooth_pt = None
            self.hover_btn = None
            self.last_mode = "none"
            return "none", None

        mode = detect_mode(landmarks)
        tip = landmarks[INDEX_TIP]
        raw = np.array([tip.x * self.w, tip.y * self.h])
        # Reset smoothing when a stroke starts, so the pen doesn't "slide"
        # in from where the finger was in the previous mode.
        if self.smooth_pt is None or (mode == "draw" and self.last_mode != "draw"):
            self.smooth_pt = raw
        else:
            self.smooth_pt = SMOOTHING * self.smooth_pt + (1 - SMOOTHING) * raw
        x, y = int(self.smooth_pt[0]), int(self.smooth_pt[1])

        if mode == "select":
            self.prev_pt = None
            b = self._button_at(x, y)
            if b is not self.hover_btn:
                self.hover_btn, self.hover_start = b, now
            elif b is not None and now - self.hover_start >= DWELL_SECONDS:
                self._trigger(b)
                self.hover_start = now + 10  # don't repeat until finger leaves
        elif mode == "draw" and y > TOOLBAR_HEIGHT:
            self.hover_btn = None
            if self.prev_pt is not None:
                if self.tool == "eraser":
                    cv2.line(self.canvas, self.prev_pt, (x, y), (0, 0, 0), self.brush * ERASER_SCALE)
                else:
                    cv2.line(self.canvas, self.prev_pt, (x, y), self.color, self.brush, cv2.LINE_AA)
            self.prev_pt = (x, y)
        else:
            self.prev_pt = None
            self.hover_btn = None

        self.last_mode = mode
        return mode, (x, y)

    # ---- rendering -------------------------------------------------------
    def render(self, frame, landmarks, mode, pt, now=None):
        now = time.time() if now is None else now
        if self.whiteboard:
            out = np.full_like(frame, 255)
        else:
            out = (frame * 0.85).astype(np.uint8)   # dim camera slightly so ink pops

        mask = self.canvas.any(axis=2)
        out[mask] = self.canvas[mask]

        if landmarks is not None and not self.whiteboard:
            self._draw_skeleton(out, landmarks)

        self._draw_toolbar(out, now)

        if pt is not None:
            x, y = pt
            if mode == "draw":
                r = self.brush * ERASER_SCALE // 2 if self.tool == "eraser" else max(self.brush // 2, 3)
                ink = (200, 200, 200) if self.tool == "eraser" else self.color
                cv2.circle(out, (x, y), r + 2, (0, 0, 0), 2)
                cv2.circle(out, (x, y), r, ink, -1 if self.tool == "brush" else 2)
            elif mode == "select":
                cv2.circle(out, (x, y), 14, (255, 255, 255), 2)

        status = f"{mode.upper():6}  tool: {self.tool}  size: {self.brush}   [c]lear [s]ave [w]hiteboard [+/-] [q]uit"
        cv2.rectangle(out, (0, self.h - 36), (self.w, self.h), (30, 30, 30), -1)
        cv2.putText(out, status, (10, self.h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if now < self.flash_until:
            (tw, th), _ = cv2.getTextSize(self.flash_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cx = (self.w - tw) // 2
            cv2.rectangle(out, (cx - 12, 110), (cx + tw + 12, 120 + th + 12), (30, 30, 30), -1)
            cv2.putText(out, self.flash_msg, (cx, 120 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def _draw_toolbar(self, out, now):
        bar = out[:TOOLBAR_HEIGHT]
        bar[:] = (bar * 0.35).astype(np.uint8)
        for b in self.buttons:
            y1, y2 = 10, TOOLBAR_HEIGHT - 10
            active = (b.action == "color" and self.tool == "brush" and b.color == self.color) or \
                     (b.action == "eraser" and self.tool == "eraser")
            fill = b.color if b.color else (70, 70, 70)
            cv2.rectangle(out, (b.x1, y1), (b.x2, y2), fill, -1)
            if active:
                cv2.rectangle(out, (b.x1 - 3, y1 - 3), (b.x2 + 3, y2 + 3), (255, 255, 255), 3)
            if b.color is None:
                (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.putText(out, b.label, ((b.x1 + b.x2 - tw) // 2, (y1 + y2 + th) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if b is self.hover_btn:
                p = min(max((now - self.hover_start) / DWELL_SECONDS, 0), 1)
                cv2.rectangle(out, (b.x1, y2 - 6), (b.x1 + int((b.x2 - b.x1) * p), y2), (255, 255, 255), -1)

    def _draw_skeleton(self, out, lm):
        pts = [(int(p.x * self.w), int(p.y * self.h)) for p in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, 3, (0, 200, 255), -1)


# ---------------------------------------------------------------------------
# MediaPipe setup
# ---------------------------------------------------------------------------
def ensure_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print("Downloading hand landmark model (~7 MB)...")
        urllib.request.urlretrieve(MODEL_URL, path)
        print("Saved to", path)
    return path


def create_detector(model_path):
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Draw in the air with your hand.")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    import mediapipe as mp

    detector = create_detector(ensure_model())

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Could not open camera {args.camera}. Try --camera 1")
    h, w = frame.shape[:2]

    app = AirDraw(w, h)
    win = "Air Draw"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t0 = time.monotonic()
    last_ts = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror so it feels like a mirror

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - t0) * 1000)
        ts = max(ts, last_ts + 1)  # timestamps must strictly increase
        last_ts = ts
        result = detector.detect_for_video(mp_image, ts)

        lm = result.hand_landmarks[0] if result.hand_landmarks else None
        mode, pt = app.update(lm)
        cv2.imshow(win, app.render(frame, lm, mode, pt))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            app.clear()
        elif key == ord("s"):
            app.save()
        elif key == ord("w"):
            app.whiteboard = not app.whiteboard
        elif key in (ord("+"), ord("=")):
            app.brush = min(app.brush + 2, 60)
        elif key in (ord("-"), ord("_")):
            app.brush = max(app.brush - 2, 2)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
