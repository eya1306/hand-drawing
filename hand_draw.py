"""
Air Board: a hand-tracked whiteboard for teaching and online meetings.

Draw on a clean board with your finger, then share the window in
Zoom / Google Meet / Teams, or publish it as a virtual webcam (--virtual-cam).

Gestures ("point" mode, the default)
------------------------------------
  Index finger up             -> DRAW
  Index + middle finger up    -> MOVE (pen lifted)
  Fist / open hand            -> PAUSE
  Hold the cursor on a toolbar button for a moment to press it.

Gestures ("pinch" mode: --pinch or key G)
-----------------------------------------
  Pinch thumb + index         -> DRAW
  Index up, not pinching      -> MOVE
  Fist                        -> PAUSE

The mouse works too: click toolbar buttons, drag on the board to draw.
Press H in the app for every keyboard shortcut.
"""

import argparse
import glob
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field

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

TOOLBAR_H = 84
STATUS_H = 30
DWELL_S = 0.45              # hover time that presses a toolbar button
DWELL_CLEAR_S = 1.0         # "Clear" needs a longer hover
SIZES = [2, 4, 6, 9, 13, 18, 26]
ERASER_SCALE = 4            # eraser is this many times thicker than the pen
MARKER_SCALE = 3            # highlighter is this many times thicker than the pen
MARKER_OPACITY = 0.38
LASER_TRAIL_S = 0.45

# A finger is "extended" when its middle and end joints are nearly straight:
# total bend (degrees) at the PIP + DIP joints, measured in 3D so it doesn't
# matter how the hand is rotated. Two thresholds give hysteresis so a relaxed,
# half-bent finger doesn't flicker between states.
BEND_ON, BEND_OFF = 50, 80
# Pinch = thumb tip to index tip distance, relative to palm size.
PINCH_ON, PINCH_OFF = 0.30, 0.45
# Frames a new gesture must persist before it takes effect. Short for
# pen-down (responsive), longer for pen-up/hand-lost (no broken strokes).
CONFIRM_FRAMES = {"draw": 2, "hover": 3, "pause": 3, "none": 6}

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP = 9

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# BGR. None = "Ink": black on light boards, white on dark boards.
PALETTE = [
    ("Ink", None),
    ("Red", (48, 48, 225)),
    ("Blue", (215, 120, 25)),
    ("Green", (70, 165, 40)),
    ("Orange", (20, 140, 250)),
    ("Purple", (170, 60, 150)),
]
TOOLS = ["pen", "marker", "line", "arrow", "rect", "ellipse", "laser", "eraser"]
TOOL_LABELS = {"pen": "Pen", "marker": "Marker", "line": "Line", "arrow": "Arrow",
               "rect": "Box", "ellipse": "Circle", "laser": "Laser", "eraser": "Eraser"}
TOOL_KEYS = {"p": "pen", "m": "marker", "l": "line", "a": "arrow",
             "r": "rect", "o": "ellipse", "k": "laser", "e": "eraser"}
ACTIONS = [("size", "Size"), ("undo", "Undo"), ("redo", "Redo"), ("clear", "Clear"),
           ("board", "Board"), ("prev", "Prev"), ("next", "Next"), ("save", "Save")]
FREEHAND = ("pen", "marker", "eraser")
SHAPES = ("line", "arrow", "rect", "ellipse")

BACKGROUNDS = ["White", "Grid", "Ruled", "Chalkboard", "Dark", "Camera"]
DARK_BACKGROUNDS = ("Chalkboard", "Dark", "Camera")

# UI colors (BGR)
UI_BAR = (40, 36, 34)
UI_BTN = (58, 54, 51)
UI_BTN_HOVER = (82, 76, 72)
UI_TEXT = (215, 215, 215)
UI_ACCENT = (255, 165, 50)
STATE_COLORS = {"draw": (90, 210, 90), "hover": (255, 180, 60), "pause": (150, 150, 150), "none": (90, 90, 90)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Signal filtering and gestures
# ---------------------------------------------------------------------------
class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al. 2012).

    Strong smoothing when the hand moves slowly (kills jitter), little
    smoothing when it moves fast (no lag). Works on 2D pixel positions.
    """

    def __init__(self, min_cutoff=1.2, beta=0.006, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * float(np.linalg.norm(self.dx)), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def finger_bend(joints):
    """Total bend in degrees at the PIP and DIP joints (MCP, PIP, DIP, TIP).

    ~0-30 for a straight finger, 150+ for one curled into a fist.
    """
    v = np.diff(joints, axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    cos = np.clip((v[:-1] * v[1:]).sum(axis=1), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).sum())


class GestureReader:
    FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
               "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}

    def __init__(self, pinch=False):
        self.pinch = pinch
        self.reset()

    def reset(self):
        self.extended = dict.fromkeys(self.FINGERS, False)
        self.pinched = False

    def read(self, world):
        """world: (21, 3) landmarks in metres. Returns draw / hover / pause."""
        for name, ids in self.FINGERS.items():
            bend = finger_bend(world[list(ids)])
            self.extended[name] = bend < (BEND_OFF if self.extended[name] else BEND_ON)
        ext = self.extended

        if self.pinch:
            palm = np.linalg.norm(world[MIDDLE_MCP] - world[WRIST]) + 1e-6
            gap = np.linalg.norm(world[THUMB_TIP] - world[INDEX_TIP]) / palm
            self.pinched = gap < (PINCH_OFF if self.pinched else PINCH_ON)
            if self.pinched:
                return "draw"
            return "hover" if ext["index"] else "pause"

        if ext["index"] and not ext["middle"]:
            return "draw"
        if ext["index"] and ext["middle"] and not ext["ring"]:
            return "hover"
        return "pause"


class Debouncer:
    """A gesture only takes effect after it has been seen for a few frames."""

    def __init__(self):
        self.state, self._cand, self._n = "none", None, 0

    def update(self, raw):
        if raw == self.state:
            self._cand = None
        else:
            if raw != self._cand:
                self._cand, self._n = raw, 0
            self._n += 1
            if self._n >= CONFIRM_FRAMES[raw]:
                self.state, self._cand = raw, None
        return self.state


# ---------------------------------------------------------------------------
# Strokes and pages
# ---------------------------------------------------------------------------
SHIFT = 3                      # sub-pixel precision for OpenCV drawing
ONE = 1 << SHIFT


@dataclass
class Stroke:
    kind: str                  # pen, marker, line, arrow, rect, ellipse, eraser, clear
    color: tuple = None        # BGR, or None for auto ink
    size: int = 6
    pts: list = field(default_factory=list)


def thickness(s):
    if s.kind == "marker":
        return s.size * MARKER_SCALE
    if s.kind == "eraser":
        return max(s.size * ERASER_SCALE, 16)
    return s.size


def smooth_path(pts, k=6):
    """Catmull-Rom spline through the points, so curves look like curves."""
    if len(pts) < 3:
        return pts
    p = np.vstack([pts[:1], pts, pts[-1:]])
    p0, p1, p2, p3 = p[:-3, None], p[1:-2, None], p[2:-1, None], p[3:, None]
    t = np.linspace(0, 1, k, endpoint=False, dtype=np.float32)[None, :, None]
    seg = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    return np.vstack([seg.reshape(-1, 2), pts[-1:]])


def _ip(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


def stroke_mask(s, w, h):
    """Render a stroke's coverage as an anti-aliased mask cropped to its bbox.

    Returns (mask, (x0, y0)) or None if the stroke is off the page.
    """
    t = thickness(s)
    pts = np.asarray(s.pts, np.float32)
    path = smooth_path(pts) if s.kind in ("pen", "marker") else pts
    head = max(14, t * 4) if s.kind == "arrow" else 0
    pad = t / 2 + head + 3
    x0, y0 = max(int(path[:, 0].min() - pad), 0), max(int(path[:, 1].min() - pad), 0)
    x1, y1 = min(int(path[:, 0].max() + pad) + 1, w), min(int(path[:, 1].max() + pad) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local = path - (x0, y0)
    P = [_ip(p * ONE) for p in local]
    aa = cv2.LINE_AA

    if s.kind in FREEHAND:
        if len(P) == 1 or np.ptp(local, axis=0).max() < 0.5:
            cv2.circle(m, P[0], max(int(t / 2 * ONE), ONE), 255, -1, aa, SHIFT)
        else:
            cv2.polylines(m, [np.array(P, np.int32)], False, 255, t, aa, SHIFT)
    elif s.kind == "line":
        cv2.line(m, P[0], P[-1], 255, t, aa, SHIFT)
    elif s.kind == "arrow":
        a, b = local[0], local[-1]
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1:
            return None
        u = d / length
        n = np.array([-u[1], u[0]])
        hl = min(head, length * 0.6)
        base = b - u * hl
        cv2.line(m, P[0], _ip(base * ONE), 255, t, aa, SHIFT)
        tri = np.array([_ip(b * ONE), _ip((base + n * hl * 0.55) * ONE),
                        _ip((base - n * hl * 0.55) * ONE)], np.int32)
        cv2.fillPoly(m, [tri], 255, aa, SHIFT)
    elif s.kind == "rect":
        cv2.rectangle(m, P[0], P[-1], 255, t, aa, SHIFT)
    elif s.kind == "ellipse":
        c = (local[0] + local[-1]) / 2
        ax = np.abs(local[-1] - local[0]) / 2
        cv2.ellipse(m, _ip(c * ONE), _ip(ax * ONE), 0, 0, 360, 255, t, aa, SHIFT)
    return m, (x0, y0)


def paint(ink, alpha, s, auto_color):
    """Composite a stroke onto a page's ink layer (straight-alpha 'over')."""
    if s.kind == "clear":
        ink[:] = 0
        alpha[:] = 0
        return
    r = stroke_mask(s, alpha.shape[1], alpha.shape[0])
    if r is None:
        return
    mask, (x0, y0) = r
    h, w = mask.shape
    opacity = MARKER_OPACITY if s.kind == "marker" else 1.0
    m = mask.astype(np.float32) * (opacity / 255.0)
    a = alpha[y0:y0 + h, x0:x0 + w]
    if s.kind == "eraser":
        a *= 1.0 - m
        return
    keep = a * (1.0 - m)
    na = m + keep
    roi = ink[y0:y0 + h, x0:x0 + w]
    color = np.array(s.color or auto_color, np.float32)
    nc = (color * m[..., None] + roi.astype(np.float32) * keep[..., None]) / np.maximum(na, 1e-6)[..., None]
    roi[:] = np.clip(nc + 0.5, 0, 255).astype(np.uint8)
    a[:] = na


def blend_onto(img, s, auto_color):
    """Draw a stroke directly onto an image (used for the live preview)."""
    r = stroke_mask(s, img.shape[1], img.shape[0])
    if r is None:
        return
    mask, (x0, y0) = r
    h, w = mask.shape
    opacity = MARKER_OPACITY if s.kind == "marker" else 1.0
    m = (mask.astype(np.float32) * (opacity / 255.0))[..., None]
    roi = img[y0:y0 + h, x0:x0 + w]
    color = np.array(s.color or auto_color, np.float32)
    roi[:] = (roi * (1.0 - m) + color * m + 0.5).astype(np.uint8)


class Page:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.strokes, self.redo_stack = [], []
        self.ink = np.zeros((h, w, 3), np.uint8)
        self.alpha = np.zeros((h, w), np.float32)
        self.auto = None
        self.version = 0

    @property
    def empty(self):
        return not np.any(self.alpha > 0.02)

    def ensure(self, auto):
        if self.auto != auto:
            self.rebuild(auto)

    def rebuild(self, auto):
        self.ink[:] = 0
        self.alpha[:] = 0
        self.auto = auto
        start = 0
        for i, s in enumerate(self.strokes):
            if s.kind == "clear":
                start = i + 1
        for s in self.strokes[start:]:
            paint(self.ink, self.alpha, s, auto)
        self.version += 1

    def add(self, s, auto, already_painted=False):
        self.ensure(auto)
        self.strokes.append(s)
        self.redo_stack.clear()
        if not already_painted:
            paint(self.ink, self.alpha, s, auto)
        self.version += 1

    def paint_live(self, s, auto):
        """Paint part of a stroke that's still in progress (eraser)."""
        self.ensure(auto)
        paint(self.ink, self.alpha, s, auto)
        self.version += 1

    def undo(self, auto):
        if not self.strokes:
            return False
        self.redo_stack.append(self.strokes.pop())
        self.rebuild(auto)
        return True

    def redo(self, auto):
        if not self.redo_stack:
            return False
        self.ensure(auto)
        s = self.redo_stack.pop()
        self.strokes.append(s)
        paint(self.ink, self.alpha, s, auto)
        self.version += 1
        return True


def make_background(name, w, h):
    if name in ("White", "Grid", "Ruled"):
        img = np.full((h, w, 3), 252, np.uint8)
        if name == "Grid":
            for i, x in enumerate(range(0, w, 40)):
                cv2.line(img, (x, 0), (x, h), (215, 205, 195) if i % 5 == 0 else (236, 230, 224), 1)
            for i, y in enumerate(range(0, h, 40)):
                cv2.line(img, (0, y), (w, y), (215, 205, 195) if i % 5 == 0 else (236, 230, 224), 1)
        elif name == "Ruled":
            for y in range(88, h, 44):
                cv2.line(img, (0, y), (w, y), (232, 205, 170), 1, cv2.LINE_AA)
            cv2.line(img, (100, 0), (100, h), (170, 170, 240), 1, cv2.LINE_AA)
        return img
    if name == "Chalkboard":
        img = np.empty((h, w, 3), np.uint8)
        img[:] = (52, 72, 44)
        noise = np.random.default_rng(1).normal(0, 3.0, (h, w, 1))
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    img = np.empty((h, w, 3), np.uint8)       # Dark
    img[:] = (38, 34, 32)
    for y in range(20, h, 40):
        for x in range(20, w, 40):
            cv2.circle(img, (x, y), 1, (78, 72, 68), -1)
    return img


# ---------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------
def put_text(img, text, org, scale=0.5, color=UI_TEXT, thick=1, center=False):
    if center:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        org = (org[0] - tw / 2, org[1])
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def rounded_rect(img, p0, p1, r, color, thickness=-1):
    (x0, y0), (x1, y1) = p0, p1
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for c in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
        return
    aa = cv2.LINE_AA
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, thickness, aa)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, thickness, aa)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, thickness, aa)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, thickness, aa)
    cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, thickness, aa)
    cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, thickness, aa)
    cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, thickness, aa)
    cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, thickness, aa)


def draw_skeleton(img, pts, color, thick=2):
    pts = [_ip(p) for p in pts]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, thick, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, thick + 1, (255, 255, 255), -1, cv2.LINE_AA)


def draw_icon(img, name, cx, cy, s, col, extra=None):
    aa = cv2.LINE_AA
    P = lambda dx, dy: (int(round(cx + dx * s)), int(round(cy + dy * s)))  # noqa: E731
    if name == "pen":
        pts = np.array([P(-1, .4), P(-.5, -.45), P(0, .4), P(.5, -.45), P(1, .3)], np.int32)
        cv2.polylines(img, [pts], False, col, 2, aa)
    elif name == "marker":
        cv2.line(img, P(-.9, .35), P(.9, -.35), (60, 210, 240), max(int(s * .55), 4), aa)
    elif name == "line":
        cv2.line(img, P(-1, .6), P(1, -.6), col, 2, aa)
    elif name == "arrow":
        cv2.arrowedLine(img, P(-1, .6), P(1, -.6), col, 2, aa, tipLength=0.35)
    elif name == "rect":
        cv2.rectangle(img, P(-1, -.6), P(1, .6), col, 2, aa)
    elif name == "ellipse":
        cv2.ellipse(img, P(0, 0), (int(s), int(s * .65)), 0, 0, 360, col, 2, aa)
    elif name == "laser":
        cv2.circle(img, P(0, 0), int(s * .7), (70, 70, 255), 1, aa)
        cv2.circle(img, P(0, 0), int(s * .35), (70, 70, 255), -1, aa)
    elif name == "eraser":
        box = cv2.boxPoints(((cx, cy), (2 * s, s * .9), -30)).astype(np.int32)
        cv2.fillPoly(img, [box], (190, 175, 245), aa)
        cv2.polylines(img, [box], True, col, 1, aa)
    elif name == "size":
        cv2.circle(img, P(0, 0), max(1, min(int(extra / 2), int(s))), col, -1, aa)
    elif name in ("undo", "redo"):
        sign = -1 if name == "undo" else 1
        cv2.ellipse(img, P(0, .25), (int(s * .75), int(s * .6)), 0, 180, 360, col, 2, aa)
        tip = P(sign * .75, .25)
        tri = np.array([(tip[0] - 5, tip[1] - 1), (tip[0] + 5, tip[1] - 1), (tip[0], tip[1] + 6)], np.int32)
        cv2.fillPoly(img, [tri], col, aa)
    elif name == "clear":
        cv2.rectangle(img, P(-.55, -.35), P(.55, .85), col, 2, aa)
        cv2.line(img, P(-.85, -.55), P(.85, -.55), col, 2, aa)
        cv2.rectangle(img, P(-.25, -.8), P(.25, -.55), col, 1, aa)
    elif name == "board":
        cv2.rectangle(img, P(-1, -.65), P(1, .65), extra, -1)
        cv2.rectangle(img, P(-1, -.65), P(1, .65), col, 1, aa)
    elif name in ("prev", "next"):
        sign = -1 if name == "prev" else 1
        tri = np.array([P(sign * .7, 0), P(-sign * .45, -.6), P(-sign * .45, .6)], np.int32)
        cv2.fillPoly(img, [tri], col, aa)
    elif name == "save":
        cv2.arrowedLine(img, P(0, -.8), P(0, .35), col, 2, aa, tipLength=0.4)
        cv2.polylines(img, [np.array([P(-.8, .2), P(-.8, .75), P(.8, .75), P(.8, .2)], np.int32)],
                      False, col, 2, aa)


@dataclass
class Button:
    kind: str          # color / tool / action
    value: object
    label: str
    x0: int
    x1: int
    y0: int
    y1: int


def layout_toolbar(width):
    groups = [
        [("color", i, name) for i, (name, _) in enumerate(PALETTE)],
        [("tool", t, TOOL_LABELS[t]) for t in TOOLS],
        [("action", a, label) for a, label in ACTIONS],
    ]
    n = sum(len(g) for g in groups)
    margin, gap, group_gap = 10, 4, 18
    bw = (width - 2 * margin - group_gap * (len(groups) - 1) - gap * (n - len(groups))) / n
    buttons, x = [], float(margin)
    for g in groups:
        for kind, value, label in g:
            buttons.append(Button(kind, value, label, int(x), int(x + bw), 8, TOOLBAR_H - 8))
            x += bw + gap
        x += group_gap - gap
    return buttons


# ---------------------------------------------------------------------------
# Camera (background thread, always hands out the newest frame)
# ---------------------------------------------------------------------------
class Camera:
    def __init__(self, index, width, height, fps=30):
        if sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        elif os.name == "nt":
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {index}. Is another app using it? Try --camera 1")
        # MJPG lets most USB webcams deliver 720p at 30 fps (raw YUYV often can't).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        frame = None
        for _ in range(30):
            ok, frame = cap.read()
            if ok:
                break
            time.sleep(0.05)
        else:
            cap.release()
            raise SystemExit(f"Camera {index} opened but sends no frames. "
                             "Close other apps using it (Zoom, Meet, another Air Board), or try --camera 1")

        self.cap, self.frame, self.seq, self.fps = cap, frame, 1, 0.0
        self.shape = frame.shape
        self._cond = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        t0, n = time.monotonic(), 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self.frame, self.seq = frame, self.seq + 1
                self._cond.notify_all()
            n += 1
            if time.monotonic() - t0 >= 1.0:
                self.fps, t0, n = n / (time.monotonic() - t0), time.monotonic(), 0

    def read(self, after_seq, timeout=0.1):
        """Wait for a frame newer than after_seq. Returns (frame, seq)."""
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after_seq, timeout)
            return self.frame, self.seq

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------
class AirBoard:
    def __init__(self, width=1280, height=720, margin=0.12, pinch=False, smooth=1.0,
                 background="White", save_root="drawings"):
        self.W, self.H = width, height
        self.win_h = TOOLBAR_H + height + STATUS_H
        self.margin = margin
        self.win = "Air Board"

        self.pages, self.pi = [Page(width, height)], 0
        self.bg_i = BACKGROUNDS.index(background)
        self._bg_cache = {}
        self._view_key, self._view = None, None

        self.color_i, self.tool, self.size_i = 0, "pen", 2
        self.active = None                  # stroke being drawn
        self.laser = deque()

        self.buttons = layout_toolbar(width)
        self.hover_btn, self.hover_t0, self.hover_fired = None, 0.0, False

        self.gestures = GestureReader(pinch)
        self.debounce = Debouncer()
        self.filter = OneEuroFilter(min_cutoff=1.2 / max(smooth, 0.05), beta=0.006)
        self.raw_state, self.state = "none", "none"
        self.cursor = None                  # window coords
        self.hand = None                    # (21, 2) normalized image coords
        self.lost_since = 0.0
        self.mouse_down = False

        self.show_pip, self.fullscreen = True, False
        self.help_until = time.monotonic() + 12
        self.toast_msg, self.toast_until = "", 0.0
        self.fps = self.cam_fps = 0.0
        self.cam_brightness = 255.0
        self.save_root = save_root
        self.session_dir = os.path.join(save_root, time.strftime("%Y-%m-%d_%H-%M-%S"))

    # ---- properties --------------------------------------------------------
    @property
    def page(self):
        return self.pages[self.pi]

    @property
    def bg_name(self):
        return BACKGROUNDS[self.bg_i]

    @property
    def auto_ink(self):
        return (240, 240, 240) if self.bg_name in DARK_BACKGROUNDS else (35, 35, 35)

    @property
    def size(self):
        return SIZES[self.size_i]

    def toast(self, msg, secs=2.0):
        self.toast_msg, self.toast_until = msg, time.monotonic() + secs

    # ---- coordinate mapping ----------------------------------------------
    def to_window(self, nx, ny):
        """Camera coords (0..1) -> window coords. The inner part of the camera
        image (inside the margin) covers toolbar + board, so you never have
        to push your hand to the very edge of the frame where tracking fails."""
        m = self.margin
        return ((nx - m) / (1 - 2 * m) * self.W,
                (ny - m) / (1 - 2 * m) * (TOOLBAR_H + self.H))

    def camera_crop(self, frame):
        """The part of the camera image that maps onto the board."""
        ch, cw = frame.shape[:2]
        m = self.margin
        top = m + TOOLBAR_H / (TOOLBAR_H + self.H) * (1 - 2 * m)
        roi = frame[int(top * ch):int((1 - m) * ch), int(m * cw):int((1 - m) * cw)]
        return cv2.resize(roi, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    # ---- hand input --------------------------------------------------------
    def process_hand(self, result, now):
        if result is not None and result.hand_landmarks:
            img = np.array([[p.x, p.y] for p in result.hand_landmarks[0]], np.float32)
            if result.hand_world_landmarks:
                world = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]], np.float32)
            else:
                world = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], np.float32)
            if self.hand is None and now - self.lost_since > 0.3:
                self.filter.reset()
                self.gestures.reset()
            self.raw_state = self.gestures.read(world)
            tip = (img[THUMB_TIP] + img[INDEX_TIP]) / 2 if self.gestures.pinch else img[INDEX_TIP]
            x, y = self.filter(self.to_window(*tip), now)
            self.cursor = (min(max(x, 0), self.W - 1), min(max(y, 0), TOOLBAR_H + self.H - 1))
            self.hand = img
        else:
            if self.hand is not None:
                self.lost_since = now
            self.raw_state, self.hand = "none", None

        self.state = self.debounce.update(self.raw_state)
        if self.state == "none":
            self.cursor = None
        # While a gesture change is unconfirmed, keep the stroke open but don't
        # add points: those frames are the finger moving between gestures.
        hold = self.state == "draw" and self.raw_state != "draw"
        if not self.mouse_down:
            self.pointer(self.state, self.cursor, now, hold)
        self._dwell(now)

    def _dwell(self, now):
        btn = None
        if (self.cursor is not None and self.cursor[1] < TOOLBAR_H
                and self.state in ("draw", "hover") and self.active is None):
            btn = self.button_at(self.cursor)
        if btn is not self.hover_btn:
            self.hover_btn, self.hover_t0, self.hover_fired = btn, now, False
        elif btn is not None and not self.hover_fired and now - self.hover_t0 >= self._dwell_time(btn):
            self.hover_fired = True
            self.press(btn)

    @staticmethod
    def _dwell_time(btn):
        return DWELL_CLEAR_S if btn.value == "clear" else DWELL_S

    def button_at(self, pos):
        x, y = pos
        if y >= TOOLBAR_H:
            return None
        for b in self.buttons:
            if b.x0 - 4 <= x <= b.x1 + 4:
                return b
        return None

    # ---- pen ----------------------------------------------------------------
    def pointer(self, state, pos, now, hold=False):
        """Drive the pen. state: draw / hover / pause / none, pos in window coords."""
        if state == "draw" and pos is not None and pos[1] >= TOOLBAR_H:
            bp = (float(pos[0]), float(pos[1] - TOOLBAR_H))
            if self.tool == "laser":
                if not hold:
                    self.laser.append((now, bp))
                return
            if self.active is None:
                if not hold:
                    self._start_stroke(bp)
            elif not hold:
                self._extend_stroke(bp)
        elif self.active is not None:
            self.finish_stroke()

    def _start_stroke(self, p):
        s = Stroke(self.tool, PALETTE[self.color_i][1], self.size, [p])
        if self.tool in SHAPES:
            s.pts = [p, p]
        elif self.tool == "eraser":
            self.page.paint_live(Stroke("eraser", None, s.size, [p]), self.auto_ink)
        self.active = s

    def _extend_stroke(self, p):
        s = self.active
        if s.kind in SHAPES:
            s.pts[1] = p
            return
        last = s.pts[-1]
        if math.hypot(p[0] - last[0], p[1] - last[1]) < 1.0:
            return
        if s.kind == "eraser":
            self.page.paint_live(Stroke("eraser", None, s.size, [last, p]), self.auto_ink)
        s.pts.append(p)

    def finish_stroke(self):
        s, self.active = self.active, None
        if s is None:
            return
        if s.kind in SHAPES:
            (x0, y0), (x1, y1) = s.pts
            if math.hypot(x1 - x0, y1 - y0) < 4:
                return
        self.page.add(s, self.auto_ink, already_painted=(s.kind == "eraser"))

    # ---- mouse ------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, _param):
        now = time.monotonic()
        if event == cv2.EVENT_LBUTTONDOWN:
            if y < TOOLBAR_H:
                b = self.button_at((x, y))
                if b is not None:
                    self.press(b)
                return
            if y < TOOLBAR_H + self.H:
                self.finish_stroke()
                self.mouse_down = True
                self.pointer("draw", (x, y), now)
        elif event == cv2.EVENT_MOUSEMOVE and self.mouse_down:
            self.pointer("draw", (x, min(max(y, TOOLBAR_H), TOOLBAR_H + self.H - 1)), now)
        elif event == cv2.EVENT_LBUTTONUP and self.mouse_down:
            self.mouse_down = False
            self.finish_stroke()

    # ---- commands -----------------------------------------------------------
    def press(self, b):
        if b.kind == "color":
            self.set_color(b.value)
        elif b.kind == "tool":
            self.set_tool(b.value)
        else:
            self.do(b.value)

    def set_color(self, i):
        self.finish_stroke()
        self.color_i = i
        if self.tool in ("eraser", "laser"):
            self.tool = "pen"

    def set_tool(self, tool):
        self.finish_stroke()
        self.tool = tool

    def do(self, action):
        self.finish_stroke()
        auto = self.auto_ink
        if action == "size":
            self.size_i = (self.size_i + 1) % len(SIZES)
        elif action == "bigger":
            self.size_i = min(self.size_i + 1, len(SIZES) - 1)
        elif action == "smaller":
            self.size_i = max(self.size_i - 1, 0)
        elif action == "undo":
            if not self.page.undo(auto):
                self.toast("Nothing to undo")
        elif action == "redo":
            if not self.page.redo(auto):
                self.toast("Nothing to redo")
        elif action == "clear":
            if self.page.empty:
                self.toast("Page is already empty")
            else:
                self.page.add(Stroke("clear"), auto)
                self.toast("Page cleared (Undo brings it back)")
        elif action == "board":
            self.bg_i = (self.bg_i + 1) % len(BACKGROUNDS)
            self.toast(f"Board: {self.bg_name}")
        elif action == "prev":
            if self.pi > 0:
                self.pi -= 1
                self.toast(f"Page {self.pi + 1} / {len(self.pages)}")
            else:
                self.toast("This is the first page")
        elif action == "next":
            if self.pi < len(self.pages) - 1:
                self.pi += 1
            elif self.page.empty:
                self.toast("Already on a blank page")
                return
            else:
                self.pages.append(Page(self.W, self.H))
                self.pi += 1
            self.toast(f"Page {self.pi + 1} / {len(self.pages)}")
        elif action == "new":
            self.pages.insert(self.pi + 1, Page(self.W, self.H))
            self.pi += 1
            self.toast(f"New page {self.pi + 1} / {len(self.pages)}")
        elif action == "save":
            self.save()
        elif action == "pip":
            self.show_pip = not self.show_pip
        elif action == "gesture":
            self.gestures.pinch = not self.gestures.pinch
            self.gestures.reset()
            self.toast("Pinch mode: pinch thumb + index to draw" if self.gestures.pinch
                       else "Point mode: index finger up to draw", 3)
        elif action == "help":
            self.help_until = 0 if time.monotonic() < self.help_until else float("inf")
        elif action == "fullscreen":
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(self.win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    def handle_key(self, key):
        """Returns False when the app should quit."""
        if key == 27:
            return False
        ch = chr(key).lower() if 0 < key < 128 else ""
        actions = {"z": "undo", "y": "redo", "c": "clear", "b": "board", "[": "prev", "]": "next",
                   "n": "new", "s": "save", "v": "pip", "g": "gesture", "h": "help", "f": "fullscreen",
                   "+": "bigger", "=": "bigger", "-": "smaller", "_": "smaller"}
        if ch == "q":
            return False
        if ch in TOOL_KEYS:
            self.set_tool(TOOL_KEYS[ch])
        elif ch.isdigit() and 1 <= int(ch) <= len(PALETTE):
            self.set_color(int(ch) - 1)
        elif ch in actions:
            self.do(actions[ch])
        return True

    def save(self):
        """Save every non-empty page as PNG plus one PDF of the whole session."""
        name = self.bg_name if self.bg_name != "Camera" else "White"
        auto = (240, 240, 240) if name in DARK_BACKGROUNDS else (35, 35, 35)
        bg = self.background(name)
        images = []
        for p in self.pages:
            p.ensure(auto)
            if not p.empty:
                images.append(cv2.blendLinear(p.ink, bg, p.alpha, 1.0 - p.alpha))
        if not images:
            self.toast("Nothing to save yet")
            return None
        os.makedirs(self.session_dir, exist_ok=True)
        for old in glob.glob(os.path.join(self.session_dir, "page_*.png")):
            os.remove(old)
        for i, img in enumerate(images, 1):
            cv2.imwrite(os.path.join(self.session_dir, f"page_{i:02d}.png"), img)
        what = f"{len(images)} page(s)"
        try:
            from PIL import Image
            pil = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
            pil[0].save(os.path.join(self.session_dir, "board.pdf"), save_all=True,
                        append_images=pil[1:], resolution=150)
            what += " + PDF"
        except ImportError:
            pass
        self.toast(f"Saved {what} to {self.session_dir}", 3.5)
        print(f"Saved {what} to {os.path.abspath(self.session_dir)}")
        return self.session_dir

    # ---- rendering ----------------------------------------------------------
    def background(self, name):
        if name not in self._bg_cache:
            self._bg_cache[name] = make_background(name, self.W, self.H)
        return self._bg_cache[name]

    def board_view(self, frame):
        page = self.page
        auto = self.auto_ink
        page.ensure(auto)
        if self.bg_name == "Camera":
            bg = self.camera_crop(frame) if frame is not None else np.zeros((self.H, self.W, 3), np.uint8)
            return cv2.blendLinear(page.ink, bg, page.alpha, 1.0 - page.alpha)
        key = (id(page), page.version, self.bg_name)
        if key != self._view_key:
            bg = self.background(self.bg_name)
            self._view = cv2.blendLinear(page.ink, bg, page.alpha, 1.0 - page.alpha)
            self._view_key = key
        return self._view.copy()

    def render(self, frame, now):
        board = self.board_view(frame)
        if self.active is not None and self.active.kind != "eraser":
            blend_onto(board, self.active, self.auto_ink)
        self._draw_laser(board, now)
        if self.bg_name == "Camera":
            if self.hand is not None:
                pts = [self.to_window(x, y) for x, y in self.hand]
                draw_skeleton(board, [(x, y - TOOLBAR_H) for x, y in pts], STATE_COLORS[self.state], 1)
        elif self.show_pip and frame is not None:
            self._draw_pip(board, frame)
        if now < self.toast_until:
            self._draw_toast(board)

        out = np.empty((self.win_h, self.W, 3), np.uint8)
        out[:TOOLBAR_H] = self._render_toolbar(now)
        out[TOOLBAR_H:TOOLBAR_H + self.H] = board
        out[TOOLBAR_H + self.H:] = self._render_status()
        self._draw_cursor(out, now)
        return out

    def board_slice(self, out):
        return out[TOOLBAR_H:TOOLBAR_H + self.H]

    def _draw_laser(self, img, now):
        while self.laser and now - self.laser[0][0] > LASER_TRAIL_S:
            self.laser.popleft()
        pts = list(self.laser)
        for (t0, a), (t1, b) in zip(pts, pts[1:]):
            k = 1 - (now - t1) / LASER_TRAIL_S
            cv2.line(img, _ip(a), _ip(b), (60, 60, 255), max(1, int(9 * k)), cv2.LINE_AA)
        if pts and self.state == "draw" and self.tool == "laser":
            p = _ip(pts[-1][1])
            cv2.circle(img, p, 13, (120, 120, 255), 2, cv2.LINE_AA)
            cv2.circle(img, p, 8, (40, 40, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, 3, (230, 230, 255), -1, cv2.LINE_AA)

    def _draw_pip(self, board, frame):
        pw = int(self.W * 0.2)
        ph = int(pw * frame.shape[0] / frame.shape[1])
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        m = self.margin
        top = m + TOOLBAR_H / (TOOLBAR_H + self.H) * (1 - 2 * m)
        # the area your hand should stay in, and where the toolbar zone ends
        cv2.rectangle(small, (int(m * pw), int(m * ph)), (int((1 - m) * pw), int((1 - m) * ph)),
                      (255, 200, 90), 1, cv2.LINE_AA)
        cv2.line(small, (int(m * pw), int(top * ph)), (int((1 - m) * pw), int(top * ph)),
                 (255, 200, 90), 1, cv2.LINE_AA)
        if self.hand is not None:
            draw_skeleton(small, self.hand * (pw, ph), STATE_COLORS[self.state], 1)
        x0, y0 = self.W - pw - 14, self.H - ph - 14
        cv2.rectangle(board, (x0 - 2, y0 - 2), (x0 + pw + 1, y0 + ph + 1), (120, 120, 120), -1)
        board[y0:y0 + ph, x0:x0 + pw] = small

    def _draw_toast(self, img):
        (tw, th), _ = cv2.getTextSize(self.toast_msg, FONT, 0.7, 2)
        cx = (self.W - tw) // 2
        rounded_rect(img, (cx - 16, 14), (cx + tw + 16, 30 + th), 10, (45, 40, 38))
        put_text(img, self.toast_msg, (cx, 22 + th), 0.7, (255, 255, 255), 2)

    def _render_toolbar(self, now):
        bar = np.empty((TOOLBAR_H, self.W, 3), np.uint8)
        bar[:] = UI_BAR
        for b in self.buttons:
            hovered = b is self.hover_btn
            selected = ((b.kind == "color" and b.value == self.color_i and self.tool not in ("eraser", "laser"))
                        or (b.kind == "tool" and b.value == self.tool))
            rounded_rect(bar, (b.x0, b.y0), (b.x1, b.y1), 8, UI_BTN_HOVER if hovered else UI_BTN)
            if selected:
                rounded_rect(bar, (b.x0, b.y0), (b.x1, b.y1), 8, UI_ACCENT, 2)
            cx, cy = (b.x0 + b.x1) // 2, b.y0 + int((b.y1 - b.y0) * 0.4)
            s = min((b.x1 - b.x0) * 0.32, 14)
            label = b.label
            if b.kind == "color":
                col = PALETTE[b.value][1] or self.auto_ink
                cv2.circle(bar, (cx, cy), int(s * 1.05), col, -1, cv2.LINE_AA)
                cv2.circle(bar, (cx, cy), int(s * 1.05), (150, 150, 150), 1, cv2.LINE_AA)
            elif b.kind == "tool":
                draw_icon(bar, b.value, cx, cy, s, UI_TEXT)
            elif b.value == "size":
                draw_icon(bar, "size", cx, cy, s, UI_TEXT, self.size)
                label = f"Size {self.size}"
            elif b.value == "board":
                draw_icon(bar, "board", cx, cy, s, UI_TEXT, tuple(int(v) for v in self.background(
                    self.bg_name)[5, 5]) if self.bg_name != "Camera" else (90, 120, 90))
                label = {"Chalkboard": "Chalk"}.get(self.bg_name, self.bg_name)
            else:
                draw_icon(bar, b.value, cx, cy, s, UI_TEXT)
            put_text(bar, label, ((b.x0 + b.x1) / 2, b.y1 - 8), 0.36,
                     (255, 255, 255) if selected or hovered else (185, 185, 185), 1, center=True)
            if hovered and not self.hover_fired:
                p = min((now - self.hover_t0) / self._dwell_time(b), 1.0)
                cv2.rectangle(bar, (b.x0 + 4, b.y1 - 4), (b.x0 + 4 + int((b.x1 - b.x0 - 8) * p), b.y1 - 2),
                              UI_ACCENT, -1)
        return bar

    def _render_status(self):
        bar = np.empty((STATUS_H, self.W, 3), np.uint8)
        bar[:] = UI_BAR
        y = STATUS_H // 2 + 5
        color = PALETTE[self.color_i][1] or self.auto_ink
        if self.tool not in ("eraser", "laser"):
            cv2.circle(bar, (16, STATUS_H // 2), 7, color, -1, cv2.LINE_AA)
            cv2.circle(bar, (16, STATUS_H // 2), 7, (150, 150, 150), 1, cv2.LINE_AA)
        tool_size = thickness(Stroke(self.tool, size=self.size))
        put_text(bar, f"{TOOL_LABELS[self.tool]}  {tool_size}px", (30, y), 0.48)
        put_text(bar, f"Page {self.pi + 1}/{len(self.pages)}   Board: {self.bg_name}",
                 (self.W * 0.30, y), 0.48)
        label = {"draw": "DRAW", "hover": "MOVE", "pause": "PAUSE", "none": "NO HAND"}[self.state]
        if self.mouse_down:
            label = "MOUSE"
        mode = "pinch" if self.gestures.pinch else "point"
        cv2.circle(bar, (int(self.W * 0.56), STATUS_H // 2), 6, STATE_COLORS[self.state], -1, cv2.LINE_AA)
        put_text(bar, f"{label}   {mode} mode   {self.fps:.0f} fps (camera {self.cam_fps:.0f})   H = help",
                 (self.W * 0.56 + 14, y), 0.48)
        return bar

    def _draw_cursor(self, out, now):
        if self.cursor is None:
            return
        x, y = _ip(self.cursor)
        aa = cv2.LINE_AA
        if self.state == "draw" and y >= TOOLBAR_H and self.tool != "laser":
            r = max(thickness(Stroke(self.tool, size=self.size)) // 2, 3)
            if self.tool == "eraser":
                cv2.circle(out, (x, y), r, (40, 40, 40), 2, aa)
                cv2.circle(out, (x, y), r, (255, 255, 255), 1, aa)
            else:
                col = PALETTE[self.color_i][1] or self.auto_ink
                cv2.circle(out, (x, y), r + 3, (40, 40, 40), 1, aa)
                cv2.circle(out, (x, y), r + 2, (255, 255, 255), 2, aa)
                cv2.circle(out, (x, y), r, col, -1, aa)
        elif self.state in ("draw", "hover"):
            cv2.circle(out, (x, y), 12, (40, 40, 40), 4, aa)
            cv2.circle(out, (x, y), 12, (255, 255, 255), 2, aa)
            cv2.circle(out, (x, y), 2, (255, 255, 255), -1, aa)
        elif self.state == "pause":
            cv2.circle(out, (x, y), 9, (40, 40, 40), 3, aa)
            cv2.circle(out, (x, y), 9, (170, 170, 170), 1, aa)
        if self.hover_btn is not None and not self.hover_fired:
            p = min((now - self.hover_t0) / self._dwell_time(self.hover_btn), 1.0)
            cv2.ellipse(out, (x, y), (19, 19), -90, 0, int(360 * p), UI_ACCENT, 3, aa)

    def draw_notices(self, out, now):
        """Presenter-only overlays (not sent to the virtual camera)."""
        if self.cam_brightness < 40:
            msg = "Camera image is too dark to see your hand: open the camera shutter / add light in front of you"
            (tw, th), _ = cv2.getTextSize(msg, FONT, 0.55, 1)
            x0, y0 = (self.W - tw) // 2, TOOLBAR_H + self.H - 60
            rounded_rect(out, (x0 - 14, y0 - th - 12), (x0 + tw + 14, y0 + 12), 8, (40, 40, 190))
            put_text(out, msg, (x0, y0), 0.55, (255, 255, 255), 1)
        self.draw_help(out, now)

    def draw_help(self, out, now):
        if now >= self.help_until:
            return
        pinch = self.gestures.pinch
        left = [("GESTURES", ""),
                ("Pinch thumb + index" if pinch else "Index finger up", "Draw"),
                ("Index up, open fingers" if pinch else "Index + middle up", "Move (pen up)"),
                ("Fist" if pinch else "Fist / open hand", "Pause"),
                ("Hold cursor on a button", "Press it"),
                ("", ""),
                ("TIPS", ""),
                ("Keep your hand inside the blue box", ""),
                ("of the camera preview (bottom right).", ""),
                ("Light your hand from the front.", "")]
        right = [("KEYS", ""),
                 ("P M L A R O K E", "Pen Marker Line Arrow"),
                 ("", "Box Circle Laser Eraser"),
                 ("1 - 6   + / -", "Color   size"),
                 ("Z  Y  C", "Undo  redo  clear"),
                 ("[  ]  N", "Prev / next / new page"),
                 ("B   V   F", "Board  camera  fullscreen"),
                 ("G", "Point / pinch gestures"),
                 ("S", "Save PNG + PDF"),
                 ("H   Q", "Help   quit")]
        pw, ph = 860, 40 + 30 * len(left)
        x0, y0 = (self.W - pw) // 2, TOOLBAR_H + (self.H - ph) // 2
        roi = out[y0:y0 + ph, x0:x0 + pw]
        roi[:] = (roi * 0.06 + np.array(UI_BAR) * 0.94).astype(np.uint8)
        cv2.rectangle(out, (x0, y0), (x0 + pw, y0 + ph), UI_ACCENT, 1)
        for col, rows in ((x0 + 30, left), (x0 + 450, right)):
            for i, (a, b) in enumerate(rows):
                y = y0 + 36 + 30 * i
                if not b:
                    heading = a.isupper()
                    put_text(out, a, (col, y), 0.55 if heading else 0.5, UI_ACCENT if heading else UI_TEXT, 1)
                else:
                    put_text(out, a, (col, y), 0.5, (255, 255, 255), 1)
                    put_text(out, b, (col + 190, y), 0.5, UI_TEXT, 1)
        put_text(out, "press H to close", (x0 + pw - 150, y0 + ph - 10), 0.42, (150, 150, 150))


# ---------------------------------------------------------------------------
# Setup helpers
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
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def open_virtual_camera(width, height):
    try:
        import pyvirtualcam
    except ImportError:
        print("Virtual camera needs pyvirtualcam:  pip install pyvirtualcam")
        return None
    try:
        cam = pyvirtualcam.Camera(width=width, height=height, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
    except Exception as e:  # noqa: BLE001 - pyvirtualcam raises plain RuntimeError
        print(f"Virtual camera unavailable: {e}")
        if sys.platform.startswith("linux"):
            print("  Linux needs the v4l2loopback kernel module:\n"
                  "    sudo apt install v4l2loopback-dkms\n"
                  "    sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=\"Air Board\" exclusive_caps=1")
        else:
            print("  Install OBS Studio once (it provides the virtual camera driver).")
        return None
    print(f"Virtual camera running on {cam.device}: choose it as your camera in Zoom / Meet / Teams.")
    return cam


def screen_size():
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:  # noqa: BLE001 - no display / no tkinter: just skip fitting
        return None


def parse_size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Hand-tracked whiteboard for teaching and meetings.")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--cam-size", type=parse_size, default=(1280, 720), help="camera resolution, e.g. 1280x720")
    ap.add_argument("--board", type=parse_size, default=(1280, 720), help="board resolution, e.g. 1600x900")
    ap.add_argument("--background", choices=BACKGROUNDS, default="White")
    ap.add_argument("--margin", type=float, default=0.12,
                    help="unused border of the camera image (0-0.3). Bigger = less arm movement")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="line smoothing: 0.5 = snappier, 2 = steadier (default 1)")
    ap.add_argument("--pinch", action="store_true", help="draw by pinching thumb and index finger")
    ap.add_argument("--virtual-cam", action="store_true",
                    help="also send the board to a virtual webcam for Zoom / Meet / Teams")
    ap.add_argument("--save-dir", default="drawings")
    args = ap.parse_args()

    import mediapipe as mp

    detector = create_detector(ensure_model())
    cam = Camera(args.camera, *args.cam_size)
    print(f"Camera {args.camera}: {cam.shape[1]}x{cam.shape[0]}")

    app = AirBoard(*args.board, margin=min(max(args.margin, 0.0), 0.3), pinch=args.pinch,
                   smooth=args.smooth, background=args.background, save_root=args.save_dir)
    vcam = open_virtual_camera(app.W, app.H) if args.virtual_cam else None

    screen = screen_size()
    cv2.namedWindow(app.win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    if screen:
        scale = min(1.0, screen[0] * 0.95 / app.W, screen[1] * 0.88 / app.win_h)
        cv2.resizeWindow(app.win, int(app.W * scale), int(app.win_h * scale))
    cv2.setMouseCallback(app.win, app.on_mouse)
    print("Window open. Share the 'Air Board' window in your meeting. Press H for help, Q to quit.")

    t0 = time.monotonic()
    last_ts, seq, frame = -1, 0, None
    fps_t, fps_n = time.monotonic(), 0
    try:
        while True:
            new_frame, new_seq = cam.read(seq)
            now = time.monotonic()
            if new_seq != seq:
                seq = new_seq
                frame = cv2.flip(new_frame, 1)  # mirror, so moving right draws right
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts = max(int((now - t0) * 1000), last_ts + 1)  # must strictly increase
                last_ts = ts
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                app.process_hand(result, now)
                app.cam_brightness = 0.9 * app.cam_brightness + 0.1 * float(frame[::16, ::16].mean())
                app.cam_fps = cam.fps
                fps_n += 1
                if now - fps_t >= 1.0:
                    app.fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0

            out = app.render(frame, now)
            if vcam is not None:
                vcam.send(app.board_slice(out))
            app.draw_notices(out, now)
            cv2.imshow(app.win, out)

            key = cv2.waitKey(1)
            if key != -1 and not app.handle_key(key & 0xFF):
                break
            if cv2.getWindowProperty(app.win, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        detector.close()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
