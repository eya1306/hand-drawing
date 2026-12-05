# Air Board: a hand-drawn whiteboard for online teaching and meetings

Your webcam tracks your hand with MediaPipe, and your index fingertip becomes a pen on a clean
whiteboard. Share the window in Zoom, Google Meet or Teams, or send it out as a virtual webcam.

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python hand_draw.py
```

The first run downloads the hand-tracking model (`hand_landmarker.task`, about 7 MB) next to the script.
If the wrong camera opens, try `python hand_draw.py --camera 1`.

## Gestures

| Gesture | What it does |
|---|---|
| ☝️ Index finger up | Draw |
| ✌️ Index + middle up | Move without drawing |
| ✊ Fist / ✋ open hand | Pause (pen lifted) |
| Hold the cursor on a toolbar button (~0.5 s) | Press it. A ring around the cursor fills up first |

Prefer pinching, like holding a real pen? Start with `--pinch` or press `G`:
pinch thumb and index to draw, open them to move.

The mouse works too: click toolbar buttons and drag on the board to draw.

## Toolbar

- **Colors:** Ink (black on light boards, white on dark ones), red, blue, green, orange, purple
- **Tools:** Pen, Marker (see-through highlighter), Line, Arrow, Box, Circle, Laser pointer (fades, never saved), Eraser
- **Actions:** Size, Undo, Redo, Clear (undoable), Board style, Prev/Next page, Save

Board styles: White, Grid, Ruled paper, Chalkboard, Dark, and Camera (draw over your live video).

## Keyboard

| Key | Action |
|---|---|
| `P` `M` `L` `A` `R` `O` `K` `E` | Pen, Marker, Line, Arrow, Box, Circle, Laser, Eraser |
| `1`–`6` | Colors |
| `+` / `-` | Brush size |
| `Z` / `Y` | Undo / redo |
| `C` | Clear page (undo brings it back) |
| `[` / `]` / `N` | Previous / next / new page |
| `B` | Change board style |
| `V` | Show/hide the camera preview |
| `F` | Fullscreen |
| `G` | Switch point / pinch gestures |
| `S` | Save every page as PNG and one PDF in `drawings/<session date>/` |
| `H` | Help overlay |
| `Q` / `Esc` | Quit |

## Using it in a meeting

**Option 1: share the window (simplest).** In Zoom / Meet / Teams choose *Share screen → Window → Air Board*.

**Option 2: virtual webcam.** The board becomes your camera, with your face in the corner preview.

```bash
python hand_draw.py --virtual-cam
```

Then pick the virtual camera in the meeting app's video settings. One-time setup:

- **Linux:**
  `sudo apt install v4l2loopback-dkms` then
  `sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Air Board" exclusive_caps=1`
  (run the `modprobe` again after each reboot)
- **Windows / macOS:** install [OBS Studio](https://obsproject.com) once. It provides the virtual camera driver.

Air Board uses your real webcam itself, so the meeting app usually can't open the same camera.
The camera preview in the bottom-right corner of the board shows your face to the audience instead.

## Getting smooth, accurate tracking

- **Light is everything.** Put a lamp or window in front of you. In a dim room the webcam drops to
  ~10 fps and tracking gets jumpy. The status bar shows the camera fps, and a red warning
  appears if the image is too dark.
- Keep your hand inside the **blue box** in the camera preview. The whole box maps to the toolbar plus the board,
  so you don't need to reach the edges of the camera image, where tracking is weakest.
  Want less arm movement? Use `--margin 0.2`.
- Hand 40–80 cm from the camera, palm facing it.
- Lines too wobbly? `--smooth 1.5`. Feels laggy? `--smooth 0.6`.

## All options

```
--camera N             webcam index (default 0)
--cam-size 1280x720    camera resolution
--board 1600x900       board resolution (also the saved image size)
--background NAME      White, Grid, Ruled, Chalkboard, Dark, Camera
--margin 0.12          unused border of the camera image (0-0.3)
--smooth 1.0           line smoothing strength
--pinch                pinch-to-draw gestures
--virtual-cam          send the board to a virtual webcam
--save-dir drawings    where Save writes PNG/PDF files
```

## How it works

1. A background thread reads the webcam (MJPG, 30 fps when the light allows), and each frame is mirrored.
2. MediaPipe's HandLandmarker finds 21 3D points on your hand.
3. A finger counts as extended when its joints are nearly straight, measured as 3D joint angles. This works
   however the hand is tilted. Hysteresis and a few frames of confirmation stop gestures from flickering,
   and frames where your hand is between gestures are skipped, so strokes neither break nor smear.
4. The fingertip goes through a One Euro filter: strong smoothing when you move slowly (no jitter),
   little smoothing when you move fast (no lag).
5. Strokes are stored as vector point lists and drawn as anti-aliased Catmull-Rom curves on a
   transparent ink layer per page. That gives undo/redo, multiple pages and board styles that can change at any time.
