import ctypes
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pyautogui
from eyeGestures import EyeGestures_v4
from eyeGestures.utils import VideoCapture

# ==============================================================================
# 1. WINDOWS HIGH-DPI AWARENESS
# ==============================================================================
# Ensures pyautogui and screen dimensions use true physical pixels (prevents
# 125% / 150% / 200% Windows scaling coordinate offsets).
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

# ==============================================================================
# 2. CONFIGURATION & TUNING PARAMETERS
# ==============================================================================
MIRROR_CAMERA = True          # Flip webcam horizontally (match natural mirror view)
ENABLE_CLAHE = True           # Adaptive lighting normalization for better iris contrast
PROFILE_PATH = Path("eye_tracker_profile.json")

# 1 Euro Filter parameters (velocity-adaptive smoothing used in modern trackers):
# - Lower MIN_CUTOFF = steadier cursor when staring at a small target (fixation)
# - Higher BETA = faster cursor snap when darting eyes across screen (saccade)
ONE_EURO_MIN_CUTOFF = 0.85    # Hz (try 0.5 - 1.5)
ONE_EURO_BETA = 0.007         # Speed coefficient (try 0.003 - 0.02)
ONE_EURO_D_CUTOFF = 1.0       # Derivative cutoff frequency

# Blink & outlier protection:
MAX_JUMP_PX = 480             # Ignore single-frame blink spikes larger than this
BLINK_HOLD_SEC = 0.16         # Hold cursor steady briefly during a blink dropout
DEADZONE_PX = 10              # Micro-jitter deadzone after 1 Euro filtering

# Dwell-click settings (dispersion-based fixation detection):
DWELL_ENABLED = True
DWELL_RADIUS_PX = 45          # Gaze dispersion radius to count as a fixation
DWELL_TIME_SEC = 1.15         # Seconds to hold gaze before left-click
DWELL_COOLDOWN_SEC = 0.65     # Cooldown after a click to prevent double-clicks

# Implicit / explicit spatial calibration refinement (WebGazer / Tobii style):
MAX_CALIB_SAMPLES = 40        # Rolling buffer of (raw_gaze -> true_screen_xy) anchors
RIDGE_LAMBDA = 150.0          # Regularization strength to prevent warping on few points


# ==============================================================================
# 3. SIGNAL PROCESSING & CALIBRATION MODELS
# ==============================================================================
class LowPassFilter:
    def __init__(self, alpha: float, init_val: float = 0.0):
        self.y = init_val
        self.s = init_val
        self.initialized = False
        self.alpha = alpha

    def filter_with_alpha(self, value: float, alpha: float) -> float:
        if not self.initialized:
            self.s = value
            self.initialized = True
        else:
            self.s = alpha * value + (1.0 - alpha) * self.s
        self.y = value
        return self.s


class OneEuroFilter2D:
    """
    Velocity-adaptive 1€ Filter (Casiez et al.):
    Eliminates jitter during eye fixations while preserving near-zero lag
    during fast saccades.
    """

    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_filter = LowPassFilter(1.0)
        self.y_filter = LowPassFilter(1.0)
        self.dx_filter = LowPassFilter(1.0)
        self.dy_filter = LowPassFilter(1.0)
        self.last_time = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self.x_filter.initialized = False
        self.y_filter.initialized = False
        self.dx_filter.initialized = False
        self.dy_filter.initialized = False
        self.last_time = None

    def __call__(self, x: float, y: float, timestamp: float):
        if self.last_time is None:
            self.last_time = timestamp
            return (
                self.x_filter.filter_with_alpha(x, 1.0),
                self.y_filter.filter_with_alpha(y, 1.0),
            )

        dt = max(timestamp - self.last_time, 1e-4)
        self.last_time = timestamp

        # Estimate velocity
        dx = (x - self.x_filter.s) / dt
        dy = (y - self.y_filter.s) / dt

        a_d = self._alpha(self.d_cutoff, dt)
        edx = self.dx_filter.filter_with_alpha(dx, a_d)
        edy = self.dy_filter.filter_with_alpha(dy, a_d)
        speed = math.hypot(edx, edy)

        # Adapt cutoff frequency dynamically to eye movement speed
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)

        fx = self.x_filter.filter_with_alpha(x, a)
        fy = self.y_filter.filter_with_alpha(y, a)
        return fx, fy


class SpatialCorrector:
    """
    2nd-order polynomial ridge regressor (similar to Tobii / WebGazer post-fit):
    Learns screen-wide scale, skew, and corner non-linearities from explicit
    calibration points ('P' key) or implicit physical mouse clicks.
    """

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = float(screen_w)
        self.screen_h = float(screen_h)
        self.samples = deque(maxlen=MAX_CALIB_SAMPLES)
        # Identity weights for features: [1, nx, ny, nx^2, ny^2, nx*ny]
        self.wx = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.wy = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _features(self, x: float, y: float) -> np.ndarray:
        nx = (x / self.screen_w) - 0.5
        ny = (y / self.screen_h) - 0.5
        return np.array([1.0, nx, ny, nx * nx, ny * ny, nx * ny], dtype=np.float64)

    def add_sample(self, raw_xy, target_xy):
        rx, ry = float(raw_xy[0]), float(raw_xy[1])
        tx, ty = float(target_xy[0]), float(target_xy[1])
        # Only accept plausible correspondences (ignore wild outliers > 350px off)
        if math.hypot(tx - rx, ty - ry) > 350.0:
            return False
        self.samples.append(((rx, ry), (tx, ty)))
        self._fit()
        return True

    def _fit(self):
        n = len(self.samples)
        if n < 3:
            # With 1-2 points, apply simple mean translation offset
            if n > 0:
                dx = np.mean([t[0] - r[0] for r, t in self.samples]) / self.screen_w
                dy = np.mean([t[1] - r[1] for r, t in self.samples]) / self.screen_h
                self.wx = np.array([dx, 1.0, 0.0, 0.0, 0.0, 0.0])
                self.wy = np.array([dy, 0.0, 1.0, 0.0, 0.0, 0.0])
            return

        X = np.vstack([self._features(r[0], r[1]) for r, _ in self.samples])
        # Fit residual deltas in normalized coordinates relative to identity mapping
        yx = np.array([(t[0] - r[0]) / self.screen_w for r, t in self.samples])
        yy = np.array([(t[1] - r[1]) / self.screen_h for r, t in self.samples])

        # Ridge penalty scales down gently as more points are collected
        lam = RIDGE_LAMBDA / max(n, 1)
        reg = np.diag([lam * 0.1, lam, lam, lam * 2.5, lam * 2.5, lam * 2.5])

        A = X.T @ X + reg
        delta_wx = np.linalg.solve(A, X.T @ yx)
        delta_wy = np.linalg.solve(A, X.T @ yy)

        identity_x = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        identity_y = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.wx = identity_x + delta_wx
        self.wy = identity_y + delta_wy

    def predict(self, raw_x: float, raw_y: float):
        phi = self._features(raw_x, raw_y)
        nx_pred = float(phi @ self.wx)
        ny_pred = float(phi @ self.wy)
        return (nx_pred + 0.5) * self.screen_w, (ny_pred + 0.5) * self.screen_h

    def reset(self):
        self.samples.clear()
        self.wx = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.wy = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def to_dict(self):
        return {
            "wx": self.wx.tolist(),
            "wy": self.wy.tolist(),
            "samples": list(self.samples),
        }

    def from_dict(self, data: dict):
        self.wx = np.array(data.get("wx", self.wx), dtype=np.float64)
        self.wy = np.array(data.get("wy", self.wy), dtype=np.float64)
        self.samples.clear()
        for r, t in data.get("samples", []):
            self.samples.append((tuple(r), tuple(t)))


# ==============================================================================
# 4. HELPER FUNCTIONS
# ==============================================================================
def preprocess_frame(frame: np.ndarray, clahe) -> np.ndarray:
    """Mirror frame once and normalize contrast so pupil/iris edges stay sharp."""
    if MIRROR_CAMERA:
        frame = cv2.flip(frame, 1)
    if ENABLE_CLAHE and clahe is not None:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = clahe.apply(l_chan)
        frame = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return frame


def extract_xy(data):
    """Return (x, y) pixel coords, ignoring None and [0.0, 0.0] inactive placeholders."""
    if data is None:
        return None
    if isinstance(data, np.ndarray):
        data = data.tolist()
    if isinstance(data, (list, tuple)) and len(data) > 0:
        if isinstance(data[0], (list, tuple, np.ndarray)):
            data = list(data[0])
        if (
            len(data) >= 2
            and isinstance(data[0], (int, float, np.number))
            and isinstance(data[1], (int, float, np.number))
        ):
            x, y = float(data[0]), float(data[1])
            if math.isnan(x) or math.isnan(y):
                return None
            if abs(x) < 1e-3 and abs(y) < 1e-3:
                return None
            return x, y
    return None


def is_left_mouse_clicked() -> bool:
    """Detect physical left mouse button press on Windows (for implicit calibration)."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x0001)
    except Exception:
        return False


def save_profile(corrector: SpatialCorrector, offset_x: int, offset_y: int):
    payload = {
        "offset_x": offset_x,
        "offset_y": offset_y,
        "corrector": corrector.to_dict(),
    }
    PROFILE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_profile(corrector: SpatialCorrector):
    if not PROFILE_PATH.exists():
        return 0, 0, False
    try:
        payload = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        corrector.from_dict(payload.get("corrector", {}))
        return int(payload.get("offset_x", 0)), int(payload.get("offset_y", 0)), True
    except Exception:
        return 0, 0, False


# ==============================================================================
# 5. MAIN TRACKING LOOP
# ==============================================================================
def main():
    gestures = EyeGestures_v4()
    cap = VideoCapture(0)
    screen_width, screen_height = pyautogui.size()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    one_euro = OneEuroFilter2D(
        min_cutoff=ONE_EURO_MIN_CUTOFF,
        beta=ONE_EURO_BETA,
        d_cutoff=ONE_EURO_D_CUTOFF,
    )
    corrector = SpatialCorrector(screen_width, screen_height)

    offset_x, offset_y, loaded_saved = load_profile(corrector)
    offset_step = 15

    # Calibration latching state (prevents infinite recalibration loops)
    force_done_calib = False
    was_calibrating = False

    mouse_enabled = True
    dwell_enabled = DWELL_ENABLED
    last_cursor_pos = None
    last_valid_raw = None
    pending_jump = None
    last_seen_time = time.time()
    status_flash = ("Loaded saved profile" if loaded_saved else "", time.time() + 2.5)

    # Fixation & dwell-click state
    fixation_window = deque(maxlen=12)
    dwell_start = None
    clicked_this_dwell = False
    last_click_time = 0.0

    window_name = "EyeGestures Tracker Pro"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    is_fullscreen = True

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        now = time.time()
        frame = preprocess_frame(raw_frame, clahe)

        gaze_data, is_calibrating, calib_data = gestures.step(
            frame,
            screen_width,
            screen_height,
        )

        gaze_xy = extract_xy(gaze_data)
        calib_xy = extract_xy(calib_data)

        # Latch calibration completion so brief blinks don't restart full-screen mode
        if was_calibrating and not is_calibrating:
            force_done_calib = True
            one_euro.reset()
        was_calibrating = bool(is_calibrating)

        calibrating_now = bool(is_calibrating) and not force_done_calib

        # ----------------------------------------------------------------------
        # MODE A: INITIAL FULLSCREEN CALIBRATION
        # ----------------------------------------------------------------------
        if calibrating_now:
            if not is_fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                is_fullscreen = True

            canvas = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)

            preview_w, preview_h = 320, 240
            preview = cv2.resize(frame, (preview_w, preview_h))
            canvas[
                screen_height - preview_h - 20 : screen_height - 20,
                screen_width - preview_w - 20 : screen_width - 20,
            ] = preview

            if calib_xy is not None:
                cx, cy = int(calib_xy[0]), int(calib_xy[1])
                cv2.circle(canvas, (cx, cy), 34, (0, 255, 255), -1)
                cv2.circle(canvas, (cx, cy), 7, (0, 0, 255), -1)
                instruction = "Stare at the center of the yellow target (keep head steady)"
            else:
                instruction = "Center your face in the bottom-right camera preview..."

            cv2.putText(
                canvas,
                instruction,
                (40, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                canvas,
                "Press C to finish calibration early | ESC to quit",
                (40, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (180, 180, 180),
                1,
            )
            cv2.imshow(window_name, canvas)

        # ----------------------------------------------------------------------
        # MODE B: ACTIVE GAZE TRACKING & CURSOR CONTROL
        # ----------------------------------------------------------------------
        else:
            if is_fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 460, 280)
                is_fullscreen = False
                last_cursor_pos = None

            mini = cv2.resize(frame, (460, 280))

            # Physical mouse override: moving your real mouse pauses eye control
            if mouse_enabled and last_cursor_pos is not None:
                real_x, real_y = pyautogui.position()
                if math.hypot(real_x - last_cursor_pos[0], real_y - last_cursor_pos[1]) > 55:
                    mouse_enabled = False
                    last_cursor_pos = None
                    dwell_start = None

            # Implicit calibration: when paused and you click your physical mouse
            # while looking at the target, record (raw_gaze -> mouse_click_xy).
            if not mouse_enabled and gaze_xy is not None and is_left_mouse_clicked():
                click_x, click_y = pyautogui.position()
                if corrector.add_sample(gaze_xy, (click_x, click_y)):
                    status_flash = (f"Learned click anchor ({len(corrector.samples)} pts)", now + 2.0)

            # Blink / spike rejection filter
            accepted_raw = None
            if gaze_xy is not None:
                if last_valid_raw is None:
                    accepted_raw = gaze_xy
                    pending_jump = None
                else:
                    dist = math.hypot(
                        gaze_xy[0] - last_valid_raw[0],
                        gaze_xy[1] - last_valid_raw[1],
                    )
                    if dist <= MAX_JUMP_PX:
                        accepted_raw = gaze_xy
                        pending_jump = None
                    elif pending_jump is not None and math.hypot(
                        gaze_xy[0] - pending_jump[0], gaze_xy[1] - pending_jump[1]
                    ) <= 120:
                        # Sustained shift across 2 frames -> genuine fast saccade
                        accepted_raw = gaze_xy
                        pending_jump = None
                    else:
                        # Single-frame spike -> likely blink artifact, hold for 1 frame
                        pending_jump = gaze_xy
                        accepted_raw = last_valid_raw

                last_valid_raw = accepted_raw
                last_seen_time = now
            elif (now - last_seen_time) <= BLINK_HOLD_SEC and last_valid_raw is not None:
                # Brief blink dropout: hold previous coordinate instead of resetting
                accepted_raw = last_valid_raw
            else:
                last_valid_raw = None
                pending_jump = None
                one_euro.reset()
                fixation_window.clear()
                dwell_start = None
                last_cursor_pos = None

            dwell_progress = 0.0

            if accepted_raw is not None:
                # 1. Apply polynomial spatial calibration + manual arrow-key offset
                corr_x, corr_y = corrector.predict(accepted_raw[0], accepted_raw[1])
                target_x = corr_x + offset_x
                target_y = corr_y + offset_y

                # 2. Apply velocity-adaptive 1 Euro filter
                filt_x, filt_y = one_euro(target_x, target_y, now)

                # 3. Apply micro-deadzone relative to last cursor position
                if last_cursor_pos is not None:
                    if math.hypot(filt_x - last_cursor_pos[0], filt_y - last_cursor_pos[1]) < DEADZONE_PX:
                        filt_x, filt_y = float(last_cursor_pos[0]), float(last_cursor_pos[1])

                cursor_x = max(8, min(screen_width - 8, int(round(filt_x))))
                cursor_y = max(8, min(screen_height - 8, int(round(filt_y))))

                if mouse_enabled:
                    try:
                        pyautogui.moveTo(cursor_x, cursor_y)
                        last_cursor_pos = (cursor_x, cursor_y)

                        # 4. Dispersion-based fixation & dwell-click
                        if dwell_enabled:
                            fixation_window.append((cursor_x, cursor_y))
                            if len(fixation_window) >= 4:
                                xs = [p[0] for p in fixation_window]
                                ys = [p[1] for p in fixation_window]
                                dispersion = max(max(xs) - min(xs), max(ys) - min(ys))
                            else:
                                dispersion = 0.0

                            if dispersion <= DWELL_RADIUS_PX:
                                if dwell_start is None:
                                    dwell_start = now
                                    clicked_this_dwell = False
                                elapsed = now - dwell_start
                                dwell_progress = min(1.0, elapsed / DWELL_TIME_SEC)

                                if (
                                    not clicked_this_dwell
                                    and elapsed >= DWELL_TIME_SEC
                                    and (now - last_click_time) >= DWELL_COOLDOWN_SEC
                                ):
                                    pyautogui.click()
                                    clicked_this_dwell = True
                                    last_click_time = now
                                    status_flash = ("Dwell Click!", now + 0.8)
                            else:
                                dwell_start = None
                                clicked_this_dwell = False
                    except pyautogui.FailSafeException:
                        mouse_enabled = False
                        last_cursor_pos = None
                        dwell_start = None

            # --- HUD Overlay ---
            if accepted_raw is None:
                status_text = "NO FACE / BLINK (Mouse free)"
                color = (0, 0, 255)
            elif mouse_enabled:
                status_text = f"ACTIVE | Dwell: {'ON' if dwell_enabled else 'OFF'}"
                color = (0, 255, 0)
            else:
                status_text = "PAUSED (Press M to resume)"
                color = (0, 165, 255)

            cv2.putText(mini, status_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

            # Dwell progress bar
            if dwell_progress > 0.0 and mouse_enabled:
                bar_w = int(440 * dwell_progress)
                cv2.rectangle(mini, (10, 36), (450, 44), (60, 60, 60), -1)
                cv2.rectangle(mini, (10, 36), (10 + bar_w, 44), (0, 255, 255), -1)

            if status_flash[0] and now < status_flash[1]:
                cv2.putText(
                    mini,
                    status_flash[0],
                    (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

            cv2.putText(
                mini,
                f"Offset: ({offset_x}, {offset_y}) | Fit Pts: {len(corrector.samples)}",
                (10, 212),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                mini,
                "M=Pause/Run | D=Dwell | P=Pinpoint | S=Save | R=Reset",
                (10, 236),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (210, 210, 210),
                1,
            )
            cv2.putText(
                mini,
                "Arrows=Nudge | SPACE=Recalibrate | ESC=Quit",
                (10, 258),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (180, 180, 180),
                1,
            )
            cv2.imshow(window_name, mini)

        # ----------------------------------------------------------------------
        # 6. KEYBOARD CONTROLS
        # ----------------------------------------------------------------------
        key = cv2.waitKeyEx(1)
        if key == 27:  # ESC
            break
        elif key in (ord("m"), ord("M")):
            mouse_enabled = not mouse_enabled
            last_cursor_pos = None
            dwell_start = None
        elif key in (ord("d"), ord("D")):
            dwell_enabled = not dwell_enabled
            dwell_start = None
            status_flash = (f"Dwell click: {'ON' if dwell_enabled else 'OFF'}", now + 1.5)
        elif key in (ord("c"), ord("C")):
            force_done_calib = True
            one_euro.reset()
        elif key in (ord("p"), ord("P")):
            # Explicit pinpoint refinement: look at your physical mouse cursor and press P
            if last_valid_raw is not None:
                mx, my = pyautogui.position()
                if corrector.add_sample(last_valid_raw, (mx, my)):
                    status_flash = (f"Added calibration point ({len(corrector.samples)})", now + 2.0)
        elif key in (ord("s"), ord("S")):
            save_profile(corrector, offset_x, offset_y)
            status_flash = ("Saved profile to disk!", now + 2.0)
        elif key in (ord("r"), ord("R")):
            offset_x, offset_y = 0, 0
            corrector.reset()
            one_euro.reset()
            status_flash = ("Offsets & fit reset", now + 1.5)
        elif key == 32:  # SPACE: full reset & recalibrate
            gestures = EyeGestures_v4()
            force_done_calib = False
            was_calibrating = False
            one_euro.reset()
            fixation_window.clear()
            last_valid_raw = None
            last_cursor_pos = None
            dwell_start = None
        # Windows arrow key virtual codes from cv2.waitKeyEx
        elif key == 2490368:  # Up
            offset_y -= offset_step
        elif key == 2621440:  # Down
            offset_y += offset_step
        elif key == 2424832:  # Left
            offset_x -= offset_step
        elif key == 2555904:  # Right
            offset_x += offset_step

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
