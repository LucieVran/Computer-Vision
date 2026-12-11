from turn_detector_v4 import TurnDetector, motion_profile
from ui_v51 import Dashboard   # side panel 
from collections import deque
import csv
import sys
import json
import time
import numpy as np
from pathlib import Path
import threading 

HERE = Path(__file__).parent
PROFILE_FILE = HERE / "profiles_v4_auto.json"
ROW_END_BUFFER = 3
RECOVERY_MAX_SECONDS = 8.0

VIDEO_SOURCE = 1   

# REPNET row verification (repnet_verify.py next to this file)
try:
    from repnet_verify import RowVerifier
except ImportError:
    RowVerifier = None
USE_REPNET = True   # check each finished row with RepNet (press K to switch on/off)

import cv2

KC_STITCH_MODEL = HERE / "best.pt"        # model 1: V's in the fabric -> rows
KC_LOOP_MODEL = HERE / "loops_best.pt"    # model 2: loops on the needle -> stitches
PHOTO_DIR = HERE / "photo_checks"
ROW_OFFSET = 1      # the measured rows were on average 1 too low in our tests (calibration)

# colours are RGB (the picture is drawn in RGB, then converted to BGR at the end)
LILAC, GREY = (214, 170, 237), (160, 160, 160)
ROW_COLOURS = [(237, 174, 190), (174, 214, 237), (190, 237, 174), (237, 222, 174), (174, 237, 222)]

_models = None


def photo_load_models(): #Load both YOLO models only when needed
    global _models

    if _models is None:
        missing = [
            p.name for p in (KC_STITCH_MODEL, KC_LOOP_MODEL)
            if not p.exists()]

        if missing:
            raise FileNotFoundError(f"Missing model file(s): {', '.join(missing)}")
        try:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
        except ImportError:
            raise ImportError("Install ultralytics and torch first.")

        _models = (YOLO(str(KC_STITCH_MODEL)), YOLO(str(KC_LOOP_MODEL)))

    return _models

def photo_unload_models(): #Release YOLO models after photo analysis

    global _models
    import gc
    _models = None
    gc.collect()
    print("YOLO models released")

def overlap(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)

def remove_doubles(boxes, scores, limit=0.5):
    keep = []
    for i in np.argsort(-scores):
        if all(overlap(boxes[i], boxes[j]) <= limit for j in keep):
            keep.append(i)
    return boxes[sorted(keep)]

def centres(boxes):
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]

def needle_line(loop_boxes): #straight line on the needle
    c = centres(loop_boxes)
    size = np.median(np.minimum(loop_boxes[:, 2] - loop_boxes[:, 0], loop_boxes[:, 3] - loop_boxes[:, 1]))
    best, best_count, best_line = np.ones(len(c), bool), -1, (c.mean(0), np.array([1.0, 0.0]))
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = c[j] - c[i]
            length = np.hypot(*d)
            if length < size:
                continue
            u = d / length
            dist = np.abs((c - c[i]) @ np.array([-u[1], u[0]]))
            inliers = dist < 0.6 * size
            if inliers.sum() > best_count:
                best, best_count, best_line = inliers, inliers.sum(), (c[i], u)
    # refine: straight line through all boxes that agreed (least squares, any angle)
    pts = c[best]
    if len(pts) >= 2:
        mean = pts.mean(0)
        u = np.linalg.svd(pts - mean)[2][0]
        best_line = (mean, u)
    return best, best_line[0], best_line[1], size

def drop_side_by_side(loop_boxes, on_line, direction, limit=0.5):
    idx = np.where(on_line)[0]
    if len(idx) < 2:
        return on_line
    widths = np.abs((loop_boxes[idx, 2:] - loop_boxes[idx, :2]) @ np.abs(direction))
    min_step = limit * np.median(widths)
    along = centres(loop_boxes[idx]) @ direction
    keep, last = on_line.copy(), None
    for i in idx[np.argsort(along)]:
        pos = centres(loop_boxes[i:i + 1])[0] @ direction
        if last is not None and pos - last < min_step:
            keep[i] = False
        else:
            last = pos
    return keep

def photo_analyse(image, conf=0.25):
    stitch_model, loop_model = photo_load_models()
    bgr = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image {image}")

    #loops on the needle (model 2) 
    r2 = loop_model.predict(bgr, conf=conf, imgsz=1024, verbose=False)[0]
    loops = remove_doubles(r2.boxes.xyxy.cpu().numpy(), r2.boxes.conf.cpu().numpy())
    if len(loops) < 3:
        return dict(stitches=len(loops), rows=None, per_row=[], method=None, picture=bgr.copy(),
                    message="I can't find the needle - is it in the photo, with the loops visible?")
    on_line, point, direction, loop_size = needle_line(loops)
    on_line = drop_side_by_side(loops, on_line, direction)
    stitches = int(on_line.sum())
    normal = np.array([-direction[1], direction[0]])           # points away from the needle

    # V's in the fabric (model 1)  - only fo stockinette
    r1 = stitch_model.predict(bgr, conf=conf, imgsz=1024, max_det=3000, verbose=False)[0]
    kinds = [r1.names[k] for k in r1.boxes.cls.cpu().numpy().astype(int)]
    real = np.array([k != "gap" for k in kinds], dtype=bool)
    vs = remove_doubles(r1.boxes.xyxy.cpu().numpy()[real], r1.boxes.conf.cpu().numpy()[real])

    # how far below the needle is each V? (the fabric side is where most V's are)
    dist = (centres(vs) - point) @ normal if len(vs) else np.array([])
    if len(dist) and np.median(dist) < 0:
        dist, normal = -dist, -normal
    fabric = dist > 0.5 * loop_size                               # not the loops themselves
    # the fabric hangs UNDER the loops: ignore V's left or right of the first / last loop
    along_loops = centres(loops[on_line]) @ direction
    gap = np.median(np.diff(np.sort(along_loops))) if on_line.sum() > 1 else loop_size
    along_vs = centres(vs) @ direction if len(vs) else np.array([])
    inside = (along_vs >= along_loops.min() - 0.75 * gap) & (along_vs <= along_loops.max() + 0.75 * gap)
    fabric = fabric & inside
    vs, dist = vs[fabric], dist[fabric]

    #rows: measure, don't count 
    rows, method, n_rows, reason = [], None, None, ""
    if len(vs):
        v_height = np.median(np.abs((vs[:, 3] - vs[:, 1])))
        order = np.argsort(dist)
        current = [order[0]]
        for i in order[1:]:
            if dist[i] - np.mean(dist[current]) > 0.5 * v_height:
                rows.append(current); current = [i]
            else:
                current.append(i)
        rows.append(current)
    per_row = [len(r) for r in rows]
    typical = np.median(per_row) if per_row else 0
    # a "row" of only 1-2 V's (or far fewer than usual) is noise, not a row
    real_rows = [r for r in rows if len(r) >= max(3, 0.25 * typical)]
    full = [len(r) >= max(3, 0.25 * typical) for r in rows]

    if len(real_rows) >= 3 and sum(map(len, real_rows)) >= 2 * stitches:
        centres_d = np.array([np.median(dist[r]) for r in real_rows])
        gaps = np.diff(centres_d)
        row_h = np.median(gaps[gaps > 0.5 * np.median(gaps)])
        # sanity check: a stockinette row is about 0.4-1.2 x as tall as a stitch is wide
        proj = np.sort(centres(loops[on_line]) @ direction)
        stitch_w = np.median(np.diff(proj)) if len(proj) > 1 else row_h
        if not (0.35 * stitch_w <= row_h <= 1.3 * stitch_w):
            reason = "the row spacing doesn't look like knitting"
        else:
            n_rows = int(round(centres_d[-1] / row_h + ROW_OFFSET))
            method = "V's (model 1)"
    else:
        reason = "too few V's found"

    # picture
    pic = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = max(2, pic.shape[1] // 600)
    k = 0
    for row, ok in zip(rows, full):
        colour = ROW_COLOURS[k % len(ROW_COLOURS)] if ok else GREY
        k += ok
        for x1, y1, x2, y2 in vs[row].astype(int):
            cv2.rectangle(pic, (x1, y1), (x2, y2), colour, t)
    for x1, y1, x2, y2 in loops[~on_line].astype(int):
        cv2.rectangle(pic, (x1, y1), (x2, y2), GREY, t)
    on = loops[on_line]
    on = on[np.argsort(centres(on) @ direction)]
    for n, (x1, y1, x2, y2) in enumerate(on.astype(int), 1):
        cv2.rectangle(pic, (x1, y1), (x2, y2), LILAC, t + 1)
        cv2.putText(pic, str(n), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, t * 0.5, (120, 80, 160), t)

    if n_rows is None:
        message = (f"{stitches} stitches on the needle - can't see the rows clearly"
                   f" ({reason}). Try a sharper photo with the fabric flat.")
    else:
        message = (f"{stitches} stitches on the needle - {n_rows} rows knitted"
                   f" - you're starting row {n_rows + 1}")
    return dict(stitches=stitches, rows=n_rows, per_row=per_row,
                picture=cv2.cvtColor(pic, cv2.COLOR_RGB2BGR), message=message, method=method)

PHOTO_ERROR = None        # why the photo check can't run (models / ultralytics missing)


def photo_preload():
    global PHOTO_ERROR
    try:
        photo_load_models()
    except Exception as e:
        PHOTO_ERROR = str(e)
        print("Photo check not available:", e)


PHOTO_COUNTDOWN = 5.0     # seconds to hold the work up before the picture is taken
PHOTO_SHOW_SECONDS = 8.0  # how long the checked picture stays on screen (any key closes it)

# WARNING SOUND
SOUND_ON = True     # press S to mute / unmute


def warning_sound(kind="pattern"):
    if not SOUND_ON:
        return
    import threading

    def play():
        try:
            if sys.platform.startswith("win"):
                import winsound
                path = HERE / ("knit_warning.wav" if kind == "pattern" else "knit_notification.wav")
                if path.is_file():
                    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
                else:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            elif sys.platform == "darwin":
                import subprocess
                subprocess.run(["afplay", "/System/Library/Sounds/" + ("Basso.aiff" if kind == "pattern" else "Tink.aiff")])
            else:
                print("\a", end="", flush=True)   # terminal bell
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=play, daemon=True).start()


# Display colours (OpenCV uses BGR)
GREEN = (0, 255, 0)
CAL_COLOUR = (0, 255, 255)      # yellow: calibration phases
WARN_COLOUR = (0, 0, 255)       # red: off pattern
NOTE_COLOUR = (0, 165, 255)     # orange: row warnings (near end, overcount)

def ask_stitches_per_row():
    if len(sys.argv) > 2 and sys.argv[2].isdigit() and int(sys.argv[2]) > 0:
        return int(sys.argv[2])
    while True:
        answer = input("How many stitches per row? ").strip()
        if answer.isdigit() and int(answer) > 0:
            return int(answer)
        print("Please type a whole number, e.g. 20")


CAL_STITCHES = 8       # stitches to knit during calibration (more = more reliable)

# search grid for auto-calibration (values tried automatically)
FEATURES = ["angle", "extension"]
ALPHAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
LOWS = [0.20, 0.25, 0.30, 0.35, 0.40]
HIGHS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

MAX_MISSING_FRAMES = 6
# FRAME-RATE FIX: smoothing and the "hand missing" limit are now measured in seconds,
# so the counter behaves the same at 30, 15 or 7 fps (e.g. when the laptop is busy).
REF_FPS = 30.0                        # ALPHA values are meant per frame at this rate
MAX_MISSING_SECONDS = MAX_MISSING_FRAMES / REF_FPS

DEFAULT_PARAMS = {
    "feature": "angle", "invert": False, "alpha": 0.20, "low": 0.30, "high": 0.60,
    "cal_min": None, "cal_max": None,
    "min_interval": 0.8, "min_cycle": 0.20, "max_cycle": 8.0, "period": 1.6,}

#computes angle at point b, between points a and c
def calculate_angle(a, b, c):
    u = a - b
    v = c - b
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

#extracts features from hand landmarks, including angle and extension
def extract_features(hand, w, h):
    p = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hand])
    scale = (np.linalg.norm(p[9] - p[0]) + 1e-8)
    extension = (np.linalg.norm(p[8] - p[9]) / scale)
    angle = calculate_angle(p[5], p[6], p[8])
    return {"angle": angle, "extension": extension}


def knitting_period(params):
    return max(0.5, float(params.get("period", max(1.6, 2 * params["min_interval"]))))

class StitchCounter:

    def __init__(self, params, adaptive=False):
        self.p = dict(params)
        self.adaptive = adaptive
        self.reference_span = (params["cal_max"] - params["cal_min"]
                               if params["cal_min"] is not None else None)
        self.history = deque()
        self.last_adapt = float("-inf")
        self.last_t = None       # time of the previous frame (frame-rate fix)
        self.missing_s = 0.0
        self.count = 0
        self.last_stitch = float("-inf")
        self.stitch_times = []
        self.reset_fsm()

    # Reset an incomplete cycle without losing the count.
    def reset_fsm(self):
        self.state = "WAIT_READY"
        self.filtered = None
        self.missing = 0
        self.active_since = None
        self.history.clear()

    def reset_count(self):
        self.count = 0
        self.last_stitch = float("-inf")
        self.stitch_times = []
        self.reset_fsm()

    def adapt_range(self, now, completed=False): #Shift the calibration slowly, using recent repeated motion only
        if not self.adaptive or self.reference_span is None:
            return
        p = self.p
        period = knitting_period(p)
        window = max(6.0, 3 * period)
        if not completed:
            self.history.append((now, self.filtered))
        while self.history and now - self.history[0][0] > window:
            self.history.popleft()
        stalled = now - self.last_stitch > max(2.5 * period, 5.0)
        active_expired = (self.state == "ACTIVE" and self.active_since is not None
                          and now - self.active_since > max(1.8 * period, 2.0))
        if (not completed and (not stalled or (self.state == "ACTIVE" and not active_expired))) or now - self.last_adapt < 2.0:
            return
        if len(self.history) < 30 or now - self.history[0][0] < 0.8 * window:
            return
        values = np.array([v for _, v in self.history])
        lo, hi = np.percentile(values, [5, 95])
        span = hi - lo
        if not 0.45 * self.reference_span <= span <= 2.0 * self.reference_span:
            return
        # Require repeated excursions, not simply one large repositioning.
        zone = 0
        crossings = 0
        for v in values:
            z = -1 if v <= lo + 0.25 * span else (1 if v >= hi - 0.25 * span else 0)
            if z and z != zone:
                crossings += int(zone != 0)
                zone = z
        if crossings < 4:
            return
        old_center = (p["cal_min"] + p["cal_max"]) / 2
        shift = float(np.clip(0.35 * ((lo + hi) / 2 - old_center),
                              -0.2 * self.reference_span, 0.2 * self.reference_span))
        old_span = p["cal_max"] - p["cal_min"]
        target_span = float(np.clip(span, 0.5 * self.reference_span,
                                    1.8 * self.reference_span))
        new_span = old_span + float(np.clip(0.25 * (target_span - old_span),
                                           -0.10 * old_span, 0.10 * old_span))
        center = old_center + shift
        # At a completed stitch, keep its resting value in the ready zone.
        # Otherwise defer the change rather than disrupting the next cycle.
        lo_new, hi_new = center - new_span / 2, center + new_span / 2
        n_new = (self.filtered - lo_new) / new_span
        if p.get("invert"):
            n_new = 1 - n_new
        if completed and n_new > p["low"]:
            return
        if abs(shift) < 0.015 * self.reference_span and abs(new_span-old_span) < 0.015 * old_span:
            return
        self.last_adapt = now
        p["cal_min"], p["cal_max"] = lo_new, hi_new
        print(f"Adaptive range: {lo_new:.3f} - {hi_new:.3f}")
        if not completed:
            self.state = "WAIT_READY"
            self.active_since = None

    def update(self, now, raw):
        p = self.p
        # FRAME-RATE FIX: how many 30-fps frames passed since the last call
        dt = (now - self.last_t) if self.last_t is not None else 1.0 / REF_FPS
        self.last_t = now
        steps = max(1.0, dt * REF_FPS)

        if raw is None:
            self.missing += 1
            self.missing_s += dt
            if self.missing_s > MAX_MISSING_SECONDS:
                self.reset_fsm()
            return None

        self.missing = 0
        self.missing_s = 0.0
        a = 1 - (1 - p["alpha"]) ** steps   # same smoothing per second at any frame rate

        #smooth the raw signal with an exponential moving average (EMA)
        self.filtered = raw if self.filtered is None else a * raw + (1 - a) * self.filtered

        if p["cal_min"] is None:
            return None

        self.adapt_range(now)

        #normalize the smoothed value to [0,1] based on the calibration min/max
        n = float(np.clip((self.filtered - p["cal_min"]) /
                          (p["cal_max"] - p["cal_min"] + 1e-8), 0, 1))
        if p.get("invert"):
            n = 1.0 - n # for some people/features a stitch is a dip instead of a peak

        if self.state == "WAIT_READY":
            if n <= p["low"]:
                self.state = "READY"

        elif self.state == "READY":
            if n >= p["high"]:
                self.state = "ACTIVE"
                self.active_since = now

        elif self.state == "ACTIVE":
            duration = now - self.active_since
            if duration > p["max_cycle"]:
                self.state = "WAIT_READY"
            elif n <= p["low"]:
                if duration >= p["min_cycle"] and now - self.last_stitch >= p["min_interval"]:
                    self.count += 1
                    self.last_stitch = now
                    self.stitch_times.append(now)
                    self.state = "READY"
                    self.adapt_range(now, completed=True)
                else:
                    if self.adaptive:
                        print(f"Rejected cycle at {now:.2f}s: active={duration:.2f}s, gap={now-self.last_stitch:.2f}s")
                self.state = "READY"

        n = float(np.clip((self.filtered - p["cal_min"]) /
                          (p["cal_max"] - p["cal_min"] + 1e-8), 0, 1))
        if p.get("invert"):
            n = 1.0 - n
        return n


# post turn fasr calibration 
class PostTurnCalibration:
    def __init__(self, counter):
        self.params = dict(counter.p)
        self.span = self.params["cal_max"] - self.params["cal_min"]
        self.period = knitting_period(self.params)
        self.timeout = min(RECOVERY_MAX_SECONDS, max(3.0, 4 * self.period))
        self.samples = []
        self.last_check = float("-inf")
        self.message = "Knit normally - recovering buffered movements"
        self.method = None

    def finish(self):
        self.method = "fallback_previous_range"
        return replay([t for t, _ in self.samples], [v for _, v in self.samples], self.params)

    def update(self, now, raw):
        self.samples.append((now, raw))
        elapsed = now - self.samples[0][0]
        if elapsed >= self.timeout:
            return self.finish()
        if elapsed < max(1.0, 1.5 * self.period) or now - self.last_check < 0.3:
            return None
        self.last_check = now
        valid = [v for _, v in self.samples if v is not None]
        if len(valid) < 20 or len(valid) < 0.7 * len(self.samples):
            return None
        lo, hi = np.percentile(ema_series(valid, self.params["alpha"]), [5, 95])
        if not 0.35 * self.span <= hi - lo <= 3.0 * self.span:
            return None
        params = dict(self.params, cal_min=float(lo), cal_max=float(hi))
        recovered = replay([t for t, _ in self.samples], [v for _, v in self.samples], params)
        gaps = np.diff(recovered.stitch_times)
        if recovered.count < 2 or not np.all((gaps >= 0.4 * self.period) & (gaps <= 2.5 * self.period)):
            return None
        self.method = "validated_new_range"
        return recovered


def merge_recovery(old, recovered, now):
    """Preserve counts and the replay FSM without counting buffered frames twice."""
    recovered.count += old.count
    if not recovered.stitch_times:
        recovered.last_stitch = old.last_stitch
    recovered.stitch_times = old.stitch_times + recovered.stitch_times
    recovered.adaptive = old.adaptive
    recovered.last_adapt = now
    return recovered


def row_warning(stitches, expected):
    if stitches > expected:
        return f"OVERCOUNT +{stitches-expected}: waiting for turn"
    if stitches == expected:
        return "Expected count reached - waiting for turn"
    if near_row_end(stitches, expected):
        return "Near row end - turn detection ready"
    return ""


def near_row_end(stitches, expected):
    return stitches >= max(1, expected - ROW_END_BUFFER)

class RowProgress: #confirms that the rows are synchornized 
    def __init__(self, expected):
        self.expected = expected
        self.completed = 0
    def confirm_turn(self):
        self.completed += 1
    def corrected_total(self, current):
        return self.completed * self.expected + current


# AUTO CALIBRATION
def ema_series(values, alpha):
    out, f = [], None
    for v in values:
        if v is None:
            continue
        f = v if f is None else alpha * v + (1 - alpha) * f
        out.append(f)
    return np.array(out)

def replay(times, values, params):
    c = StitchCounter(params)
    for t, v in zip(times, values):
        c.update(t, v)
    return c

def autotune(samples, n_target, only_feature=None):
    times = [t for t, _ in samples]
    results = {}   # (feature, invert, ai, li, hi) -> (error, interval_cv, params)
    snr = {}       # how clear the knitting movement is in each feature

    for feature in ([only_feature] if only_feature is not None else FEATURES):
        values = [f[feature] if f is not None else None for _, f in samples]
        if sum(v is not None for v in values) < 30:
            continue

        # signal-to-noise: slow movement vs frame-to-frame jitter
        v = np.array([x for x in values if x is not None])
        slow = ema_series(list(v), 0.1)
        snr[feature] = float(np.std(slow) / (np.std(v - slow) + 1e-8))

        for ai, alpha in enumerate(ALPHAS):
            filt = ema_series(values, alpha)
            lo, hi = np.percentile(filt, [5, 95])
            if hi - lo < 1e-4:
                continue

            for li, low in enumerate(LOWS):
              for hi_i, high in enumerate(HIGHS):
                for invert in (False, True):
                    params = dict(DEFAULT_PARAMS, feature=feature, alpha=alpha,
                                  low=low, high=high, invert=invert,
                                  cal_min=float(lo), cal_max=float(hi),
                                  # lenient timing while searching
                                  min_interval=0.25, min_cycle=0.10, max_cycle=8.0)
                    c = replay(times, values, params)
                    err = abs(c.count - n_target)
                    gaps = np.diff(c.stitch_times)
                    cv = float(np.std(gaps) / np.mean(gaps)) if len(gaps) >= 2 else 9.9
                    results[(feature, invert, ai, li, hi_i)] = (err, cv, params, c.stitch_times)
    if not results:
        return None, "Not enough movement / hand not visible"

    def robustness(key):
        f, inv, a, l, h = key
        score = 0
        for da in (-1, 0, 1):
            for dl in (-1, 0, 1):
                for dh in (-1, 0, 1):
                    nb = results.get((f, inv, a + da, l + dl, h + dh))
                    if nb is not None and nb[0] == 0:
                        score += 1
        return score

    regular = {k: r for k, r in results.items() if r[1] < 0.5}
    exact = {k: r for k, r in results.items() if r[0] == 0}
    pool = ({k: r for k, r in exact.items() if r[1] < 0.5} or exact) if exact else (regular or results)

    best_err = min(r[0] for r in pool.values())
    candidates = [k for k, r in pool.items() if r[0] == best_err]
    best_key = max(candidates, key=lambda k: (robustness(k), -results[k][1], snr[k[0]]))
    err, cv, params, stitch_times = results[best_key]

    search_params = dict(params)
    gaps = np.diff(stitch_times)
    if len(gaps) >= 2:
        period = float(np.median(gaps))
        params["min_interval"] = 0.5 * period
        params["min_cycle"] = 0.15 * period
        params["max_cycle"] = max(3.0 * period, 2.0)
    else:
        params["min_interval"] = DEFAULT_PARAMS["min_interval"]
        params["min_cycle"] = DEFAULT_PARAMS["min_cycle"]
        params["max_cycle"] = DEFAULT_PARAMS["max_cycle"]

    values = [f[params["feature"]] if f is not None else None for _, f in samples]
    checked = replay(times, values, params)
    if abs(checked.count - n_target) > best_err:
        params = search_params
        print("Timing adjustment rejected: it worsened calibration count")
    if len(gaps) >= 2:
        params["period"] = float(np.median(gaps))
    if best_err == 0:
        msg = f"OK: {params['feature']}{' (inverted)' if params['invert'] else ''}, safe-zone score {robustness(best_key)}/27"
    else:
        msg = f"Best found was off by {best_err} - try calibrating again"
    params.update(calibration_robustness=robustness(best_key), calibration_cv=cv,
                  calibration_snr=snr[best_key[0]])
    return params, msg


def autotune_hands(samples, n_target, min_visibility=0.50):
    candidates = []
    for hand in ("Left", "Right"):
        stream = [(t, hands.get(hand)) for t, hands in samples]
        coverage = sum(f is not None for _, f in stream) / max(1, len(stream))
        if coverage < min_visibility:
            print(f"{hand}: rejected, visibility {coverage:.1%} (need {min_visibility:.0%})")
            continue
        if coverage < 0.70:
            print(f"WARNING: {hand} has low visibility ({coverage:.1%}); check tracking gaps.")
        for feature in FEATURES:
            # Restrict the existing search to this feature, without changing its FSM.
            params, _ = autotune(stream, n_target, only_feature=feature)
            if params is None:
                continue
            check = replay([t for t, _ in stream],
                           [f[feature] if f is not None else None for _, f in stream], params)
            gaps = np.diff(check.stitch_times)
            cv = float(np.std(gaps)/np.mean(gaps)) if len(gaps) >= 2 else 9.9
            params.update(hand=hand, calibration_visibility=coverage, calibration_cv=cv)
            err = abs(check.count - n_target)
            # exact fit first; regularity, robust neighbourhood, visibility, then SNR
            rank = (-err, cv < 0.5, params['calibration_robustness'], coverage, -cv, params['calibration_snr'])
            print(f"{hand} {feature}: {check.count}/{n_target}, visibility={coverage:.1%}, safe zone={params['calibration_robustness']}/27, CV={cv:.3f}")
            candidates.append((rank, params))
    if not candidates or max(candidates, key=lambda x:x[0])[0][0] != 0:
        return None, "No reliable exact fit; retry calibration with both hands visible"
    _, params = max(candidates, key=lambda x:x[0])
    return params, f"OK: {params['hand']} / {params['feature']} | safe zone {params['calibration_robustness']}/27"


def both_hand_features(result, w, h):
    output, scores = {}, {}
    for hand, labels in zip(result.hand_landmarks, result.handedness):
        label, score = labels[0].category_name, labels[0].score
        if label in ('Left', 'Right') and score > scores.get(label, -1):
            output[label] = extract_features(hand, w, h)
            scores[label] = score
    return output

# profiles
def load_profiles():
    if PROFILE_FILE.exists():
        return json.loads(PROFILE_FILE.read_text())
    return {}

def save_profile(person, params):
    profiles = load_profiles()
    profiles[person] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in params.items()}
    PROFILE_FILE.write_text(json.dumps(profiles, indent=2))

# Select the calibrated hand by handedness and confidence, without a spatial gate.
def pick_hand(result, target_hand):
    best, best_score = None, -1.0
    for hand, labels in zip(result.hand_landmarks, result.handedness):
        if labels[0].category_name == target_hand and labels[0].score > best_score:
            best, best_score = hand, labels[0].score
    return best

def speed_text(stitches, seconds):
    return f"{60 * stitches / seconds:.1f} st/min" if seconds > 0 and stitches > 0 else "-- st/min"


def available_profiles():
    profiles = {}
    for name in ("profiles_v321.json", "profiles_v4.json", PROFILE_FILE.name):
        path = HERE / name
        if path.exists():
            profiles.update(json.loads(path.read_text()))
    return profiles


def startup_settings():
    import argparse
    parser = argparse.ArgumentParser(description="KnitCount live counter")
    parser.add_argument("person", nargs="?")
    parser.add_argument("per_row", nargs="?", type=int)
    parser.add_argument("camera", nargs="?", type=int, default=VIDEO_SOURCE)
    parser.add_argument("--start-stitches", type=int, default=0)
    a = parser.parse_args()
    if a.person is None:
        from ui_v51 import setup_dialog
        return setup_dialog(available_profiles(), VIDEO_SOURCE)
    per_row = a.per_row if a.per_row is not None else ask_stitches_per_row()
    if per_row <= 0 or not 0 <= a.start_stitches <= per_row or a.camera < 0:
        parser.error("row length must be positive; starting stitches must be 0..row length; camera must be nonnegative")
    return a.person, per_row, a.start_stitches, a.camera


def main():
    global SOUND_ON
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    settings = startup_settings()
    if settings is None:
        return
    PERSON, STITCHES_PER_ROW, initial_credit, source = settings
    TARGET_HAND = None

    # setup
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HERE / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5)
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera or video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30

    is_webcam = isinstance(source, int)
    frame_i = 0
    prev_now = 0.0
    prev_wall = time.monotonic()
    processing_dt = 1.0 / 30.0
    start_time = time.monotonic()

    profiles = available_profiles()
    if PERSON in profiles and profiles[PERSON].get("hand") in ("Left", "Right"):
        TARGET_HAND = profiles[PERSON]["hand"]
        counter = StitchCounter(profiles[PERSON], adaptive=True)
        status_msg = f"Loaded profile '{PERSON}' ({TARGET_HAND})"
    else:
        counter = StitchCounter(DEFAULT_PARAMS, adaptive=True)
        status_msg = f"New profile '{PERSON}' - press C to calibrate both hands"
    print(status_msg)

    counter.count = initial_credit
    print(f"Starting stitches credited: {initial_credit}")
    detector = TurnDetector(counter.p)
    auto = True

    # REPNET: row verifier (counts each finished row in the background)
    verifier = None
    if USE_REPNET and RowVerifier is not None:
        try:
            verifier = RowVerifier(fps, knitting_period(counter.p))
            print("RepNet row check ON")
        except Exception as e:
            print("RepNet row check not available:", e)
    check_line, check_kind, check_until = "", "", 0.0
    over_warned_at = None     # row stitch count we last beeped an overcount for
    photo_rows = None         # PHOTO CHECK: rows from the last photo, until Y applies it
    photo_row_done = False    # PHOTO CHECK: was the row finished when that photo was taken?
    photo_countdown = None    # PHOTO CHECK: time the picture will be taken
    photo_view = None         # PHOTO CHECK: (checked picture, show until)
    photo_badge = None        # PHOTO CHECK: (row, stitches in the photo, used as row count?)
    photo_undo = None         # PHOTO CHECK: (row, total count before the photo) for L
    photo_job = None          # PHOTO CHECK: background analysis of the last picture
    #threading.Thread(target=photo_preload, daemon=True).start()   # load the YOLO models now

    def start_photo_countdown():
        nonlocal photo_countdown, photo_view
        if detector.state == "CANDIDATE":          # give back the frames it was holding
            for t, v in detector.buffer:
                counter.update(t, v)
        if detector.state != "TURNING":
            detector.reset(now)
        photo_countdown = now + PHOTO_COUNTDOWN
        photo_view = None

    def start_row_check(row_no, row_stitches):
        if row_no == 1 and initial_credit:
            if verifier is not None:
                verifier.reset()
            note = "First partial row: RepNet skipped"
            if abs(row_stitches - STITCHES_PER_ROW) >= 2:
                warning_sound("pattern")
                return f"OFF PATTERN? row {row_no} counted {row_stitches} of {STITCHES_PER_ROW} | {note}"
            return note
        if verifier is not None and verifier.finish_row(row_no, row_stitches, STITCHES_PER_ROW):
            return f"Row {row_no}: RepNet checking..."
        if abs(row_stitches - STITCHES_PER_ROW) >= 2:   # no RepNet: warn on the counter alone
            warning_sound("pattern")
            return f"OFF PATTERN? row {row_no} counted {row_stitches} of {STITCHES_PER_ROW}"
        return ""
    cal_motion = []
    calibrating = False
    cal_samples = []

    progress = RowProgress(STITCHES_PER_ROW)
    row = 1          # current row
    row_start = 0    # total count at the moment this row started

    def session_row_stitches(n):
        return max(0, n - (initial_credit if row == 1 else 0))

    phase = "KNITTING"
    post_turn = None
    row_elapsed = 0.0
    clock_last = None
    last_row_summary = ""
    cal_credit = 0
    recovery_method = ""

    # Per-frame diagnostic log (no video recorded).
    log_path = HERE / f"v4_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_file = open(log_path, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow(["time", "row", "phase", "feature", "raw", "filtered", "normalized", "cal_min", "cal_max", "low", "high", "state", "count", "hand_visible", "calibrating", "row_elapsed_s", "row_speed_spm", "tracked_hand", "raw_detected", "corrected_progress", "near_row_end", "recovery_method", "turn_state", "auto_enabled", "row_stitches", "row_overcount"])

    ui = Dashboard()   # DISPLAY
    cv2.namedWindow("KnitCount", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.moveWindow("KnitCount", 12, 12)
    window_initialized = False
    last_display = -float("inf")
    # Keep original camera pixels for YOLO; only resize the tracking input.
    tracking_width = 640
    display_interval = 1.0 / 10.0

    # MAIN LOOP
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = (time.monotonic() - start_time) if is_webcam else frame_i / fps
        wall_now = time.monotonic()
        processing_dt = 0.9 * processing_dt + 0.1 * (wall_now - prev_wall)
        prev_wall = wall_now
        loop_dt = now - prev_now if frame_i > 0 else 1.0 / fps
        prev_now = now
        frame_i += 1
        # Row elapsed includes within-row pauses but not turning or offline tuning.
        if clock_last is not None and phase != "TURNING":
            row_elapsed += max(0.0, now - clock_last)
        clock_last = now if phase != "TURNING" and (calibrating or counter.p["cal_min"] is not None) else None
        h, w = frame.shape[:2]
        clean_frame = frame.copy() if photo_countdown is not None and now >= photo_countdown else None

        # Detect both hands in the full frame.
        tracking_frame = frame
        if w > tracking_width:
            tracking_frame = cv2.resize(frame, (tracking_width, max(1, round(h * tracking_width / w))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(img, int(now * 1000))

        # REPNET: keep this row's frames (clean, before drawing) while knitting or calibrating
        if verifier is not None:
            if phase != "TURNING":
                verifier.push(frame, result.hand_landmarks)
            # the row check only works while knitting normally and while the loop is fast enough
            verifier.allowed = phase == "KNITTING" and not calibrating and detector.state == "IDLE"
            verifier.loop_dt = 0.8 * verifier.loop_dt + 0.2 * loop_dt

        hand = pick_hand(result, TARGET_HAND)
        features = None

        if hand is not None:
            features = extract_features(hand, w, h)

            for i, lm in enumerate(hand):
                color = (0, 255, 0) if i in [5, 6, 7, 8] else (150, 150, 150)
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, color, -1)
            for a, b in [(5, 6), (6, 7), (7, 8)]:
                cv2.line(frame, (int(hand[a].x * w), int(hand[a].y * h)),
                         (int(hand[b].x * w), int(hand[b].y * h)), (0, 255, 0), 2)

        hands = {}
        for label in ("Left", "Right"):
            landmarks = pick_hand(result, label)
            if landmarks is not None:
                hands[label] = np.array([[lm.x*w, lm.y*h] for lm in landmarks])

        # counting / recording
        normalized = None
        raw = features[counter.p["feature"]] if features is not None else None
        if calibrating:
            cal_samples.append((now, both_hand_features(result, w, h)))
            cal_motion.append((now, hands))
            for landmarks in result.hand_landmarks:
                for lm in landmarks:
                    cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 3, (0, 200, 255), -1)
        elif photo_countdown is not None or photo_job is not None:
            pass   # PHOTO CHECK: work held up to the camera - no counting, no turn detection
        elif phase == "TURNING":
            if auto and detector.state == "TURNING":
                action, samples = detector.step(now, hands, raw, 0, STITCHES_PER_ROW, counter.last_stitch, knitting_period(counter.p))
                if action == "end":
                    row += 1
                    row_start = counter.count
                    row_elapsed = 0.0
                    clock_last = now
                    post_turn = PostTurnCalibration(counter)
                    phase = "FAST_CALIBRATION"
                    for t, v in samples:
                        recovered = post_turn.update(t, v)
                        if recovered is not None:
                            recovery_method = post_turn.method
                            counter = merge_recovery(counter, recovered, t)
                            post_turn = None
                            phase = "KNITTING"
                            break
                    status_msg = "Automatic turn ended - knit normally"
                    print(f"Auto turn end: {now:.2f}s, row {row}")
        elif phase == "FAST_CALIBRATION":
            recovered = post_turn.update(now, raw)
            if recovered is not None:
                old = counter
                recovery_method = post_turn.method
                counter = merge_recovery(old, recovered, now)
                phase = "KNITTING"
                status_msg = f"Recovered {counter.count - old.count} stitches ({recovery_method})"
                print(f"Post-turn range: {counter.p['cal_min']:.3f} - {counter.p['cal_max']:.3f}")
                print(status_msg, f"| Total: {counter.count}")
                post_turn = None
            else:
                status_msg = post_turn.message
        else:
            if auto and counter.p["cal_min"] is not None:
                action, samples = detector.step(now, hands, raw, counter.count-row_start, STITCHES_PER_ROW, counter.last_stitch, knitting_period(counter.p))
                for t, v in samples:
                    normalized = counter.update(t, v)
                if action == "start":
                    check_line, check_kind, check_until = start_row_check(row, counter.count-row_start), "pending", now + 60
                    progress.confirm_turn()
                    phase = "TURNING"
                    clock_last = None
                    last_row_summary = f"Last R{row}: {speed_text(session_row_stitches(counter.count-row_start), row_elapsed)}"
                    counter.reset_fsm()
                    status_msg = "Automatic turn detected"
                    print(f"Auto turn start: {now:.2f}s, row {row}, count {counter.count-row_start}/{STITCHES_PER_ROW}, error {counter.count-row_start-STITCHES_PER_ROW:+d}")
                elif action == "hold":
                    status_msg = "Checking possible turn"
                elif action == "replay":
                    status_msg = "Turn rejected - buffer replayed"
            else:
                normalized = counter.update(now, raw)

        logger.writerow([now, row, phase, counter.p["feature"], raw, counter.filtered,
                         normalized, counter.p["cal_min"], counter.p["cal_max"],
                         counter.p["low"], counter.p["high"], counter.state,
                         counter.count, int(hand is not None), int(calibrating), row_elapsed,
                         60 * session_row_stitches(counter.count-row_start)/row_elapsed if row_elapsed > 0 else None, TARGET_HAND, len(counter.stitch_times),
                         progress.corrected_total(0 if phase == "TURNING" else counter.count-row_start),
                         int(phase == "KNITTING" and near_row_end(counter.count-row_start, STITCHES_PER_ROW)), recovery_method, detector.state, int(auto), counter.count-row_start,
                         max(0, counter.count-row_start-STITCHES_PER_ROW)])
        p = counter.p
        stitch = counter.count - row_start

        # REPNET: show the verdict for the last finished row when it arrives
        if verifier is not None:
            res = verifier.new_result()
            if res is not None:
                check_kind, check_line, check_until = res[4], res[5], now + 12
                if check_kind == "off":
                    warning_sound("pattern")

        # OFF PATTERN: more stitches in this row than the pattern has -> beep once per extra stitch
        if phase == "KNITTING" and not calibrating and stitch > STITCHES_PER_ROW:
            if over_warned_at != stitch:
                over_warned_at = stitch
                warning_sound("pattern")
        else:
            over_warned_at = None

        if photo_countdown is not None and now >= photo_countdown:
            print("[PHOTO] Countdown completed", flush=True)
            photo_countdown = None

            job = {"frame": clean_frame, "res": None, "err": None}

            def photo_work(job=job):
                print("[YOLO] Worker started", flush=True)

                try:
                    job["res"] = photo_analyse(job["frame"])
                    print("YOLO stitches:", job["res"]["stitches"], flush=True)
                    print("YOLO rows:", job["res"]["rows"], flush=True)

                except Exception as e:
                    job["err"] = e
                    print("YOLO ERROR:", repr(e), flush=True)

            job["thread"] = threading.Thread(
                target=photo_work,
                daemon=True )

            print("[PHOTO] Starting thread", flush=True)

            job["thread"].start()
            photo_job = job

            print("Photo check: counting the stitches...")
            
        # PHOTO CHECK: analysis finished -> show it and calibrate the counter on it
        if photo_job is not None and not photo_job["thread"].is_alive():
            job, photo_job = photo_job, None
            res = job["res"]
            if job["err"] is not None:
                print("Photo check failed:", job["err"])
                check_line, check_kind, check_until = "Photo check failed - see terminal", "unsure", now + 12
            row_done = phase == "TURNING" or (phase == "KNITTING" and stitch >= STITCHES_PER_ROW)
            done_rows = row if row_done else row - 1   # rows finished so far, per the counter
            if res is not None:
                loops, photo_rows = res["stitches"], res["rows"]
                photo_row_done = row_done
                if loops < 3:
                    check_line, check_kind = f"Row {row} photo: needle not found - L or P to retake", "unsure"
                    photo_rows = None
                    photo_undo = (row, counter.count)
                else:
                    diff = loops - STITCHES_PER_ROW
                    rows_differ = photo_rows is not None and photo_rows != done_rows
                    verdict = "OK" if diff == 0 else f"{'+' if diff > 0 else ''}{diff} vs pattern"
                    tolerance = max(3, round(0.25 * STITCHES_PER_ROW))
                    applied = (abs(loops - stitch) <= tolerance and loops <= 1.5 * STITCHES_PER_ROW
                               and phase in ("KNITTING", "TURNING"))
                    if applied:
                        counted = stitch
                        photo_undo = (row, counter.count)
                        counter.count = row_start + loops
                        stitch = loops
                        counter_note = (f"counter {counted} -> set to {loops}" if counted != loops
                                        else f"counter {counted} agrees") + " | L: wrong, retake"
                    else:
                        counter_note = (f"too far from counter {stitch} - not applied"
                                        " | L: retake, +/-: fix by hand")
                        photo_undo = (row, counter.count)
                    photo_badge = (row, loops, applied)
                    parts = [f"Row {row} photo: {loops} of {STITCHES_PER_ROW} stitches {verdict}", counter_note]
                    parts.append(f"rows {photo_rows} (counter {done_rows})" if photo_rows is not None
                                 else "rows not visible")
                    if rows_differ:
                        parts.append("Y: use photo rows")
                    check_line = " | ".join(parts)
                    check_kind = "off" if abs(diff) >= 2 else ("unsure" if diff else "ok")
                    if abs(diff) >= 2:
                        warning_sound("pattern")
                    if not rows_differ:
                        photo_rows = None          # nothing to apply
                check_until = now + 20
                print(check_line)
                print("  KnitCount:", res["message"])
                PHOTO_DIR.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(PHOTO_DIR / f"row{row}_{stamp}.jpg"), job["frame"])
                cv2.imwrite(str(PHOTO_DIR / f"row{row}_{stamp}_checked.jpg"), res["picture"])
                photo_view = (res["picture"], time.monotonic() + PHOTO_SHOW_SECONDS)
            clock_last = None  # exclude the photo time from the row speed
            # Turn detection restarts clean after the photo pose, so holding the work up and
            # lowering it again is never read as a turn, a turn end or a stitch.
            if phase == "TURNING":
                detector.quiet_since = None            # old "hands still" time is stale
                detector.buffer = []
                detector.motion = type(detector.motion)()
            else:
                detector.reset(now)
                counter.reset_fsm()

        # DISPLAY: camera picture + side panel (ui_v4.py). Text no longer covers the video.
        warning = row_warning(stitch, STITCHES_PER_ROW) if phase == "KNITTING" and not calibrating else ""

        # PHOTO CHECK countdown: shrinking ring with the seconds left
        if photo_countdown is not None:
            left = max(0.0, photo_countdown - now)
            cx, cy, r = w // 2, h // 2, max(40, min(w, h) // 7)
            shade = frame.copy()
            cv2.circle(shade, (cx, cy), r + 20, (25, 25, 25), -1)
            cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)
            cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, 360 * left / PHOTO_COUNTDOWN, CAL_COLOUR, 10)
            digit = str(int(np.ceil(left)) if left > 0 else 0)
            size = r / 30
            (tw, th), _ = cv2.getTextSize(digit, cv2.FONT_HERSHEY_SIMPLEX, size, 6)
            cv2.putText(frame, digit, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 6)

        if photo_job is not None:
            msg = "Counting the stitches in the photo..."
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(frame, (w // 2 - tw // 2 - 20, h // 2 - th - 20), (w // 2 + tw // 2 + 20, h // 2 + 20), (25, 25, 25), -1)
            cv2.putText(frame, msg, (w // 2 - tw // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, CAL_COLOUR, 2)

        # PHOTO CHECK result: shown in the video area for a few seconds (any key closes it)
        display = frame
        showing_photo = False
        if photo_view is not None:
            if time.monotonic() < photo_view[1]:
                showing_photo = True
                display = photo_view[0].copy()
                if photo_badge is not None:   # the photo's stitch count, big, bottom right
                    pw, ph = display.shape[1], display.shape[0]
                    result_colour = {"off": WARN_COLOUR, "unsure": NOTE_COLOUR}.get(check_kind, GREEN)
                    big_txt = f"{photo_badge[1]} stitches"
                    size = max(1.2, pw / 900)
                    (tw, th), _ = cv2.getTextSize(big_txt, cv2.FONT_HERSHEY_SIMPLEX, size, 5)
                    cv2.rectangle(display, (pw - tw - 50, ph - th - 60), (pw - 10, ph - 10), (25, 25, 25), -1)
                    cv2.putText(display, big_txt, (pw - tw - 30, ph - 35), cv2.FONT_HERSHEY_SIMPLEX, size, result_colour, 5)
            else:
                photo_view = None

        ui_state = dict(
            person=PERSON, hand=TARGET_HAND, feature=p["feature"], row=row,
            stitch=0 if phase == "TURNING" else stitch, per_row=STITCHES_PER_ROW,
            total=progress.corrected_total(0 if phase == "TURNING" else stitch), raw=len(counter.stitch_times),
            phase=phase, calibrating=calibrating, not_calibrated=p["cal_min"] is None,
            hand_visible=features is not None, normalized=normalized, low=p["low"], high=p["high"],
            fsm=counter.state, speed=speed_text(session_row_stitches(stitch), row_elapsed),
            last_row=("last row " + last_row_summary.split(": ", 1)[-1].replace(" st/min", "")) if last_row_summary else "",
            status_msg=status_msg, adaptive=counter.adaptive, auto=auto, sound_on=SOUND_ON,
            repnet_on=verifier is not None, check_line=check_line if now < check_until else "",
            check_kind=check_kind if now < check_until else "", warning=warning, cal_stitches=CAL_STITCHES,
            photo=(photo_badge[1], photo_badge[2]) if photo_badge is not None and photo_badge[0] == row else None,
            photo_countdown=photo_countdown is not None, photo_counting=photo_job is not None,
            photo_view=showing_photo, processing_fps=1.0 / max(1e-6, processing_dt))
        display_now = time.monotonic()
        if not window_initialized or display_now - last_display >= display_interval:
            canvas = ui.render(display, ui_state)
            cv2.imshow("KnitCount", canvas)
            last_display = display_now
            if not window_initialized:
                cv2.resizeWindow("KnitCount", canvas.shape[1], canvas.shape[0])
                window_initialized = True

    # KEYS
        key = cv2.waitKey(1 if is_webcam else max(1, int(1000 / fps))) & 0xFF
        if key != 255 and photo_view is not None:   # any key closes the checked picture
            photo_view = None
            if key in (27, ord(" ")):
                continue

        if key == ord("q"):
            break

        elif key == ord("c"):
            if phase != "KNITTING":
                print("Finish the turn / recovery first, or press R to reset.")
                continue
            if not calibrating:
                if STITCHES_PER_ROW - stitch < CAL_STITCHES:
                    print("Not enough stitches left in this row for calibration; use a fresh row or lower CAL_STITCHES.")
                    continue
                calibrating = True
                if detector.state == "CANDIDATE":
                    for t, v in detector.buffer: counter.update(t, v)
                detector.reset(now)
                cal_motion = []
                cal_samples = []
                clock_last = now
                status_msg = "Both hands visible; hold still 1 s, then knit"
                print(f"Calibration started - knit exactly {CAL_STITCHES} stitches")
            else:
                calibrating = False
                print(f"Tuning on {len(cal_samples)} frames...")
                params, status_msg = autotune_hands(cal_samples, CAL_STITCHES)
                print(status_msg)
                # C confirms the user physically knitted CAL_STITCHES on this project.
                counter.count += CAL_STITCHES
                cal_credit += CAL_STITCHES
                print(f"Credited {CAL_STITCHES} calibration stitches | Total: {counter.count}")
                clock_last = None  # exclude offline parameter search time
                if params is not None and status_msg.startswith("OK:"):
                    params.update(motion_profile(cal_motion))
                    detector = TurnDetector(params)
                    old_counter = counter
                    counter = StitchCounter(params, adaptive=old_counter.adaptive)
                    counter.count = old_counter.count
                    counter.last_stitch = old_counter.last_stitch
                    counter.stitch_times = old_counter.stitch_times.copy()
                    TARGET_HAND = params["hand"]
                    if verifier is not None:   # REPNET: match the window to this knitter's rhythm
                        verifier.set_period(knitting_period(params))
                    save_profile(PERSON, params)
                    print("Saved profile:", json.dumps(params, indent=2))
                else:
                    counter.reset_fsm()
                    print("Calibration fit not exact; previous settings retained. Known stitches credited.")

        elif key == ord("p"):   # PHOTO CHECK: countdown, then check this row on a picture
            if PHOTO_ERROR:
                print("Photo check not available:", PHOTO_ERROR)
            elif photo_countdown is not None or photo_job is not None:
                pass   # a photo check is already running
            elif calibrating:
                print("Finish calibration first.")
            else:
                start_photo_countdown()
                print(f"Photo check in {PHOTO_COUNTDOWN:.0f} s - hold the needle up to the camera")

        elif key == ord("l"):   # PHOTO CHECK: don't agree with the photo -> undo and retake
            if photo_countdown is not None or photo_job is not None:
                pass   # a photo check is already running
            elif photo_undo is None or photo_undo[0] != row:
                print("No photo correction to undo for this row - press P for a photo check.")
            elif calibrating:
                print("Finish calibration first.")
            else:
                counter.count = photo_undo[1]
                photo_undo = None
                photo_badge = None
                photo_rows = None
                start_photo_countdown()
                check_line, check_kind, check_until = (
                    f"Photo rejected - counter back to {counter.count - row_start}, retaking", "unsure", now + 8)
                print(check_line)

        elif key == ord("y"):   # PHOTO CHECK: take over the photo's row count
            if photo_rows is None:
                print("No photo row count to apply - take a photo check first.")
            elif calibrating:
                print("Finish calibration first.")
            else:
                # photo_rows = rows finished. If the row was done when the photo was taken,
                # that finished row is the current one; otherwise the next row is in progress.
                row = max(1, photo_rows if photo_row_done else photo_rows + 1)
                progress.completed = row if phase == "TURNING" else row - 1
                status_msg = f"Rows set from photo: {photo_rows} done, row {row}"
                check_line, check_kind, check_until = status_msg, "ok", now + 8
                print(status_msg)
                photo_rows = None

        elif key == ord("s"):   # mute / unmute warning sounds
            SOUND_ON = not SOUND_ON
            print("Warning sound:", "ON" if SOUND_ON else "OFF")

        elif key == ord("k"):   # REPNET row check on / off
            if verifier is None and RowVerifier is not None:
                try:
                    verifier = RowVerifier(fps, knitting_period(counter.p))
                except Exception as e:
                    print("RepNet row check not available:", e)
            elif verifier is not None:
                verifier = None
                check_line = ""
            print("RepNet row check:", "ON" if verifier is not None else "OFF")

        elif key == ord("a"):
            counter.adaptive = not counter.adaptive
            counter.history.clear()
            print("Adaptive calibration:", "ON" if counter.adaptive else "OFF")

        elif key == ord("t"):
            if detector.state == "CANDIDATE":
                for t, v in detector.buffer: counter.update(t, v)
            detector.reset(now)
            auto = not auto
            status_msg = f"Automatic turning: {'ON' if auto else 'OFF'}"
            print(status_msg)

        elif key == ord("n"):
            if detector.state == "CANDIDATE":
                for t, v in detector.buffer: counter.update(t, v)
                stitch = counter.count-row_start
            detector.reset(now)
            if calibrating or counter.p["cal_min"] is None:
                print("Complete initial calibration first.")
            elif phase in ("KNITTING", "FAST_CALIBRATION"):
                if phase == "FAST_CALIBRATION":
                    counter = merge_recovery(counter, post_turn.finish(), now)
                    recovery_method = post_turn.method
                    post_turn = None
                    phase = "KNITTING"
                    stitch = counter.count - row_start
                check_line, check_kind, check_until = start_row_check(row, stitch), "pending", now + 60
                progress.confirm_turn()
                phase = "TURNING"
                clock_last = None
                last_row_summary = f"Last R{row}: {speed_text(session_row_stitches(stitch), row_elapsed)}"
                print(f"Row {row}: {stitch} counted / {STITCHES_PER_ROW} expected; error {stitch-STITCHES_PER_ROW:+d}; {row_elapsed:.1f}s; {speed_text(session_row_stitches(stitch), row_elapsed)}")
                counter.reset_fsm()
                status_msg = "Counting paused; turn fabric, then press N"
                print(f"Row {row} finished with {stitch} detected stitches. {status_msg}")
            elif phase == "TURNING":
                row += 1
                row_start = counter.count
                row_elapsed = 0.0
                clock_last = now
                counter.reset_fsm()
                post_turn = PostTurnCalibration(counter)
                phase = "FAST_CALIBRATION"
                status_msg = "Knit normally - recovering buffered movements"
                print(f"Row {row}: {status_msg}")

        elif key in (ord("+"), ord("="), ord("-")):
            if phase == "KNITTING" and not calibrating:
                counter.count = max(row_start, counter.count + (1 if key != ord("-") else -1))
                print(f"Manual correction: total {counter.count}, row stitches {counter.count-row_start}")

        elif key == ord("r"):
            detector.reset(now)
            counter.reset_count()
            row_elapsed = 0.0
            clock_last = None
            last_row_summary = ""
            cal_credit = 0
            initial_credit = 0
            progress = RowProgress(STITCHES_PER_ROW)
            recovery_method = ""
            row, row_start = 1, 0
            phase = "KNITTING"
            post_turn = None
            calibrating = False
            cal_samples = []
            status_msg = "Counter reset"
            check_line = ""
            photo_rows = None
            photo_countdown = None
            photo_job = None
            photo_view = None
            photo_badge = None
            photo_undo = None
            if verifier is not None:   # REPNET
                verifier.reset()


    if detector.state == "CANDIDATE":
        for t, v in detector.buffer: counter.update(t, v)
    log_file.close()
    print("Diagnostic log:", log_path)
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    if phase == "FAST_CALIBRATION":
        counter = merge_recovery(counter, post_turn.finish(), now)
        print("Final pending buffer replayed with previous parameters.")
    print("Final stitch count:", counter.count)
    print("Raw detected stitches:", len(counter.stitch_times))
    print("Corrected progress:", progress.corrected_total(0 if phase == "TURNING" else counter.count-row_start))
    print("Calibration stitches credited:", cal_credit)
    print("Starting stitches credited:", initial_credit)
    if phase != "TURNING":
        print(f"Current row {row}: {counter.count-row_start} stitches, {speed_text(session_row_stitches(counter.count-row_start), row_elapsed)}")

if __name__ == "__main__":
    main()