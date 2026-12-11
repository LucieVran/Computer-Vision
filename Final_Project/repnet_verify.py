"""
RepNet row verification for the live knit counter (V4).

RepNet (Dwibedi et al., CVPR 2020) counts repeated motion in video without
knowing what the motion is. Here it VERIFIES each row: while you knit, the
frames of the current row are kept (small, 112x112). When a turn starts
(automatic or N), RepNet counts the whole row in the background and the
counter shows a verdict:

  ROW OK         RepNet agrees with the pattern  -> fine, even if the counter missed some
  RepNet unsure  only RepNet is off the pattern  -> ignored (RepNet is weak during pauses)
  OFF PATTERN    counter AND RepNet both off the pattern -> beep, check your knitting

RepNet never changes the count. In our offline test on 14 scenario videos,
counting whole rows like this was far more accurate (13% error) than RepNet
on short clips (24%).

Setup (once):
  git clone https://github.com/materight/RepNet-pytorch
  pip install torch torchvision timm
  Download pytorch_weights.pth from huggingface.co/materight/repnet into
  RepNet-pytorch/checkpoints/
  In RepNet-pytorch/repnet/model.py replace
      encoder = torch.hub.load('huggingface/pytorch-image-models', 'resnetv2_50')
  with
      import timm; encoder = timm.create_model('resnetv2_50', pretrained=False)
  Set REPNET_DIR below (or the REPNET_DIR environment variable) to that folder.
"""

import os
import sys
import threading
import time

import cv2
import numpy as np

REPNET_DIR = os.environ.get("REPNET_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "RepNet-pytorch"))
CROP_TO_HANDS = False   # whole frame was more accurate on our scenario videos (13% vs 17%)
MAX_ROW_SECONDS = 240   # keep at most this much video per row (memory)
TOLERANCE = 3           # a row within +-2 of the pattern counts as OK
MIN_LOOP_FPS = 20       # RepNet pauses whenever the camera loop drops below this


def hands_box(hand_landmarks, w, h, pad=0.35):
    if not hand_landmarks:
        return None
    xs = np.array([lm.x * w for hand in hand_landmarks for lm in hand])
    ys = np.array([lm.y * h for hand in hand_landmarks for lm in hand])
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    size = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad)
    return np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2])


def verdict(counter_n, repnet_n, expected):
    """Return (kind, text). kind: 'ok', 'unsure' or 'off'."""
    r = int(round(repnet_n))
    if abs(r - expected) < TOLERANCE:
        extra = f" (counter had {counter_n})" if abs(counter_n - expected) >= TOLERANCE else ""
        return "ok", f"ROW OK: RepNet {r} of {expected}{extra}"
    if abs(counter_n - expected) < TOLERANCE:
        return "unsure", f"RepNet unsure ({r}); counter {counter_n} of {expected} - kept"
    return "off", f"OFF PATTERN? counter {counter_n}, RepNet {r}, pattern {expected} - check the row"


class RowVerifier:
    def __init__(self, fps, period_s=2.0, device=None):
        import torch
        sys.path.insert(0, REPNET_DIR)
        from repnet.model import RepNet

        self.torch = torch
        torch.set_num_threads(1)   # leave the other cores to MediaPipe and the camera loop
        self.allowed = False       # set by the main loop: only work while knitting normally
        self.loop_dt = 0.0         # set by the main loop: time per camera frame
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RepNet()
        weights = os.path.join(REPNET_DIR, "checkpoints", "pytorch_weights.pth")
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)
        self.fps = fps
        self.frames = []
        self.box = None
        self.busy = False
        self.lock = threading.Lock()
        self.results = []          # (row, counter_n, repnet_n, expected, kind, text)
        self.set_period(period_s)

    def set_period(self, period_s):
        """Strides to try: about 4 stitches per 64-frame window, plus neighbours."""
        s0 = int(np.clip(round(period_s * self.fps * 4 / 64), 2, 8))
        self.strides = sorted({max(2, s0 - 1), s0, min(8, s0 + 1), min(8, s0 + 2)})

    def push(self, frame_bgr, hand_landmarks=None):
        """Call once per frame while the current row is being knitted."""
        img = frame_bgr
        if CROP_TO_HANDS:
            h, w = frame_bgr.shape[:2]
            new = hands_box(hand_landmarks, w, h)
            if new is not None:
                self.box = new if self.box is None else 0.8 * self.box + 0.2 * new
            if self.box is not None:
                x1, y1, x2, y2 = self.box.astype(int)
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 - x1 > 32 and y2 - y1 > 32:
                    img = frame_bgr[y1:y2, x1:x2]
        self.frames.append(cv2.cvtColor(cv2.resize(img, (112, 112)), cv2.COLOR_BGR2RGB))
        if len(self.frames) > MAX_ROW_SECONDS * self.fps:
            self.frames.pop(0)

    def reset(self):
        """Forget the frames of the current row (new row, reset)."""
        self.frames = []
        self.box = None

    def finish_row(self, row, counter_n, expected):
        """Call when a turn starts: count this row in the background, then start a new row."""
        frames, self.frames = self.frames, []
        self.box = None
        if len(frames) < 64 * min(self.strides):
            return False
        threading.Thread(target=self._run, args=(row, counter_n, expected, frames), daemon=True).start()
        return True

    def _wait_for_quiet(self):
        """Only run while knitting normally and while the camera loop keeps its frame rate."""
        while not self.allowed or self.loop_dt > 1.0 / MIN_LOOP_FPS:
            time.sleep(0.1)
        time.sleep(0.03)   # small pause between pieces of work

    def _count(self, frames):
        torch = self.torch
        best = None
        for s in self.strides:
            sub = frames[::s]
            if len(sub) < 32:
                continue
            n = int(np.ceil(len(sub) / 64)) * 64
            sub = sub + [sub[-1]] * (n - len(sub))
            x = torch.from_numpy(np.stack(sub)).float().div(255).sub(0.5).div(0.5)
            x = x.permute(0, 3, 1, 2).unflatten(0, (-1, 64)).movedim(1, 2)   # B x C x 64 x H x W
            lengths, scores = [], []
            with torch.no_grad():
                for b in range(x.shape[0]):
                    self._wait_for_quiet()
                    pl, ps, _ = self.model(x[b:b + 1].to(self.device))
                    lengths.append(pl[0].cpu()); scores.append(ps[0].cpu())
            conf, _, cum, _ = self.model.get_counts(torch.cat(lengths), torch.cat(scores), s)
            c = float(cum[:len(frames)][-1]) if len(cum) else 0.0
            if best is None or float(conf) > best[1]:
                best = (c, float(conf))
        return best[0] if best else None

    def _run(self, row, counter_n, expected, frames):
        self.busy = True
        if sys.platform.startswith("win"):   # lowest thread priority on Windows
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -2)
            except Exception:
                pass
        try:
            r = self._count(frames)
            if r is not None:
                kind, text = verdict(counter_n, r, expected)
                with self.lock:
                    self.results.append((row, counter_n, r, expected, kind, f"Row {row}: {text}"))
                print(f"RepNet row check - row {row}: counter {counter_n}, RepNet {r:.1f}, pattern {expected} -> {kind}")
        except Exception as e:   # never let the check crash the counter
            print("RepNet row check failed:", e)
        finally:
            self.busy = False

    def new_result(self):
        """Return the newest unseen result once, else None."""
        with self.lock:
            if self.results and not getattr(self, "_seen", 0) == len(self.results):
                self._seen = len(self.results)
                return self.results[-1]
        return None

