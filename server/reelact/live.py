"""Live Preview: per-frame SAM 2 segmentation plus compositing. Not generative video."""
import time

import cv2
import numpy as np

from . import ops, perception, safety

MODES = ("outline", "blur_background", "replace_background", "recolor", "isolate", "grade")


def usable(mask, score):
    return score >= 0.3 and mask.sum() >= 50


def appearance(frame, mask):
    """Coarse colour histogram (Lab) of the masked pixels."""
    lab = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2LAB)
    hist = cv2.calcHist([lab], [0, 1, 2], mask.astype(np.uint8), [4, 10, 10], [0, 256, 60, 200, 60, 200])
    return hist / max(hist.sum(), 1)


def similarity(a, b):
    return float(np.minimum(a, b).sum())


class Session:
    def __init__(self):
        self.box = None  # fractions of the frame: the upload size changes with server speed
        self.target = None  # what was selected, kept while it is out of sight so it can be found again
        self.pending = None  # click or text awaiting the next frame
        self.config = {"mode": "outline", "color": "red", "look": "teal_orange"}
        self.background = None
        self.notice = None

    def configure(self, message):
        for key in ("mode", "color", "look"):
            if key in message:
                self.config[key] = message[key]
        if message.get("click"):
            self.pending, self.box, self.target = ("click", message["click"]), None, None
        if message.get("text"):
            safety.check_text(message["text"])
            self.pending, self.box, self.target = ("text", message["text"]), None, None
        if message.get("clear"):
            self.pending, self.box, self.target = None, None, None

    def warm(self):
        """Load the models and compile their kernels, so the first selection is not seconds behind the camera."""
        blank = np.zeros((360, 640, 3), np.uint8)
        perception.detect(blank, "person")
        perception.segment_image(blank, points=[[320, 180]])

    def _mask(self, frame):
        h, w = frame.shape[:2]
        if self.pending:
            kind, value = self.pending
            self.pending = None
            text = value if kind == "text" else None
            if kind == "click":
                mask, score = perception.segment_image(frame, points=[[value[0] * w, value[1] * h]])
            else:
                found = perception.detect(frame, value)
                if not found:
                    self.notice = f"'{value}' was not found. Click the object instead."
                    return None, 0.0
                mask, score = perception.segment_image(frame, box=found[0]["box"])
            if not usable(mask, score):
                return None, score
            look = appearance(frame, mask)
            self.target = {"text": text, "first": look, "recent": look, "missed": 0}
            self._remember(frame, mask, look)
            return mask, score
        if not self.target:
            return None, 0.0
        if not self.target["missed"]:
            mask, score = perception.segment_image(frame, box=self._pixels(self.box, w, h))
            if usable(mask, score):
                look = appearance(frame, mask)
                # Only a sudden change of colour is rejected, so turning or changing light does not drop it.
                if similarity(look, self.target["recent"]) >= 0.35:
                    self._remember(frame, mask, look)
                    return mask, score
        return self._search(frame)

    def _search(self, frame):
        """Look for a lost object; accept only something of a similar colour and size."""
        h, w = frame.shape[:2]
        target = self.target
        target["missed"] += 1
        boxes = []
        small = cv2.resize(frame, (320, max(round(320 * h / w), 1)))
        sh, sw = small.shape[:2]
        patch = target["patch"]
        th, tw = max(round(patch[1] * sh), 8), max(round(patch[1] * sh * patch[2]), 8)
        if th < sh and tw < sw:
            match = cv2.matchTemplate(small, cv2.resize(patch[0], (tw, th)), cv2.TM_CCOEFF_NORMED)
            _, best, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(match, posinf=0, neginf=0))
            if best > 0.35:
                boxes.append(self._pixels([x / sw, y / sh, (x + tw) / sw, (y + th) / sh], w, h))
        # Three ways to look, taking turns, so a poor picture match cannot starve the others.
        if target["missed"] % 2 == 1:
            boxes.append(self._pixels(self.box, w, h))  # it may have come back to where it was
        if target["text"] and target["missed"] % 3 == 0:
            boxes += [d["box"] for d in perception.detect(frame, target["text"])[:1]]
        best_score = 0.0
        for box in boxes:
            mask, score = perception.segment_image(frame, box=box)
            best_score = max(best_score, score)
            if not usable(mask, score) or not 0.35 < mask.mean() / target["area"] < 3:
                continue
            look = appearance(frame, mask)
            if max(similarity(look, target["first"]), similarity(look, target["recent"])) >= 0.55:
                target["missed"] = 0
                self._remember(frame, mask, look)
                return mask, score
        return None, min(best_score, 0.29)

    def _remember(self, frame, mask, look):
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        pad = 6  # the next frame is prompted with this box
        self.box = [float(max(x0 - pad, 0) / w), float(max(y0 - pad, 0) / h),
                    float(min(x1 + pad, w - 1) / w), float(min(y1 + pad, h - 1) / h)]
        crop = frame[y0:y1, x0:x1]
        scale = 320 / w
        patch = cv2.resize(crop, (max(round(crop.shape[1] * scale), 8), max(round(crop.shape[0] * scale), 8)))
        self.target.update(recent=look, area=float(mask.mean()),
                           patch=(patch, (y1 - y0) / h, (x1 - x0) / max(y1 - y0, 1)))

    @staticmethod
    def _pixels(box, w, h):
        return (np.array(box) * [w, h, w, h]).tolist()

    def process(self, jpeg):
        start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or max(bgr.shape) > 1280:
            raise ValueError("Bad frame.")
        frame = bgr[..., ::-1].copy()
        mask, score = self._mask(frame)
        segmented = time.perf_counter()
        out, mode = frame, self.config["mode"]
        if mode == "grade":
            look = ops.GRADES.get(self.config["look"], ops.GRADES["teal_orange"])
            out = np.clip(look(frame.astype(np.float32)), 0, 255).astype(np.uint8)
        elif mask is not None:
            alpha = ops.soft(mask)
            if mode == "blur_background":
                out = ops.blend(cv2.GaussianBlur(frame, (0, 0), 9), frame.astype(np.float32), alpha)
            elif mode in ("replace_background", "isolate"):
                h, w = mask.shape
                back = ops.cover(self.background, w, h) if mode == "replace_background" and self.background is not None \
                    else np.full_like(frame, (0, 177, 64))
                out = ops.blend(back.astype(np.float32), frame.astype(np.float32), alpha)
            elif mode == "recolor":
                ctx = ops.Context(frame[None], 24, mask[None])
                out = ops.recolor(ctx, {"color": self.config["color"]})[0]
            else:
                out = ops.blend(frame, np.full_like(frame, (67, 217, 173)), alpha * 0.45)
        ok, encoded = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        end = time.perf_counter()
        notice, self.notice = self.notice, None
        return encoded.tobytes(), {"notice": notice, "latency_ms": round((end - start) * 1000), "segmentation_ms": round((segmented - start) * 1000),
                                   "tracking_confidence": round(score, 3), "selected": mask is not None,
                                   "searching": mask is None and self.target is not None,
                                   "engine": "Live Preview: SAM 2 + compositing (not generative)"}
