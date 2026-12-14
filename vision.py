"""
wellness/vision.py
------------------
Answers questions about what the camera sees right now:

    "how many people are in the room?"
    "how many blue shirts?"  /  "how many people are wearing red?"

How: an object detector finds each person; for shirt colour we look at the
patch of the box where the torso is and name its dominant colour.

Honest limits (say these out loud if you ever demo it):
  * it only counts people the camera can see; someone behind you, hidden or
    out of frame is missed, and two people overlapping may count as one;
  * colour is a guess from the pixels: jackets over shirts, patterned tops,
    dim light or a coloured lamp can fool it. It works best in even daylight.

Everything runs on this computer; no picture leaves it.
"""
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]        # x, y, w, h as fractions of the frame

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
_ALIASES = {"grey": "gray", "violet": "purple", "navy": "blue", "maroon": "red", "tan": "brown"}

_PEOPLE_Q = re.compile(r"\bhow many (?:people|persons|humans|folks|of us|are (?:in|there)|in)\b|"
                       r"\bhow many are (?:in|here)\b|\bcount (?:the )?(?:people|persons)\b|"
                       r"\bwho(?:'s| is| else is) (?:in|here)\b|\bis anyone (?:else )?(?:here|in)\b", re.I)
_COLOR_WORDS = "|".join(COLORS + list(_ALIASES))
_COLOR_Q = re.compile(rf"\b(?:how many|count)\b.*\b({_COLOR_WORDS})\b", re.I)


def parse_question(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """('color', 'blue') for colour questions, ('people', None) for headcount, else None."""
    m = _COLOR_Q.search(text)
    if m:
        c = m.group(1).lower()
        return "color", _ALIASES.get(c, c)
    if _PEOPLE_Q.search(text):
        return "people", None
    return None


def _iou(a: Box, b: Box) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def merge_overlaps(boxes: Sequence[Box], iou: float = 0.5) -> List[Box]:
    """One box per person: when two boxes overlap heavily keep the bigger one."""
    kept: List[Box] = []
    for b in sorted(boxes, key=lambda b: -(b[2] * b[3])):
        if all(_iou(b, k) < iou for k in kept):
            kept.append(b)
    return kept


def torso_pixels(frame, box: Box):
    """The part of the frame where this person's shirt is."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box
    full_body = (h * fh) / max(1.0, w * fw) >= 1.6
    r0, r1 = (0.22, 0.48) if full_body else (0.45, 0.85)
    x0, x1 = x + 0.25 * w, x + 0.75 * w
    y0, y1 = y + r0 * h, y + r1 * h
    px0, px1 = max(0, int(x0 * fw)), min(fw, int(x1 * fw))
    py0, py1 = max(0, int(y0 * fh)), min(fh, int(y1 * fh))
    if px1 - px0 < 2 or py1 - py0 < 2:
        return None
    return frame[py0:py1, px0:px1]


def classify_color(patch_bgr) -> Optional[str]:
    """Dominant colour name of a BGR patch, or None if there's nothing to judge."""
    import cv2
    import numpy as np
    if patch_bgr is None or patch_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    n = len(h)
    black = v < 55
    white = (~black) & (s < 40) & (v >= 170)
    gray = (~black) & (s < 40) & (v >= 55) & (v < 170)
    chroma = (~black) & (s >= 40)

    def hue(lo, hi, extra=None):
        m = chroma & (h >= lo) & (h < hi)
        return m if extra is None else m & extra

    counts: Dict[str, int] = {
        "black": int(black.sum()), "white": int(white.sum()), "gray": int(gray.sum()),
        "red": int((chroma & ((h < 8) | (h >= 170))).sum()),
        "orange": int(hue(8, 20, v >= 140).sum()),
        "brown": int(hue(8, 20, v < 140).sum()),
        "yellow": int(hue(20, 35).sum()),
        "green": int(hue(35, 85).sum()),
        "blue": int(hue(85, 130).sum()),
        "purple": int(hue(130, 150).sum()),
        "pink": int(hue(150, 170).sum()),
    }
    # a coloured shirt has some neutral pixels (shadows, folds); prefer the colour if it is a good share
    best = max(counts, key=counts.get)
    colored = {k: c for k, c in counts.items() if k not in ("black", "white", "gray")}
    best_col = max(colored, key=colored.get)
    if colored[best_col] >= 0.30 * n:
        return best_col
    return best if counts[best] >= 0.30 * n else None


def answer(kind: str, color: Optional[str], people: int, colors: List[Optional[str]]) -> str:
    if people == 0:
        return "I don't see anyone right now."
    noun = "person" if people == 1 else "people"
    if kind == "people":
        return f"I can see {people} {noun}."
    n = sum(1 for c in colors if c == color)
    if n == 0:
        return f"I can see {people} {noun}, and nobody is wearing {color} that I can tell."
    if people == 1:
        return f"Yes, the person I can see is wearing {color}."
    return f"{n} of the {people} people {'is' if n == 1 else 'are'} wearing {color}."


class Vision:
    """Voice entry point. frame_fn() returns the latest camera frame; detector_fn() builds
    a person detector (called once, the first time it's needed)."""

    def __init__(self, frame_fn: Callable[[], object], detector_fn: Callable[[], object]):
        self._frame_fn, self._detector_fn = frame_fn, detector_fn
        self._detector = None
        self.last_boxes: List[Box] = []

    def handle(self, text: str) -> Optional[str]:
        q = parse_question(text)
        if q is None:
            return None
        kind, color = q
        frame = self._frame_fn()
        if frame is None:
            return "My camera is off. Say camera on, then ask me again."
        try:
            if self._detector is None:
                self._detector = self._detector_fn()
            boxes = merge_overlaps(self._detector.detect(frame))
        except Exception as e:
            return f"I can't count people yet. {e}"
        self.last_boxes = boxes
        colors = [classify_color(torso_pixels(frame, b)) for b in boxes] if kind == "color" else []
        return answer(kind, color, len(boxes), colors)
