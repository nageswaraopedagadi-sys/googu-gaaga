"""
wellness/posture.py
--------------------
Tells SITTING from STANDING using where your face is in the camera picture.

How: for the first few seconds it learns what "sitting" looks like for you (how
high your face is in the frame, and how big). After that, if your face rises a
lot, or gets much smaller (you stepped back), you count as STANDING. If you
stand close to a low camera your face usually leaves the picture entirely,
which the presence check already treats as away.

Honest limits: this is a rule of thumb, not body tracking. It depends on the
camera staying put, and leaning way back may be read as standing. Tell it to
"recalibrate" (or restart) if you move the laptop or change chairs.

Pure logic (time and face box are passed in), so it is unit-tested.
"""
from statistics import median
from typing import List, Optional, Tuple

Box = Tuple[float, float, float, float]    # x, y, w, h as fractions of the frame


class PostureTracker:
    def __init__(self, calib_s: float = 4.0, min_samples: int = 4,
                 rise: float = 0.12, shrink: float = 0.7, hold_s: float = 2.0):
        self.calib_s, self.min_samples = calib_s, min_samples
        self.rise, self.shrink, self.hold_s = rise, shrink, hold_s
        self.reset()

    def reset(self):
        self.state = "calibrating"
        self.base_cy: Optional[float] = None
        self.base_h: Optional[float] = None
        self._samples: List[Tuple[float, float]] = []
        self._calib_start: Optional[float] = None
        self._cand = "sitting"
        self._cand_since: Optional[float] = None

    @staticmethod
    def _measure(box: Box):
        _, y, _, h = box
        return y + h / 2.0, h

    def is_stood(self, box: Box) -> bool:
        cy, h = self._measure(box)
        return (cy < self.base_cy - self.rise) or (h < self.base_h * self.shrink)

    def update(self, now: float, box: Optional[Box], legs_visible: bool = False) -> str:
        """box = this frame's face/shoulders (or None); legs_visible = hips and knees
        are in view (clearly standing). Returns calibrating / sitting / standing."""
        if box is None:
            if legs_visible and self.state == "sitting":
                box = (0.0, 0.0, 0.0, 0.0)     # legs seen but no usable box: still counts
            else:
                return self.state              # nothing usable this frame: keep the last answer
        cy, h = self._measure(box)

        if self.state == "calibrating":
            if legs_visible:
                return self.state              # standing while learning: don't learn from it
            if self._calib_start is None:
                self._calib_start = now
            self._samples.append((cy, h))
            if now - self._calib_start >= self.calib_s and len(self._samples) >= self.min_samples:
                self.base_cy = median(s[0] for s in self._samples)
                self.base_h = median(s[1] for s in self._samples)
                self.state, self._cand, self._cand_since = "sitting", "sitting", now
            return self.state

        cand = "standing" if (legs_visible or self.is_stood(box)) else "sitting"
        if cand != self._cand:
            self._cand, self._cand_since = cand, now
        if cand != self.state and now - self._cand_since >= self.hold_s:
            self.state = cand
        if self.state == "sitting" and cand == "sitting":      # follow slow, normal drift
            self.base_cy += 0.01 * (cy - self.base_cy)
            self.base_h += 0.01 * (h - self.base_h)
        return self.state
