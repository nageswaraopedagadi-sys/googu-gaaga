"""
wellness/drink.py
------------------
Guesses "that was a drink of water" from the camera, by combining signals:

   a cup or bottle is IN YOUR HAND   (object detector + wrist position)
   and your hand is AT YOUR MOUTH    (pose: wrist next to mouth)
   and it STAYS there for a moment   (about 1.5 s, so a quick scratch doesn't count)

Any one of these alone is unreliable. Together they are decent, not perfect:
  * a cup hidden behind your hand is remembered for a few seconds after it was
    last seen in your hand;
  * after one drink it waits (cooldown) before it can fire again.
Expect misses (cup hidden, camera angle) and the odd false alarm. The sure way to
log a drink is still to say "I drank water".

DrinkDetector is pure logic (time and positions are passed in) so it is unit-tested.
CupDetector wraps MediaPipe's object detector (needs --pose's packages).
"""
import math
import os

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]          # x, y, w, h as fractions of the frame

CUP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
                 "efficientdet_lite0/float16/latest/efficientdet_lite0.tflite")
CUP_CLASSES = ["cup", "bottle", "wine glass"]


def _centre(b: Box) -> Point:
    return (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class DrinkDetector:
    def __init__(self, hold_s: float = 1.5, near: float = 0.38, grab: float = 0.30,
                 cup_memory_s: float = 4.0, cooldown_s: float = 20.0, gap_s: float = 0.8,
                 min_sightings: int = 3, hand_hold_s: float = 2.0, hand_near: float = 0.15):
        self.hold_s, self.near, self.grab = hold_s, near, grab
        self.cup_memory_s, self.cooldown_s, self.gap_s = cup_memory_s, cooldown_s, gap_s
        self._active_since: Optional[float] = None
        self._last_active: Optional[float] = None
        self._cup_in_hand_at: Optional[float] = None
        self.min_sightings = min_sightings
        self.hand_hold_s = hand_hold_s          # a hand held at the mouth this long counts even if no cup is seen
        self.hand_near = hand_near              # the no-cup backup needs the wrist really close to the mouth (resting hands sit at ~0.2)
        self._hand_score = 0.0
        self._hand_t: Optional[float] = None
        self._sightings: List[float] = []      # when a cup was seen in the hand or at the mouth
        self._cooldown_until = 0.0
        self.debug = "-"

    def update(self, now: float, mouth: Optional[Point], wrists: Sequence[Point],
               cups: Sequence[Box]) -> bool:
        """Feed one frame's mouth, wrists and cup boxes. True when a drink is detected."""
        centres = [_centre(b) for b in cups]
        if any(_dist(c, w) < self.grab for c in centres for w in wrists):
            self._cup_in_hand_at = now
            self._sightings.append(now)
        elif mouth is not None and any(_dist(c, mouth) < self.near for c in centres):
            self._sightings.append(now)
        # a single wrong guess of the cup detector must not count: it takes several separate sightings
        self._sightings = [t for t in self._sightings if now - t <= self.cup_memory_s]

        dw = min((_dist(w, mouth) for w in wrists), default=None) if mouth is not None else None
        dc = min((_dist(c, w) for c in centres for w in wrists), default=None)
        dm = min((_dist(c, mouth) for c in centres), default=None) if mouth is not None else None
        self.debug = (f"wrist-mouth={'-' if dw is None else f'{dw:.2f}'} "
                      f"cup-wrist={'-' if dc is None else f'{dc:.2f}'} "
                      f"cup-mouth={'-' if dm is None else f'{dm:.2f}'}")
        active = False
        hand_near = bool(mouth is not None and wrists and any(_dist(w, mouth) < self.near for w in wrists))
        if hand_near:
            active = len(self._sightings) >= self.min_sightings
        # backup for when the cup is not recognised: a hand held up at the mouth for a couple of seconds
        # time with the hand up builds a score; a moment of lost tracking only slows it, a real pause drains it
        gap = (now - self._hand_t) if self._hand_t is not None else 0.0
        if gap > 1.0:                           # nothing seen for a while: start over
            self._hand_score = 0.0
        dt = gap if gap <= 1.0 else 0.0
        self._hand_t = now
        hand_close = bool(mouth is not None and wrists and any(_dist(w, mouth) < self.hand_near for w in wrists))
        if hand_close:
            self._hand_score += dt
            if self._hand_score >= self.hand_hold_s and now >= self._cooldown_until:
                self._cooldown_until = now + self.cooldown_s
                self._hand_score = 0.0
                self._active_since = None
                return True
        else:
            self._hand_score = max(0.0, self._hand_score - dt * 0.5)

        if active:
            if self._active_since is None or (self._last_active is not None
                                              and now - self._last_active > self.gap_s):
                self._active_since = now
            self._last_active = now
            if now - self._active_since >= self.hold_s and now >= self._cooldown_until:
                self._cooldown_until = now + self.cooldown_s
                self._active_since = None
                return True
        elif self._last_active is not None and now - self._last_active > self.gap_s:
            self._active_since = None
        return False


class CupDetector:
    """Finds cups, bottles and glasses in a frame (MediaPipe object detector)."""

    def __init__(self, score: float = 0.2, classes=None, max_results: int = 5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from pose import ensure_model
        path = ensure_model(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "efficientdet_lite0.tflite"), CUP_MODEL_URL)
        opts = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path,
                                                delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE, score_threshold=score,
            category_allowlist=list(classes or CUP_CLASSES), max_results=max_results)
        self._det = vision.ObjectDetector.create_from_options(opts)
        self._mp = mp
        self.last_boxes: List[Box] = []

    def detect(self, frame_bgr) -> List[Box]:
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        self.last_boxes = [(d.bounding_box.origin_x / w, d.bounding_box.origin_y / h,
                            d.bounding_box.width / w, d.bounding_box.height / h)
                           for d in res.detections]
        return self.last_boxes
