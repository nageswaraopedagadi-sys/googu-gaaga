"""
wellness/detect.py
-------------------
Decides "is a person at the desk?" from camera frames, entirely on this
computer. No frame is saved or sent anywhere.

Method (deliberately simple, for a first prototype): OpenCV's bundled face
detectors -- frontal, plus left and right profile -- run on a shrunken
grayscale copy of each frame. A person counts as present until no face has
been seen for `grace_s` seconds, which smooths over looking down at a
keyboard, turning your head, or a missed frame.

Known limits (expected, and why the real bot may use a better detector):
  * Needs your face to be visible some of the time; a long stretch looking far
    away from the camera or wearing a mask can read as "absent".
  * Presence alone cannot tell sitting from standing; posture.py adds a rule of
    thumb for that using where your face sits in the picture.
  * Poor light hurts it.
"""
import cv2

_MAX_WIDTH = 480


class PresenceDetector:
    def __init__(self, grace_s: float = 30.0):
        base = cv2.data.haarcascades
        self._frontal = cv2.CascadeClassifier(base + "haarcascade_frontalface_alt2.xml")
        self._profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        if self._frontal.empty() or self._profile.empty():
            raise RuntimeError("Could not load OpenCV's face detectors.")
        self.grace_s = grace_s
        self._last_face_at = None
        self.last_box = None          # this frame's face box, or None (used for posture)

    @staticmethod
    def _prepare(frame_bgr):
        h, w = frame_bgr.shape[:2]
        if w > _MAX_WIDTH:
            scale = _MAX_WIDTH / float(w)
            frame_bgr = cv2.resize(frame_bgr, (_MAX_WIDTH, int(h * scale)))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)

    def face_box(self, frame_bgr):
        """The largest face in this frame as (x, y, w, h) fractions of the frame, or None."""
        gray = self._prepare(frame_bgr)
        H, W = gray.shape
        kw = dict(scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        found = [tuple(int(v) for v in r) for r in self._frontal.detectMultiScale(gray, **kw)]
        if not found:
            found += [tuple(int(v) for v in r) for r in self._profile.detectMultiScale(gray, **kw)]
            for x, y, w, h in self._profile.detectMultiScale(cv2.flip(gray, 1), **kw):   # the other profile
                found.append((W - int(x) - int(w), int(y), int(w), int(h)))
        if not found:
            return None
        x, y, w, h = max(found, key=lambda b: b[2] * b[3])
        return (x / W, y / H, w / W, h / H)

    def face_in_frame(self, frame_bgr) -> bool:
        """True if a face is visible in this single frame."""
        return self.face_box(frame_bgr) is not None

    def update(self, frame_bgr, now: float) -> bool:
        """Feed a frame; returns whether the person should count as present."""
        self.last_box = self.face_box(frame_bgr)
        if self.last_box is not None:
            self._last_face_at = now
        return self._last_face_at is not None and (now - self._last_face_at) <= self.grace_s
