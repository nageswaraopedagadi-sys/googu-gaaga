"""
wellness/pose.py
-----------------
A sturdier "is someone here, and are they standing?" than the face detector.
It finds your BODY (shoulders, hips, knees) with Google's MediaPipe pose model,
running on this computer. No frame is saved or sent anywhere.

Why it helps:
  * Your shoulders stay visible when your face turns or looks down, so it does
    not flicker "away" as much.
  * If your hips and knees come into view you are clearly standing, even when
    you are close to the camera.
  * Shoulder height and width feed the same sitting/standing rule as before.

Needs:  pip uninstall -y opencv-python ; pip install -r requirements-pose.txt
The model file (about 6 MB) is downloaded once, from Google, into this folder.
"""
import os
import urllib.request

# Ask MediaPipe not to use the GPU. On some Macs it aborts the whole program with
# "Service is unavailable" otherwise. Must be set before mediapipe is imported.
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
from typing import Optional

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE = 0, 11, 12, 23, 24, 25, 26
VISIBLE = 0.5
MIN_SHOULDER_WIDTH = 0.08


def _seen(lm) -> bool:
    return getattr(lm, "visibility", 1.0) >= VISIBLE and 0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0


def analyze(lms):
    """From one person's 33 landmarks return (present, box, legs_visible).

    box is a stand-in 'face box' built from the shoulders: centred on the shoulder
    line, as wide as the shoulders, so posture.py can reuse its height/size rule.
    legs_visible is True when hips AND knees are in view and the knees are well
    below the hips, which does not happen when seated behind a desk."""
    nose, ls, rs = lms[NOSE], lms[L_SHOULDER], lms[R_SHOULDER]
    both_shoulders = _seen(ls) and _seen(rs)
    # A shoulder width under ~8% of the frame is a junk reading (e.g. hands or a
    # background blob), not a person: ignore it so it can't keep "present" alive.
    if both_shoulders and abs(ls.x - rs.x) < MIN_SHOULDER_WIDTH:
        both_shoulders = False
    present = both_shoulders or _seen(nose)
    box = None
    if both_shoulders:
        width = abs(ls.x - rs.x)
        if width > 0.02:
            mid_x, mid_y = (ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0
            box = (mid_x - width / 2.0, mid_y - width / 2.0, width, width)
    legs = False
    lh, rh, lk, rk = lms[L_HIP], lms[R_HIP], lms[L_KNEE], lms[R_KNEE]
    if both_shoulders and _seen(lh) and _seen(rh) and _seen(lk) and _seen(rk):
        sh_y = (ls.y + rs.y) / 2.0
        hip_y = (lh.y + rh.y) / 2.0
        knee_y = (lk.y + rk.y) / 2.0
        torso = max(hip_y - sh_y, 0.05)
        legs = (knee_y - hip_y) > 0.45 * torso
    return present, box, legs


def keypoints(lms):
    """Mouth and wrist positions (x, y as fractions of the frame) for drink detection.
    Anything not clearly visible is left out."""
    mouth = None
    pts = [lms[i] for i in (9, 10) if _seen(lms[i])]          # mouth corners
    if pts:
        mouth = (sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))
    elif _seen(lms[NOSE]):
        mouth = (lms[NOSE].x, lms[NOSE].y + 0.03)
    wrists = [(lms[i].x, lms[i].y) for i in (15, 16) if _seen(lms[i])]
    return {"mouth": mouth, "wrists": wrists}


def ensure_model(path: str = MODEL_FILE, url: str = None) -> str:
    url = url or MODEL_URL
    if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
        print("  Downloading the pose model (about 6 MB, once)...", flush=True)
        tmp = path + ".part"
        # Python on a Mac often has no certificate list of its own; netutil supplies one (certifi).
        from netutil import ssl_context
        ctx = ssl_context()
        with urllib.request.urlopen(url, context=ctx, timeout=60) as resp, open(tmp, "wb") as out:
            out.write(resp.read())
        os.replace(tmp, path)
    return path


class PoseDetector:
    """Same interface as PresenceDetector: update(frame, now) -> present,
    plus last_box (shoulder stand-in box) and legs_visible."""

    def __init__(self, grace_s: float = 8.0, model_path: Optional[str] = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_path or MODEL_FILE),
                                                delegate=mp_python.BaseOptions.Delegate.CPU),   # not the Mac GPU: it aborts
            running_mode=vision.RunningMode.IMAGE, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.grace_s = grace_s
        self._last_seen_at = None
        self.last_box = None
        self.legs_visible = False
        self.last_points = None       # {"mouth": (x, y) | None, "wrists": [(x, y), ...]}

    def update(self, frame_bgr, now: float) -> bool:
        import cv2
        h, w = frame_bgr.shape[:2]
        if w > 640:
            frame_bgr = cv2.resize(frame_bgr, (640, int(h * 640.0 / w)))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        present, self.last_box, self.legs_visible, self.last_points = False, None, False, None
        if result.pose_landmarks:
            present, self.last_box, self.legs_visible = analyze(result.pose_landmarks[0])
            self.last_points = keypoints(result.pose_landmarks[0])
        if present:
            self._last_seen_at = now
        return self._last_seen_at is not None and (now - self._last_seen_at) <= self.grace_s
