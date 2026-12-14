"""
wellness/slideshow.py
---------------------
Standby photos: when nobody is at the desk, the preview window shows a slideshow
of the pictures in a folder (for example your daughter's photos); the camera view
comes back as soon as you sit down.

    python run.py --show --photos ~/Pictures/family

The pictures stay on this computer; nothing is uploaded. Formats: JPG, PNG, BMP,
WEBP. iPhone HEIC photos can't be shown, so export them as JPG first.
"""
import os
import random
from typing import List, Optional, Tuple

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_photos(folder: str) -> List[str]:
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if n.lower().endswith(EXTS) and not n.startswith(".")]


def count_heic(folder: str) -> int:
    try:
        return sum(1 for n in os.listdir(folder) if n.lower().endswith((".heic", ".heif")))
    except OSError:
        return 0


def letterbox(img, size: Tuple[int, int]):
    """Fit img inside size=(width, height) on black, keeping its shape."""
    import cv2
    import numpy as np
    w, h = size
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    return canvas


class Slideshow:
    def __init__(self, folder: str, seconds: float = 8.0, shuffle: bool = True, rng=None):
        self.folder, self.seconds, self.shuffle = folder, seconds, shuffle
        self._rng = rng or random.Random()
        self._order: List[str] = []
        self._started: Optional[float] = None
        self._cache = (None, None, None)      # (path, size, image)

    def _refresh(self):
        photos = list_photos(self.folder)
        if set(photos) != set(self._order):   # a new photo was dropped in (or one removed)
            self._order = photos[:]
            if self.shuffle:
                self._rng.shuffle(self._order)

    def reset(self):
        """Call when the slideshow starts being shown, so it begins with a fresh photo."""
        self._started = None

    def frame(self, now: float, size: Tuple[int, int]):
        """The picture to show at this moment, or None when the folder has no usable photos."""
        import cv2
        self._refresh()
        if not self._order:
            return None
        if self._started is None:
            self._started = now
        idx = int((now - self._started) // self.seconds) % len(self._order)
        path = self._order[idx]
        if self._cache[0] == path and self._cache[1] == size:
            return self._cache[2]
        img = cv2.imread(path)
        if img is None:                       # unreadable file: skip it for good
            self._order.remove(path)
            return self.frame(now, size) if self._order else None
        shown = letterbox(img, size)
        self._cache = (path, size, shown)
        return shown
