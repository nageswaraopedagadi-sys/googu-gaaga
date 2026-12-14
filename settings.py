"""
wellness/settings.py
---------------------
Remembers the reminder settings between runs (a small JSON file), so a change
made by voice -- "water every 1 minute" -- is still there after a restart.

Only the timings and the on/off switches are stored. Snooze is not (a restart
clears it). A damaged or hand-edited file never crashes the program: bad values
are ignored and the defaults stay.
"""
import json
import os
import tempfile
from typing import Dict

from coach import CoachConfig, MAX_INTERVAL_S, MIN_INTERVAL_S

NUMBERS = ("sit_limit_s", "nag_every_s", "water_every_s", "defer_s")
SWITCHES = ("water_enabled", "stand_enabled")


def snapshot(cfg: CoachConfig) -> Dict[str, object]:
    d: Dict[str, object] = {k: float(getattr(cfg, k)) for k in NUMBERS}
    d.update({k: bool(getattr(cfg, k)) for k in SWITCHES})
    return d


def save(path: str, cfg: CoachConfig) -> None:
    """Write atomically, so a crash mid-write can't leave a half file."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".settings-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(snapshot(cfg), f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(path: str, cfg: CoachConfig) -> Dict[str, object]:
    """Apply saved values onto cfg. Returns what was applied ({} if nothing)."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    applied: Dict[str, object] = {}
    for k in NUMBERS:
        v = data.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and MIN_INTERVAL_S <= v <= MAX_INTERVAL_S:
            setattr(cfg, k, float(v))
            applied[k] = float(v)
    for k in SWITCHES:
        v = data.get(k)
        if isinstance(v, bool):
            setattr(cfg, k, v)
            applied[k] = v
    return applied
