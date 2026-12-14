"""
wellness/integrations.py
------------------------
One small settings file for the "connect GG to things" features: lights (Home Assistant),
Google Calendar, and iMessage contacts. Copy integrations.example.json to integrations.json
and fill in what you have. A missing or damaged file just means those features say
"not set up yet", and GG prints what it found at start-up so you can see why.

If integrations.json is missing but integrations.example.json has been edited (real values in it),
GG reads that one instead and says so.
"""
import json
import os
from typing import Callable, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "integrations.json")
EXAMPLE = os.path.join(HERE, "integrations.example.json")
_SAMPLE_CONTACTS = {"+15555550100", "sam@example.com", "+15555550101", "mom@example.com"}


def _read(path: str) -> Tuple[dict, str]:
    """(data, problem). problem is '' when the file read fine."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError as e:
        return {}, f"can't open it ({e.strerror or e})"
    try:
        data = json.loads(raw)
    except ValueError as e:
        hint = ""
        if any(c in raw for c in "“”‘’"):
            hint = " It contains curly quotes: save the file as plain text (TextEdit: Format > Make Plain Text)."
        return {}, f"it isn't valid JSON ({e}).{hint}"
    return (data, "") if isinstance(data, dict) else ({}, "it should start with { and end with }")


def _edited(data: dict) -> bool:
    """True if the example file has been filled in (no longer just the sample values)."""
    contacts = set(str(v) for v in (data.get("contacts") or {}).values())
    cal = str(data.get("calendar_ics", ""))
    return (bool(contacts) and not contacts <= _SAMPLE_CONTACTS) or (cal.startswith("http") and "PASTE" not in cal) \
        or (data.get("home_assistant", {}).get("token", "PASTE").find("PASTE") < 0)


def load(path: str = PATH, example: str = EXAMPLE, log: Callable[[str], None] = lambda m: None) -> dict:
    if os.path.exists(path):
        data, problem = _read(path)
        if problem:
            log(f"  (integrations.json: {problem})")
        return data
    if os.path.exists(example):
        data, problem = _read(example)
        if problem:
            log(f"  (integrations.example.json: {problem})")
        elif _edited(data):
            log("  (no integrations.json found, so I'm using your edited integrations.example.json. "
                "Rename it to integrations.json to keep it.)")
            return data
    log("  (no integrations.json yet: copy integrations.example.json to integrations.json and fill it in "
        "for the calendar, texting and lights)")
    return {}


def summary(cfg: dict) -> str:
    """One line saying what is set up, for the start-up banner."""
    contacts = ", ".join((cfg.get("contacts") or {}).keys()) or "none"
    cal = str(cfg.get("calendar_ics", ""))
    cal_ok = cal.startswith("http") and "PASTE" not in cal
    ha = cfg.get("home_assistant") or {}
    ha_ok = bool(ha.get("url")) and "PASTE" not in str(ha.get("token", "PASTE"))
    return (f"Connections: texting contacts [{contacts}]; calendar {'ready' if cal_ok else 'NOT set (paste the iCal address)'}; "
            f"lights {'ready' if ha_ok else 'not set up'}.")
