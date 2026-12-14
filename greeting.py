"""
wellness/greeting.py
--------------------
"Good morning!" the first time you sit down in the morning, once per day.

Pure logic: the time of day and whether you're at the desk are passed in, so it
is unit-tested without a camera. The date of the last greeting is remembered in a
small file so restarting the program doesn't greet you twice in one morning.
"""
import datetime as dt
import json
import os
from typing import Optional

MORNING_START_H = 4      # "morning" is 4:00 am ...
MORNING_END_H = 12       # ... up to noon
SEEN_FOR_S = 3.0         # must be at the desk this long (ignores a camera flicker)


class Greeter:
    def __init__(self, state_path: Optional[str] = None, name: str = ""):
        self.state_path = state_path
        self.name = name
        self.last_greeted: Optional[str] = self._load()
        self._since: Optional[float] = None

    def _load(self) -> Optional[str]:
        if not self.state_path:
            return None
        try:
            with open(self.state_path, encoding="utf-8") as f:
                return json.load(f).get("last_greeted")
        except (OSError, ValueError, AttributeError):
            return None

    def _save(self):
        if not self.state_path:
            return
        try:
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"last_greeted": self.last_greeted}, f)
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def update(self, now: float, when: dt.datetime, at_desk: bool) -> Optional[str]:
        """Call every camera check. Returns the greeting once, else None."""
        if not at_desk:
            self._since = None
            return None
        if self._since is None:
            self._since = now
        if now - self._since < SEEN_FOR_S:
            return None
        if not (MORNING_START_H <= when.hour < MORNING_END_H):
            return None
        today = when.date().isoformat()
        if self.last_greeted == today:
            return None
        self.last_greeted = today
        self._save()
        who = f", {self.name}" if self.name else ""
        return f"Good morning{who}! Ready for a good day?"
