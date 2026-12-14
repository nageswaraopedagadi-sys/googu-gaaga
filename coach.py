"""
wellness/coach.py
------------------
The reminder logic, with no camera and no speaker in it. Feed it "is someone
at the desk?" once a second and it tells you what to say, if anything.

Rules:
  * Sitting timer: counts continuous time at the desk. After `sit_limit_s` it
    says to stand up, then repeats every `nag_every_s` while you are still there.
  * A real break: being away for at least `away_to_reset_s` resets the sitting
    timer. A quick glance away does not.
  * Water: a reminder every `water_every_s`, but only when you are actually at
    the desk to hear it. The camera cannot see you drink, so this is time-based.
  * Never speaks when nobody is there, or while snoozed.

Settings can be changed while it runs (set_interval, set_enabled, snooze,
resume). Those are the same calls a voice command on the bot will make.

When an interval changes:
  * water: the countdown restarts from now, so "water every 1 minute" means the
    next reminder is one minute from the moment you said it.
  * stand-up: how long you have actually been sitting is a fact, so it is NOT
    reset. If you have already sat longer than the new limit, you are reminded
    on the next check.

Pure and deterministic (time is passed in), so it is fully unit-testable.
"""
from dataclasses import dataclass, field
from typing import List, Optional

MIN_INTERVAL_S = 5          # shortest allowed interval (handy for testing)
MAX_INTERVAL_S = 8 * 3600
KINDS = ("water", "stand", "repeat", "defer")   # what can be changed by voice


@dataclass
class CoachConfig:
    sit_limit_s: float = 20 * 60      # first stand-up reminder
    nag_every_s: float = 10 * 60      # repeat while still sitting
    away_to_reset_s: float = 2 * 60   # away this long = a real break
    water_every_s: float = 30 * 60
    defer_s: float = 8 * 60           # "ok I will" / "later": ask again after this
    water_enabled: bool = True
    stand_enabled: bool = True
    sit_messages: List[str] = field(default_factory=lambda: [
        "You've been sitting for {dur}. Time to stand up and walk around for a few minutes.",
        "{dur} at the desk. Stand up, stretch, and move a little.",
        "Still sitting after {dur}. Please take a short walk.",
    ])
    water_messages: List[str] = field(default_factory=lambda: [
        "Time for some water.",
        "Take a moment to drink some water.",
    ])


def speak_duration(seconds: float) -> str:
    """'20 seconds', '1 minute', '1 minute 30 seconds', '2 hours' -- for speech."""
    s = int(round(seconds))
    if s < 60:
        return f"{s} second" + ("" if s == 1 else "s")
    if s < 3600:
        m, rem = divmod(s, 60)
        out = f"{m} minute" + ("" if m == 1 else "s")
        return out + (f" {rem} second" + ("" if rem == 1 else "s") if rem else "")
    h, rem = divmod(s, 3600)
    out = f"{h} hour" + ("" if h == 1 else "s")
    m = rem // 60
    return out + (f" {m} minute" + ("" if m == 1 else "s") if m else "")


def _duration(seconds: float) -> str:
    """Sitting time for the stand-up message: seconds when under a minute (test
    timings), otherwise whole minutes."""
    if seconds < 60:
        return speak_duration(seconds)
    n = max(1, int(round(seconds / 60.0)))
    return f"{n} minute" + ("" if n == 1 else "s")


class WellnessCoach:
    def __init__(self, config: Optional[CoachConfig] = None, now: float = 0.0):
        self.cfg = config or CoachConfig()
        self.present_since: Optional[float] = None   # start of the current sitting stretch
        self.away_since: Optional[float] = None
        self.last_sit_reminder: Optional[float] = None
        self.last_water: float = now
        self.snoozed_until: Optional[float] = None
        self._sit_count = 0
        self._water_count = 0
        self._last_reminded = None            # (kind, time) of the latest spoken reminder

    # ---------- what the UI may want to show ----------
    def sitting_seconds(self, now: float) -> float:
        return 0.0 if self.present_since is None else now - self.present_since

    # ---------- changing settings while running ----------
    def set_interval(self, kind: str, seconds: float, now: float) -> float:
        """Change one timing. kind is 'water', 'stand' or 'repeat'. Returns the
        value actually stored. Raises ValueError for an unknown kind or a value
        outside the allowed range."""
        if kind not in KINDS:
            raise ValueError(f"Unknown reminder: {kind!r}")
        if not (MIN_INTERVAL_S <= seconds <= MAX_INTERVAL_S):
            raise ValueError(f"Interval must be between {MIN_INTERVAL_S} seconds and 8 hours.")
        if kind == "water":
            self.cfg.water_every_s = float(seconds)
            self.cfg.water_enabled = True      # setting a time implies you want it on
            self.last_water = now              # countdown restarts from now
        elif kind == "stand":
            self.cfg.sit_limit_s = float(seconds)
            self.cfg.stand_enabled = True
        elif kind == "defer":
            self.cfg.defer_s = float(seconds)
        else:
            self.cfg.nag_every_s = float(seconds)
        return float(seconds)

    def set_enabled(self, kind: str, enabled: bool, now: float) -> None:
        if kind == "water":
            self.cfg.water_enabled = enabled
            if enabled:
                self.last_water = now          # don't fire the instant it is switched on
        elif kind == "stand":
            self.cfg.stand_enabled = enabled
        else:
            raise ValueError(f"Can't switch {kind!r} on or off.")

    def defer(self, now: float, seconds: Optional[float] = None, kind: Optional[str] = None):
        """You said "ok I will" / "later": you have NOT done it, so ask again after
        `seconds` (default: the follow-up time). Applies to `kind`, or to whatever
        was reminded most recently (within 10 minutes). Returns (kind, seconds),
        or None if there is nothing recent to put off."""
        secs = float(self.cfg.defer_s if seconds is None else seconds)
        if not (MIN_INTERVAL_S <= secs <= MAX_INTERVAL_S):
            raise ValueError(f"Interval must be between {MIN_INTERVAL_S} seconds and 8 hours.")
        if kind is None:
            if self._last_reminded is None or now - self._last_reminded[1] > 600:
                return None
            kind = self._last_reminded[0]
        if kind == "water":
            self.last_water = now + secs - self.cfg.water_every_s
        elif kind == "stand":
            self.last_sit_reminder = now + secs - self.cfg.nag_every_s
        else:
            raise ValueError(f"Can't put off {kind!r}.")
        return kind, secs

    def log_drink(self, now: float) -> None:
        """You drank water: the next water reminder is a full interval from now."""
        self.last_water = now

    def snooze(self, seconds: float, now: float) -> None:
        self.snoozed_until = now + seconds

    def resume(self) -> None:
        self.snoozed_until = None

    def is_snoozed(self, now: float) -> bool:
        return self.snoozed_until is not None and now < self.snoozed_until

    def settings_summary(self, now: float = 0.0) -> str:
        """One speakable description of the current settings."""
        c = self.cfg
        parts = []
        if c.stand_enabled:
            parts.append(f"I remind you to stand up after {speak_duration(c.sit_limit_s)} of sitting, "
                         f"and again every {speak_duration(c.nag_every_s)}")
        else:
            parts.append("Stand-up reminders are off")
        if c.water_enabled:
            parts.append(f"I remind you to drink water every {speak_duration(c.water_every_s)}")
        else:
            parts.append("Water reminders are off")
        parts.append(f"If you put a reminder off, I ask again after {speak_duration(c.defer_s)}")
        text = ". ".join(parts) + "."
        if self.is_snoozed(now):
            text += f" Reminders are snoozed for another {speak_duration(self.snoozed_until - now)}."
        return text

    # ---------- the main loop call ----------
    def update(self, now: float, present: bool, watching: bool = True) -> List[str]:
        """Call regularly. Returns the sentences to speak right now (often none).

        watching=False means the camera is off: nobody can tell whether you are sitting,
        so there are no stand-up reminders and the sitting timer stays reset. The water
        reminder is a plain timer and keeps running."""
        if not watching:
            self.present_since = None
            self.last_sit_reminder = None
            self.away_since = None
            if self.is_snoozed(now):
                return []
            return self._water(now)

        if not present:
            if self.away_since is None:
                self.away_since = now
            if now - self.away_since >= self.cfg.away_to_reset_s:
                # a real break: restart the sitting timer and the water clock
                self.present_since = None
                self.last_sit_reminder = None
                self.last_water = now
            return []

        # present
        self.away_since = None
        if self.present_since is None:
            self.present_since = now

        if self.is_snoozed(now):
            return []

        said: List[str] = []

        sat = now - self.present_since
        if self.cfg.stand_enabled and sat >= self.cfg.sit_limit_s:
            due = (self.last_sit_reminder is None or
                   now - self.last_sit_reminder >= self.cfg.nag_every_s)
            if due:
                msgs = self.cfg.sit_messages
                said.append(msgs[self._sit_count % len(msgs)].format(dur=_duration(sat)))
                self._sit_count += 1
                self.last_sit_reminder = now
                self._last_reminded = ("stand", now)

        said.extend(self._water(now))
        return said

    def _water(self, now: float) -> List[str]:
        if self.cfg.water_enabled and now - self.last_water >= self.cfg.water_every_s:
            msgs = self.cfg.water_messages
            self._water_count += 1
            self.last_water = now
            self._last_reminded = ("water", now)
            return [msgs[(self._water_count - 1) % len(msgs)]]
        return []
