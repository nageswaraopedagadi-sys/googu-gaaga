"""
wellness/calendar_ctl.py
------------------------
"What's on my calendar today?", "do I have any meetings tomorrow?", "when is my next meeting?"

Reads your Google Calendar through its private iCal address: no sign-in screens, no app
approval, read-only. In Google Calendar: Settings > your calendar > "Secret address in iCal format",
copy it into integrations.json as "calendar_ics". Anyone with that link can read the calendar,
so treat it like a password.

Needs:  pip install icalendar recurring-ical-events   (the second one expands repeating events)
The download and the clock are injected, so the logic is tested without the internet.
"""
import datetime as dt
import re
import time as _time
from typing import Callable, List, Optional, Tuple

_CAL = re.compile(r"\b(?:calendar|meetings?|appointments?|schedule|agenda|events?)\b", re.I)
_NEXT = re.compile(r"\bnext\s+(?:meeting|event|appointment)\b|\bwhen(?:'s| is)\s+my\s+next\b", re.I)
_BLOCK = re.compile(r"\b(?:water|stand|remind\w*|timer|set|snooze)\b", re.I)
_TOMORROW = re.compile(r"\btomorrow\b", re.I)
_WEEK = re.compile(r"\b(?:this week|next 7 days|week)\b", re.I)


def _http_get(url: str, timeout: float = 10.0) -> str:
    from netutil import open_url
    with open_url(url, timeout) as r:
        return r.read().decode("utf-8", "replace")


def _clock(t: dt.datetime) -> str:
    h = t.hour % 12 or 12
    return f"{h}{'' if t.minute == 0 else f':{t.minute:02d}'} {'AM' if t.hour < 12 else 'PM'}"


def _local(value) -> Tuple[dt.datetime, bool]:
    """(naive local datetime, is_all_day) from an iCal DTSTART value."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone().replace(tzinfo=None)
        return value, False
    return dt.datetime.combine(value, dt.time.min), True


class Calendar:
    def __init__(self, config: Optional[dict] = None, fetch: Callable[[str], str] = _http_get,
                 now: Callable[[], dt.datetime] = dt.datetime.now, cache_s: float = 300.0,
                 log: Callable[[str], None] = print):
        self.url = str((config or {}).get("calendar_ics", ""))
        self._fetch, self._now, self.cache_s, self._log = fetch, now, cache_s, log
        self._text, self._at = "", -1e9

    @property
    def configured(self) -> bool:
        return self.url.startswith("http")

    def _download(self) -> str:
        if self._text and _time.monotonic() - self._at < self.cache_s:
            return self._text
        self._text = self._fetch(self.url)
        self._at = _time.monotonic()
        return self._text

    def events(self, start: dt.date, end: dt.date) -> List[Tuple[dt.datetime, bool, str]]:
        """Events starting on days [start, end), as (start, all_day, title), earliest first."""
        import icalendar
        import recurring_ical_events
        cal = icalendar.Calendar.from_ical(self._download())
        out = []
        for ev in recurring_ical_events.of(cal).between(start, end):
            if str(ev.get("STATUS", "")).upper() == "CANCELLED":
                continue
            when, all_day = _local(ev["DTSTART"].dt)
            if not (dt.datetime.combine(start, dt.time.min) <= when < dt.datetime.combine(end, dt.time.min)):
                continue
            out.append((when, all_day, str(ev.get("SUMMARY", "Busy")).strip() or "Busy"))
        out.sort(key=lambda e: (not e[1], e[0]))
        return out

    @staticmethod
    def _item(e) -> str:
        when, all_day, title = e
        return f"{title} all day" if all_day else f"{title} at {_clock(when)}"

    def day_summary(self, label: str, evs) -> str:
        if not evs:
            return f"You have nothing on your calendar {label}."
        n = len(evs)
        items = [self._item(e) for e in evs[:5]]
        more = f", and {n - 5} more" if n > 5 else ""
        joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + (", and " if n <= 5 else ", ") + items[-1]
        return f"You have {n} {'event' if n == 1 else 'events'} {label}: {joined}{more}."

    def answer(self, text: str) -> str:
        today = self._now().date()
        if _NEXT.search(text):
            upcoming = [e for e in self.events(today, today + dt.timedelta(days=14))
                        if not e[1] and e[0] >= self._now()]
            if upcoming:
                when, _, title = upcoming[0]
                day = ("today" if when.date() == today else "tomorrow" if when.date() == today + dt.timedelta(days=1)
                       else when.strftime("on %A"))
                return f"Your next event is {title}, {day} at {_clock(when)}."
            return "You have nothing coming up in the next two weeks."
        if _WEEK.search(text):
            evs = self.events(today, today + dt.timedelta(days=7))
            if not evs:
                return "You have nothing on your calendar this week."
            by_day = {}
            for e in evs:
                by_day.setdefault(e[0].date(), []).append(e)
            parts = []
            for d, items in list(by_day.items())[:4]:
                name = "today" if d == today else "tomorrow" if d == today + dt.timedelta(days=1) else d.strftime("%A")
                parts.append(f"{name}: {', '.join(self._item(i) for i in items[:2])}")
            return f"This week, {len(evs)} {'event' if len(evs) == 1 else 'events'}. " + ". ".join(parts) + "."
        if _TOMORROW.search(text):
            d = today + dt.timedelta(days=1)
            return self.day_summary("tomorrow", self.events(d, d + dt.timedelta(days=1)))
        return self.day_summary("today", self.events(today, today + dt.timedelta(days=1)))

    def handle(self, text: str) -> Optional[str]:
        if not _CAL.search(text) or _BLOCK.search(text):
            return None
        if not re.search(r"\b(?:what|what's|whats|do i|have|any|next|when|how many|read|check|tell|my|show|list)\b", text, re.I):
            return None
        if not self.configured:
            return ("Your calendar isn't set up yet. Put your Google Calendar's secret iCal address in "
                    "integrations.json, then ask again.")
        try:
            return self.answer(text)
        except ImportError:
            return "I need two small add-ons for the calendar. In Terminal run: pip install icalendar recurring-ical-events"
        except Exception as e:
            self._log(f"  (calendar: {type(e).__name__}: {e})")
            return "I couldn't read your calendar right now."
