"""
wellness/commands.py
---------------------
Turns a sentence ("set my water reminder to 1 minute") into a settings change on
the WellnessCoach, and returns a sentence to speak back.

It works on plain text, so it does not care whether the text was typed or came
from speech-to-text. On the finished bot, the same text would arrive from the
voice pipeline (or the same actions would be exposed as MCP tools:
set_interval / set_enabled / snooze / get_settings).

    execute(coach, "set water to 1 minute", now)  ->  "Okay. I'll remind you to drink water every 1 minute, starting now."
    execute(coach, "what's the weather", now)     ->  None   (not a reminder command)
"""
import re
from typing import Optional

from coach import (MAX_INTERVAL_S, MIN_INTERVAL_S, WellnessCoach, speak_duration)

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_UNITS = {"second": 1, "seconds": 1, "sec": 1, "secs": 1,
          "minute": 60, "minutes": 60, "min": 60, "mins": 60,
          "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600}
_DIGITS = re.compile(r"^\d+(?:\.\d+)?$")

DEFAULT_SNOOZE_S = 30 * 60


def _num(tok: str) -> Optional[float]:
    if _DIGITS.match(tok):
        return float(tok)
    if tok in _ONES:
        return float(_ONES[tok])
    if tok in _TENS:
        return float(_TENS[tok])
    return None


def parse_duration(text: str) -> Optional[float]:
    """Seconds named in the text, or None. Understands '1 min', 'one minute',
    'twenty five seconds', '1 hour 30 minutes', 'half an hour', 'an hour and a half'."""
    t = text.lower()

    m = re.search(r"\bhalf an? (hour|minute)\b", t)
    if m:
        return 0.5 * _UNITS[m.group(1)]
    m = re.search(r"\b(?:an?|one) (hour|minute) and a half\b", t)
    if m:
        return 1.5 * _UNITS[m.group(1)]
    m = re.search(r"\b(\w+) and a half (hours?|minutes?)\b", t)
    if m and _num(m.group(1)) is not None:
        return (_num(m.group(1)) + 0.5) * _UNITS[m.group(2)]

    tokens = re.findall(r"\d+(?:\.\d+)?|[a-z]+", t)
    total, found = 0.0, False
    for i, tok in enumerate(tokens):
        if tok not in _UNITS:
            continue
        j, values = i, []
        while j > 0 and _num(tokens[j - 1]) is not None:
            j -= 1
            values.append(_num(tokens[j]))
        if values:
            total += sum(values) * _UNITS[tok]
            found = True
        elif i > 0 and tokens[i - 1] in ("a", "an"):
            total += _UNITS[tok]
            found = True
    return total if found else None


_WATER = re.compile(r"\b(water|drink|drinking|hydrate|hydration)\b")
_STAND = re.compile(r"\b(stand|standing|standup|sit|sitting|walk|walking|move|moving|stretch|stretching|break)\b")
_REPEAT = re.compile(r"\b(repeat|repeating|nag|nagging|again|keep reminding)\b")
_REMIND = re.compile(r"\b(remind|reminder|reminders|reminding|timer|interval|every)\b")

_DRANK = re.compile(r"\b(i|we)\b.*\b(drank|drunk|finished|had|having|just drank)\b.*\b(water|drink|bottle|glass|cup)\b"
                    r"|\b(drank|had) (some |my )?water\b|\bwater (done|finished)\b")
_DRINKING = re.compile(r"\b(drinking|sipping|having|taking)\b.*\b(water|sip)\b|\b(a little|some|a sip of|a glass of|a bit of) water\b")
_QUESTION = re.compile(r"^(how|what|why|when|where|who|should|can|could|do|does|is|are|will|would)\b")


def _said_drank(t: str) -> bool:
    """"I drank water", and the casual ways people say it: "I'm drinking water", "just a little water"."""
    if _DRANK.search(t):
        return True
    return (len(t.split()) <= 8 and not _QUESTION.match(t) and not _REMIND.search(t)
            and bool(_DRINKING.search(t)))


# "ok I will" / "later": acknowledged but NOT done yet -> ask again soon
_ACK = re.compile(r"\bi('ll| will)\b|\bwill do\b|\bin a (bit|minute|moment|sec)\b|\blater\b|\bnot now\b"
                  r"|\bgive me a (bit|few minutes?)\b|\bremind me again\b|\bask me again\b|\bafter this\b")
_FOLLOW_SET = re.compile(r"\bfollow ?-?up\b")
_SET_VERB = re.compile(r"\b(set|change|make|update)\b")
_RESUME = re.compile(r"\b(resume|unsnooze|un snooze)\b|\b(cancel|end|stop) (the )?snooze\b")
_SNOOZE = re.compile(r"\b(snooze|quiet|pause|silence|mute|shush|hush|hold off)\b")
_OFF = re.compile(r"\b(turn|switch) (the )?(.* )?off\b|\bstop (reminding|the|my)\b|\b(disable|cancel)\b|"
                  r"\bno more\b|\b(don't|do not|dont) (remind|tell)\b")
_ON = re.compile(r"\b(turn|switch) (the )?(.* )?on\b|\benable\b|\bstart (reminding|the)\b|\bbring back\b")
_SUMMARY = re.compile(r"\b(what|which|tell me|status|settings?|how often|current|check)\b")


def _target(t: str):
    """Returns (kind, error). kind in water/stand/repeat/None; error is a question to ask."""
    water, stand, rep = bool(_WATER.search(t)), bool(_STAND.search(t)), bool(_REPEAT.search(t))
    if water and (stand or rep):
        return None, "Which reminder do you mean: water, or standing up?"
    if water:
        return "water", None
    if rep:
        return "repeat", None
    if stand:
        return "stand", None
    return None, None


def _clean(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^\w\s'.\-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _in_duration(t: str) -> Optional[float]:
    """'in 5 minutes' -> 300 (None if there is no 'in <number> <unit>')."""
    if re.search(r"\bevery\b", t):
        return None
    for mt in re.finditer(r"\bin\b", t):
        d = parse_duration(t[mt.end():])
        if d is not None:
            return d
    return None


def execute(coach: WellnessCoach, text: str, now: float) -> Optional[str]:
    """Apply a spoken/typed command. Returns what to say back, or None if the
    text isn't about these reminders."""
    t = _clean(text)
    if not t:
        return None

    if _said_drank(t) and parse_duration(t) is None:
        coach.log_drink(now)
        return f"Nice. I'll remind you again in {speak_duration(coach.cfg.water_every_s)}."

    if _RESUME.search(t):
        coach.resume()
        return "Okay, reminders are back on."

    dur = parse_duration(t)
    kind, ask = _target(t)

    # "set the follow up time to 10 minutes"
    if _FOLLOW_SET.search(t) and _SET_VERB.search(t) and dur is not None:
        try:
            secs = coach.set_interval("defer", _checked(dur), now)
        except ValueError as e:
            return str(e)
        return f"Okay. If you put a reminder off, I'll ask again after {speak_duration(secs)}."

    # "ok I will", "later", "remind me again in 5 minutes": not done yet, ask again soon
    in_dur = _in_duration(t)
    if (in_dur is not None and (_REMIND.search(t) or _ACK.search(t) or re.search(r"\bask\b", t))) \
            or (_ACK.search(t) and dur is None and not _SNOOZE.search(t)):
        try:
            res = coach.defer(now, in_dur, kind if kind in ("water", "stand") else None)
        except ValueError as e:
            return str(e)
        if res is None:
            return "Okay."
        return f"Okay. I'll remind you again in {speak_duration(res[1])}."

    if _SNOOZE.search(t):
        secs = dur if dur is not None else DEFAULT_SNOOZE_S
        try:
            coach.snooze(_checked(secs), now)
        except ValueError as e:
            return str(e)
        return f"Okay, I'll stay quiet for {speak_duration(secs)}."

    if dur is None:
        if _OFF.search(t) or _ON.search(t):
            on = not _OFF.search(t)
            if ask:
                return ask
            kinds = [kind] if kind in ("water", "stand") else (
                ["water", "stand"] if _REMIND.search(t) else [])
            if not kinds:
                return None
            for k in kinds:
                coach.set_enabled(k, on, now)
            names = " and ".join("water" if k == "water" else "stand-up" for k in kinds)
            return f"Okay, {names} reminders are {'on' if on else 'off'}."
        if _SUMMARY.search(t) and (_REMIND.search(t) or _WATER.search(t) or _STAND.search(t)
                                   or re.search(r"\b(settings?|status)\b", t)):
            return coach.settings_summary(now)
        return None

    # a duration is present: this is "change a timing"
    if ask:
        return ask
    if kind is None:
        return "Which reminder should I change: water, or standing up?" if _REMIND.search(t) else None
    try:
        secs = coach.set_interval(kind, _checked(dur), now)
    except ValueError as e:
        return str(e)
    d = speak_duration(secs)
    if kind == "water":
        return f"Okay. I'll remind you to drink water every {d}, starting now."
    if kind == "stand":
        sat = coach.sitting_seconds(now)
        extra = (f" You've already been sitting for {speak_duration(sat)}, so expect one right away."
                 if sat >= secs else "")
        return f"Okay. I'll remind you to stand up after {d} of sitting.{extra}"
    return f"Okay. If you keep sitting, I'll repeat the stand-up reminder every {d}."


def _checked(seconds: float) -> float:
    if not (MIN_INTERVAL_S <= seconds <= MAX_INTERVAL_S):
        raise ValueError(f"I can only do between {speak_duration(MIN_INTERVAL_S)} and 8 hours.")
    return seconds
