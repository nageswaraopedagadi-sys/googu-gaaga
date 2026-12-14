"""
wellness/extras.py
------------------
Everyday voice commands that are not reminders or music:

    "tell me a joke" / "another one"      (offline, no internet needed)
    "what's the weather" / "...tomorrow"  (free Open-Meteo service, needs internet)

Extras.handle(text) returns the sentence to speak, or None when the text isn't
one of these commands.
"""
import datetime as _dt
import json
import random
import re
import urllib.parse
import urllib.request
from typing import Callable, List, Optional

# Where the weather is for. Set with --city or profile.city in integrations.json (see set_city()).
HOME_NAME, HOME_LAT, HOME_LON, HOME_TZ = "", None, None, ""
_PENDING_CITY = ""
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
NEED_CITY_MSG = ("Tell me your city first. Add it under profile, city in integrations.json, "
                 "or start me with dash dash city.")

_US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york", "nc": "north carolina",
    "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas",
    "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming", "dc": "district of columbia"}


class NeedCity(Exception):
    """No city has been set, so there is nowhere to get the weather for."""


def _geocode_fetch(name: str, timeout: float = 8.0) -> dict:
    from netutil import open_url          # uses certifi: python.org Python on a Mac has no certificate list
    q = urllib.parse.urlencode({"name": name, "count": 10, "language": "en", "format": "json"})
    with open_url(f"{GEOCODE_URL}?{q}", timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def set_city(city: str) -> None:
    """Remember the city ("Seattle", "Denver, CO", "Paris, France"). It is looked up the first time
    the weather is asked for, so starting up never needs the internet."""
    global _PENDING_CITY, HOME_NAME, HOME_LAT, HOME_LON, HOME_TZ
    _PENDING_CITY = str(city or "").strip()
    HOME_NAME, HOME_LAT, HOME_LON, HOME_TZ = "", None, None, ""


def lookup_place(place: str, fetch: Optional[Callable[[str], dict]] = None) -> Optional[dict]:
    """Find a place by name ("Paris", "Austin, Texas", "Austin Texas", "Denver CO"). Returns the best
    Open-Meteo geocoding match (name, latitude, longitude, timezone, ...) or None."""
    fetch = fetch or _geocode_fetch
    place = str(place or "").strip()
    if not place:
        return None
    if "," in place:
        parts = [p.strip() for p in place.split(",") if p.strip()]
        options = [(parts[0], " ".join(parts[1:]))]
    else:
        w = place.split()
        options = [(" ".join(w[:k]), " ".join(w[k:])) for k in range(len(w), 0, -1)][:3]
    fallback = None
    for name, hint in options:
        results = (fetch(name) or {}).get("results") or []
        if not results:
            continue
        h = hint.lower()
        h = _US_STATES.get(h, h)
        if not h:
            return results[0]
        for r in results:
            hay = " ".join(str(r.get(k, "")).lower() for k in ("admin1", "country", "country_code"))
            if h in hay:
                return r
        fallback = fallback or results[0]
    return fallback


def resolve_city(fetch: Optional[Callable[[str], dict]] = None) -> bool:
    """Turn the remembered city into coordinates (free Open-Meteo geocoding, no key). True if it worked."""
    global _PENDING_CITY, HOME_NAME, HOME_LAT, HOME_LON, HOME_TZ
    if HOME_LAT is not None:
        return True
    pick = lookup_place(_PENDING_CITY, fetch)
    if not pick:
        return False
    HOME_NAME = str(pick.get("name") or _PENDING_CITY)
    HOME_LAT, HOME_LON = float(pick["latitude"]), float(pick["longitude"])
    HOME_TZ = str(pick.get("timezone") or "auto")
    _PENDING_CITY = ""
    return True


def _in(name: Optional[str] = None) -> str:
    n = HOME_NAME if name is None else name
    return f" in {n}" if n else ""


_NOT_PLACE = re.compile(r"^(?:the|a|an|my|this|next|that|these|those|it|here|there|about|case|general|"
                        r"morning|afternoon|evening|hour|minute|few|town|city|area)\b", re.I)
_TRAIL = re.compile(r"\s+(?:today|tomorrow|tonight|right now|now|please|this (?:morning|afternoon|evening|week|weekend))$", re.I)


def place_in(text: str) -> str:
    """The place a weather question names ("weather in Paris", "rain in Austin, Texas tomorrow"), or ''
    when it names none (then the answer is for your own city)."""
    t = re.sub(r"[?.!]+\s*$", "", str(text or "").strip())
    for _ in range(3):
        t = _TRAIL.sub("", t)
    found = list(re.finditer(r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z.'\- ]*(?:,\s*[A-Za-z][A-Za-z.'\- ]*)?)$", t, re.I))
    for m in reversed(found):
        place = re.split(r"\b(?:in|for|at)\b", m.group(1))[-1].strip()      # "tomorrow in Tokyo" -> "Tokyo"
        if place and not _NOT_PLACE.match(place) and len(place.split()) <= 5:
            return place
    return ""

JOKES: List[str] = [
    "Why don't scientists trust atoms? Because they make up everything.",
    "I told my computer I needed a break, and now it won't stop sending me vacation ads.",
    "Why did the scarecrow win an award? He was outstanding in his field.",
    "What do you call a fake noodle? An impasta.",
    "Why did the bicycle fall over? It was two tired.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "What did the ocean say to the beach? Nothing, it just waved.",
    "Why can't you give Elsa a balloon? Because she will let it go.",
    "What do you call cheese that isn't yours? Nacho cheese.",
    "Why did the math book look sad? It had too many problems.",
    "How does a penguin build its house? Igloos it together.",
    "What's a robot's favourite snack? Computer chips.",
    "Why was the broom late? It over-swept.",
    "What do you call a sleeping bull? A bulldozer.",
    "Why did the cookie go to the doctor? It felt crummy.",
    "What did the left eye say to the right eye? Between us, something smells.",
    "Why are ghosts bad at lying? You can see right through them.",
    "I used to hate facial hair, but then it grew on me.",
    "What did one wall say to the other? I'll meet you at the corner.",
    "Why don't eggs tell jokes? They'd crack each other up.",
    "What do you call a bear with no teeth? A gummy bear.",
    "Why did the tomato turn red? Because it saw the salad dressing.",
    "How do you organise a space party? You planet.",
    "Stand up and stretch. That's no joke, it's good for you.",
]

_JOKE = re.compile(r"\b(?:joke|jokes|make me laugh|something funny)\b", re.I)
_WEATHER = re.compile(r"\b(?:weather\w*|temperature|forecast|how (?:hot|cold|warm) is it|"
                      r"(?:is|will) it (?:going to )?(?:rain|snow)|do i need an umbrella)\b", re.I)
_TOMORROW = re.compile(r"\btomorrow\b", re.I)
_RAIN = re.compile(r"\b(?:rain|snow|umbrella)\b", re.I)

# WMO weather codes used by Open-Meteo
_CODES = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
          51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
          61: "light rain", 63: "rainy", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
          71: "light snow", 73: "snowy", 75: "heavy snow", 77: "snow grains",
          80: "light showers", 81: "showers", 82: "heavy showers", 85: "snow showers", 86: "snow showers",
          95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail"}


def describe_code(code) -> str:
    return _CODES.get(int(code), "mixed") if code is not None else "mixed"


def weather_url(lat: Optional[float] = None, lon: Optional[float] = None, tz: Optional[str] = None) -> str:
    if lat is None:
        if HOME_LAT is None:
            raise NeedCity()
        lat, lon, tz = HOME_LAT, HOME_LON, HOME_TZ
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "timezone": tz, "forecast_days": 2})
    return f"https://api.open-meteo.com/v1/forecast?{q}"


def fetch_weather(timeout: float = 8.0) -> dict:
    from netutil import open_url
    with open_url(weather_url(), timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_weather_at(place: dict, timeout: float = 8.0) -> dict:
    """Weather for a place found by lookup_place()."""
    from netutil import open_url
    url = weather_url(float(place["latitude"]), float(place["longitude"]), str(place.get("timezone") or "auto"))
    with open_url(url, timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def summarize_weather(data: dict, tomorrow: bool = False, rain_only: bool = False,
                      place: Optional[str] = None) -> str:
    """Turn an Open-Meteo reply into a sentence to speak."""
    d = data["daily"]
    i = 1 if tomorrow else 0
    hi, lo = round(d["temperature_2m_max"][i]), round(d["temperature_2m_min"][i])
    chance = d.get("precipitation_probability_max", [None, None])[i]
    sky = describe_code(d["weather_code"][i])
    if rain_only:
        when = "tomorrow" if tomorrow else "today"
        if chance is None:
            return f"I can't tell the chance of rain {when}{_in(place)}."
        if chance >= 50:
            return f"Yes, take an umbrella. There's a {round(chance)} percent chance of rain {when}{_in(place)}."
        if chance >= 20:
            return f"Maybe. There's a {round(chance)} percent chance of rain {when}{_in(place)}."
        return f"Probably not. Only a {round(chance)} percent chance of rain {when}{_in(place)}."
    rain = f", with a {round(chance)} percent chance of rain" if chance is not None and chance >= 20 else ""
    if tomorrow:
        return f"Tomorrow{_in(place)}: {sky}, a high of {hi} and a low of {lo}{rain}."
    cur = data.get("current", {})
    now = ""
    if "temperature_2m" in cur:
        now = f"Right now it's {round(cur['temperature_2m'])} degrees and {describe_code(cur.get('weather_code'))}{_in(place)}. "
    return f"{now}Today's high is {hi} and the low is {lo}{rain}."


# ---------- timers, time and date (all local, no internet) ----------
_TIMER_SET = re.compile(r"\btimer\b.*\b(?:for|of)\b|\b(?:set|start)\b.*\btimer\b", re.I)
_TIMER_CANCEL = re.compile(r"\b(?:cancel|stop|clear|delete)\b.*\btimers?\b", re.I)
_TIMER_LEFT = re.compile(r"\b(?:how (?:much )?(?:time|long)|time left|how many minutes)\b.*\btimers?\b|\btimers?\b.*\b(?:left|remaining)\b", re.I)
_TIME_Q = re.compile(r"\bwhat(?:'s| is)? the time\b|\bwhat time is it\b|\bcurrent time\b|\btell me the time\b", re.I)
_DATE_Q = re.compile(r"\bwhat(?:'s| is)? (?:today'?s? )?(?:the )?date\b|\bwhat day is (?:it|today)\b|\btoday'?s date\b", re.I)


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def say_time(when) -> str:
    h = when.hour % 12 or 12
    ampm = "AM" if when.hour < 12 else "PM"
    return f"It's {h}:{when.minute:02d} {ampm}."


def say_date(when) -> str:
    return f"Today is {when.strftime('%A')}, {when.strftime('%B')} {_ordinal(when.day)}."


# ---- sums: "what is 1000 plus 4200", "what's 12 times 8", "what is 15 percent of 200" ----
# A language model gets arithmetic wrong, so this is done by the program (plain +, -, *, / only).
_NUM = r"\d[\d,]*(?:\.\d+)?"
_OPS = [(r"\bmultiplied by\b|\btimes\b|\bx\b|\u00d7", "*"), (r"\bdivided by\b|\bover\b|\u00f7", "/"),
        (r"\bplus\b", "+"), (r"\bminus\b|\bless\b", "-")]
_CALC_LEAD = re.compile(r"^(?:(?:please|hey|ok|okay|gg)\s+)*(?:tell me\s+)?(?:what(?:'s| is| are)|whats|how much is|calculate|compute)\s+(?:the (?:sum|answer) of\s+)?(.+)$")


def _safe_eval(expr: str) -> float:
    import ast
    import operator as op
    table = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}

    def go(n):
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in table:
            return table[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        raise ValueError("not a sum")
    return go(ast.parse(expr, mode="eval"))


def _say_number(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def calculate(text: str) -> Optional[str]:
    """The spoken answer to a plain sum, or None if the text is not one."""
    t = (text or "").lower().strip().rstrip("?.! ")
    m = _CALC_LEAD.match(t)
    if not m:
        return None
    expr = m.group(1).strip()
    pct = re.fullmatch(rf"({_NUM})\s*(?:percent|%)\s*of\s*({_NUM})", expr)
    try:
        if pct:
            a, b = (float(x.replace(",", "")) for x in pct.groups())
            return f"That's {_say_number(a / 100 * b)}."
        for pattern, sym in _OPS:
            expr = re.sub(pattern, f" {sym} ", expr)
        expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)            # 1,000 -> 1000
        if not re.fullmatch(r"[\d\s.+\-*/()]+", expr) or not re.search(r"\d\s*[+\-*/]\s*[\d(]", expr):
            return None
        return f"That's {_say_number(_safe_eval(expr.strip()))}."
    except ZeroDivisionError:
        return "I can't divide by zero."
    except (ValueError, SyntaxError, OverflowError):
        return None


class Timers:
    """"set a timer for 10 minutes", "how much time is left", "cancel the timer"."""

    def __init__(self):
        self.items = []          # [(ends_at, spoken_length)]

    def handle(self, text: str, now: float) -> Optional[str]:
        from commands import parse_duration
        from coach import speak_duration
        if _TIMER_CANCEL.search(text):
            n = len(self.items)
            self.items = []
            return "Timer cancelled." if n == 1 else (f"{n} timers cancelled." if n else "You have no timers.")
        if _TIMER_LEFT.search(text):
            if not self.items:
                return "You have no timers running."
            ends, label = min(self.items)
            return f"About {speak_duration(max(1, ends - now))} left on your {label} timer."
        if _TIMER_SET.search(text):
            secs = parse_duration(text)
            if not secs or secs < 1:
                return "For how long? Say, set a timer for ten minutes."
            if secs > 24 * 3600:
                return "That's too long for a timer. The most is twenty four hours."
            label = speak_duration(secs)
            self.items.append((now + secs, label))
            return f"Okay, {label} timer started."
        return None

    def tick(self, now: float) -> List[str]:
        done = [i for i in self.items if i[0] <= now]
        self.items = [i for i in self.items if i[0] > now]
        return [f"Your {label} timer is done." for _, label in done]


class Extras:
    def __init__(self, fetch: Callable[[], dict] = fetch_weather, rng: Optional[random.Random] = None,
                 geocode: Optional[Callable[[str], dict]] = None,
                 fetch_at: Optional[Callable[[dict], dict]] = None):
        self._fetch = fetch
        self._geocode = geocode
        self._fetch_at = fetch_at
        self._rng = rng or random.Random()
        self._bag: List[str] = []

    def joke(self) -> str:
        if not self._bag:                      # shuffle bag: no repeats until all have been told
            self._bag = JOKES[:]
            self._rng.shuffle(self._bag)
        return self._bag.pop()

    def weather(self, text: str) -> str:
        place = place_in(text)
        if place:                                       # "weather in Paris": that place, not your own city
            try:
                found = lookup_place(place, self._geocode)
                if not found:
                    return f"I couldn't find a place called {place}."
                data = (self._fetch_at or fetch_weather_at)(found)
            except Exception as e:
                print(f"  (weather lookup failed: {type(e).__name__}: {e})", flush=True)
                return "I can't reach the weather service right now."
            try:
                return summarize_weather(data, tomorrow=bool(_TOMORROW.search(text)),
                                         rain_only=bool(_RAIN.search(text)),
                                         place=str(found.get("name") or place))
            except (KeyError, IndexError, TypeError, ValueError):
                return "I got a weather reply I couldn't understand."
        try:
            if self._fetch is fetch_weather and HOME_LAT is None:
                if not _PENDING_CITY:
                    return NEED_CITY_MSG
                try:
                    found = resolve_city()
                except Exception as e:
                    print(f"  (weather lookup failed: {type(e).__name__}: {e})", flush=True)
                    return "I can't reach the weather service right now."
                if not found:
                    return f"I couldn't find a city called {_PENDING_CITY}. Check profile, city in integrations.json."
            data = self._fetch()
        except NeedCity:
            return NEED_CITY_MSG
        except Exception as e:
            print(f"  (weather lookup failed: {type(e).__name__}: {e})", flush=True)
            return "I can't reach the weather service right now."
        try:
            return summarize_weather(data, tomorrow=bool(_TOMORROW.search(text)),
                                     rain_only=bool(_RAIN.search(text)))
        except (KeyError, IndexError, TypeError, ValueError):
            return "I got a weather reply I couldn't understand."

    def handle(self, text: str) -> Optional[str]:
        if _TIME_Q.search(text):
            return say_time(_dt.datetime.now())
        if _DATE_Q.search(text):
            return say_date(_dt.datetime.now())
        if _WEATHER.search(text):
            return self.weather(text)
        if _JOKE.search(text) and not re.search(r"\b(?:water|remind\w*|timer)\b", text, re.I):
            return self.joke()
        return None
