"""
wellness/lights.py
------------------
"Turn on the office light", "lights off", "dim the lights", "set the bedroom light to 40 percent",
"make the lights blue". Talks to Home Assistant (free, runs on your own network) over its REST API.

Config (integrations.json):
  "home_assistant": {"url": "http://homeassistant.local:8123", "token": "<long-lived token>",
                     "lights": {"office": "light.office_lamp", "bedroom": "light.bedroom"}}
Anything not named, or "all the lights", means every light. The network call is injected, so
the logic is tested without Home Assistant.
"""
import json
import re
from typing import Callable, Optional

_LIGHT = re.compile(r"\b(?:lights?|lamps?)\b", re.I)
_OFF = re.compile(r"\b(?:turn|switch|put|shut|power)\s+(?:the\s+\w+(?:\s\w+)?\s+)?(?:lights?\s+|lamps?\s+)?off\b|"
                  r"\b(?:lights?|lamps?)\s+(?:off|out)\b|\boff\b", re.I)
_ON = re.compile(r"\b(?:turn|switch|put|power)\s+(?:the\s+\w+(?:\s\w+)?\s+)?(?:lights?\s+|lamps?\s+)?on\b|"
                 r"\b(?:lights?|lamps?)\s+on\b|\bon\b", re.I)
_PERCENT = re.compile(r"\b(\d{1,3})\s*(?:%|percent)", re.I)
_DIM = re.compile(r"\b(?:dim|dimmer|lower|darker)\b", re.I)
_BRIGHT = re.compile(r"\b(?:brighten|brighter|raise|lighter)\b", re.I)
_FULL = re.compile(r"\b(?:full|max|maximum)\b", re.I)
COLORS = {"red", "green", "blue", "purple", "pink", "orange", "yellow", "white", "cyan", "magenta", "violet"}
_WARM = re.compile(r"\bwarm(?:er)?\b", re.I)
_COOL = re.compile(r"\b(?:cool(?:er)?|daylight)\b", re.I)


def _http_post(url: str, headers: dict, body: dict, timeout: float = 6.0) -> None:
    import urllib.request
    from netutil import ssl_context
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as r:
        r.read()


class Lights:
    def __init__(self, config: Optional[dict] = None, post: Callable[..., None] = _http_post,
                 log: Callable[[str], None] = print):
        cfg = (config or {}).get("home_assistant", {}) if config else {}
        self.url = str(cfg.get("url", "")).rstrip("/")
        self.token = str(cfg.get("token", ""))
        self.rooms = {k.lower(): v for k, v in (cfg.get("lights") or {}).items()}
        self._post, self._log = post, log

    @property
    def configured(self) -> bool:
        return bool(self.url and self.token and "PASTE" not in self.token)

    def _targets(self, text: str):
        """(entity id to control, name to say)."""
        t = text.lower()
        named = [(name, ent) for name, ent in self.rooms.items() if name != "all" and name in t]
        if named:
            name, ent = max(named, key=lambda x: len(x[0]))
            return ent, f"{name} light"
        if len(self.rooms) == 1 and not re.search(r"\b(?:all|every)\b", t):
            (name, ent), = self.rooms.items()
            return ent, f"{name} light"
        return self.rooms.get("all", "all"), "lights"

    def plan(self, text: str):
        """(service, data, spoken confirmation) for a light request, or None if it isn't one."""
        if not _LIGHT.search(text) or re.search(r"\b(?:are|is|was|were)\s+(?:on|off)\b", text, re.I):
            return None
        entity, name = self._targets(text)
        data = {"entity_id": entity}
        pct = _PERCENT.search(text)
        color = next((c for c in COLORS if re.search(rf"\b{c}\b", text, re.I)), None)
        if _OFF.search(text) and not _ON.search(text.replace("turn off", "")) or re.search(r"\blights?\s+out\b", text, re.I):
            return "turn_off", {"entity_id": entity}, f"Okay, {name} off."
        if pct:
            data["brightness_pct"] = max(1, min(100, int(pct.group(1))))
            return "turn_on", data, f"Okay, {name} at {data['brightness_pct']} percent."
        if color:
            data["color_name"] = color
            return "turn_on", data, f"Okay, {name} {color}."
        if _WARM.search(text):
            data["color_temp_kelvin"] = 2700
            return "turn_on", data, f"Okay, warmer {name}."
        if _COOL.search(text):
            data["color_temp_kelvin"] = 6500
            return "turn_on", data, f"Okay, cooler {name}."
        if _DIM.search(text):
            data["brightness_step_pct"] = -25
            return "turn_on", data, f"Okay, dimmer {name}."
        if _FULL.search(text):
            data["brightness_pct"] = 100
            return "turn_on", data, f"Okay, {name} at full brightness."
        if _BRIGHT.search(text):
            data["brightness_step_pct"] = 25
            return "turn_on", data, f"Okay, brighter {name}."
        if _ON.search(text):
            return "turn_on", data, f"Okay, {name} on."
        return None

    def handle(self, text: str) -> Optional[str]:
        planned = self.plan(text)
        if planned is None:
            return None
        if not self.configured:
            return ("Lights aren't set up yet. Put your Home Assistant address and token in "
                    "integrations.json, then ask again.")
        service, data, said = planned
        try:
            self._post(f"{self.url}/api/services/light/{service}",
                       {"Authorization": f"Bearer {self.token}", "content-type": "application/json"}, data)
        except Exception as e:
            self._log(f"  (Home Assistant: {type(e).__name__}: {e})")
            return "I couldn't reach Home Assistant."
        return said
