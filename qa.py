"""
wellness/qa.py
--------------
"Ask me anything": questions, facts, stories and back-and-forth chat, answered by Claude.

Setup (once):
  1. Get an API key at https://console.anthropic.com (Settings > API keys). It is a paid
     service billed per use; a spoken question costs a fraction of a cent.
  2. In Terminal, before running:      export ANTHROPIC_API_KEY="sk-ant-..."
     (or put the key alone in a file named anthropic_key.txt next to run.py)

Privacy: what you ask (as text, not audio) is sent to Anthropic to get the answer, and
web searches are used for current facts. Nothing else leaves your computer. Never put the
key in a file you share.

No extra packages: it talks to the API directly.
"""
import json
import os
import re
import time
import urllib.error
from typing import Callable, List, Optional

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-4-5-20251001"          # fast and cheap, good for spoken answers
HERE = os.path.dirname(os.path.abspath(__file__))

SYSTEM = (
    "You are Googu Gaaga, called GG: a friendly voice assistant on a desk device. "
    "Your answers are read aloud, so: reply in one to three short sentences "
    "of plain spoken English, under 40 words; no lists, headings, markdown, links or emoji; say numbers and "
    "units the way a person would speak them. Use web search for anything current (news, "
    "sports, prices, weather, who holds an office today) rather than guessing. If you are "
    "unsure, say so briefly. If asked for a story, tell a gentle, kid-friendly one of about "
    "150 words, with no scary parts. Keep follow-up answers short too. You cannot control anything: no lights, "
    "temperature, devices or settings, so never offer to; if asked, say briefly that you can't do that."
)
class Freshness:
    """Counts commands so a slow answer can tell that you have said something newer since."""

    def __init__(self):
        self.n = 0

    def bump(self) -> int:
        self.n += 1
        return self.n

    def is_current(self, token: int) -> bool:
        return token == self.n


PROFILE = {"name": "", "city": ""}          # filled in by run.py from --name/--city or integrations.json


def profile_note() -> str:
    """A short sentence about the user for the system prompt ('' when nothing is set)."""
    note = ""
    if PROFILE.get("name"):
        note += f" The person is {PROFILE['name']}."
    if PROFILE.get("city"):
        note += f" They live near {PROFILE['city']}."
    if note:
        note += (" Use this only when it is directly useful (a greeting, local weather). "
                 "Never put the person or the place into stories, jokes or facts.")
    return note


STORY = re.compile(r"\bstor(?:y|ies)\b", re.I)
_FILLER = {"huh", "yeah", "yes", "no", "okay", "ok", "hmm", "um", "uh", "thanks", "thank you", "good", "bye"}


def load_key() -> Optional[str]:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    try:
        with open(os.path.join(HERE, "anthropic_key.txt"), encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def worth_asking(text: str) -> bool:
    """Skip one-word noise such as 'huh' or 'yeah' (and empty text)."""
    t = re.sub(r"[^a-z' ]", "", text.lower()).strip()
    return len(t.split()) >= 2 and t not in _FILLER


def clean_for_speech(text: str, max_words: Optional[int] = None) -> str:
    t = re.sub(r"[*_#`>]+", "", text)
    t = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if max_words and len(t.split()) > max_words:      # long answers: keep whole sentences up to the limit
        out = ""
        for sent in re.findall(r"[^.!?]+[.!?]+|[^.!?]+$", t):
            if out and len((out + sent).split()) > max_words:
                break
            out += sent
        t = out.strip()
    return t


def _http_post(url: str, headers: dict, body: dict, timeout: float = 30.0) -> dict:
    import urllib.request
    from netutil import ssl_context
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as r:
        return json.loads(r.read().decode("utf-8"))


class Assistant:
    def __init__(self, key: Optional[str] = None, post: Callable[..., dict] = _http_post,
                 model: str = MODEL, web: bool = True, memory_s: float = 300.0,
                 log: Callable[[str], None] = print, now: Callable[[], float] = time.time):
        self.key = key if key is not None else load_key()
        self._post, self.model, self.web, self.memory_s = post, model, web, memory_s
        self._log, self._now = log, now
        self.history: List[dict] = []
        self._last = 0.0

    @property
    def ready(self) -> bool:
        return bool(self.key)

    def forget(self):
        self.history = []

    def ask(self, text: str) -> str:
        if not self.ready:
            return ("I need an A.I. key to answer questions. See the README, section Ask me anything. "
                    "You can set it up in a few minutes.")
        now = self._now()
        if now - self._last > self.memory_s:
            self.history = []                      # the conversation went cold: start fresh
        msgs = self.history[-6:] + [{"role": "user", "content": text}]
        body = {"model": self.model, "max_tokens": 700 if STORY.search(text) else 300,
                "system": SYSTEM + profile_note(), "messages": msgs}
        if self.web:
            body["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}]
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        try:
            data = self._post(API_URL, headers, body)
        except urllib.error.HTTPError as e:
            self._log(f"  (AI service error {e.code}: {_err_text(e)})")
            if e.code in (401, 403):
                return "My A.I. key was rejected. Check the key."
            if e.code == 429:
                return "I'm being rate limited. Try again in a minute."
            return "The A.I. service had a problem. Try again in a moment."
        except Exception as e:
            self._log(f"  (AI service unreachable: {type(e).__name__}: {e})")
            return "I couldn't reach the A.I. service."
        answer = clean_for_speech(" ".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"),
            None if STORY.search(text) else 45)
        if not answer:
            return "Sorry, I couldn't find an answer to that."
        self.history = (self.history + [{"role": "user", "content": text},
                                        {"role": "assistant", "content": answer}])[-8:]
        self._last = now
        return answer


def _err_text(e) -> str:
    try:
        return json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
    except Exception:
        return ""


# ======================================================================================
# Free, private option: Ollama runs an AI model on this computer. No key, no cost, nothing
# leaves the Mac. Trade-offs: smaller models are less accurate, and it has no live web, so
# for "who is..." / "what is..." questions it is given a short Wikipedia excerpt to work
# from. It can't know today's scores, news or prices.
#
# Setup: install the Ollama app from https://ollama.com, then in Terminal run once:
#       ollama pull llama3.2
# ======================================================================================
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"
LOCAL_SYSTEM = SYSTEM.replace(
    "Use web search for anything current (news, sports, prices, weather, who holds an office today) "
    "rather than guessing. If you are unsure, say so briefly.",
    "You cannot browse the web. If a Reference is given (from Wikipedia, fetched just now) treat it as "
    "more current than your memory and rely on it. For live scores, news or prices that the Reference "
    "does not clearly answer, say briefly that you can't check that. Never invent facts.")
_FACTUAL = re.compile(r"^\s*(?:who|what|when|where|which|how (?:many|tall|old|far|long|big|much|high|fast)|"
                      r"is|are|was|were|does|do|did)\b", re.I)
_LEAD = re.compile(r"^\s*(?:who|what|when|where|which|how \w+)\s+(?:is|are|was|were|does|do|did|'s)?\s*(?:the|a|an)?\s*", re.I)


_LIVE = re.compile(
    r"^\s*(?:who(?:'s| is)(?: the)?\s+)?(?:current\s+|new\s+)?(?:president|vice president|prime minister|governor|"
    r"mayor|ceo|leader|champion)\b|"
    r"\b(?:current(?:ly)?|right now|latest|breaking|tonight|today'?s|this (?:week|weekend|month|season)|"
    r"scores?|standings|news|headlines|stock|price of|who (?:won|wins|is winning|is playing)|"
    r"did .{1,40}\bwin|weather)\b", re.I)


def needs_live(text: str) -> bool:
    """True for questions whose answer changes over time (office holders, scores, news, prices)."""
    return bool(_LIVE.search(text))


LIVE_MSG = ("I couldn't find a reliable current answer for that. Live scores, news and prices need the "
            "Claude web search, which I'll get later.")


def _clean_wiki(v: str) -> str:
    v = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", "", v, flags=re.S)
    for _ in range(3):
        v = re.sub(r"\{\{(?:nowrap|small|nobold|ubl|plainlist|flatlist)\s*\|([^{}]*)\}\}", r"\1", v, flags=re.I)
    v = re.sub(r"\{\{[^{}]*\}\}", "", v)
    v = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", v)
    v = re.sub(r"'{2,}|<br\s*/?>", " ", v)
    return re.sub(r"\s+", " ", v).strip(" |*")


def wiki_facts(wikitext: str) -> str:
    """'Current holder: X (since Y).' from a Wikipedia infobox, or ''."""
    def get(*keys):
        for k in keys:
            m = re.search(r"\|\s*" + k + r"\s*=\s*([^\n]+)", wikitext)
            if m:
                v = _clean_wiki(m.group(1))
                if v:
                    return v
        return ""
    who, since = get("incumbent", "officeholder"), get("incumbentsince", "term_start", "since")
    if not who:
        return ""
    return f"Current holder: {who}" + (f" (since {since})" if since else "") + "."


_ALIASES = [(r"\b(?:america|usa|u\.?s\.?a?\.?|the states)\b", "United States"), (r"\b(?:the )?uk\b", "United Kingdom"),
            (r"\bpm\b", "prime minister")]


def wikidata_holder(topic: str, fetch: Callable[[str], dict]) -> str:
    """'Current holder: X (since DATE).' for an office such as 'president of India', from Wikidata
    (structured data: the officeholder who has no end date). '' if not an office or not found."""
    import urllib.parse
    base = "https://www.wikidata.org/w/api.php?"
    def call(**kw):
        return fetch(base + urllib.parse.urlencode(dict(format="json", **kw)))
    try:
        hits = call(action="wbsearchentities", search=topic, language="en", limit=3).get("search", [])
        for hit in hits:
            claims = call(action="wbgetentities", ids=hit["id"], props="claims").get("entities", {}) \
                .get(hit["id"], {}).get("claims", {}).get("P1308", [])
            current = [c for c in claims
                       if "P582" not in c.get("qualifiers", {}) and c.get("rank") != "deprecated"]
            current.sort(key=lambda c: c.get("rank") == "preferred", reverse=True)
            if not current:
                continue
            c = current[0]
            qid = c["mainsnak"]["datavalue"]["value"]["id"]
            label = call(action="wbgetentities", ids=qid, props="labels", languages="en") \
                .get("entities", {}).get(qid, {}).get("labels", {}).get("en", {}).get("value", "")
            if not label:
                continue
            since = ""
            for q in c.get("qualifiers", {}).get("P580", []):
                since = q.get("datavalue", {}).get("value", {}).get("time", "").lstrip("+")[:10]
            return f"Current holder: {label}" + (f" (since {since})" if since else "") + "."
    except Exception:
        return ""
    return ""


def wiki_context(question: str, get: Optional[Callable[[str], dict]] = None, chars: int = 900) -> str:
    """A short Wikipedia excerpt about the question's topic, plus the infobox's current holder
    for offices ('' if nothing found or offline). Free, no key."""
    import urllib.parse
    topic = _LEAD.sub("", question).strip(" ?.!")
    topic = re.sub(r"^(?:the\s+)?(?:current|new)\s+", "", topic, flags=re.I)
    for pat, rep in _ALIASES:
        topic = re.sub(pat, rep, topic, flags=re.I)
    if not topic:
        return ""

    def fetch(url):
        if get is not None:
            return get(url)
        from netutil import open_url
        with open_url(url, 4.0) as r:
            return json.loads(r.read().decode("utf-8"))
    q = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": topic, "gsrlimit": 1, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "exchars": chars, "format": "json"})
    try:
        pages = fetch(f"https://en.wikipedia.org/w/api.php?{q}").get("query", {}).get("pages", {})
        page = sorted(pages.values(), key=lambda p: p.get("index", 0))[0]
        text = f"{page.get('title', '')}: {page.get('extract', '').strip()}"[:chars + 80]
    except Exception:
        return ""
    holder = wikidata_holder(topic, fetch) if re.match(
        r"^(?:the\s+)?(?:president|vice president|prime minister|chief minister|governor|mayor|[a-z ]*minister|ceo|"
        r"chancellor|speaker|secretary)\b", topic, re.I) else ""
    if holder:
        return f"{holder} {text}"
    try:
        wq = urllib.parse.urlencode({"action": "parse", "page": page.get("title", ""), "prop": "wikitext",
                                     "section": 0, "format": "json", "formatversion": 2})
        facts = wiki_facts(fetch(f"https://en.wikipedia.org/w/api.php?{wq}").get("parse", {}).get("wikitext", ""))
        if facts:
            text = f"{facts} {text}"
    except Exception:
        pass
    return text


def _local_post(url: str, body: dict, timeout: float = 90.0) -> dict:
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def warm_up(model: str) -> None:
    """Load the local model into memory in the background, so the first question or story is not slow."""
    import json
    import threading
    import urllib.request

    def _go():
        try:
            req = urllib.request.Request(f"{OLLAMA_URL}/api/generate",
                                         data=json.dumps({"model": model, "keep_alive": "30m"}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
        except Exception:
            pass                                   # only a speed-up: ignore any failure
    threading.Thread(target=_go, daemon=True).start()


def ollama_up(timeout: float = 1.0) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout):
            return True
    except Exception:
        return False


class LocalAssistant:
    """Same interface as Assistant, but answers with a model running on this computer (Ollama)."""

    def __init__(self, model: str = OLLAMA_MODEL, post: Callable[..., dict] = _local_post,
                 context: Callable[[str], str] = wiki_context, memory_s: float = 300.0,
                 log: Callable[[str], None] = print, now: Callable[[], float] = time.time):
        self.model, self._post, self._context = model, post, context
        self.memory_s, self._log, self._now = memory_s, log, now
        self.history: List[dict] = []
        self._last = 0.0

    @property
    def ready(self) -> bool:
        return True                       # we find out when asked; ask() explains what's missing

    def forget(self):
        self.history = []

    def ask(self, text: str) -> str:
        now = self._now()
        if now - self._last > self.memory_s:
            self.history = []
        user = text
        live = needs_live(text)
        if (live or _FACTUAL.match(text)) and not STORY.search(text):
            ref = self._context(text)
            if ref:
                user = f"Reference (from Wikipedia, fetched just now, may be incomplete):\n{ref}\n\nQuestion: {text}"
            elif live:
                return LIVE_MSG               # a live question and nothing to ground it on: don't guess
        system = LOCAL_SYSTEM + profile_note() + time.strftime(" Today is %A, %B %d, %Y.")
        msgs = [{"role": "system", "content": system}] + self.history[-6:] + [{"role": "user", "content": user}]
        body = {"model": self.model, "messages": msgs, "stream": False, "keep_alive": "30m",
                "options": {"num_predict": 600 if STORY.search(text) else 200, "temperature": 0.4}}
        try:
            data = self._post(f"{OLLAMA_URL}/api/chat", body)
        except urllib.error.HTTPError as e:
            self._log(f"  (Ollama error {e.code}: {_err_text(e)})")
            if e.code == 404:
                return f"I need the model first. In Terminal run: ollama pull {self.model}"
            return "The local A.I. had a problem. Try again."
        except Exception as e:
            self._log(f"  (Ollama unreachable: {type(e).__name__}: {e})")
            return "The local A.I. isn't running. Open the Ollama app, then ask again."
        answer = clean_for_speech(data.get("message", {}).get("content", ""), None if STORY.search(text) else 45)
        if not answer:
            return "Sorry, I couldn't come up with an answer."
        self.history = (self.history + [{"role": "user", "content": text},
                                        {"role": "assistant", "content": answer}])[-8:]
        self._last = now
        return answer


def make_assistant(provider: str = "auto", ollama_model: str = OLLAMA_MODEL):
    """provider: 'claude', 'ollama' or 'auto' (Claude if a key is set, else Ollama)."""
    if provider == "claude" or (provider == "auto" and load_key()):
        return Assistant()
    return LocalAssistant(model=ollama_model)
