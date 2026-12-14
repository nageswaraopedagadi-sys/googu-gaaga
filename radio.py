"""
wellness/radio.py
-----------------
Voice-controlled internet radio:  "play Carnatic music", "play jazz", "next station",
"pause the music", "turn it up", "stop the music".

* Stations come from the free Radio Browser directory (radio-browser.info), looked
  up by genre tag each time, so there are no stale links to maintain. If the
  lookup fails it falls back to stations.json (edit that file to add your own).
* Sound is played by mpv, ffplay or VLC if one is installed; otherwise by a built-in
  player (PyAV + sounddevice, which the voice install already has). Nothing to install.
* While the bot talks or listens to you, the music is paused, then resumes.

The bot's own speaker will play the same streams later; only the player changes.
"""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from typing import Callable, Iterator, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DIRECTORY = "https://all.api.radio-browser.info/json/stations/search"
Station = Tuple[str, str]          # (name, stream url)

# what people say -> the tag stations are filed under
GENRES = {
    "carnatic": "carnatic", "karnatik": "carnatic", "karnatic": "carnatic", "carnatik": "carnatic",
    "karnataka": "carnatic", "south indian classical": "carnatic",
    "hindustani": "hindustani", "bollywood": "bollywood", "hindi": "bollywood",
    "tamil": "tamil", "telugu": "telugu", "telegu": "telugu", "teluga": "telugu", "telagu": "telugu",
    "television": "telugu", "telephone": "telugu", "tell a goo": "telugu", "tele goo": "telugu", "telugo": "telugu",
    "car natic": "carnatic", "carnatik": "carnatic", "ballywood": "bollywood", "bolly wood": "bollywood", "kannada": "kannada", "malayalam": "malayalam",
    "devotional": "devotional", "bhajan": "devotional",
    "pop": "pop", "jazz": "jazz", "zas": "jazz", "jaz": "jazz", "jas": "jazz", "jass": "jazz", "chaz": "jazz", "classical": "classical", "rock": "rock", "blues": "blues",
    "lofi": "lofi", "lo-fi": "lofi", "lo fi": "lofi", "ambient": "ambient", "country": "country",
    "hip hop": "hiphop", "hip-hop": "hiphop", "news": "news", "oldies": "oldies", "reggae": "reggae",
}

_PLAY = re.compile(r"\b(?:play|put on|start|turn on|tune (?:in )?to)\s+(?:me\s+)?(?:some\s+|a\s+|the\s+|any\s+)?(.+)", re.I)
_STOP = re.compile(r"\b(?:stop|turn off|switch off|shut off|end)\b.*\b(?:music|radio|song|songs|station|playing)\b|"
                   r"\b(?:music|radio)\s+(?:off|stop)\b", re.I)
_BARE_STOP = re.compile(r"^\s*(?:stop|stop it|stop playing|stop that|be quiet|quiet|silence|shut up|enough)\s*[.!]?\s*$", re.I)
_PAUSE = re.compile(r"\bpause\b.*\b(?:music|radio|song|it)\b|\bpause (?:the )?(?:music|radio)\b", re.I)
_RESUME = re.compile(r"\b(?:resume|continue|unpause)\b.*\b(?:music|radio|song|playing)\b", re.I)
_NEXT = re.compile(r"\b(?:next|another|different|change)\b.*\b(?:station|channel|one|song)\b|\bskip\b", re.I)
_UP = re.compile(r"\b(?:volume up|turn (?:it|the music|the volume) up|louder|raise the volume|increase the volume)\b", re.I)
_DOWN = re.compile(r"\b(?:volume down|turn (?:it|the music|the volume) down|quieter|softer|lower the volume|decrease the volume)\b", re.I)
_NOW = re.compile(r"\bwhat(?:'s| is)\s+(?:this|playing|on)\b|\bwhich station\b", re.I)
_NOT_MUSIC = re.compile(r"\b(?:water|remind\w*|timer|stand|snooze|sitting|settings?|drank|drink)\b", re.I)


def request_words(text: str) -> Optional[str]:
    """What was asked for, in plain words: 'play some Karnatik music please' -> 'karnatik'."""
    if _NOT_MUSIC.search(text):
        return None
    m = _PLAY.search(text)
    if not m:
        return None
    what = re.sub(r"\b(?:music|radio|songs?|tunes?|tracks?|something|anything|station|channel|please|for me|on the radio|playlist)\b", " ",
                  m.group(1).lower())
    what = re.sub(r"[^a-z0-9\- ]+", " ", what)
    what = re.sub(r"\s+", " ", what).strip()
    if not what:
        return "pop" if re.search(r"\b(?:music|songs?|tunes?|tracks?|something|anything)\b", text, re.I) else None
    return what


def genre_from(text: str) -> Optional[str]:
    """'play some Karnatik music please' -> 'carnatic'.  None if it isn't a play request."""
    what = request_words(text)
    if what is None:
        return None
    for said in sorted(GENRES, key=len, reverse=True):
        if said in what:
            return GENRES[said]
    return what.replace(" ", "")          # any other word is tried as a tag, e.g. "country"


def pick_stations(rows: list, limit: int = 8) -> List[Station]:
    """Working, playable stations from a directory reply, most-voted first."""
    good = []
    for r in rows:
        url = r.get("url_resolved") or r.get("url") or ""
        codec = (r.get("codec") or "").upper()
        if not url.startswith("http") or r.get("lastcheckok", 1) != 1:
            continue
        if r.get("hls") or codec not in ("MP3", "AAC", "AAC+"):
            continue
        good.append((r.get("votes", 0), (r.get("name") or "radio").strip(), url))
    good.sort(key=lambda g: -g[0])
    seen, out = set(), []
    for _, name, url in good:
        if url in seen:
            continue
        seen.add(url)
        out.append((name, url))
    return out[:limit]


SERVERS = ["all", "de1", "nl1", "fr1"]


def fetch_directory(tag: str, timeout: float = 8.0) -> list:
    """Ask the Radio Browser directory (tries a few of its servers)."""
    from netutil import open_url
    q = urllib.parse.urlencode({"tag": tag, "hidebroken": "true", "order": "votes",
                                "reverse": "true", "limit": 25})
    last = None
    for host in SERVERS:
        try:
            with open_url(f"https://{host}.api.radio-browser.info/json/stations/search?{q}", timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                      # try the next server
            last = e
    raise last


RATE = 44100
MUSIC_GAIN = 0.6      # radio plays a bit quieter than full, so your voice stands out from it
BUILTIN = "__builtin__"


def _av_source(url: str) -> Iterator[bytes]:
    """Decode an internet radio stream to 44.1 kHz stereo 16-bit sound, chunk by chunk (PyAV)."""
    import av
    container = av.open(url, timeout=10.0)
    try:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=RATE)
        for packet in container.demux(stream):
            for frame in packet.decode():
                out = resampler.resample(frame)
                for f in (out if isinstance(out, list) else [out]):
                    if f is not None:
                        yield f.to_ndarray().tobytes()
    finally:
        container.close()


@contextmanager
def _sd_sink():
    import sounddevice as sd
    with sd.RawOutputStream(samplerate=RATE, channels=2, dtype="int16") as out:
        yield out


def _scaled(chunk: bytes, gain: float) -> bytes:
    """Make 16-bit sound quieter (gain below 1). Left alone if gain is 1."""
    if gain >= 0.999:
        return chunk
    import numpy as np
    return (np.frombuffer(chunk, dtype="<i2").astype("float32") * gain).astype("<i2").tobytes()


class StreamPlayer:
    """Plays a radio URL itself (PyAV + sounddevice, both already installed for voice), so no
    separate player is needed. Looks like a subprocess to Radio: poll / terminate / send_signal."""

    def __init__(self, url: str, source: Callable[[str], Iterator[bytes]] = _av_source,
                 sink=_sd_sink, log: Callable[[str], None] = print, gain: float = MUSIC_GAIN, tap=None):
        self.url, self._source, self._sink, self._log, self._gain = url, source, sink, log, gain
        import aec as _aec
        self._tap = tap if tap is not None else _aec.TAP
        self._stop, self._pause = threading.Event(), threading.Event()
        self._done = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        zeros = b"\x00" * (int(RATE * 0.02) * 4)          # 20 ms of silence
        self._tap.start(self)
        try:
            with self._sink() as out:
                for chunk in self._source(self.url):
                    # while paused keep the sound card fed with silence, so the echo reference
                    # (a copy of everything sent to the speakers) stays in step with real time
                    while self._pause.is_set() and not self._stop.is_set():
                        out.write(zeros)
                        self._tap.push(zeros, self)
                    if self._stop.is_set():
                        break
                    sound = _scaled(chunk, self._gain)
                    out.write(sound)
                    self._tap.push(sound, self)
        except Exception as e:
            if not self._stop.is_set():
                self._log(f"  (radio stream stopped: {e})")
        finally:
            self._tap.stop(self)
            self._done = True

    def poll(self):
        return 0 if self._done else None

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return 0

    def terminate(self):
        self._stop.set()

    def send_signal(self, sig):
        if sig == signal.SIGSTOP:
            self._pause.set()
        elif sig == signal.SIGCONT:
            self._pause.clear()


def _can_play_builtin() -> bool:
    try:
        import av          # noqa: F401
        import sounddevice  # noqa: F401
        return True
    except Exception:
        return False


def find_player() -> Optional[List[str]]:
    """The command (without the URL) of an installed audio player."""
    if shutil.which("mpv"):
        return ["mpv", "--no-video", "--really-quiet", "--no-terminal"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-loglevel", "quiet"]
    vlc = "/Applications/VLC.app/Contents/MacOS/VLC"
    if os.path.exists(vlc):
        return [vlc, "-I", "dummy", "--quiet"]
    if shutil.which("vlc"):
        return ["vlc", "-I", "dummy", "--quiet"]
    if _can_play_builtin():
        return [BUILTIN]
    return None


def _volume(delta: int):
    if platform.system() != "Darwin":
        return
    script = (f"set v to output volume of (get volume settings)\n"
              f"set volume output volume (v + ({delta}))")
    subprocess.run(["osascript", "-e", script], check=False)


class Radio:
    def __init__(self, fetch: Callable[[str], list] = fetch_directory,
                 spawn: Optional[Callable[[List[str]], "subprocess.Popen"]] = None,
                 player: Optional[List[str]] = None,
                 fallback_file: str = os.path.join(HERE, "stations.json"),
                 volume: Callable[[int], None] = _volume,
                 log: Callable[[str], None] = print):
        self._fetch, self._volume, self._log = fetch, volume, log
        self.last_error: Optional[str] = None
        self._spawn = spawn or (lambda cmd: StreamPlayer(cmd[-1]) if cmd[0] == BUILTIN else subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL))
        self._player = player if player is not None else find_player()
        self._fallback_file = fallback_file
        self.genre: Optional[str] = None
        self.stations: List[Station] = []
        self.index = 0
        self._proc = None
        self._active = False        # we are supposed to be playing something
        self._started_at = 0.0
        self._attempts = 0          # stations in a row that died at once
        self._paused = False        # you asked for pause
        self._held = False          # paused only while the bot talks / listens

    # ---- stations ----
    def _fallback(self, genre: str) -> List[Station]:
        try:
            with open(self._fallback_file, encoding="utf-8") as f:
                data = json.load(f)
            return [(s["name"], s["url"]) for s in data.get(genre, [])]
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def _lookup(self, genre: str, spoken: Optional[str] = None) -> List[Station]:
        self.last_error = None
        tags = [genre]
        if spoken and " " in spoken:             # "f1 race songs": also try "race" and "f1"
            tags += [w for w in sorted(spoken.split(), key=len, reverse=True) if len(w) > 2 and w not in tags]
        for tag in tags[:3]:
            try:
                found = pick_stations(self._fetch(tag))
            except Exception as e:
                found = []
                self.last_error = f"{type(e).__name__}: {e}"
                self._log(f"  (radio directory lookup failed: {self.last_error})")
                break
            if found:
                return found
        return self._fallback(genre)

    # ---- playback ----
    def playing(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start(self):
        self._kill()
        name, url = self.stations[self.index]
        self._proc = self._spawn(self._player + [url])
        self._paused = self._held = False
        self._active = True
        self._started_at = time.monotonic()
        return name

    def _kill(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGCONT)
            except Exception:
                pass
            self._proc.terminate()
        self._proc = None

    def play_genre(self, genre: str, spoken: Optional[str] = None) -> str:
        if self._player is None:
            return "I need a way to play sound. Run: pip install sounddevice av"
        label = spoken or genre
        stations = self._lookup(genre, spoken)
        if not stations:
            if self.last_error:
                return "I couldn't reach the radio station directory, so I can't look up that genre right now."
            return f"I couldn't find a working station for {label}. I play by genre, like jazz, pop, Carnatic or Telugu."
        self.genre, self.stations, self.index = label, stations, 0
        self._attempts = 0
        return f"Playing {label} radio: {self._start()}."

    def next_station(self) -> str:
        if not self.stations:
            return "Nothing is playing. Say, play jazz."
        self.index = (self.index + 1) % len(self.stations)
        return f"Switching to {self._start()}."

    def tick(self, now: Optional[float] = None) -> Optional[str]:
        """Call often. If the station we're on died by itself, move to the next one.
        Returns a sentence to speak, or None."""
        if not self._active or not self.stations or self.playing():
            return None
        now = time.monotonic() if now is None else now
        if now - self._started_at >= 30:        # it played for a while, then dropped
            self._attempts = 0
        else:
            self._attempts += 1
        if self._attempts >= len(self.stations):
            self._active = False
            return f"I couldn't get any {self.genre} station to play. Try another genre."
        self.index = (self.index + 1) % len(self.stations)
        return f"That station stopped. Trying {self._start()}."

    def stop(self) -> str:
        was = self.playing() or self._paused
        self._active = False
        self._kill()
        self.stations, self.genre = [], None
        return "Music stopped." if was else "Nothing is playing."

    def pause(self) -> str:
        if not self.playing():
            return "Nothing is playing."
        self._signal(signal.SIGSTOP)
        self._paused = True
        return "Paused."

    def resume(self) -> str:
        if not self.playing():
            return "Nothing to resume. Say, play jazz."
        self._paused = False
        if not self._held:
            self._signal(signal.SIGCONT)
        return "Back to the music."

    def now_playing(self) -> str:
        if not self.playing():
            return "Nothing is playing."
        return f"This is {self.stations[self.index][0]}, a {self.genre} station."

    def _signal(self, sig):
        try:
            self._proc.send_signal(sig)
        except Exception:
            pass

    def hold(self, on: bool):
        """Quiet the music while the bot speaks or listens; never overrides a pause you asked for."""
        if not self.playing():
            return
        if on and not self._held:
            self._held = True
            self._signal(signal.SIGSTOP)
        elif not on and self._held:
            self._held = False
            if not self._paused:
                self._signal(signal.SIGCONT)

    # ---- the voice entry point ----
    def handle(self, text: str) -> Optional[str]:
        """A reply if this was a music command, otherwise None (let the coach handle it)."""
        if _STOP.search(text) or (self.playing() and _BARE_STOP.match(text)):
            return self.stop()
        if _PAUSE.search(text):
            return self.pause()
        if _RESUME.search(text):
            return self.resume()
        wanted = genre_from(text)
        if wanted in set(GENRES.values()):          # "change the station and play Telugu" -> Telugu
            return self.play_genre(wanted, wanted)
        if self.playing() and _NEXT.search(text):
            return self.next_station()
        if _UP.search(text):
            self._volume(+12)
            return "Louder."
        if _DOWN.search(text):
            self._volume(-12)
            return "Quieter."
        if _NOW.search(text) and not _NOT_MUSIC.search(text):
            return self.now_playing()
        genre = genre_from(text)
        if genre:
            return self.play_genre(genre, request_words(text))
        return None
