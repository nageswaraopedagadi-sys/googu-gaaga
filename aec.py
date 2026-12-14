"""
wellness/aec.py
---------------
Echo cancellation, so "Hey GG" and "stop" can be heard while music is playing.

Problem: the microphone hears the speakers. Music is a steady stream of "speech-like"
sound, so the bot could not tell your voice from it.

Fix: GG knows exactly what sound it is sending to the speakers, so it keeps a copy
(the "reference") and subtracts that copy, as the room changes it, from what the
microphone hears. What is left is you. This is what speakerphones do.

    radio StreamPlayer  --writes sound-->  speakers
          \\--copy of the same sound--> TAP (reference)
    microphone --> aec_blocks(mic, TAP) --> cleaned microphone --> wake word / commands

Uses the small `pyaec` package (Speex echo canceller): pip install pyaec
If it isn't installed everything still works, just without echo cancellation.
"""
import os
import threading
from typing import Callable, Iterable, Iterator, Optional

import numpy as np

MIC_RATE = 16000
PLAY_RATE = 44100
FRAME = 160                    # 10 ms at 16 kHz: what the canceller works on
FILTER = 8000                  # 0.5 s of echo path it can model (device delay + room)


def available() -> bool:
    try:
        import pyaec  # noqa: F401
        return True
    except Exception:
        return False


class RefTap:
    """Collects a copy of the sound being played (44.1 kHz stereo, 16-bit) as 16 kHz mono.

    Several things can play at once (music, and GG's own voice). Each one is an "owner": it
    calls start(owner), push(pcm, owner) for each chunk it sends to the speakers, and
    stop(owner). The copies are added together on one shared timeline, so the echo canceller
    sees everything the microphone can hear."""

    KEEP_S = 10

    def __init__(self, clock=None):
        import time
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._owners = {}                      # owner -> [carry, pos, next_index]
        self.session = 0
        self._t0 = 0.0
        self._reset()

    @property
    def active(self) -> bool:
        return bool(self._owners)

    def _reset(self):
        self._arr = np.zeros(0, dtype="float32")
        self._base = 0                         # index of _arr[0] in the whole timeline

    def start(self, owner=None):
        with self._lock:
            if not self._owners:               # first sound of a new stretch: fresh timeline
                self._reset()
                self.session += 1
                self._t0 = self._clock()
            self._owners[owner] = [np.zeros(0, dtype="float32"), 0.0, None]

    def stop(self, owner=None):
        with self._lock:
            self._owners.pop(owner, None)

    def push(self, pcm: bytes, owner=None):
        """Add what was just sent to the speakers (little-endian int16, 2 channels, 44.1 kHz)."""
        if len(pcm) < 4:
            return
        x = np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<i2").astype("float32") / 32768.0
        mono = x.reshape(-1, 2).mean(axis=1)
        mono = np.convolve(mono, [0.25, 0.5, 0.25], mode="same")      # crude low-pass before dropping to 16 kHz
        ratio = PLAY_RATE / MIC_RATE
        with self._lock:
            st = self._owners.get(owner)
            if st is None:
                return
            carry, pos, nxt = st
            buf = np.concatenate([carry, mono])
            if len(buf) < 2:
                st[0] = buf
                return
            n = int(np.floor((len(buf) - 1 - pos) / ratio)) + 1
            if n <= 0:
                st[0] = buf
                return
            positions = pos + ratio * np.arange(n)
            out = np.interp(positions, np.arange(len(buf)), buf).astype("float32")
            newpos = pos + ratio * n
            used = int(np.floor(newpos))
            st[0], st[1] = buf[used:], newpos - used
            now_idx = int((self._clock() - self._t0) * MIC_RATE)
            if nxt is None or nxt < now_idx - MIC_RATE // 3:     # new, or fell behind real time: sit at "now"
                nxt = max(now_idx, 0)
            st[2] = nxt + len(out)
            self._mix(nxt, out)

    def _mix(self, start: int, out: np.ndarray):
        end = start + len(out)
        have_end = self._base + len(self._arr)
        if end > have_end:
            self._arr = np.concatenate([self._arr, np.zeros(end - have_end, dtype="float32")])
        lo = start - self._base
        if lo < 0:                              # older than what we keep: drop the part that is gone
            out, lo = out[-lo:], 0
        self._arr[lo:lo + len(out)] += out
        cap = self.KEEP_S * MIC_RATE
        if len(self._arr) > cap:
            drop = len(self._arr) - cap
            self._arr = self._arr[drop:]
            self._base += drop

    def total(self) -> int:
        """How many reference samples this session has so far (the end of the timeline)."""
        with self._lock:
            return self._base + len(self._arr)

    def window(self, start: int, n: int) -> np.ndarray:
        """Reference samples [start, start+n) of this session (zeros where not available)."""
        with self._lock:
            lo, hi = start - self._base, start - self._base + n
            out = np.zeros(n, dtype="float32")
            a, b = max(lo, 0), min(hi, len(self._arr))
            if b > a:
                out[a - lo: b - lo] = self._arr[a:b]
            return out


TAP = RefTap()


class EchoCanceller:
    """Subtracts the reference from the microphone, 10 ms at a time (Speex AEC)."""

    def __init__(self):
        from pyaec import Aec
        self._aec = Aec(FRAME, FILTER, MIC_RATE, os.environ.get("GG_AEC_PRE", "1") != "0")

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        m = np.clip(mic * 32767.0, -32768, 32767).astype(np.int16)
        r = np.clip(ref * 32767.0, -32768, 32767).astype(np.int16)
        out = np.empty(len(m), dtype="float32")
        for i in range(0, len(m) - FRAME + 1, FRAME):
            cleaned = self._aec.cancel_echo(m[i:i + FRAME].tolist(), r[i:i + FRAME].tolist())
            out[i:i + FRAME] = np.asarray(cleaned, dtype="float32") / 32768.0
        rest = len(m) % FRAME
        if rest:
            out[len(m) - rest:] = mic[len(m) - rest:]
        return out


def aec_blocks(blocks: Iterable, tap: RefTap = TAP,
               make: Optional[Callable[[], EchoCanceller]] = None,
               log: Callable[[str], None] = print) -> Iterator:
    """Wrap the microphone block stream. While music is playing (tap.active) each block is
    cleaned; otherwise blocks pass through untouched.

    Alignment: music takes a while to connect, so the reference timeline does not start at
    the same moment as the first microphone block. When the first reference sound arrives,
    that moment is matched to the current microphone block, and from then on both are
    counted in step."""
    make = make or EchoCanceller
    canceller, session, offset, k, failed = None, -1, None, 0, False
    debug = os.environ.get("GG_AEC_DEBUG") == "1"
    acc = []                                        # (mic level, cleaned level, reference level)
    for blk in blocks:
        if tap.active and not failed:
            if tap.session != session:
                if canceller is None:               # built once and kept: it learns the room, which stays the same
                    try:
                        canceller = make()
                    except Exception as e:
                        failed = True
                        log(f"  (echo cancellation unavailable: {e}. Try: pip install pyaec)")
                        yield blk
                        continue
                session, offset, k = tap.session, None, 0
            if offset is None:
                total = tap.total()
                if total == 0:                      # nothing has been played yet
                    yield blk
                    continue
                offset, k = max(0, total - len(blk)), 0
            ref = tap.window(offset + k * len(blk), len(blk))
            k += 1
            out = canceller.process(blk, ref)
            if debug:
                rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if len(a) else 0.0
                acc.append((rms(blk), rms(out), rms(ref)))
                if len(acc) >= 30:                  # about every 3 seconds
                    m, c, r = (sum(x[i] for x in acc) / len(acc) for i in range(3))
                    log(f"  [aec] mic {m:.3f}  after cleaning {c:.3f}  played {r:.3f}")
                    acc.clear()
            yield out
        else:
            if not tap.active:
                session, offset = -1, None
            yield blk


def threaded(blocks: Iterable, max_backlog: int = 15, keep: int = 3) -> Iterator:
    """Read (and clean) the microphone in a background thread so no sound is ever dropped
    while the main loop is busy; that keeps the echo cancellation in step. If the main loop
    falls behind, old blocks are thrown away here, after cleaning."""
    import queue
    q: "queue.Queue" = queue.Queue()

    def pump():
        try:
            for b in blocks:
                q.put(b)
        except Exception as e:                      # surfaced to the consumer
            q.put(e)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        b = q.get()
        if isinstance(b, Exception):
            raise b
        if q.qsize() > max_backlog:
            while q.qsize() > keep:
                try:
                    b = q.get_nowait()
                except Exception:
                    break
                if isinstance(b, Exception):
                    raise b
        yield b
