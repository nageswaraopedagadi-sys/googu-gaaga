"""
wellness/voice_in.py
---------------------
Listen for ONE spoken command and return it as text. Runs fully on this
computer (faster-whisper); nothing is sent anywhere.

Needs (only for --voice):  pip install sounddevice faster-whisper
macOS asks Terminal for MICROPHONE permission the first time. Allow it.
"""
import threading
from typing import Callable, Iterable, Optional

SAMPLE_RATE = 16000
BLOCK_S = 0.1
PROMPT = ("Reminder settings: water, stand up, seconds, minutes, snooze, resume. "
          "Play Telugu music. Play Carnatic music. Play jazz. Play pop. Play Bollywood. Next station. Stop the music.")

_models = {}
_lock = threading.Lock()


def capture(blocks: Iterable, max_s: float = 8.0, wait_s: float = 5.0,
            end_silence_s: float = 0.9, calibrate_s: float = 0.3,
            adaptive: bool = False, on_speech_start: Optional[Callable[[], None]] = None,
            mult: float = 1.8, margin: float = 0.01, min_onset: int = 1,
            stats: Optional[dict] = None, tune: Optional[Callable[[], tuple]] = None,
            early_end: Optional[Callable[[object], bool]] = None, early_after_s: float = 0.6):
    """Pick the spoken part out of a stream of mono float32 blocks (0.1 s each).
    Returns the audio as one array, or None if nobody spoke. Pure: no mic here.

    adaptive=True is for rooms with music or steady noise: "speech" is anything clearly
    louder than the recent background (a moving middle value), not above a fixed level.
    on_speech_start() is called once, the moment speech begins (used to pause the music).
    With music playing, use a bigger mult/margin and min_onset=2 so beats and loud notes in the
    music (short bursts) are not mistaken for a voice."""
    import numpy as np
    from collections import deque
    noise, got, speech, quiet, n = [], [], False, 0.0, 0
    thr = None
    recent = deque(maxlen=30)                 # last ~3 s of background-only levels
    above = 0                                 # consecutive loud blocks
    early_done = False                        # already asked early_end during this pause
    for blk in blocks:
        n += 1
        level = float(np.sqrt(np.mean(np.square(blk)))) if len(blk) else 0.0
        if stats is not None:
            stats['max'] = max(stats.get('max', 0.0), level)
            stats['thr'] = thr
            stats['last'] = level
        t = n * BLOCK_S
        if thr is None:
            noise.append(level)
            got.append(blk)
            if t >= calibrate_s:
                thr = min(0.035, max(0.012, 3 * float(np.mean(noise))))
                recent.extend(noise)
                got = []                      # the calibration slice is background only
            continue
        if tune is not None:                  # (mult, margin, min_onset) can change while waiting
            mult, margin, min_onset = tune()
        if adaptive and not speech:
            base = float(np.median(recent)) if recent else 0.0
            thr = min(0.4, max(0.012, mult * base, base + margin))
        loud = level > thr
        above = above + 1 if loud else 0
        if loud and (speech or above >= min_onset):
            if not speech and on_speech_start is not None:
                on_speech_start()
            speech, quiet, early_done = True, 0.0, False
        elif loud:
            pass                              # a short burst: wait to see if it lasts
        else:
            if adaptive and not speech:
                recent.append(level)
            if speech:
                quiet += BLOCK_S
        if speech or level > thr:
            got.append(blk)
        elif len(got) < 3:
            got.append(blk)                   # tiny lead-in so the first word isn't clipped
        else:
            got = got[-2:] + [blk]
        if speech and early_end is not None and not early_done and quiet >= early_after_s:
            early_done = True                 # a short, complete command (e.g. "camera on"): don't wait
            if early_end(np.concatenate(got).astype("float32")):
                break
        if speech and quiet >= end_silence_s:
            break
        if not speech and t >= wait_s:
            return None
        if t >= max_s:
            break
    if not speech or not got:
        return None
    return np.concatenate(got).astype("float32")


def _mic_blocks():
    import sounddevice as sd
    size = int(SAMPLE_RATE * BLOCK_S)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=size) as s:
        while True:
            data, _ = s.read(size)
            yield data[:, 0]


def _get_model(name: str):
    with _lock:
        if name not in _models:
            from faster_whisper import WhisperModel
            _models[name] = WhisperModel(name, device="cpu", compute_type="int8")
        return _models[name]


def preload(names=("tiny.en", "base.en")):
    """Load the speech models and run one dummy pass, so the first 'Hey GG' isn't slow."""
    import numpy as np
    for n in names:
        _get_model(n)
        transcribe(np.zeros(SAMPLE_RATE, dtype="float32"), n, beam_size=1, vad=False)


def transcribe(audio, model_name: str = "base.en", prompt: str = PROMPT, beam_size: int = 5,
               vad: bool = True) -> str:
    model = _get_model(model_name)
    segs, _ = model.transcribe(audio, language="en", initial_prompt=prompt, vad_filter=vad,
                               beam_size=beam_size, without_timestamps=True,
                               condition_on_previous_text=False)
    return clean_transcript(" ".join(s.text.strip() for s in segs).strip())


def clean_transcript(text: str) -> str:
    """Whisper sometimes loops on silence or echo ("play play play play ..."). A text that is
    mostly one repeated word is noise, so return nothing; a short repeat is just collapsed."""
    import re
    words = text.split()
    if len(words) >= 6:
        from collections import Counter
        top, n = Counter(w.lower().strip(".,!?") for w in words).most_common(1)[0]
        if n / len(words) >= 0.5:
            return ""
    return re.sub(r"\b(\w+)(?:\W+\1\b){2,}", r"\1", text, flags=re.I)


def listen_once(blocks: Optional[Iterable] = None, say: Callable[[str], None] = print,
                prompt: str = PROMPT, fast: Optional[Callable[[str], bool]] = None, wait_s: float = 7.0) -> str:
    """Record one command and return its text ('' if nothing was said)."""
    say("  Listening... speak now.")
    quick = {}

    def _early(a):
        t = transcribe(a, "tiny.en", prompt, beam_size=1, vad=False)
        if fast(t):
            quick["text"] = t
            return True
        return False
    audio = capture(blocks if blocks is not None else _mic_blocks(), end_silence_s=1.8, max_s=15.0, wait_s=wait_s,
                    early_end=_early if fast else None)
    if audio is None:
        say("  (didn't hear anything)")
        return ""
    if quick:
        return quick["text"]
    say("  Transcribing...")
    return transcribe(audio, prompt=prompt)
