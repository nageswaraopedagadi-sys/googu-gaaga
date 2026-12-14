"""
wellness/wake.py
----------------
Hands-free wake word, no training needed: the microphone is always on, anything
that sounds like speech is transcribed on this computer (faster-whisper), and
the bot only reacts when the sentence STARTS with its name.

Names it answers to: "Hey GG", "GG", "Googu", "Gaaga", "Googu Gaaga" (and the
usual ways a speech model spells them: goo goo, gaga, gee gee, ...).

Nothing is recorded to disk and nothing leaves this computer.
"""
import os
import random
import re
import time
from typing import Callable, Optional, Tuple

HEY = r"(?:(?:hey|hay|hi|hello|okay|ok|yo)\s+)?"
# the name itself, however Whisper happens to spell it
NAME = (r"(?:g\s?g|gee\s?gee|dj\s?g+|dee\s?jee|g\s?g\s?g|jee\s?jee|gigi|"
        r"goo\s?gu+|goo\s?goo|gu\s?gu+|goog[uo]o?|"
        r"gaa+\s?ga+|ga\s?ga+|gah\s?gah|gagga|gaga)")
_WAKE = re.compile(rf"^\s*{HEY}(?:{NAME}\s*)+", re.IGNORECASE)

# GG_STRICT_WAKE=1: the name only wakes GG after a greeting ("Hey GG"). A bare "Googu Gaaga" or "gaga"
# overheard from a TV or a chat is then ignored.
_WAKE_STRICT = re.compile(rf"^\s*(?:hey|hay|hi|hello|okay|ok|yo)\s+(?:{NAME}\s*)+", re.IGNORECASE)

_STOP_NAME = re.compile(rf"^(?:stop|pause|quiet|silence|shut up)\s+(?:{NAME}\s*)+$", re.IGNORECASE)

WAKE_PROMPT = ("Hey GG. Googu Gaaga. Reminder settings: water, stand up, seconds, "
               "minutes, snooze, resume. Play Telugu music. Play Carnatic music. Play jazz. Play pop. "
               "Play Bollywood. Next station. Stop the music.")


def _clean(text: str) -> str:
    """Lowercase; drop punctuation and the dots in 'G.G.' so 'Hey, G.G.!' == 'hey gg'."""
    t = text.lower().replace(".", "")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_wake(text: str) -> Tuple[bool, str]:
    """(woke, rest). 'Hey GG, set water to 1 minute' -> (True, 'set water to 1 minute').
    The name has to come first, so a TV mentioning 'gaga' mid-sentence is ignored."""
    t = _clean(text)
    m = (_WAKE_STRICT if os.environ.get("GG_STRICT_WAKE") == "1" else _WAKE).match(t)
    if not m:
        s = _STOP_NAME.match(t)             # "stop GG" = name last, but clearly meant for the bot
        if s:
            return True, "stop"
        return False, ""
    rest = t[m.end():].strip(" ,")
    return True, rest


END_PHRASES = {"thanks", "thank you", "thank you gg", "thanks gg", "that's all", "thats all", "that is all",
               "stop listening", "never mind", "nevermind", "bye", "goodbye", "ok thanks", "okay thanks"}


_CMD_START = re.compile(
    r"^(?:please |hey |ok |okay |and |also |now )*(?:text|message|send|who|what|whats|when|where|why|how|which|tell|can you|could you|"
    r"will you|would you|play|stop|pause|resume|next|skip|set|turn|switch|change|start|open|show|remind|add|cancel|"
    r"snooze|count|give|say|read|explain|define|translate|calculate|camera|monitor|monitoring|watch|track|volume|louder|quieter|mute|unmute|"
    r"recalibrate|stand|sit|make|increase|decrease|lower|raise|reset|enable|disable|update|good (?:morning|night)|i need|i want|let me know|repeat|again|continue|go on|more)\b")
_CMD_AUX = re.compile(r"^(?:yes|yeah|yep|yup|no|nope|send it|go ahead|turn|dim|brighten|is|are|do|does|did|was|were|will|would|should|any|find|suggest|search|look|list|name|recommend|"
                      r"i(?:'m| am)? (?:ask|said|say|meant)|i asked|not that|no i|no,)\b")
_CMD_WORDS = re.compile(r"\b(?:music|station|radio|water|reminder|timer|camera|monitor|monitoring|weather|joke|story|volume|settings|lights?|lamp|calendar|meetings?|appointments?|schedule)\b")
# a sentence that stops on one of these words is not finished ("who is the president of ...")
_DANGLING = re.compile(r"\b(?:of|the|a|an|is|are|was|to|and|in|on|at|for|about|with|from|by|that|which|who|what|my|your|"
                       r"me|set|play|tell|how|when|where|why|if|or|but|than|then|into|called|named)\W*$", re.I)


def looks_like_command(text: str) -> bool:
    """True if overheard speech sounds like something said TO the bot (a request or a question),
    not people chatting nearby. Used when the bot is listening without having heard its name."""
    t = _clean(text)
    if "?" in text or _CMD_START.match(t) or _CMD_WORDS.search(t) or _CMD_AUX.match(t):
        return True
    return False




def is_unfinished(text: str) -> bool:
    t = text.strip()
    if _MON_CMD.search(t):          # "monitor me" ends in "me" but is a whole command: don't wait for more
        return False
    return bool(_DANGLING.search(t))



_SLEEP = re.compile(r"^(?:ok |okay |please )?(?:stop listening|go to sleep|be quiet|go quiet|"
                    r"that'?s all|that is all|never ?mind)(?: now| for now| please)?$")
SLEEP_ACKS = ["Okay, I'll be quiet. Say Hey GG when you need me.", "Going quiet. Call me when you need me.",
              "Okay, I'm resting. Just say Hey GG."]


class Conversation:
    """After the bot is woken (or has just answered), keep it listening for a few
    seconds so you can carry on without saying the name again. Each command
    restarts the clock. 'Thanks' / 'that's all' closes it early."""

    def __init__(self, follow_s: float = 60.0):
        self.follow_s = follow_s
        self.awake_until = 0.0
        self.last_cmd = -1e9

    def is_open(self, now: float) -> bool:
        return now < self.awake_until

    def hear(self, text: str, now: float) -> Optional[str]:
        """Return the command to run, or None to ignore. '' means woken with no command yet."""
        woke, rest = strip_wake(text)
        if woke:
            if rest:
                self.awake_until = now + self.follow_s
                self.last_cmd = now
            return rest
        if not self.is_open(now):
            return None
        t = _clean(text)
        if not t:
            return None
        if t not in END_PHRASES and not looks_like_command(text):
            return None                         # people talking nearby, not a request for the bot
        if t in END_PHRASES:
            self.awake_until = 0.0
            self.last_cmd = -1e9
            return None
        self.awake_until = now + self.follow_s
        self.last_cmd = now
        return t

    def close(self):
        self.awake_until = 0.0
        self.last_cmd = -1e9

    def keep_open(self, now: float):
        self.awake_until = now + self.follow_s
        self.last_cmd = now

    def note_speech(self, end: float):
        """The bot just finished talking (its answer, or a reminder right after). The
        follow-up window runs from then, not from when you spoke, so a long reply
        can't use it up. Only counts for ~30 s after your last command."""
        if self.awake_until > 0 and self.last_cmd <= end < self.last_cmd + 60:
            self.awake_until = max(self.awake_until, end + self.follow_s)


ACKS = ["Yes, {n}?", "Hey {n}.", "What's up, {n}?", "I'm listening, {n}.", "Go ahead, {n}.",
        "Yes {n}, I'm here.", "Hi {n}, what do you need?", "At your service, {n}.", "Yeah, {n}?", "Sure, {n}."]
ACKS_NO_NAME = ["Yes?", "I'm listening.", "Go ahead.", "What's up?", "Yeah?", "I'm here."]


def all_acks(name: str = "") -> list:
    """Every phrase pick_ack can return (so they can be recorded ahead of time)."""
    return [a.format(n=name) for a in ACKS] if name else ACKS_NO_NAME[:]


def pick_ack(name: str = "", last: Optional[str] = None, rng: Optional[random.Random] = None) -> str:
    """A different short answer to 'Hey GG' each time ("Yes, Nag?", "What's up, Nag?", ...)."""
    rng = rng or random
    pool = [a.format(n=name) for a in ACKS] if name else ACKS_NO_NAME[:]
    choices = [a for a in pool if a != last] or pool
    return rng.choice(choices)


def _guarded(blocks, is_speaking: Callable[[], bool], passthrough: Callable[[], bool] = lambda: False):
    """Silence the microphone while the bot talks, so it never wakes itself, unless the
    bot's own voice is being cancelled out of the microphone (passthrough), in which case
    you can talk over it and it will stop and listen."""
    import numpy as np
    for blk in blocks:
        yield np.zeros_like(blk) if (is_speaking() and not passthrough()) else blk


def _words(text: str) -> list:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


_STOP_TAIL = re.compile(r"\b(stop|pause|quiet|hush|enough|silence|shut up)\W*$", re.I)


def stop_tail(heard: str, spoken: str) -> bool:
    """A short phrase that ENDS in "stop" ("... rabbit. Stop"): your word came after a scrap of my own voice that the
    microphone also caught. Not counted when the word is something I was saying myself."""
    t = (heard or "").strip()
    m = _STOP_TAIL.search(t)
    if not m or len(t.split()) > 5:
        return False
    return m.group(1).lower() not in re.findall(r"[a-z']+", (spoken or "").lower())


def is_own_voice(heard: str, spoken: str, since_spoke_s: float, window_s: float = 12.0) -> bool:
    """What the microphone caught just after I finished talking is, most likely, the end of my own reply."""
    return 0 <= since_spoke_s <= window_s and echo_like(heard, spoken)


def echo_like(heard: str, spoken: str, min_share: float = 0.6) -> bool:
    """True if what the microphone heard is mostly the bot's own words coming back."""
    h, s = _words(heard), set(_words(spoken))
    if not h or not s:
        return False
    def same(x: str) -> bool:           # "monitor" heard back from "monitoring" is still my own voice
        return x in s or (len(x) >= 4 and any(len(y) >= 4 and (y.startswith(x) or x.startswith(y)) for y in s))
    return sum(1 for x in h if same(x)) / len(h) >= min_share


_FAST = re.compile(r"^(?:stop|stop the music|next station|camera (?:on|off)|turn the camera (?:on|off)|"
                   r"monitor me|start monitoring|stop monitoring|stop monitor)$")


def is_fast_command(text: str) -> bool:
    """A short, complete command that can be acted on without waiting out the pause."""
    woke, tail = strip_wake(text)
    return bool(_FAST.match(_clean(tail if woke else text)))


_MUSIC_STOP = re.compile(r"\b(?:stop|pause|silence|shut up|keep quiet|be quiet|quiet|hush|enough|(?:turn )?(?:it|that|this|the music) off)\b", re.I)


def music_stop(text: str) -> bool:
    """While music plays, a short phrase with 'stop' in it ("hey GG stop", or a mis-hearing
    like "did you stop") stops it; the wake word is often swallowed by the music."""
    t = (text or "").strip()
    return bool(t) and len(t.split()) <= 4 and bool(_MUSIC_STOP.search(t))


_BARGE_MARGIN = float(os.environ.get("GG_BARGE_MARGIN", "0.03"))
_BARGE_ONSET = int(os.environ.get("GG_BARGE_ONSET", "3"))
_BARGE_GRACE_S = float(os.environ.get("GG_BARGE_GRACE", "1.5"))
heard_at = [0.0]      # when the last thing you said finished (for timing the reply)
_MON_CMD = re.compile(r"\b(?:stop|start|end) monitor(?:ing)?\b|\bmonitor me\b|\bmonitoring off\b", re.I)


class _BareMon:
    """Short phrase that is a monitoring command ("monitor me", "stop monitoring me")."""
    @staticmethod
    def match(text):
        t = (text or "").strip()
        return bool(t) and len(t.split()) <= 6 and bool(_MON_CMD.search(t))


_BARE_MON = _BareMon()
_BARE_STOP = re.compile(r"^\W*(?:please\s+)?(?:stop|pause|stop it|keep quiet|be quiet|quiet|hush|enough|stop the (?:music|song|radio)|stop playing)\W*$", re.I)


def wake_loop(emit: Callable[[str], None], say: Callable[[str], None],
              is_speaking: Callable[[], bool], on_listen: Callable[[bool], None] = lambda b: None,
              blocks=None, log: Callable[[str], None] = print, follow_s: float = 60.0,
              last_spoke: Callable[[], float] = lambda: 0.0,
              chime: Optional[Callable[[], None]] = None, name: str = "",
              music_playing: Callable[[], bool] = lambda: False,
              duck: Callable[[bool], None] = lambda on: None,
              can_barge: Callable[[], bool] = lambda: False,
              speech_hold: Callable[[bool], None] = lambda on: None,
              speech_cancel: Callable[[], None] = lambda: None,
              speech_text: Callable[[], str] = lambda: "",
              say_async: Optional[Callable[[str], None]] = None,
              debug_barge: bool = False,
              expecting: Callable[[], bool] = lambda: False):
    """Run forever: wait for the name, then pass the command to emit(text).
    say(text) speaks a short prompt such as 'Yes?'."""
    import voice_in
    if blocks is None:
        try:
            voice_in.preload()
        except Exception as e:
            log(f"  (couldn't preload speech models: {e})")
    raw = blocks
    aec_on = False
    if raw is None:
        import aec
        raw = voice_in._mic_blocks()
        aec_on = aec.available()
        if aec_on:
            raw = aec.threaded(aec.aec_blocks(raw, aec.TAP, log=log))
        else:
            log("  (echo cancellation is off: run  pip install pyaec  so GG can hear you over music)")
    stream = _guarded(raw, is_speaking, can_barge)
    convo = Conversation(follow_s)
    last_ack = [None]
    closed_noted = [True]
    barged = [False]           # you spoke while the bot was talking
    talk_since = [None]        # when the bot started its current reply
    no_duck_until = [0.0]      # after a false alarm, don't pause the music again for a few seconds
    while True:
        # adaptive: works over music. The moment you start speaking the music is paused, so
        # the rest of "Hey GG ..." isn't buried; it resumes below if that wasn't the name.
        music = music_playing()
        now0 = time.monotonic()
        if not convo.is_open(now0) and not closed_noted[0]:
            closed_noted[0] = True
            log('  (not listening for follow-ups any more: say "Hey GG" first)')
        can_duck = music and now0 >= no_duck_until[0]
        stats = {}
        barged[0] = False
        base_tune = ((2.2 if aec_on else 2.6) if music else 1.8,
                     (0.02 if aec_on else 0.03) if music else 0.01, 2 if music else 1)

        dbg_t = [0.0]

        def _tune():
            talking = can_barge() and is_speaking()
            if os.environ.get("GG_BARGE_DEBUG") and talking and time.monotonic() - dbg_t[0] >= 1.0:
                dbg_t[0] = time.monotonic()
                thr = stats.get("thr") or 0.0
                log(f"  [barge] while I talk: mic level {stats.get('last', 0.0):.3f}, "
                    f"loudest so far {stats.get('max', 0.0):.3f}, needed above {thr:.3f}")
            # while GG talks, its own voice leaks into the mic a little: be pickier about what counts as
            # you (louder, and for longer) so that echo does not make it pause itself. Tune with
            # GG_BARGE_MARGIN (smaller = easier to interrupt) and GG_BARGE_ONSET (blocks of 0.1 s).
            if not talking:
                talk_since[0] = None
                return base_tune
            if talk_since[0] is None:
                talk_since[0] = time.monotonic()
            if time.monotonic() - talk_since[0] < _BARGE_GRACE_S:
                return (2.5, _BARGE_MARGIN, _BARGE_ONSET)      # the first moments: only a clearly loud voice counts
            return (1.8, 0.012, 2)                              # after that the level has settled: a normal "stop" works

        def _onset():
            if can_barge() and is_speaking():     # you (or an echo) started something while the bot talks
                barged[0] = True
                # Do not pause yet: GG's own voice sometimes spikes as loud as "stop" (at the start of each
                # sentence), and pausing on every spike sounded like stuttering. Keep talking, listen to what it
                # was, and only stop if it really was you. GG_BARGE_PAUSE=1 brings back pause-first.
                if os.environ.get("GG_BARGE_PAUSE") != "0":
                    speech_hold(True)
            elif can_duck:
                duck(True)
        audio = voice_in.capture(
            stream, max_s=12.0, wait_s=30.0,
            end_silence_s=1.6 if (convo.is_open(now0) and not music) else 0.5, adaptive=True,
            on_speech_start=_onset, mult=base_tune[0], margin=base_tune[1], min_onset=base_tune[2],
            stats=stats, tune=_tune,
            early_end=None if music else (lambda a: is_fast_command(
                voice_in.transcribe(a, "tiny.en", WAKE_PROMPT, beam_size=1, vad=False))))
        if audio is None:
            if barged[0]:
                speech_hold(False)
            if music and stats:
                log(f"  (music on, nothing heard as speech: loudest {stats.get('max', 0):.3f}, needed above {stats.get('thr') or 0:.3f})")
            duck(False)
            no_duck_until[0] = time.monotonic() + 8
            continue
        heard_at[0] = t0 = time.monotonic()
        text = voice_in.transcribe(audio, "tiny.en", WAKE_PROMPT, beam_size=1, vad=False)
        took = time.monotonic() - t0
        now = time.monotonic()
        if barged[0]:
            if not (_BARE_STOP.match(text or "") or strip_wake(text)[0]) and len(audio) <= 4 * voice_in.SAMPLE_RATE:
                # the quick model mishears a short "stop" over my own voice ("Once it..."): look again with the better one
                better = voice_in.transcribe(audio, "base.en", WAKE_PROMPT, beam_size=1, vad=False)
                if (better or "").strip():
                    text = better
            stop_only = bool(_BARE_STOP.match(text or "") or (music_stop(text) and not echo_like(text, speech_text()))
                             or stop_tail(text, speech_text()))
            named = bool(strip_wake(text)[0])
            if not (text or "").strip() or (not stop_only and not named and (
                    echo_like(text, speech_text()) or not looks_like_command(text))):
                speech_hold(False)              # it was only my own voice or chatter: carry on talking
                if (text or "").strip():
                    log(f'  (heard "{text.strip()}" while talking: not for me, carrying on)')
                else:
                    log("  (heard a sound while talking, but no words I could make out: carrying on)")
                continue
            speech_cancel()
            log("  (you spoke, so I stopped talking)")
            if stop_only and not _BARE_MON.match(text):
                continue
        convo.note_speech(last_spoke())
        was_open = convo.is_open(now) and not music_playing()   # with music on, the name is needed every time
        if was_open and (text or "").strip() and not strip_wake(text)[0] and is_own_voice(text, speech_text(), now - last_spoke()):
            log(f'  (that was my own voice, not a request: "{text.strip()}")')
            duck(False)
            continue
        if not was_open and not strip_wake(text)[0] and (text or "").strip() and expecting():
            log(f'  Heard: "{text.strip()}"')      # GG just asked "say yes to send": no name needed
            emit(text.strip())
            continue
        if not was_open and not strip_wake(text)[0]:
            if _BARE_STOP.match(text or "") or _BARE_MON.match(text or "") or (music and music_stop(text)):
                duck(False)
                log(f'  Heard: "{text}"' + (f"  (recognised in {took:.1f}s)" if _BARE_MON.match(text or "") else ""))
                emit(text.strip() if _BARE_MON.match(text or "") else "stop")
                continue
            if music:
                log(f'  (music on; heard "{text}", not the wake word)')
            elif (text or "").strip():
                log(f'  (heard "{text.strip()}", but I wait for "Hey GG" first)')
            duck(False)                 # not for us: let the music carry on
            no_duck_until[0] = time.monotonic() + 8
            continue
        woke_now, tail = strip_wake(text)
        if (woke_now or was_open) and _SLEEP.match(_clean(tail if woke_now else text)):
            convo.close()
            duck(False)
            say(random.choice(SLEEP_ACKS))
            log("  (resting: say Hey GG to wake me)")
            continue
        rest = convo.hear(text, now)
        if rest is None:
            if was_open and not convo.is_open(now):
                log("  (conversation closed)")
            elif was_open and text.strip():
                log(f'  (ignored, not a request: "{text.strip()}". Say Hey GG if it was for me)')
            duck(False)
            continue
        closed_noted[0] = False
        # a command in the same breath: redo it with the accurate model. Not for monitor commands (the quick
        # pass already got those) and not for long recordings (the redo takes seconds per second of speech).
        if rest and not _MON_CMD.search(rest) and len(audio) <= 6 * voice_in.SAMPLE_RATE:
            # (not for "monitor me" / "stop monitoring": the quick pass already got those, and redoing is slow)
            again = voice_in.transcribe(audio, "base.en", WAKE_PROMPT)
            woke2, rest2 = strip_wake(again)
            rest = (rest2 if woke2 else _clean(again)) or rest
        if not rest:
            log(f'  (woke up: "{text}", recognised in {took:.1f}s)')
            if chime is not None:
                on_listen(True)
                chime()                 # a beep
                ack_running = False
            elif say_async is not None:
                last_ack[0] = pick_ack(name, last_ack[0])
                say_async(last_ack[0])  # answer while already listening: don't wait for it to finish
                on_listen(True)
                ack_running = True
            else:
                last_ack[0] = pick_ack(name, last_ack[0])
                say(last_ack[0])        # spoken answer first (reminders/music wait their turn), then listen
                on_listen(True)
                ack_running = False
            try:
                for _ in range(2 if ack_running else 6):      # skip the tail of the reply / paused music
                    next(stream)
                rest = voice_in.listen_once(stream, say=log, prompt=WAKE_PROMPT, fast=is_fast_command)
                if rest:
                    again, tail = strip_wake(rest)      # said "Hey GG" twice? the name is not the command
                    if again:
                        rest = tail or voice_in.listen_once(stream, say=log, prompt=WAKE_PROMPT)
            finally:
                if ack_running:
                    speech_cancel()
                on_listen(False)
            if not rest:
                continue
            convo.keep_open(time.monotonic())
        for _ in range(2):                  # "who is the president of ..." [pause] "... India"
            if not is_unfinished(rest):
                break
            more = voice_in.listen_once(stream, say=lambda m: None, prompt=WAKE_PROMPT, wait_s=3.5)   # a pause, not a long wait
            if not more:
                break
            rest = f"{rest.rstrip('.,?! ')} {more}".strip()
        log(f'  Heard: "{rest}"  (recognised in {took:.1f}s)')
        emit(rest)
        convo.keep_open(time.monotonic())
