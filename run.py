"""
wellness/run.py
----------------
Googu Gaaga (GG), the desk wellness coach: watches the webcam for whether you are at your desk and
SPEAKS reminders to stand up and drink water.

Everything runs on this computer. Frames are looked at and thrown away; none
are saved or sent anywhere.

Run (from the wellness/ folder, in a venv):
    pip install -r requirements.txt
    python run.py                 # real timings: stand-up at 20 min, water every 30
    python run.py --demo          # test timings: stand-up 10 s, water 20 s
    python run.py --show          # also open a preview window (press q to quit)
    python run.py --voice         # press Enter, then SPEAK a command (needs sounddevice + faster-whisper)

While it runs you can TYPE a command and press Enter, for example:
    set water reminder to 1 minute
    remind me to stand up every 30 minutes
    turn off water reminders        /  turn on water reminders
    snooze for 10 minutes           /  resume
    what are my reminder settings
On the finished bot the same sentences will come from your voice instead.
Changes are saved (settings.json) and reused next time; --demo never saves.

macOS will ask Terminal for camera permission the first time. Allow it.
Stop with Ctrl+C.
"""
import argparse
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time

import cv2

import settings
from coach import CoachConfig, WellnessCoach, speak_duration
from camera_ctl import parse_camera, parse_monitor
from commands import execute
from detect import PresenceDetector
from posture import PostureTracker

HERE = os.path.dirname(os.path.abspath(__file__))

DEMO_STAND_S = 10
DEMO_WATER_S = 20

BOT_NAME = "Googu Gaaga"      # what it calls itself (and says when it starts)


# So the bot never talks over you (and never hears itself): reminders wait while
# the microphone is listening, and listening waits while the bot is talking.
listening = threading.Event()
speaking = threading.Lock()
radio_ref = [None]          # the Radio, once created; paused while the bot talks or listens
current_say = [None]        # the running `say`/`afplay` process, so "stop" can cut it off
last_spoke_end = [0.0]      # when the bot last finished talking (monotonic), for the follow-up window


# Short phrases recorded ahead of time, so replies like "Yes, Sam?" start instantly
# (macOS `say` takes a moment to warm up; playing a finished sound file does not).
_recorded = {}


def prerecord(phrases):
    if platform.system() != "Darwin":
        return
    import tempfile
    folder = tempfile.mkdtemp(prefix="gg_ack_")
    for i, phrase in enumerate(phrases):
        path = os.path.join(folder, f"{i}.aiff")
        try:
            subprocess.run(["say", "-o", path, phrase], check=True, capture_output=True)
            _recorded[phrase] = path
        except Exception:
            pass


# Barge-in: GG's own voice is played through the same path as the radio (so its sound is a
# known reference and gets cancelled out of the microphone). That lets you talk over GG:
# it pauses, checks it was really you, and stops to listen. GG_BARGE=0 turns it off.
BARGE = os.environ.get("GG_BARGE", "1") != "0"
barge_speaking = [False]    # a barge-capable reply is being spoken right now
speech_text = [""]
resume_text = [""]         # what was left unsaid when a long reply was stopped ("continue the story")
speech_cancelled = threading.Event()
speech_held = [False]
_barge_ok = [None]


def barge_available() -> bool:
    if _phone_on():
        return True
    if _barge_ok[0] is None:
        try:
            import av, sounddevice  # noqa: F401
            import aec
            _barge_ok[0] = bool(BARGE and platform.system() == "Darwin" and aec.available())
        except Exception:
            _barge_ok[0] = False
    return _barge_ok[0]


def can_barge() -> bool:
    return barge_speaking[0]


def hold_speech(on: bool):
    speech_held[0] = on
    p = current_say[0]
    if p is not None and hasattr(p, "send_signal"):
        import signal as _sig
        p.send_signal(_sig.SIGSTOP if on else _sig.SIGCONT)


phone_ref = [None]          # the PhoneLink when run with --phone


def _phone_on() -> bool:
    return phone_ref[0] is not None and phone_ref[0].connected


def _phone_state_for(text: str) -> str:
    low = text.lower()
    if re.search(r"\bwater\b|\bdrink\b", low):
        return "water"
    if re.search(r"stand up|sitting|take a (?:short )?walk|stretch", low):
        return "standup"
    return "speaking"


def _speak_phone(text: str):
    """Say it on the phone: GG's voice is a WAV played by the phone's browser, which also cancels
    the echo, so you can talk over it (the same stop-and-listen as on the Mac)."""
    import phone as _ph
    link = phone_ref[0]
    speech_cancelled.clear()
    speech_text[0] = text
    barge_speaking[0] = True
    current_say[0] = link.handle
    try:
        link.screen(_phone_state_for(text), text)
        link.play(_ph.render_wav(text, _recorded), text)
    finally:
        barge_speaking[0] = False
        current_say[0] = None
        link.screen("eyes", "")


def stop_speaking() -> bool:
    if barge_speaking[0]:
        speech_cancelled.set()
        speech_held[0] = False
        p = current_say[0]
        if p is not None:
            p.terminate()
        return True
    p = current_say[0]
    if p is not None and p.poll() is None:
        p.terminate()
        return True
    return False


def _sentences(text: str) -> list:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts or [text]


def _speak_barge(text: str):
    """Say text sentence by sentence through the echo-cancelled player."""
    if _phone_on():
        _speak_phone(text)
        return
    import tempfile
    import radio as _radio
    speech_cancelled.clear()
    speech_text[0] = text
    pieces = [text] if text in _recorded else _sentences(text)
    cut_at = None
    for i, piece in enumerate(pieces):
        if speech_cancelled.is_set():
            cut_at = i
            break
        path, temp = _recorded.get(piece), False
        if path is None:
            fd, path = tempfile.mkstemp(suffix=".aiff", prefix="gg_say_")
            os.close(fd)
            temp = True
            subprocess.run(["say", "-o", path, piece], check=False, capture_output=True)
        try:
            if speech_cancelled.is_set():
                cut_at = i
                break
            p = _radio.StreamPlayer(path, gain=1.0, log=lambda m: None)
            current_say[0] = p
            if speech_held[0]:
                hold_speech(True)
            if speech_cancelled.is_set():
                p.terminate()
            p.wait()
            current_say[0] = None
            if speech_cancelled.is_set():
                cut_at = i                  # stopped part-way through this sentence: it is said again on "continue"
                break
        finally:
            if temp:
                try:
                    os.remove(path)
                except OSError:
                    pass
    if len(pieces) >= 3:                    # a long reply (a story): remember what was left, for "continue"
        resume_text[0] = " ".join(pieces[cut_at:]) if cut_at is not None else ""


def _lag() -> str:
    """How long after you stopped speaking GG began to answer (shows where any slowness is)."""
    try:
        import wake as _w
        d = time.monotonic() - _w.heard_at[0]
        return f"  (+{d:.1f}s after you spoke)" if 0 <= d < 30 else ""
    except Exception:
        return ""


def speak_ack_async(text: str):
    """Say a short reply without making the caller wait, so GG can already be listening."""
    barge_speaking[0] = True        # set now, so the microphone is open from the first moment

    def _run():
        with speaking:
            try:
                if radio_ref[0] is not None:
                    radio_ref[0].hold(True)
                print(f"  SAYING: {text}{_lag()}", flush=True)
                _speak_barge(text)
            finally:
                barge_speaking[0] = False
                current_say[0] = None
                last_spoke_end[0] = time.monotonic()
    threading.Thread(target=_run, daemon=True).start()


def speak(text: str, enabled: bool = True):
    waited = 0.0
    while listening.is_set() and waited < 20:
        time.sleep(0.1)
        waited += 0.1
    print(f"  SAYING: {text}{_lag()}", flush=True)
    if not enabled:
        return
    if _phone_on():
        with speaking:
            if radio_ref[0] is not None:
                radio_ref[0].hold(True)
            _speak_phone(text)
            last_spoke_end[0] = time.monotonic()
            if radio_ref[0] is not None and not listening.is_set():
                radio_ref[0].hold(False)
        return
    if platform.system() == "Darwin":
        with speaking:
            if radio_ref[0] is not None:
                radio_ref[0].hold(True)
            if barge_available():
                barge_speaking[0] = True
                try:
                    _speak_barge(text)
                finally:
                    barge_speaking[0] = False
                    current_say[0] = None
            else:
                cmd = ["afplay", _recorded[text]] if text in _recorded else ["say", text]
                proc = subprocess.Popen(cmd)
                current_say[0] = proc
                proc.wait()
                current_say[0] = None
            last_spoke_end[0] = time.monotonic()
            if radio_ref[0] is not None and not listening.is_set():
                radio_ref[0].hold(False)
    else:
        print("  (spoken output is only wired up for macOS 'say' so far)", file=sys.stderr)


def build_config(args) -> CoachConfig:
    """Defaults, then saved settings (not in --demo), then explicit command-line flags."""
    if args.demo:
        cfg = CoachConfig(sit_limit_s=DEMO_STAND_S, nag_every_s=15, away_to_reset_s=8,
                          water_every_s=DEMO_WATER_S, defer_s=15)
    else:
        cfg = CoachConfig()
        settings.load(args.settings, cfg)
    if args.sit_minutes is not None:
        cfg.sit_limit_s = args.sit_minutes * 60
    if args.nag_minutes is not None:
        cfg.nag_every_s = args.nag_minutes * 60
    if args.away_minutes is not None:
        cfg.away_to_reset_s = args.away_minutes * 60
    if args.water_minutes is not None:
        cfg.water_every_s = args.water_minutes * 60
    return cfg


def _probe(code: str) -> str:
    """Try to start a MediaPipe model in a separate process. MediaPipe can abort the
    whole program (not raise an error) on some Macs, so test first. Returns '' if it
    works, otherwise a short reason."""
    try:
        res = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True,
                             text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "it took too long to start"
    if res.returncode == 0:
        return ""
    lines = [ln.strip() for ln in (res.stderr or "").strip().splitlines() if ln.strip()]
    key = [ln for ln in lines if "Check failed" in ln or "Error" in ln or "error" in ln]
    why = (key or lines[-1:])[-1]
    return f"MediaPipe stopped with exit code {res.returncode}: {why[:200]}"



def _expecting() -> bool:
    """True while GG waits for a spoken answer (the 'say yes to send' prompt)."""
    m = _MESSAGES[0]
    return bool(m is not None and m.waiting())


_MESSAGES = [None]

def _read_commands(q: "queue.Queue[str]", voice: bool = False):
    """Typed lines are commands. With --voice, an empty Enter means 'listen now'."""
    for line in sys.stdin:
        line = line.strip()
        if line:
            q.put(line)
        elif stop_speaking():
            print("  (stopped talking)", flush=True)
        elif voice:
            try:
                import voice_in
                with speaking:          # wait until the bot has finished talking
                    listening.set()     # and hold any new reminders until we're done
                if radio_ref[0] is not None:
                    radio_ref[0].hold(True)     # pause the music so it can hear you
                    time.sleep(0.4)
                try:
                    heard = voice_in.listen_once()
                finally:
                    listening.clear()
                    if radio_ref[0] is not None:
                        radio_ref[0].hold(False)
            except Exception as e:                      # missing package, mic permission, ...
                print(f"  (voice input failed: {e})", flush=True)
                continue
            if heard:
                print(f'  Heard: "{heard}"', flush=True)
                q.put(heard)


_hb = [time.time()]          # the main loop updates this every round; the watchdog reports when it stalls


def _watchdog(main_ident):
    """If the main thread is stuck for a few seconds, say where (one line per stall). It helps find slow spots."""
    import sys
    import traceback
    reported = None
    while True:
        time.sleep(1.0)
        stuck = time.time() - _hb[0]
        if stuck > 3.0 and reported != _hb[0]:
            reported = _hb[0]
            fr = sys._current_frames().get(main_ident)
            if fr is not None:
                st = traceback.extract_stack(fr)[-3:]
                where = " <- ".join(f"{os.path.basename(s.filename)}:{s.lineno} {s.name}" for s in reversed(st))
                print(f"  (busy: the main loop has been stuck for {stuck:.0f}s, at {where})", flush=True)


def main(argv=None):
    threading.Thread(target=_watchdog, args=(threading.get_ident(),), daemon=True).start()
    p = argparse.ArgumentParser(description="Googu Gaaga (GG): desk wellness coach and voice assistant.")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--sit-minutes", type=float, default=None, help="stand-up reminder after this long (default 20)")
    p.add_argument("--nag-minutes", type=float, default=None, help="repeat the stand-up reminder this often (default 10)")
    p.add_argument("--away-minutes", type=float, default=None, help="away this long counts as a real break (default 2)")
    p.add_argument("--water-minutes", type=float, default=None, help="water reminder every this long (default 30)")
    p.add_argument("--grace-seconds", type=float, default=None,
                   help="keep counting you as present this long after the last face (default 30; 5 in --demo)")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between camera checks")
    p.add_argument("--settings", default=os.path.join(HERE, "settings.json"), help="where changes are remembered")
    p.add_argument("--demo", action="store_true", help="test timings: stand-up 10 s, water 20 s (nothing saved)")
    p.add_argument("--show", action="store_true", help="show a preview window")
    p.add_argument("--voice", action="store_true",
                   help="press Enter (empty line) to speak a command into the microphone")
    p.add_argument("--photos", default=None, metavar="FOLDER",
                   help="with --show: slideshow of this folder's pictures while nobody is at the desk")
    p.add_argument("--ack", choices=["beep", "voice"], default="voice",
                   help='how it answers "Hey GG": a spoken reply like "Yes, Sam?" (default) or a quick beep')
    p.add_argument("--name", default=None, help="what the bot calls you (or set profile, name in integrations.json; default: no name)")
    p.add_argument("--city", default=None, help='city for the weather, e.g. "Seattle" or "Denver, CO" (or set profile, city in integrations.json)')
    p.add_argument("--camera-on", action="store_true",
                   help="start with the camera already on (default: off until you say \"camera on\")")
    p.add_argument("--ai", choices=["auto", "claude", "ollama"], default="auto",
                   help="who answers general questions: Claude (needs a key), Ollama (free, on this Mac), "
                        "or auto = Claude if a key is set, otherwise Ollama")
    p.add_argument("--ollama-model", default="llama3.2", help="Ollama model name (default llama3.2)")
    p.add_argument("--phone", action="store_true",
                   help="use a phone as GG's screen, mic and speaker (open the address it prints, on the phone)")
    p.add_argument("--phone-port", type=int, default=8443, help="port for --phone (default 8443)")
    p.add_argument("--wake", action="store_true",
                   help='hands-free: say "Hey GG" (or GG, Googu, Gaaga, Googu Gaaga) then your command')
    p.add_argument("--pose", action="store_true",
                   help="use body pose (MediaPipe) instead of the face detector; steadier, see README")
    p.add_argument("--drink", action="store_true",
                   help="with --pose: also look for a cup in your hand at your mouth and log it as a drink")
    p.add_argument("--debug", action="store_true",
                   help="print what the detector sees about once a second (for tuning)")
    p.add_argument("--no-posture", action="store_true",
                   help="don't try to tell standing from sitting (face in view = at desk)")
    p.add_argument("--no-speak", action="store_true", help="print reminders without speaking")
    args = p.parse_args(argv)
    import integrations as _ints
    _profile = (_ints.load() or {}).get("profile") or {}
    if args.name is None:
        args.name = str(_profile.get("name") or "").strip()
    if args.city is None:
        args.city = str(_profile.get("city") or "").strip()

    cap = None            # the camera is opened only when you say "camera on" (or start with --camera-on)

    def open_camera():
        print("  (opening the camera...)", flush=True)
        hint = threading.Timer(4.0, lambda: print(
            "  (still waiting for the camera. If macOS asked to let Terminal use the camera, click OK; "
            "otherwise check System Settings > Privacy & Security > Camera.)", flush=True))
        hint.daemon = True
        hint.start()
        try:
            c = cv2.VideoCapture(args.camera)
            if not c.isOpened():
                print("  (the camera did not open)", flush=True)
                return None
            for _ in range(5):          # let auto-exposure settle
                c.read()
        finally:
            hint.cancel()
        print("  (camera is open)", flush=True)
        return c

    grace = args.grace_seconds if args.grace_seconds is not None else (5 if args.demo else 30)
    if args.pose:
        try:
            problem = _probe("import pose; pose.PoseDetector()")
            if problem:
                raise RuntimeError(problem)
            from pose import PoseDetector
            detector = PoseDetector(grace_s=args.grace_seconds if args.grace_seconds is not None else 8)
            print("Using body pose detection.", flush=True)
        except Exception as e:
            print(f"Could not start pose detection ({e}). Falling back to the face detector.\n"
                  "To use it: pip uninstall -y opencv-python ; pip install -r requirements-pose.txt", flush=True)
            detector = PresenceDetector(grace_s=grace)
    else:
        detector = PresenceDetector(grace_s=grace)
    coach = WellnessCoach(build_config(args), now=time.time())
    cfg = coach.cfg
    talk = not args.no_speak
    if args.phone:
        args.wake = True

    print(f"While monitoring: water reminder every {speak_duration(cfg.water_every_s)}, "
          f"stand-up reminder after {speak_duration(cfg.sit_limit_s)} of sitting. Nothing runs until you say "
          '"Monitor me". Ctrl+C to stop.')
    print('Camera is OFF. Say "Hey GG, monitor me" to start tracking sitting and drinks, "stop monitoring" to stop.', flush=True)
    print('Type a command any time, e.g. "set water reminder to 1 minute" or "what are my settings".', flush=True)
    if args.voice:
        print("Voice: press Enter on an empty line, then speak a command.", flush=True)

    drink = cups = None
    if args.drink:
        try:
            if not args.pose or not hasattr(detector, "last_points"):
                raise RuntimeError("it needs --pose to be running")
            problem = _probe("import drink; drink.CupDetector()")
            if problem:
                raise RuntimeError(problem)
            from drink import CupDetector, DrinkDetector
            cups, drink = CupDetector(), DrinkDetector()
            print("Drink spotting on (experimental: it needs to see the cup). The sure way: say \"I drank water\".", flush=True)
        except Exception as e:
            print(f"Could not start drink spotting ({e}). Carrying on without it.", flush=True)
            drink = cups = None
    if drink and args.interval == 1.0:
        args.interval = 0.25          # drinking is quick; look more often

    tracker = None if args.no_posture else PostureTracker(
        calib_s=3.0 if args.demo else 5.0)
    if tracker:
        print("Posture: sit normally for a few seconds so it can learn what sitting looks like. "
              'Say or type "recalibrate" if you move the camera.', flush=True)

    commands: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=_read_commands, args=(commands, args.voice or args.wake), daemon=True).start()
    if args.wake:
        import wake

        def _set_listening(on):
            listening.set() if on else listening.clear()
            if phone_ref[0] is not None and phone_ref[0].connected and not barge_speaking[0]:
                phone_ref[0].screen("listening" if on else "eyes", "")
            if radio_ref[0] is not None:
                radio_ref[0].hold(on)

        def _chime():
            subprocess.run(["afplay", "-v", "2", "/System/Library/Sounds/Glass.aiff"], check=False)

        if talk:
            import wake as _w
            threading.Thread(target=prerecord, args=(_w.all_acks(args.name),), daemon=True).start()

        def _wake_thread():
            try:
                phone_blocks = None
                if args.phone:
                    import voice_in as _vi
                    _vi.preload()
                    phone_blocks = phone_ref[0].blocks()
                wake.wake_loop(commands.put, lambda t: speak(t, talk), speaking.locked, _set_listening,
                               log=lambda m: print(m, flush=True), last_spoke=lambda: last_spoke_end[0],
                               chime=_chime if platform.system() == "Darwin" and args.ack == "beep" else None,
                               blocks=phone_blocks,
                               expecting=_expecting,
                               name=args.name, music_playing=lambda: radio_ref[0] is not None and radio_ref[0].playing(),
                               duck=lambda on: radio_ref[0] is not None and radio_ref[0].hold(on),
                               can_barge=can_barge, speech_hold=hold_speech, speech_cancel=stop_speaking,
                               speech_text=lambda: speech_text[0],
                               say_async=speak_ack_async if (talk and (args.phone or barge_available())) else None,
                               debug_barge=args.debug)
            except Exception as e:
                print(f"  (wake word stopped: {e})", flush=True)

        if args.phone:
            from phone import PhoneLink
            link = PhoneLink(args.phone_port, log=lambda m: print(m, flush=True))
            if link.start():
                phone_ref[0] = link
                print(f"Phone: on the phone's browser open  {link.url()}  and tap Wake GG "
                      "(accept the certificate warning once).", flush=True)
            else:
                print("Phone mode is off (see above). Using this computer's mic and speaker.", flush=True)
                args.phone = False
        threading.Thread(target=_wake_thread, daemon=True).start()
        print('Wake word on: say "Hey GG" (or GG, Googu, Gaaga, Googu Gaaga), then your command.', flush=True)
        print('You can interrupt me: speak over me, or say "stop".' if barge_available() else
              '(Interrupting needs echo cancellation: pip install pyaec. You can still type or say "stop".)', flush=True)

    import datetime as _dt
    from extras import Extras
    from greeting import Greeter
    extras = Extras()
    from extras import Timers
    timers = Timers()
    import integrations
    from lights import Lights
    from calendar_ctl import Calendar
    from messages import Messages
    _cfg = integrations.load(log=lambda m: print(m, flush=True))
    print(integrations.summary(_cfg), flush=True)
    lights, calendar_, messages = Lights(_cfg), Calendar(_cfg), Messages(_cfg)
    _MESSAGES[0] = messages
    import qa
    import extras as _extras
    qa.PROFILE.update(name=args.name, city=args.city)
    if args.city:
        _extras.set_city(args.city)
    ai = qa.make_assistant(args.ai, args.ollama_model)
    if isinstance(ai, qa.LocalAssistant):
        if qa.ollama_up():
            qa.warm_up(ai.model)             # load the model now, so the first story is not slow
        print("Ask me anything: ON with the free local model" + (f" ({ai.model})." if qa.ollama_up() else
              f". Ollama isn't running yet: open the Ollama app and run 'ollama pull {ai.model}' once."), flush=True)
    else:
        print("Ask me anything: ON with Claude." if ai.ready else
              "Ask me anything: needs an API key, see README > Ask me anything.", flush=True)

    newest = qa.Freshness()

    def answer_question(question, token):
        print("  (thinking...)", flush=True)
        answer = ai.ask(question)
        if not newest.is_current(token):       # you said something newer while this was thinking
            print("  (dropped the old answer: you asked something newer)", flush=True)
            return
        speak(answer, talk)
    greeter = Greeter(None if args.demo else os.path.join(HERE, "greeted.json"), name=args.name)
    from vision import Vision

    def _person_detector():
        from drink import CupDetector
        return CupDetector(score=0.4, classes=["person"], max_results=10)

    latest_frame = [None]
    people_until = [0.0]
    vision = Vision(lambda: latest_frame[0], _person_detector)
    slideshow = None
    if args.photos:
        import slideshow as _ss
        folder = os.path.expanduser(args.photos)
        if not _ss.list_photos(folder):
            print(f"Photos: no JPG/PNG pictures found in {folder}. Slideshow is off.", flush=True)
        else:
            slideshow = _ss.Slideshow(folder)
            if not args.show:
                print("Photos: add --show to see the slideshow.", flush=True)
            if _ss.count_heic(folder):
                print(f"Photos: {_ss.count_heic(folder)} HEIC picture(s) skipped. Export them as JPG to show them.", flush=True)
    from radio import Radio
    radio = Radio()
    radio_ref[0] = radio
    print(f'Also: "tell me a joke", "what\'s the weather" ({args.city or "set a city with --city"}). Good morning greeting is on.', flush=True)
    print('Music: say "play Carnatic music", "play jazz", "next station", "stop the music".', flush=True)
    cam = {"on": False}
    cam_since = [0.0]

    def camera_on() -> str:
        nonlocal cap, last_state
        if cam["on"]:
            return "The camera is already on."
        cap = open_camera()
        if cap is None:
            return ("I couldn't open the camera. On a Mac, allow Terminal under System Settings, "
                    "Privacy and Security, Camera.")
        cam["on"] = True
        cam_since[0] = time.time()
        coach.last_water = time.time()      # the first water reminder comes one full interval from now
        if tracker:
            tracker.reset()
        last_state = None
        return "Camera on. I'm watching now."

    def camera_off() -> str:
        nonlocal cap, last_state
        if not cam["on"]:
            return "The camera is already off."
        cam["on"] = False
        if cap is not None:
            cap.release()
            cap = None
        latest_frame[0] = None
        if args.show:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        if tracker:
            tracker.reset()
        last_state = None
        return "Camera off. No reminders until you say monitor me."

    if talk and (args.phone or barge_available()):     # said only now, when everything has loaded; don't make
        speak_ack_async(f"{BOT_NAME} is on.")            # the first command wait for the voice to warm up
    else:
        speak(f"{BOT_NAME} is on.", talk)
    last_state, last_status, last_dbg = None, 0.0, 0.0
    if args.camera_on:
        print(camera_on(), flush=True)
    try:
        while True:
            _hb[0] = time.time()
            # commands are handled here, in the one loop that owns the coach (no races)
            while True:
                try:
                    text = commands.get_nowait()
                except queue.Empty:
                    break
                token = newest.bump()                  # every new command makes older, slower answers stale
                if tracker and re.search(r"\brecalibrat\w*|\bcalibrat\w*", text.lower()):
                    tracker.reset()
                    last_state = None
                    speak("Okay. Sit normally for a few seconds.", talk)
                    continue
                if re.fullmatch(r"\s*(?:stop|stop talking|be quiet|keep quiet|quiet|hush|stop it|enough|that's enough|shut up|cancel)\s*[.!]?\s*", text, re.I) \
                        and stop_speaking():
                    print("  (stopped talking)", flush=True)
                    continue
                if resume_text[0] and re.fullmatch(
                        r"\s*(?:ok(?:ay)?,? )?(?:please )?(?:continue|resume|keep going|carry on|go on|finish)"
                        r"(?: with| telling| reading)?(?: the| that| my| it)?(?: story)?(?: please)?\s*[.!]?\s*", text, re.I):
                    left, resume_text[0] = resume_text[0], ""
                    speak(left, talk)               # carries on from where it was stopped
                    continue
                want_mon = parse_monitor(text)
                if want_mon is not None:
                    print(f"  (monitor command: {'on' if want_mon else 'off'}){_lag()}", flush=True)
                    if want_mon and not cam["on"] and platform.system() == "Darwin":
                        # the camera takes a few seconds to open: a quick beep says "heard you" right away
                        # (a beep is a separate sound, so it can't make the voice cut out)
                        subprocess.Popen(["afplay", "-v", "2", "/System/Library/Sounds/Glass.aiff"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if want_mon:
                        said = camera_on()          # open the camera first, then speak: talking while it
                        if said.startswith("Camera on."):     # opens makes the voice cut out
                            said = ("Monitoring on. I'll remind you to stand up if you sit too long, "
                                    "and to drink water.")
                    else:
                        said = camera_off().replace("Camera off.", "Monitoring off.", 1)
                    speak(said, talk)
                    continue
                want_cam = parse_camera(text)
                if want_cam is not None:
                    speak(camera_on() if want_cam else camera_off(), talk)
                    continue
                early_reply = messages.handle(text) or calendar_.handle(text)   # before music: "what's on my calendar"
                if early_reply:
                    speak(early_reply, talk)
                    continue
                music_reply = radio.handle(text)
                if music_reply is not None:
                    speak(music_reply, talk)
                    continue
                seen_reply = vision.handle(text)
                if seen_reply is not None:
                    people_until[0] = time.time() + 6
                    speak(seen_reply, talk)
                    continue
                timer_reply = timers.handle(text, time.time())
                if timer_reply is not None:
                    speak(timer_reply, talk)
                    continue
                extra_reply = (messages.handle(text) or lights.handle(text) or calendar_.handle(text)
                               or _extras.calculate(text) or extras.handle(text))
                if extra_reply is not None:
                    speak(extra_reply, talk)
                    continue
                before = settings.snapshot(cfg)
                reply = execute(coach, text, time.time())
                if reply is None:
                    if qa.worth_asking(text):          # not one of my commands: ask Claude
                        threading.Thread(target=answer_question, args=(text, token), daemon=True).start()
                    else:
                        print('  (nothing to stop.)' if re.fullmatch(r"\s*(?:stop|stop it|quiet|be quiet|enough)\s*[.!]?\s*", text, re.I)
                              else '  (not a command I know, and too short to be a question.)', flush=True)
                    continue
                speak(reply, talk)
                if not args.demo and settings.snapshot(cfg) != before:
                    try:
                        settings.save(args.settings, cfg)
                    except OSError as e:
                        print(f"  (couldn't save settings: {e})", flush=True)

            for done in timers.tick(time.time()):
                speak(done, talk)
            radio_msg = radio.tick()
            if radio_msg:
                speak(radio_msg, talk)

            if not cam["on"]:
                time.sleep(0.2)         # not monitoring: no water or stand-up reminders at all
                continue

            ok, frame = cap.read()
            now = time.time()
            if not ok:
                print("Camera frame failed; retrying...")
                time.sleep(2)
                continue

            latest_frame[0] = frame.copy()          # clean copy (no drawings) for "how many people?"
            present = detector.update(frame, now)
            posture = tracker.update(now, detector.last_box, getattr(detector, 'legs_visible', False)) if tracker else "sitting"
            at_desk = present and posture != "standing"      # standing counts as a break
            label = ("Away / standing out of view (counts as a break)." if not present else
                     "Standing up (not counted as sitting)." if posture == "standing" else
                     "Calibrating..." if posture == "calibrating" else "At desk (sitting).")
            if args.debug and now - last_dbg >= 1.0:
                last_dbg = now
                b = detector.last_box
                box = "none" if b is None else f"cy={b[1] + b[3] / 2:.2f} w={b[3]:.2f}"
                base = ("-" if not tracker or tracker.base_cy is None
                        else f"cy={tracker.base_cy:.2f} w={tracker.base_h:.2f}")
                pts = getattr(detector, "last_points", None) or {}
                print(f"  [debug] seen={present} shoulders:{box} baseline:{base} "
                      f"legs={getattr(detector, 'legs_visible', False)} posture={posture} "
                      f"mouth={'y' if pts.get('mouth') else 'n'} wrists={len(pts.get('wrists', []))} "
                      f"cups={len(cups.last_boxes) if cups is not None else '-'} "
                      f"drink={getattr(drink, 'debug', '-') if drink else '-'}", flush=True)

            if label != last_state:
                print(label, flush=True)
                last_state = label
            if at_desk and now - last_status >= 60:
                print(f"  sitting for {coach.sitting_seconds(now) / 60:.1f} min", flush=True)
                last_status = now

            if drink and getattr(detector, "last_points", None):
                pts = detector.last_points
                boxes = cups.detect(frame)
                if now - cam_since[0] > 6 and drink.update(now, pts["mouth"], pts["wrists"], boxes):   # not while the camera settles
                    coach.log_drink(now)
                    speak("Looks like you had some water. Good.", talk)

            hello = greeter.update(now, _dt.datetime.now(), at_desk)
            if hello:
                speak(hello, talk)

            for sentence in coach.update(now, at_desk):
                speak(sentence, talk)

            if args.show:
                if detector.last_box is not None:
                    fh, fw = frame.shape[:2]
                    bx, by, bw, bh = detector.last_box
                    cv2.rectangle(frame, (int(bx * fw), int(by * fh)),
                                  (int((bx + bw) * fw), int((by + bh) * fh)), (255, 200, 0), 2)   # face (or shoulder) box
                if cups is not None:
                    fh, fw = frame.shape[:2]
                    for bx, by, bw, bh in cups.last_boxes:
                        cv2.rectangle(frame, (int(bx * fw), int(by * fh)),
                                      (int((bx + bw) * fw), int((by + bh) * fh)), (0, 200, 255), 2)
                if now < people_until[0]:
                    fh, fw = frame.shape[:2]
                    for bx, by, bw, bh in vision.last_boxes:
                        cv2.rectangle(frame, (int(bx * fw), int(by * fh)),
                                      (int((bx + bw) * fw), int((by + bh) * fh)), (0, 255, 0), 2)   # people counted
                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if at_desk else (0, 0, 255), 2)
                out, away_now = frame, slideshow is not None and not at_desk
                if away_now:
                    fh, fw = frame.shape[:2]
                    pic = slideshow.frame(now, (fw, fh))
                    if pic is not None:
                        out = pic
                else:
                    if slideshow is not None:
                        slideshow.reset()
                cv2.imshow(f"{BOT_NAME} (q to quit)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception:
        import traceback
        print("\n  *** Googu Gaaga hit an error and stopped. Please send this to the developer: ***", flush=True)
        traceback.print_exc()
    finally:
        radio.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        # The pose/mic libraries can crash while Python tears them down ("segmentation
        # fault" after "Stopped."). Everything is saved by now, so leave immediately.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
