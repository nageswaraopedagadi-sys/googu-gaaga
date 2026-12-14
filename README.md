# Googu Gaaga (GG): a little voice helper for your desk
https://github.com/user-attachments/assets/e2fb4d46-222d-40d8-a9d3-6ed1764ac1ea

https://github.com/user-attachments/assets/272cfc57-b5eb-4d77-8043-d66b16016cc5

A hobby project, made while learning. It runs on a Mac, listens for **"Hey GG"**, and helps with
the weather, radio, jokes and stories, text messages, timers, questions, and gentle reminders to
stand up and drink water. Open source, and kind ideas are very welcome.

> **Status: prototype, macOS only.** Built for learning. Spoken replies use the Mac's built-in voice;
> Windows/Linux voices, a custom wake word on a device, and a phone/Pi build are still to do.
> Not a replacement for a commercial smart speaker: no music services, no far-field microphone array.
> What it does well: runs locally (speech recognition and the free Ollama model stay on your machine),
> reminds you to stand up only when the camera sees you've been sitting, posture and drink detection,
> a wake word ("Hey GG"), and you can interrupt it mid-sentence.
> The camera stays off until you say **"Hey GG, monitor me"** (sit/stand and drink tracking; "stop monitoring" turns it off).
> Stand-up and water reminders both run only while monitoring is on (after "Monitor me").
> Copy `integrations.example.json` to `integrations.json` and add your own contacts/calendar/lights.
> Set your name and city for the weather in `integrations.json` under `profile` (`name`, `city`), or start with
> `--name Sam --city "Seattle"`. With no city set, "what's the weather" asks you to set one.

<!-- Demo: add a short GIF here, e.g.  ![GG demo](docs/demo.gif) -->

**Why you might like it:** it runs on your own Mac (speech and the free Ollama model stay local), you can
talk over it and it stops, and it reminds you to stand up and drink water only when you ask it to watch.
Want to help? See [CONTRIBUTING.md](CONTRIBUTING.md).

Watches your webcam for whether you are at your desk, and **speaks** reminders:
stand up after a long sit, and drink water. Think "Apple Watch stand reminder,
but it talks."

Everything runs on your computer. Camera frames are checked and discarded; none
are saved or sent anywhere.

## Run it (Mac)

Quick way: `cd googu-gaaga && ./setup.sh` does everything below for you. Or by hand:

```bash
cd googu-gaaga
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r requirements-voice.txt -r requirements-pose.txt
ollama pull llama3.2                              # optional: the free local model for questions
cp integrations.example.json integrations.json    # then edit: your name, city, contacts
python run.py --wake --pose --drink               # say "Hey GG", then "Monitor me"
```

Reminders (stand up after 20 minutes of sitting, water every 30 minutes) run only while
monitoring is on. Say "Monitor me" to start and "Stop monitoring" to stop. For a quick test,
`--sit-minutes 0.5 --water-minutes 0.25` makes them 30 and 15 seconds.

Useful options: `--show` (preview window, press q), `--sit-minutes 30`,
`--water-minutes 45`, `--away-minutes 2`, `--no-speak` (print only),
`--camera 1` (a different camera).

macOS asks Terminal for **camera** permission the first time. Allow it. If it
says it can't open the camera, check System Settings > Privacy & Security >
Camera, and close other apps that use the camera.

## Changing the timings by command

While it runs, type a sentence and press Enter (on the finished bot you will
say it instead):

| Say / type | What happens |
|---|---|
| `set water reminder to 1 minute` | water every 1 minute, countdown restarts now |
| `remind me to stand up every 30 minutes` | stand-up after 30 min of sitting |
| `repeat the stand up reminder every 5 minutes` | how often it nags while you stay |
| `turn off water reminders` / `turn on water reminders` | switch one on or off |
| `snooze for 10 minutes` / `resume` | quiet for a while / back on |
| `what are my reminder settings` | it reads them out |

Numbers can be digits or words ("two minutes", "half an hour", "1 hour 30
minutes"). Allowed range: 5 seconds to 8 hours. If it is unclear which reminder
you mean, it asks. Changes are saved in `settings.json` and used next time
(`--demo` never saves). Command-line flags such as `--water-minutes` override
saved values.

Changing the stand-up time does not reset how long you have actually been
sitting: if you already sat longer than the new limit, you are reminded right away.

## Standing vs sitting

For the first few seconds it learns what *your* sitting looks like (how high
and how big your face is in the picture). After that, if your face rises a lot
or gets much smaller (you stood or stepped back) for about 2 seconds, it prints
"Standing up" and stops counting you as sitting. Standing long enough counts as
a break and resets the sitting timer. If you stand close to a low camera and
your face leaves the picture, that is treated as away as before.

It is a rule of thumb, not body tracking: keep the camera still, and say or type
`recalibrate` if you move it or change chairs. `--no-posture` turns it off.
With `--show` the preview draws a box around the face it found.

## "OK, I will" is not "done"

If you answer a reminder with "ok I will", "later", "not now" or "in a bit", it
does NOT count as done. It asks again after the follow-up time (8 minutes; 15
seconds in `--demo`). You can also say "remind me again in 10 minutes" or "set
the follow up time to 10 minutes". Say "I drank water" to really log a drink.

## Spotting a drink with the camera (optional, experimental)

`--pose --drink` watches for a drink in two ways, and either one counts:

1. a cup or bottle in your hand at your mouth, seen in a few separate camera frames; or
2. as a backup (cup detectors often miss a cup held close to the face), your hand held up at
   your mouth for about 2 seconds.

A drink restarts the water timer. It is ignored for the first 6 seconds after "Monitor me"
(while the camera settles). It will miss some drinks and may fire for other things that hold your
hand at your mouth, such as eating or resting your chin. The sure way is to say
**"I drank water"** (also "I'm drinking water", "had some water", "water done").
First run downloads a second small model (cup detector).

```
python run.py --demo --voice --show --pose --drink
```

## Steadier detection with body pose (optional)

The face detector flickers and cannot see you when you stand close. `--pose`
uses Google's MediaPipe body-pose model instead (runs locally): your shoulders
stay visible when you look down, and hips and knees in view mean "standing".

```
pip uninstall -y opencv-python
pip install -r requirements-pose.txt
python run.py --demo --voice --show --pose
```

MediaPipe 1.0.x aborts on some Macs, so `requirements-pose.txt` pins 0.10.33, which works on an M2 MacBook. The first run downloads a 6 MB model file into this folder. If pose can't start
it says why and falls back to the face detector.

## How it decides

- **At the desk** = a face seen within the last 30 seconds (smooths over looking
  down at the keyboard or turning your head).
- **Stand-up reminder** after 20 minutes of continuous sitting, repeated every
  10 minutes while you stay.
- **A real break** = away for 2 minutes or more. That resets the sitting timer.
  A quick glance away does not.
- **Water** every 30 minutes, only when you are at the desk to hear it. The
  camera can't see you drink, so this one is just a timer.
- It never speaks when nobody is there.

## Honest limits

- Posture is a face-position rule of thumb (see above), not real body tracking.
  It can be fooled by leaning far back or moving the camera.
- The face detector is basic (OpenCV's built-in). It wants decent light and your
  face visible some of the time. Looking away from the camera for long stretches
  can read as "away".
- Tested on simulated timelines and on one Mac with a built-in webcam in one room, so expect to
  adjust `--grace-seconds` and your camera angle.
- `--phone` (using a phone as the microphone and speaker) is experimental and lightly tested.
- **Mac only.** The voice, texting, echo cancelling and sounds use macOS features.
- It can mishear, especially short words and when there is background noise or music.
- GG hears its own voice a little through the speakers. Interrupting by speaking works best with a
  clear, firm "stop" or "Hey GG", and most reliably with headphones.


## What to say

Start each with **"Hey GG"** (after a command, GG keeps listening for about a minute, so you can carry on
without saying it again).

| Ask | Say |
|---|---|
| Fun | "Tell me a joke", "Tell me a story", then "Stop" and later "Continue the story" |
| Weather | "How's the weather?", "Weather in Paris" |
| Music | "Play jazz", "Play Telugu music", "Next station", "Stop" |
| Reminders | "Monitor me", "Stop monitoring", "I drank water" |
| Messages | "Text my wife I'm running late", then "Yes" to send |
| Timers | "Set a timer for 10 minutes" |
| Sums | "What is 25 plus 32?", "What is 15 percent of 200?" |
| Questions | "Who is the president of India?" |
| Changed your mind | "Stop", "Keep quiet", or just talk over GG |

## Troubleshooting

- **GG wakes when nobody called it** (a TV or chat says something like "Googu Gaaga"): start it with `GG_STRICT_WAKE=1 python run.py --wake --pose --drink`. The name then only works after a greeting, like "Hey GG".

- **`python: command not found`**: turn on the environment first (`source venv/bin/activate`), or use `python3`.
- **Nothing is heard / the camera will not open**: System Settings > Privacy & Security > Microphone and
  Camera, and allow Terminal. For texting, allow Terminal under Automation > Messages.
- **A certificate error when it fetches the weather or a model** (`CERTIFICATE_VERIFY_FAILED`): in
  `/Applications/Python 3.x/` run `Install Certificates.command`, then start GG again.
- **An OpenCV warning about "Class AVFFrameReceiver is implemented in both..."**: harmless, ignore it.
- **GG's voice cuts out, or it stops itself**: its own voice is leaking into the microphone. Lower the
  volume or use headphones. You can tune it for a run, for example
  `GG_BARGE_MARGIN=0.05 python run.py ...` (higher = harder to interrupt), or `GG_BARGE=0` to switch off
  interrupting. `GG_BARGE_DEBUG=1` prints the microphone levels.
- **Questions get no answer**: open the Ollama app and run `ollama pull llama3.2` once.
- **The first start is slow**: the speech and vision models download the first time.
- **See what GG heard**: start with `--debug`.
- **Windows or Linux**: not supported yet (the voice, texting and sounds are macOS-specific).

## Privacy

- Listening (Whisper) and answering (the Ollama model) run on your own computer.
- Camera pictures are looked at and thrown away. They are never saved or sent anywhere.
- The internet is used only for: the weather (your city name goes to Open-Meteo), radio streams,
  fact look-ups (the question text goes to Wikipedia / Wikidata), and downloading models the first time.
  If you add a Claude key, general questions go to Anthropic instead of the local model.
- Texts are sent through the Messages app on your Mac, only after you say "yes".
- Your name, city and contacts live in `integrations.json` on your computer. It is ignored by git. Never commit it.

## Credits and thanks

Built on the work of others, each under its own licence: faster-whisper and OpenAI Whisper (speech
recognition), MediaPipe (body pose and object detection), OpenCV, Ollama and Meta's Llama 3.2 (the local
model), Open-Meteo (weather), Radio Browser (stations), Wikipedia and Wikidata (facts), and pyaec / Speex
(echo cancelling). Thank you.

## Files

- `run.py`      the main program: webcam loop, spoken output (macOS `say`), command handling
- `wake.py`, `voice_in.py`, `aec.py`   "Hey GG", speech recognition, and echo cancelling (so you can talk over GG)
- `coach.py`, `commands.py`, `settings.py`   reminder rules, turning a sentence into a settings change, saved settings
- `pose.py`, `drink.py`, `posture.py`, `detect.py`   body pose, drink spotting, sitting vs standing, presence
- `qa.py`       questions and stories (local Ollama model, optional Claude key)
- `extras.py`, `radio.py`, `messages.py`, `lights.py`, `calendar_ctl.py`   weather, timers, sums, radio, texts, lights, calendar
- `setup.sh`    one-command setup on a Mac; `CONTRIBUTING.md` how to help
- `test_wellness.py`   the tests: `python -m unittest test_wellness -v` (one known failure on some OpenCV builds)

## Ideas for later

The reminder rules in `coach.py` do not depend on any hardware: they only need to know whether
someone is there, once a second, and they return what to say. That makes it easy to move the idea
onto other devices, for example a small speaker with a microphone and camera. Windows and Linux
voices (for example Piper) and a custom wake word are also on the wish list.

## More things it does (added after the reminders)

Say "Hey GG" (or GG, Googu, Gaaga, Googu Gaaga) first when running with `--wake`.

| Say | What happens | Needs |
|---|---|---|
| "play Carnatic music" / "play jazz" / "next station" / "stop the music" / "turn it up" | Internet radio, see `radio.py` | `brew install mpv`, internet |
| "tell me a joke" / "another one" | Offline joke, no repeats until all are told | nothing |
| "what's the weather" / "...tomorrow" / "will it rain today" | Spoken forecast for your city (set `profile.city` or `--city`), or any place you name: "weather in Paris", "will it rain in Austin, Texas tomorrow" (Open-Meteo, free) | internet |
| (nothing, just sit down) | "Good morning!" the first time you sit down between 4 am and noon, once per day (remembered in `greeted.json`) | camera |
| "how many people are in the room" | Counts people the camera can see | `--pose` packages, camera |
| "how many blue shirts" / "how many people are wearing red" | Counts shirt colours (a guess from the pixels) | same |
| (nothing) with `--show --photos ~/Pictures/family` | Photo slideshow while nobody is at the desk | JPG/PNG photos in that folder |

Limits: people counting sees only what the camera sees; shirt colour is a guess and
suffers in dim or coloured light. HEIC photos must be exported as JPG.
Not built yet: stories and "answer any question" (they need an AI service), and
Bluetooth speakers (see PARKED.md).

## Camera is off until you ask

The coach starts with the camera OFF (light CPU, microphone has the computer to itself).

- "Hey GG, camera on" / "on the camera" / "turn on the camera" starts watching.
- "Hey GG, camera off" / "turn off the camera" stops it.
- `--camera-on` starts with it already on.
- Water reminder: every 30 min (default), but only while monitoring is on ("Monitor me").
- Stand-up reminder (default 20 min of sitting): only while the camera is on and watching you.
  The sitting timer starts when you turn the camera on.
- Camera-based extras (people count, shirt colours, drink spotting, "Good morning" greeting,
  photo slideshow) only work while the camera is on. Shirt and people counting are a rough guess
  from the pixels.
- "Stop GG", "GG stop" or just "stop" (while music plays) stops the music.


## Ask me anything (Siri-style questions and stories)

Anything GG doesn't recognise as one of its own commands is sent, as text, to Claude and the
answer is read aloud. It keeps the thread for about 5 minutes, so you can follow up
("and K2?"). It uses web search for current facts.

Set up once:
1. Create an API key at https://console.anthropic.com (Settings > API keys). It is paid per
   use (a spoken question costs a fraction of a cent). Add a little credit under Billing.
2. In Terminal, before running GG:
       export ANTHROPIC_API_KEY="sk-ant-...your key..."
   (or save the key alone in a file called anthropic_key.txt next to run.py; keep that file private).
3. Run as usual; the start-up says "Ask me anything: ON".

Examples: "Hey GG, how tall is Mount Everest", "who won the Panthers game", "tell me a story
about a dragon", then "and make it funny".

To cut it off while it talks: type "stop" (or press Enter) in the Terminal. While it is speaking
the microphone is muted so it never hears itself, so voice "stop" can't interrupt it yet.

Also built in, with no internet or key: timers ("set a timer for ten minutes", "how much time is
left", "cancel the timer"), "what time is it", "what's the date".

Not done: calendar, messages, calls, and smart-home lights (see PARKED.md).

### Free option: Ollama (runs on your Mac, no key, nothing leaves it)

1. Install the Ollama app from https://ollama.com (download and open it).
2. In Terminal, once:  `ollama pull llama3.2`   (about 2 GB)
3. Run `python run.py --wake`. With no API key set, GG uses Ollama automatically
   (`--ai ollama` forces it, `--ai claude` forces Claude, `--ollama-model qwen2.5:7b` picks another model).

Trade-offs vs Claude: a bit slower (a few seconds), less accurate, and no live web. For "who/what/
how tall" questions it reads a short Wikipedia excerpt first; it cannot know today's scores, news or
prices and says so instead of guessing (questions like "who is the president", "who won the game", "latest news" get a polite "I need live information" answer). Stories, chat and timeless facts work well.


## Lights, calendar and messages (set up in integrations.json)

Copy `integrations.example.json` to `integrations.json` and fill in what you have. Missing pieces just make GG say "not set up yet".

**Lights (Home Assistant, free).** Needs Home Assistant running on your network and a long-lived access token (Home Assistant > your profile > Security). List your lights under `home_assistant.lights`. Say: "turn on the office light", "lights off", "dim the lights", "set the bedroom light to 40 percent", "make the lights blue".

**Google Calendar (read-only, free).** `pip install icalendar recurring-ical-events`. In Google Calendar open Settings > your calendar > "Secret address in iCal format", copy it into `calendar_ics`. Treat the link like a password. Say: "what's on my calendar today", "do I have any meetings tomorrow", "what's on my calendar this week", "when is my next meeting".

**iMessage (Mac, free).** Put names and numbers (or Apple-ID emails) under `contacts`. Say: "text my wife I'm running late", "tell my wife that dinner is ready". GG reads the message back and only sends after you say "yes" ("no" cancels). The first send, macOS asks to let Terminal control Messages: click OK. Android recipients need Text Message Forwarding on your iPhone.
