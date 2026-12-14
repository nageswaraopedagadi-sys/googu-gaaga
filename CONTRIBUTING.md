# Contributing to Googu Gaaga

Thank you for looking! GG is a hobby project made while learning, so kind ideas, questions and
small fixes are all very welcome. You do not need to be an expert.

## Try it first
Run `./setup.sh` (Mac), then `python run.py --wake --pose --drink`. If something fails, please open an
issue and paste the Terminal output (running with `--debug` shows more).

## Ways to help
- **Report a problem:** what you said, what GG did, and the log. Things GG mishears are useful too.
- **Try it on your Mac** (different microphone, speakers, camera, macOS version) and tell us what worked.
- **Pick an issue** labelled `good first issue`. Say you are on it, so two people don't do the same one.
- **Improve the docs:** anything that confused you is worth fixing in the README.

## Ideas we would love help with
- Windows and Linux voices (for example Piper) so GG is not Mac only.
- A custom wake word, and a Raspberry Pi or small-speaker build.
- More languages for speech and replies.
- Better drink and cup detection in poor light.
- More ready-made "what to say" examples and radio stations (`stations.json`).

## Making a change
1. Fork the repository and make a branch.
2. Run the tests: `python -m unittest test_wellness -v`. One known failure appears on some OpenCV builds
   (`CascadeClassifier`); anything else failing is worth a look.
3. Keep changes small and focused. Add a test when you fix a bug.
4. Never commit personal details: `integrations.json`, phone numbers, keys. They are already in `.gitignore`.
5. Open a pull request and say what you changed and how you tried it.

By contributing you agree your work is shared under the project's MIT license.
Please be kind. Everyone here is learning.
