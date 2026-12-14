#!/usr/bin/env bash
# One-command setup for Googu Gaaga (GG) on a Mac.
# Run from this folder:   ./setup.sh
# It makes a private Python space (venv), installs the pieces, and prepares your settings file.
# It never deletes anything and is safe to run again.
set -e

say_step() { printf '\n==> %s\n' "$1"; }

if [ "$(uname)" != "Darwin" ]; then
  echo "GG currently needs a Mac (it uses macOS voices, Messages and echo cancelling)."
  echo "Other systems are on the wish list, see CONTRIBUTING.md."
  exit 1
fi

say_step "Checking Python (3.11 or newer)"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Your Python is too old: $(python3 --version). GG needs 3.11 or newer."
  echo "Install a newer one from https://www.python.org/downloads/ and run this again."
  exit 1
fi
python3 --version

say_step "Making a private Python space (venv)"
[ -d venv ] || python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate

say_step "Installing the pieces (this can take a few minutes the first time)"
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-voice.txt -r requirements-pose.txt

say_step "Preparing your settings file"
if [ ! -f integrations.json ]; then
  cp integrations.example.json integrations.json
  echo "Created integrations.json. Open it and add your name, city and contacts."
else
  echo "integrations.json already exists, leaving it as it is."
fi

say_step "Checking the optional extras"
if command -v ollama >/dev/null 2>&1; then
  echo "Ollama found. Downloading the free local model (about 2 GB, once)..."
  ollama pull llama3.2 || echo "Could not download the model now. Run 'ollama pull llama3.2' later."
else
  echo "Ollama not found. It is optional: it lets GG answer questions on your Mac."
  echo "Get it from https://ollama.com, then run:  ollama pull llama3.2"
fi
if ! command -v mpv >/dev/null 2>&1; then
  echo "mpv not found. It is optional, for the radio:  brew install mpv"
fi

cat <<'DONE'

All set. To start GG:

  source venv/bin/activate
  python run.py --wake --pose --drink

Then say "Hey GG", and try "tell me a joke" or "monitor me".
The first time, macOS will ask to let Terminal use the Microphone and Camera. Please allow both.
Stuck? See "Troubleshooting" in README.md.
DONE
