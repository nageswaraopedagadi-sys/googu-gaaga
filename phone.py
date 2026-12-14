"""
wellness/phone.py
-----------------
Use a phone (the Pixel 4a, or any phone with a browser) as GG's face, mic and speaker.

The phone opens https://<this computer>:8443 and taps once. After that:
  phone -> computer : microphone audio (16 kHz, mono), streamed continuously
  computer -> phone : what to show on screen, and GG's voice (a WAV to play)
The thinking (speech recognition, Ollama, reminders, texting) stays on the computer.
The phone's browser does the echo cancellation, so you can talk over GG.

HTTPS is required because browsers only allow the microphone on secure pages. A self-signed
certificate is made the first time (needs the `openssl` command, which a Mac has). On the phone,
accept the certificate warning once.

Needs:  pip install aiohttp
"""
import asyncio
import io
import json
import os
import queue
import signal
import socket
import subprocess
import tempfile
import threading
import wave
from typing import Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = 1600                      # 0.1 s at 16 kHz
RATE = 16000


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(folder: str, ip: str, run=subprocess.run):
    """(cert_path, key_path), made with openssl if missing or if the computer's address changed."""
    os.makedirs(folder, exist_ok=True)
    cert, key, stamp = (os.path.join(folder, n) for n in ("cert.pem", "key.pem", "ip.txt"))
    if all(os.path.exists(p) for p in (cert, key, stamp)) and open(stamp).read().strip() == ip:
        return cert, key
    conf = os.path.join(folder, "openssl.cnf")
    with open(conf, "w") as f:
        f.write("[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN=gg-bot\n"
                f"[v3]\nsubjectAltName=IP:{ip},DNS:localhost,IP:127.0.0.1\n")
    run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
         "-days", "825", "-config", conf], check=True, capture_output=True)
    with open(stamp, "w") as f:
        f.write(ip)
    return cert, key


_wav_cache = {}


def render_wav(text: str, recorded: Optional[dict] = None) -> bytes:
    """Speech as WAV bytes. macOS `say` for now; the Pi version will use an offline voice."""
    if text in _wav_cache:
        return _wav_cache[text]
    src = (recorded or {}).get(text)
    tmpdir = tempfile.mkdtemp(prefix="gg_phone_")
    try:
        if src is None:
            src = os.path.join(tmpdir, "say.aiff")
            subprocess.run(["say", "-o", src, text], check=True, capture_output=True)
        out = os.path.join(tmpdir, "out.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", src, out],
                       check=True, capture_output=True)
        with open(out, "rb") as f:
            data = f.read()
    finally:
        for n in os.listdir(tmpdir):
            try:
                os.remove(os.path.join(tmpdir, n))
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    if len(text) <= 80:
        _wav_cache[text] = data
    return data


def wav_seconds(data: bytes) -> float:
    try:
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 10.0


class PhoneLink:
    def __init__(self, port: int = 8443, log: Callable[[str], None] = print, cert_dir: Optional[str] = None):
        self.port, self._log = port, log
        self.cert_dir = cert_dir or os.path.join(HERE, "phone_certs")
        self._loop = None
        self._ws = None
        self._q: "queue.Queue" = queue.Queue(maxsize=100)
        self._buf = b""
        self._done = threading.Event()
        self._playing = threading.Event()
        self._state = ("eyes", "")
        self.handle = _Player(self)         # looks like a process to run.py: terminate / send_signal
        self.ready = threading.Event()
        self.error: Optional[str] = None

    # ----- state seen by the rest of GG -----
    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    @property
    def playing(self) -> bool:
        return self._playing.is_set()

    def url(self) -> str:
        return f"https://{lan_ip()}:{self.port}"

    # ----- the microphone as 0.1 s float32 blocks, like voice_in._mic_blocks() -----
    def blocks(self):
        import numpy as np
        while True:
            try:
                yield self._q.get(timeout=0.1)
            except queue.Empty:
                yield np.zeros(BLOCK, dtype="float32")      # nobody connected: keep time moving

    def _on_pcm(self, data: bytes):
        import numpy as np
        self._buf += data
        step = BLOCK * 2
        while len(self._buf) >= step:
            chunk, self._buf = self._buf[:step], self._buf[step:]
            blk = np.frombuffer(chunk, dtype="<i2").astype("float32") / 32768.0
            if self._q.full():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
            self._q.put(blk)

    # ----- sending to the phone (called from other threads) -----
    def _send(self, obj=None, binary: Optional[bytes] = None):
        ws, loop = self._ws, self._loop
        if ws is None or ws.closed or loop is None:
            return False

        async def go():
            if obj is not None:
                await ws.send_str(json.dumps(obj))
            if binary is not None:
                await ws.send_bytes(binary)
        try:
            asyncio.run_coroutine_threadsafe(go(), loop)
            return True
        except RuntimeError:
            return False

    def screen(self, state: str, text: str = ""):
        self._state = (state, text)
        self._send({"type": "screen", "state": state, "text": text})

    def play(self, wav: bytes, text: str = "") -> None:
        """Send speech to the phone and wait until it has finished, or was stopped or lost."""
        self._done.clear()
        self._playing.set()
        try:
            if self._send({"type": "say", "text": text, "size": len(wav)}, wav):
                self._done.wait(wav_seconds(wav) + 8.0)
        finally:
            self._playing.clear()

    def stop(self):
        self._send({"type": "stop"})
        self._done.set()

    def pause(self, on: bool):
        self._send({"type": "pause", "on": bool(on)})

    # ----- the web server -----
    def start(self):
        threading.Thread(target=self._serve, daemon=True).start()
        self.ready.wait(10)
        return self.error is None

    def _serve(self):
        try:
            from aiohttp import web, WSMsgType
        except ImportError:
            self.error = "phone mode needs aiohttp: run  pip install aiohttp"
            self._log("  (" + self.error + ")")
            self.ready.set()
            return
        import ssl

        async def index(request):
            return web.FileResponse(os.path.join(HERE, "phone", "index.html"))

        async def ws_handler(request):
            ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
            await ws.prepare(request)
            old = self._ws
            self._ws = ws
            if old is not None and not old.closed:
                await old.close()
            self._log("  (phone connected)")
            await ws.send_str(json.dumps({"type": "screen", "state": self._state[0], "text": self._state[1]}))
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    self._on_pcm(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        j = json.loads(msg.data)
                    except ValueError:
                        continue
                    if j.get("type") == "ended":
                        self._done.set()
            if self._ws is ws:
                self._ws = None
                self._done.set()
                self._log("  (phone disconnected)")
            return ws

        async def main():
            app = web.Application()
            app.router.add_get("/", index)
            app.router.add_get("/ws", ws_handler)
            runner = web.AppRunner(app)
            await runner.setup()
            try:
                cert, key = ensure_cert(self.cert_dir, lan_ip())
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(cert, key)
            except Exception as e:
                self.error = f"couldn't make the HTTPS certificate: {e}"
                self._log("  (" + self.error + ")")
                self.ready.set()
                return
            site = web.TCPSite(runner, "0.0.0.0", self.port, ssl_context=ctx)
            await site.start()
            self.ready.set()
            while True:
                await asyncio.sleep(3600)

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(main())
        except Exception as e:
            self.error = str(e)
            self._log(f"  (phone server stopped: {e})")
            self.ready.set()


class _Player:
    """What run.py keeps in current_say: terminate() stops the speech, SIGSTOP / SIGCONT pause it."""

    def __init__(self, link: PhoneLink):
        self._link = link

    def poll(self):
        return None if self._link.playing else 0

    def terminate(self):
        self._link.stop()

    def send_signal(self, sig):
        if sig == signal.SIGSTOP:
            self._link.pause(True)
        elif sig == signal.SIGCONT:
            self._link.pause(False)

    def wait(self, timeout=None):
        return 0
