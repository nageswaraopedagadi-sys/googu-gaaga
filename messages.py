"""
wellness/messages.py
--------------------
"Text my wife I'm running late", "send a message to mom saying I'll call tonight",
"tell my wife that dinner is ready".

Sends through the Messages app on the Mac (iMessage), which is free. GG always reads the message
back and waits for "yes" before sending, because speech recognition can mishear.

Setup: put names and numbers/Apple-ID emails in integrations.json under "contacts". The first send,
macOS asks "Terminal wants to control Messages": click OK. Messages must be signed in to iMessage.
Texts to an iPhone go as iMessage. Texts to an Android phone only work if your iPhone has
"Text Message Forwarding" turned on (Settings > Messages).
"""
import platform
import re
import subprocess
from typing import Callable, Optional

CONFIRM_S = 30.0

_SEND = re.compile(
    r"^\s*(?:please\s+)?(?:send\s+(?:a\s+)?(?:text\s+message|text|message|imessage|i message)\s+to|"
    r"(?:text|message|imessage))\s+(?:my\s+)?(?P<who>[a-z][a-z' ]*?)\s*"
    r"(?:(?:saying|that|to say|and say|and tell (?:him|her|them))\s+|[:,]\s*|\s+)(?P<body>.+?)\s*$", re.I)
_TELL = re.compile(r"^\s*(?:please\s+)?tell\s+(?:my\s+)?(?P<who>[a-z][a-z']*)\s+(?:that\s+)?(?P<body>.+?)\s*$", re.I)
_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|sure|send it|send|confirm|go ahead|do it|okay|ok)\W*$", re.I)
_NO = re.compile(r"^\W*(?:no|nope|cancel|don'?t|do not|never ?mind|stop|discard)\W*$", re.I)

_SCRIPT = ['on run argv',
           'tell application "Messages"',
           'set svc to 1st service whose service type = iMessage',
           'send (item 2 of argv) to buddy (item 1 of argv) of svc',
           'end tell',
           'end run']


def _osascript_send(handle: str, body: str) -> None:
    args = ["osascript"]
    for line in _SCRIPT:
        args += ["-e", line]
    subprocess.run(args + [handle, body], check=True, capture_output=True, text=True, timeout=20)


class Messages:
    def __init__(self, config: Optional[dict] = None, send: Callable[[str, str], None] = _osascript_send,
                 clock: Callable[[], float] = None, system: str = None, log: Callable[[str], None] = print):
        import time
        self.contacts = {k.lower().strip(): str(v) for k, v in ((config or {}).get("contacts") or {}).items()}
        self._send, self._log = send, log
        self._clock = clock or time.monotonic
        self._system = system or platform.system()
        self._pending = None            # (name, handle, body, expires)
        self._awaiting = None           # (name, expires): "text my wife" came without a message

    _VERB = re.compile(r"^\s*(?:please\s+)?(?:send\s+(?:a\s+)?(?:text\s+message|text|message|imessage|i message)\s+to|"
                       r"text|message|imessage|tell)\s+(?:my\s+)?", re.I)
    _JOIN = re.compile(r"^(?:saying|that|to say|and say|and tell (?:him|her|them))\b[\s:,]*|^[:,]\s*", re.I)

    def _parse(self, text: str):
        """(who, body) or None. A known contact name is matched first (longest wins), so
        'text best friend lunch today' works; an unknown name after an explicit 'text ...' is
        reported back so GG can say it has no number."""
        v = self._VERB.match(text)
        if not v:
            return self._parse_send_a(text)
        explicit = not re.match(r"\s*(?:please\s+)?tell\b", text, re.I)
        rest = text[v.end():].strip()
        low = rest.lower()
        known = [n for n in self.contacts if re.match(re.escape(n) + r"(?![a-z'])", low)]
        if known:
            who = max(known, key=len)
            tail = re.sub(r"^[\s.,:;!?-]+", "", rest[len(who):])
            body = self._JOIN.sub("", tail).strip().rstrip(". ").strip()
            return (who, body)          # body may be empty: GG then asks what to say
        if not explicit:
            return None                 # "tell me a joke", "tell the kids ..." is not for us
        m = _SEND.match(text)
        return (m.group("who").strip().lower(), m.group("body").strip()) if m else None

    _SEND_A = re.compile(r"^\s*(?:please\s+)?send\s+(?:my\s+)?(?P<rest>.+?)\s*$", re.I)
    _KIND = re.compile(r"^\s*(?:a\s+)?(?:text\s+message|text|message|imessage|i message)\b", re.I)

    def _parse_send_a(self, text: str):
        """'send my wife a text message that I am late' -> ('wife', 'I am late')."""
        m = self._SEND_A.match(text)
        if not m:
            return None
        rest = m.group("rest")
        low = rest.lower()
        names = [n for n in self.contacts if re.match(re.escape(n) + r"(?![a-z'])", low)]
        who = max(names, key=len) if names else None
        if who is None:
            w = re.match(r"([a-z][a-z']*)\s+(?:a\s+)?(?:text\s+message|text|message|imessage)\b", low)
            if not w:
                return None
            who = w.group(1)
        tail = rest[len(who):]
        k = self._KIND.match(tail)
        if not k:
            return None
        body = self._JOIN.sub("", re.sub(r"^[\s.,:;!?-]+", "", tail[k.end():])).strip().rstrip(". ").strip()
        return (who, body)

    def waiting(self) -> bool:
        """True while GG has asked a question (confirm a text, or what to say) and awaits the answer."""
        now = self._clock()
        return bool((self._pending and now <= self._pending[3]) or (self._awaiting and now <= self._awaiting[1]))

    def handle(self, text: str) -> Optional[str]:
        now = self._clock()
        if self._pending:
            name, handle, body, expires = self._pending
            if now > expires:
                self._pending = None
            elif _YES.match(text):
                self._pending = None
                return self._do_send(name, handle, body)
            elif _NO.match(text):
                self._pending = None
                return "Okay, I won't send it."
            # anything else: treat it as a fresh request (the pending message lapses)
        if self._awaiting:
            name, expires = self._awaiting
            self._awaiting = None
            if now <= expires:
                if _NO.match(text):
                    return "Okay, I won't send anything."
                if not self._parse(text):
                    body = text.strip().rstrip(". ").strip()
                    if body:
                        body = body[:1].upper() + body[1:]
                        self._pending = (name, self.contacts[name], body, now + CONFIRM_S)
                        return f'I\'ll text {name}: "{body}". Say yes to send it, or no to cancel.'
        parsed = self._parse(text)
        if parsed is None:
            return None
        who, body = parsed
        if self._system != "Darwin":
            return "Sending messages only works on the Mac for now."
        if who not in self.contacts:
            known = ", ".join(sorted(self.contacts)) or "nobody yet"
            return (f"I don't have a number for {who}. Add it to integrations.json under contacts. "
                    f"Right now I have: {known}.")
        if not body:
            self._awaiting = (who, now + CONFIRM_S)
            return f"What should I say to {who}?"
        body = body[:1].upper() + body[1:]
        self._pending = (who, self.contacts[who], body, now + CONFIRM_S)
        return f'I\'ll text {who}: "{body}". Say yes to send it, or no to cancel.'

    def _do_send(self, name: str, handle: str, body: str) -> str:
        try:
            self._send(handle, body)
        except subprocess.CalledProcessError as e:
            self._log(f"  (Messages: {(e.stderr or '').strip()[:200]})")
            return ("I couldn't send it. Check that Messages is signed in to iMessage, and that Terminal is "
                    "allowed to control Messages in System Settings, Privacy and Security, Automation.")
        except Exception as e:
            self._log(f"  (Messages: {type(e).__name__}: {e})")
            return "I couldn't send that message."
        return f"Sent to {name}."
