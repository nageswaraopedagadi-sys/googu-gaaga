"""wellness/camera_ctl.py - 'camera on' / 'camera off' voice commands."""
import re
from typing import Optional

_CAM = re.compile(r"\b(?:camera|cam|webcam)\b", re.I)
_OFF = re.compile(r"\b(?:off|stop|close|disable|shut|end|kill)\b", re.I)
_ON = re.compile(r"\b(?:on|start|open|enable|begin|launch)\b", re.I)


def parse_camera(text: str) -> Optional[bool]:
    """True = turn the camera on, False = turn it off, None = not about the camera.
    'camera on', 'on the camera', 'turn the camera on', 'stop the camera', 'camera off' ..."""
    if not _CAM.search(text):
        return None
    if _OFF.search(text):
        return False
    if _ON.search(text):
        return True
    return None


_MON_ON = re.compile(r"\b(?:monitor(?:ing)? me|start monitoring|begin monitoring|keep an eye on me|watch me|track me|"
                     r"start tracking|start watching me|monitor mode(?: on)?)\b", re.I)
_MON_OFF = re.compile(r"\b(?:stop|end|quit|pause|disable|cancel|turn off)\b.*\b(?:monitor(?:ing)?|watching me|tracking)\b|"
                      r"\bmonitor(?:ing)? (?:me )?off\b|\bdon'?t (?:monitor|watch|track) me\b", re.I)


def parse_monitor(text: str) -> Optional[bool]:
    """'monitor me' / 'start monitoring' = True (camera on, sit and drink tracking);
    'stop monitoring' = False; None = not about monitoring."""
    if _MON_OFF.search(text):
        return False
    if _MON_ON.search(text):
        return True
    return None
