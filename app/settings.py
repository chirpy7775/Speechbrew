import json
import os
import re

from export import FORMATS
from paths import DATA

DEFAULTS = {
    "model": "",
    "language": "ru",
    "device": "auto",        # auto | cpu | gpu:N
    "accurate": True,
    "skip_silence": True,
    "threads": 0,            # 0 = choose automatically
    "formats": ["txt", "srt"],
    "timecodes": False,
    "live": True,
    "fast_live": False,      # grey text is written by Nemotron, not Whisper
    "redo": True,            # after recording, transcribe it as a whole to replace the rough live text
    "beside": True,          # put the text next to the source file
    "source": "both",        # mic | desktop | both
    "mic": "",               # "" = default device
    "speaker": "",
    "folder": "",            # where files were last added from
    "api": False,            # let other programs in
    "api_network": False,    # not only from this computer but also from the local network
    "api_port": 8484,
    "api_key": "",           # empty = no key
    "prepared": [],          # which GPUs are already prepared with which models, see warm_up
}

LANGUAGES = [
    ("Russian", "ru"), ("Detect automatically", "auto"), ("English", "en"),
    ("Ukrainian", "uk"), ("Belarusian", "be"), ("Kazakh", "kk"),
    ("German", "de"), ("French", "fr"), ("Spanish", "es"),
    ("Italian", "it"), ("Portuguese", "pt"), ("Polish", "pl"),
    ("Turkish", "tr"), ("Chinese", "zh"), ("Japanese", "ja"), ("Korean", "ko"),
]


CHECKS = {
    "language": lambda v: v in dict(LANGUAGES).values(),
    "device": lambda v: re.fullmatch(r"auto|cpu|gpu:\d+", v),
    "source": lambda v: v in ("mic", "desktop", "both"),
    "threads": lambda v: 0 <= v <= 256,
    "api_port": lambda v: 1 <= v <= 65535,
    "api_key": lambda v: re.fullmatch(r"[!-~]*", v),  # nothing else can be sent in a header
    "prepared": lambda v: all(isinstance(m, str) for m in v),
    "formats": lambda v: all(isinstance(f, str) and f in FORMATS for f in v),
}


def valid(key, value):
    return key in DEFAULTS and type(value) is type(DEFAULTS[key]) and (key not in CHECKS or CHECKS[key](value))


class Settings(dict):
    def __init__(self):
        super().__init__(DEFAULTS)
        self.path = DATA / "settings.json"
        try:
            saved = json.loads(self.path.read_text("utf-8"))
            self.update({k: v for k, v in saved.items() if valid(k, v)})
        except (OSError, ValueError, AttributeError):
            pass

    def put(self, key, value):
        if self[key] == value:
            return
        self[key] = value
        # write next to it first, then replace: a crash halfway will not reset the settings
        fresh = self.path.with_suffix(".tmp")
        try:
            with open(fresh, "w", encoding="utf-8") as f:
                json.dump(self, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(fresh, self.path)
        except OSError:
            pass
