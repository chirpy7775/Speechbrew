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
    "threads": 0,            # 0 = подобрать автоматически
    "formats": ["txt", "srt"],
    "timecodes": False,
    "live": True,
    "fast_live": False,      # серый текст пишет Nemotron, а не Whisper
    "redo": True,            # после записи распознать её целиком вместо чернового живого текста
    "beside": True,          # класть текст рядом с исходным файлом
    "source": "both",        # mic | desktop | both
    "mic": "",               # "" = устройство по умолчанию
    "speaker": "",
    "folder": "",            # откуда последний раз добавляли файлы
    "prepared": [],          # какие видеокарты с какими моделями уже подготовлены, см. warm_up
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
        # сначала пишем рядом, потом подменяем: сбой посреди записи не сбросит настройки
        fresh = self.path.with_suffix(".tmp")
        try:
            with open(fresh, "w", encoding="utf-8") as f:
                json.dump(self, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(fresh, self.path)
        except OSError:
            pass
