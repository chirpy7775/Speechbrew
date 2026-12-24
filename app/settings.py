import json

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
    "redo": True,            # после записи распознать её целиком вместо чернового живого текста
    "beside": True,          # класть текст рядом с исходным файлом
    "source": "both",        # mic | desktop | both
    "mic": "",               # "" = устройство по умолчанию
    "speaker": "",
    "folder": "",            # откуда последний раз добавляли файлы
}

LANGUAGES = [
    ("Russian", "ru"), ("Detect automatically", "auto"), ("English", "en"),
    ("Ukrainian", "uk"), ("Belarusian", "be"), ("Kazakh", "kk"),
    ("German", "de"), ("French", "fr"), ("Spanish", "es"),
    ("Italian", "it"), ("Portuguese", "pt"), ("Polish", "pl"),
    ("Turkish", "tr"), ("Chinese", "zh"), ("Japanese", "ja"), ("Korean", "ko"),
]


class Settings(dict):
    def __init__(self):
        super().__init__(DEFAULTS)
        self.path = DATA / "settings.json"
        try:
            saved = json.loads(self.path.read_text("utf-8"))
            self.update({k: v for k, v in saved.items()
                         if k in DEFAULTS and type(v) is type(DEFAULTS[k])})
        except (OSError, ValueError, AttributeError):
            pass

    def put(self, key, value):
        self[key] = value
        try:
            self.path.write_text(json.dumps(self, ensure_ascii=False, indent=2), "utf-8")
        except OSError:
            pass
