"""The Settings tab. Every change goes straight to the settings, the rest of the program reads them from there."""
import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget)

import audio
import engine
import models
import paths
from settings import LANGUAGES
from widgets import Choice, open_path


class SettingsTab(QScrollArea):
    models_asked = Signal()
    fast_asked = Signal()                     # Nemotron was turned on but is not downloaded yet
    engine_changed = Signal()                 # something else has to be loaded now: another model or GPU, Nemotron
    sound_changed = Signal()                  # another recording source or device list
    _devices_found = Signal(object, object, str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.gpus = []
        self.recording = False
        self.known_models = None
        self.sound_error, self.no_mic = "", False
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tab = QWidget()
        self.box = QVBoxLayout(tab)
        self._build_recognition()
        self.box.addSpacing(12)
        self._build_recording()
        self.box.addStretch()
        self.setWidget(tab)

        self.refresh_models()
        self.check_fast()
        self._show_devices("Auto (looking for a GPU)")
        self._devices_found.connect(self._show_sound)
        self._refresh_sound()

    # ---------- layout ----------

    def _build_recognition(self):
        form = self._section("Recognition")
        self.model = self._choice("model")
        manage = QPushButton("Models…")
        manage.clicked.connect(self.models_asked)
        row = QHBoxLayout()
        row.addWidget(self.model, 1)
        row.addWidget(manage)
        self._field(form, "Model", row)
        self.model.currentIndexChanged.connect(self.engine_changed)
        language = self._choice("language", LANGUAGES)
        language.currentIndexChanged.connect(self.engine_changed)  # Nemotron does not know them all
        self._field(form, "Speech language", language)
        self.device = self._choice("device")
        self._field(form, "Run on", self.device)
        self.device.currentIndexChanged.connect(self.engine_changed)
        self._field(form, "Mode", self._choice("accurate", [("Accurate", True), ("Fast", False)]))
        self._check("Skip silence", "skip_silence",
                    "Prevents made-up text in pauses. Turn it off if very quiet speech goes missing.")
        self._check("Save transcripts next to the files", "beside",
                    "When off, transcripts go to the transcriptions folder of the program. "
                    "Existing files are never overwritten: a number is added to the new name.")

    def _build_recording(self):
        form = self._section("Recording")
        self.source = self._choice("source", [("Microphone and computer audio", "both"), ("Microphone only", "mic"),
                                              ("Computer audio only", "desktop")])
        self.source.currentIndexChanged.connect(self._source_changed)
        self._field(form, "Source", self.source)
        self.mic = self._choice("mic")
        self._field(form, "Microphone", self.mic)
        self.speaker = self._choice("speaker")
        self._field(form, "Computer audio", self.speaker)
        self.live = self._check("Show text while recording", "live",
                                "The current phrase is shown in grey and corrected as you speak. "
                                "When off, the recording is transcribed in full after you stop.")
        self.fast = self._check("Use Nemotron while recording (faster)", "fast_live",
                                "Words appear in about half a second as you speak. They come from one more model, Nemotron "
                                "(742 MB to download, about 1 GB of memory). After each pause the main "
                                "model still makes the final text. Belarusian and Kazakh are not supported.")
        self.fast.toggled.connect(lambda on: on and not models.fast_installed() and self.fast_asked.emit())
        self.fast.setVisible(paths.NEMO.exists())
        self.redo = self._check("Redo the whole recording when it ends", "redo",
                                "Live text is made phrase by phrase, so it has more mistakes. After you stop, "
                                "the whole recording is transcribed again and the clean text replaces the draft.")
        self.live.toggled.connect(self._refresh)
        for check in (self.live, self.fast):
            check.toggled.connect(self.engine_changed)
        row = QHBoxLayout()
        self.rescan = QPushButton("Refresh devices")
        self.rescan.clicked.connect(self._refresh_sound)
        folder = QPushButton("Open recordings")
        folder.clicked.connect(lambda: open_path(paths.RECORDINGS))
        row.addWidget(self.rescan)
        row.addWidget(folder)
        row.addStretch()
        self.box.addLayout(row)

    def _section(self, title):
        label = QLabel(title)
        label.setObjectName("section")
        self.box.addWidget(label)
        form = QFormLayout()
        self.box.addLayout(form)
        return form

    def _field(self, form, title, field):
        label = QLabel(title)
        label.setMinimumWidth(110)       # fields in both sections start on the same line
        form.addRow(label, field)

    def _choice(self, key, rows=()):
        choice = Choice()
        choice.fill(rows, self.cfg[key])
        choice.currentIndexChanged.connect(lambda: self.cfg.put(key, choice.currentData()))
        return choice

    def _check(self, title, key, hint):
        check = QCheckBox(title)
        check.setToolTip(hint)
        check.setChecked(self.cfg[key])
        check.toggled.connect(lambda on: self.cfg.put(key, on))
        self.box.addWidget(check)
        return check

    # ---------- models and GPUs ----------

    def refresh_models(self):
        """A model may have been downloaded, deleted or put in the folder by hand."""
        have = models.installed()
        if have == self.known_models:
            return
        self.known_models = have
        names = [file for file, _ in have]
        current = self.cfg["model"]
        if current not in names:
            current = models.PREFERRED if models.PREFERRED in names else (names[-1] if names else "")
            self.cfg.put("model", current)
        self.model.fill([(title, file) for file, title in have] or [("No models", "")], current)

    def check_fast(self):
        """The fast text model was not downloaded or was deleted: the checkbox must not lie."""
        if self.cfg["fast_live"] and not models.fast_installed():
            self.fast.setChecked(False)

    def show_gpus(self, gpus):
        self.gpus = gpus
        auto = engine.pick_gpu("auto", gpus)
        self._show_devices(f"Auto ({engine.gpu_name(auto, gpus)})")

    def _show_devices(self, auto):
        self.device.fill([(auto, "auto"), ("CPU", "cpu")] + [(g["name"], f"gpu:{g['index']}") for g in self.gpus],
                         self.cfg["device"])

    # ---------- sound ----------

    def _refresh_sound(self):
        def work():
            try:
                self._devices_found.emit(*audio.list_devices(), "")
            except Exception as e:
                self._devices_found.emit([], [], str(e))
        self.rescan.setEnabled(False)
        threading.Thread(target=work, daemon=True).start()

    def _show_sound(self, mics, speakers, error):
        self.mic.fill([("Default", "")] + [(name, i) for i, name in mics], self.cfg["mic"])
        self.speaker.fill([("Default", "")] + [(name, i) for i, name in speakers], self.cfg["speaker"])
        self.sound_error, self.no_mic = error, not mics
        self._refresh()
        self.sound_changed.emit()

    def sound_problem(self):
        missing = self.no_mic and self.cfg["source"] != "desktop"
        return self.sound_error or ("No microphone found" if missing else "")

    def _source_changed(self):
        self._refresh()
        self.sound_changed.emit()

    def lock(self, recording):
        """The source cannot be changed while recording."""
        self.recording = recording
        self._refresh()

    def _refresh(self):
        free, source = not self.recording, self.cfg["source"]
        for widget in (self.source, self.rescan, self.live):
            widget.setEnabled(free)
        self.fast.setEnabled(free and self.cfg["live"])
        self.redo.setEnabled(free and self.cfg["live"])  # without live text the recording is transcribed as a whole anyway
        self.mic.setEnabled(free and source != "desktop")
        self.speaker.setEnabled(free and source != "mic")
