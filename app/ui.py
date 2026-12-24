import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QIcon, QPainter, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import audio
import devices
import engine
import export
import models
import paths
from settings import LANGUAGES, Settings

MEDIA = {"." + e for e in (
    "mp3 wav m4a aac ogg oga opus flac wma amr aiff aif ac3 mka caf "
    "mp4 mkv avi mov webm wmv flv m4v mpg mpeg ts mts m2ts 3gp ogv vob").split()}

STYLE = """
QWidget { font-size: 10pt; }
QPushButton { padding: 6px 14px; }
QComboBox { padding: 4px 8px; }
QPushButton#main { background: #2f6fde; color: white; border: none; border-radius: 6px; padding: 9px 20px; font-weight: 600; }
QPushButton#main:hover { background: #3f7df0; }
QPushButton#main:disabled { background: #8a94a6; color: #e4e7ec; }
QPushButton#main[danger="true"] { background: #cf3b3b; }
QPushButton#main[danger="true"]:hover { background: #e04a4a; }
QPushButton#rec { padding: 9px 20px; font-weight: 600; }
QPushButton#rec[danger="true"] { background: #cf3b3b; color: white; border: none; border-radius: 6px; }
QPushButton#rec[danger="true"]:hover { background: #e04a4a; }
QLabel#clock { font-size: 15pt; font-weight: 600; }
QLabel#section { font-size: 11pt; font-weight: 600; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }
QLabel#warn { color: #d9822b; }
"""


log = logging.getLogger("window")


def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def show_in_folder(path):
    """Открывает папку и выделяет в ней файл."""
    if paths.WINDOWS:
        subprocess.Popen(f'explorer.exe /select,"{Path(path)}"')
    else:
        open_path(Path(path).parent)


def keep_awake(on):
    """Не даём Windows уснуть посреди лекции."""
    if paths.WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))


def fill(combo, rows, current):
    """rows = [(название, значение)]"""
    combo.blockSignals(True)
    combo.clear()
    for title, value in rows:
        combo.addItem(title, value)
    combo.setCurrentIndex(max(0, combo.findData(current)))
    combo.blockSignals(False)


def red_dot():
    image = QPixmap(24, 24)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#cf3b3b"))
    painter.drawEllipse(3, 3, 18, 18)
    painter.end()
    return QIcon(image)


class Note(QLabel):
    """Подпись, которая не занимает места, пока пуста."""

    def __init__(self, name=""):
        super().__init__()
        self.setObjectName(name)
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


@dataclass
class Draft:
    """Живой текст записи, пока не готов чистовой."""
    segments: list
    files: dict  # файл черновика -> его содержимое, чтобы заметить правки пользователя


class Row(QTreeWidgetItem):
    """Строка очереди. Состояния:
    new - добавлена и ждёт Start; wait - пойдёт в работу сама, как только освободится движок;
    record - ещё записывается; run - распознаётся; stopped, done, error - закончена."""

    __eq__, __hash__ = object.__eq__, object.__hash__  # Qt определяет только «меньше», для сортировки

    def __init__(self, path, state, text="Waiting"):
        path = Path(path)
        super().__init__([path.name])
        self.setToolTip(0, str(path))
        self.path = path
        self.segments = []
        self.draft = None   # Draft
        self.saved = None   # файл с готовым текстом
        self.mark(state, text)

    def mark(self, state, text, hint=""):
        self.state = state
        self.setText(1, text)
        self.setToolTip(1, hint)


class Bridge(QObject):
    gpus = Signal(object)
    sound = Signal(object, object, str)
    found = Signal(object, bool)


class ModelsDialog(QDialog):
    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.resize(820, 400)
        self.download = None
        box = QVBoxLayout(self)
        info = QLabel("Models are stored in the models folder next to the program and move with it. "
                      "You only need the internet to download them. You can also add your own "
                      "whisper.cpp model in .bin format.")
        info.setWordWrap(True)
        box.addWidget(info)
        self.table = QTreeWidget()
        self.table.setHeaderLabels(["Model", "Size", "Best for", "Status"])
        self.table.setRootIsDecorated(False)
        self.table.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.header().setStretchLastSection(False)
        self.table.itemSelectionChanged.connect(self.refresh_buttons)
        box.addWidget(self.table)
        self.message = QLabel()
        self.message.setWordWrap(True)
        box.addWidget(self.message)
        row = QHBoxLayout()
        self.get = QPushButton("Download")
        self.get.clicked.connect(self.toggle_download)
        self.remove = QPushButton("Delete")
        self.remove.clicked.connect(self.delete)
        folder = QPushButton("Open folder")
        folder.clicked.connect(lambda: open_path(paths.MODELS))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (self.get, self.remove, folder):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(close)
        box.addLayout(row)
        self.reload()

    def reload(self):
        selected = self.current()
        self.table.clear()
        have = dict(models.installed())
        for m in models.CATALOG:
            item = QTreeWidgetItem([m.title, models.human(m.size), m.note, "Installed" if m.file in have else ""])
            item.setData(0, Qt.UserRole, m.file)
            self.table.addTopLevelItem(item)
        for name in have:
            if name not in models.BY_FILE:
                size = (paths.MODELS / name).stat().st_size
                item = QTreeWidgetItem([name, models.human(size), "Added manually", "Installed"])
                item.setData(0, Qt.UserRole, name)
                self.table.addTopLevelItem(item)
        for i in range(self.table.topLevelItemCount()):
            if self.table.topLevelItem(i).data(0, Qt.UserRole) == selected:
                self.table.setCurrentItem(self.table.topLevelItem(i))
        self.refresh_buttons()

    def suggest(self):
        """Моделей ещё нет: подсказываем, что скачать."""
        if not self.download and not self.current():
            self.table.setCurrentItem(self.table.topLevelItem(
                [m.file for m in models.CATALOG].index(models.PREFERRED)))
            self.message.setText("There are no models yet. Download one to start. Large v3 Turbo is the best choice, "
                                 "Small is faster on a computer without a good GPU.")

    def current(self):
        items = self.table.selectedItems()
        return items[0].data(0, Qt.UserRole) if items else None

    def refresh_buttons(self):
        name = self.current()
        exists = bool(name) and (paths.MODELS / name).exists()
        self.get.setText("Stop" if self.download else "Download")
        self.get.setEnabled(bool(self.download) or (name in models.BY_FILE and not exists))
        self.remove.setEnabled(exists and not self.download and not self.parent().busy())

    def toggle_download(self):
        if self.download:
            self.get.setEnabled(False)
            return self.download.cancel()
        model = models.BY_FILE[self.current()]
        self.download = models.Download(model, self)
        self.download.progress.connect(lambda p: self.message.setText(f"Downloading {model.title}: {p}%"))
        self.download.done.connect(self.downloaded)
        self.message.setText(f"Downloading {model.title}")
        self.download.start()
        self.refresh_buttons()

    def downloaded(self, error):
        self.message.setText(error or f"{self.download.model.title} downloaded")
        self.download.wait()
        self.download = None
        self.reload()
        self.changed.emit()

    def delete(self):
        name = self.current()
        if QMessageBox.question(self, "Delete model", f"Delete {name}?") == QMessageBox.Yes:
            try:
                (paths.MODELS / name).unlink()
            except OSError as e:
                self.message.setText(f"Could not delete: {e}")
            self.reload()
            self.changed.emit()

    def stop(self):
        if self.download:
            self.download.cancel()
            self.download.wait(12000)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.cfg = Settings()
        self.gpus = []
        self.job = self.item = None          # распознавание файла и его строка
        self.stopping = ""                   # распознавание останавливают, строка перейдёт в это состояние
        self.recorder = self.live = None     # запись и живой текст
        self.recording = None                # строка записи, пока не решено, что с ней делать дальше
        self.live_soon = False               # живой текст вот-вот начнётся, движок не занимать
        self.segments = []                   # то, что показано справа
        self.shown = None                    # строка очереди, чей текст показан
        self.closing = False
        self.sound_error, self.no_mic = "", False

        self.setWindowTitle(f"Speechbrew {paths.VERSION}")
        icon = Path(__file__).with_name("icon.png")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        self.resize(1040, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        split = QSplitter()
        self.tabs = QTabWidget()
        self.tabs.addTab(self._queue_tab(), "Queue")
        self.tabs.addTab(self._settings_tab(), "Settings")
        split.addWidget(self.tabs)
        split.addWidget(self._text_panel())
        split.setSizes([430, 610])
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        self.models_dialog = ModelsDialog(self)
        self.models_dialog.changed.connect(self.models_changed)
        self.refresh_models()
        self.refresh_buttons()

        self.bridge = Bridge()
        self.bridge.gpus.connect(self.set_gpus)
        self.bridge.sound.connect(self.set_sound)
        self.bridge.found.connect(self.folder_scanned)
        self.probing = True
        threading.Thread(target=self._probe_gpus, daemon=True).start()
        self.refresh_sound()

    # ---------- построение окна ----------

    def _queue_tab(self):
        tab = QWidget()
        box = QVBoxLayout(tab)
        self.hint = QLabel("Drop video, audio or a whole folder here")
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setMinimumHeight(44)
        box.addWidget(self.hint)
        self.queue = QTreeWidget()
        self.queue.setHeaderLabels(["Name", "Status"])
        self.queue.setRootIsDecorated(False)
        self.queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.queue.header().setStretchLastSection(False)
        self.queue.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.queue.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.queue.currentItemChanged.connect(lambda item, _: item and self.show_item(item))
        self.queue.itemDoubleClicked.connect(lambda item, _: self.show_row(item))
        self.queue.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue.customContextMenuRequested.connect(self.open_row_menu)
        box.addWidget(self.queue, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(8)
        box.addWidget(self.bar)
        self.file_status = Note()
        box.addWidget(self.file_status)
        row = QHBoxLayout()
        add = QPushButton("Add…")
        add.clicked.connect(self.choose_files)
        self.remove = QPushButton("Remove")
        self.remove.setToolTip("Removes the row from the queue. Files stay on the disk.")
        self.remove.clicked.connect(self.remove_files)
        self.go = QPushButton("Start")
        self.go.setObjectName("main")
        self.go.clicked.connect(self.toggle_queue)
        row.addWidget(add)
        row.addWidget(self.remove)
        row.addStretch()
        row.addWidget(self.go)
        box.addLayout(row)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        box.addWidget(line)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.rec = QPushButton()
        self.rec.setObjectName("rec")
        self.dot = red_dot()
        self.rec.clicked.connect(self.toggle_record)
        self.clock = QLabel("0:00:00")
        self.clock.setObjectName("clock")
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setMaximumHeight(8)
        row.addWidget(self.rec)
        row.addWidget(self.clock)
        row.addWidget(self.meter, 1)
        box.addLayout(row)
        self.record_source = QLabel()        # что именно пишется, чтобы не записать лекцию не оттуда
        box.addWidget(self.record_source)
        self.record_status = Note()
        box.addWidget(self.record_status)
        self.record_warning = Note("warn")
        box.addWidget(self.record_warning)
        return tab

    def _settings_tab(self):
        tab = QWidget()
        box = QVBoxLayout(tab)

        def section(title):
            if box.count():
                box.addSpacing(12)
            label = QLabel(title)
            label.setObjectName("section")
            box.addWidget(label)
            form = QFormLayout()
            box.addLayout(form)
            return form

        def add(form, title, field):
            label = QLabel(title)
            label.setMinimumWidth(110)       # поля в обоих разделах начинаются на одной линии
            form.addRow(label, field)

        def check(title, key, hint):
            c = QCheckBox(title)
            c.setToolTip(hint)
            c.setChecked(self.cfg[key])
            c.toggled.connect(lambda on: self.cfg.put(key, on))
            box.addWidget(c)
            return c

        def narrow(combo):  # длинные названия устройств не растягивают окно
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            return combo

        form = section("Recognition")
        self.model = narrow(QComboBox())
        self.model.currentIndexChanged.connect(lambda: self.cfg.put("model", self.model.currentData() or ""))
        manage = QPushButton("Models…")
        manage.clicked.connect(self.show_models)
        row = QHBoxLayout()
        row.addWidget(self.model, 1)
        row.addWidget(manage)
        add(form, "Model", row)
        self.language = narrow(QComboBox())
        fill(self.language, LANGUAGES, self.cfg["language"])
        self.language.currentIndexChanged.connect(lambda: self.cfg.put("language", self.language.currentData()))
        add(form, "Speech language", self.language)
        self.device = narrow(QComboBox())
        self.device.currentIndexChanged.connect(lambda: self.cfg.put("device", self.device.currentData()))
        self.set_devices("Auto (looking for a GPU)")
        add(form, "Run on", self.device)
        self.accurate = narrow(QComboBox())
        fill(self.accurate, [("Accurate", True), ("Fast", False)], self.cfg["accurate"])
        self.accurate.currentIndexChanged.connect(lambda: self.cfg.put("accurate", self.accurate.currentData()))
        add(form, "Mode", self.accurate)
        self.skip = check("Skip silence", "skip_silence",
                          "Prevents made-up text in pauses. Turn it off if very quiet speech goes missing.")
        check("Save transcripts next to the files", "beside",
              "When off, transcripts go to the transcriptions folder of the program. "
              "Existing files are never overwritten: a number is added to the new name.")

        form = section("Recording")
        self.source = narrow(QComboBox())
        fill(self.source, [("Microphone and computer audio", "both"), ("Microphone only", "mic"),
                           ("Computer audio only", "desktop")], self.cfg["source"])
        self.source.currentIndexChanged.connect(self.source_changed)
        add(form, "Source", self.source)
        self.mic = narrow(QComboBox())
        self.mic.currentIndexChanged.connect(lambda: self.cfg.put("mic", self.mic.currentData() or ""))
        add(form, "Microphone", self.mic)
        self.speaker = narrow(QComboBox())
        self.speaker.currentIndexChanged.connect(lambda: self.cfg.put("speaker", self.speaker.currentData() or ""))
        add(form, "Computer audio", self.speaker)
        self.live_on = check("Show text while recording", "live",
                             "New text appears every 10 seconds. "
                             "When off, the recording is transcribed in full after you stop.")
        self.redo = check("Redo the whole recording when it ends", "redo",
                          "Live text is made in 10-second pieces, so sentences may break in two. After you stop, the whole "
                          "recording is transcribed again and the clean text replaces the draft.")
        self.redo.setEnabled(self.cfg["live"])
        self.live_on.toggled.connect(self.redo.setEnabled)  # без живого текста запись и так распознаётся целиком
        row = QHBoxLayout()
        self.rescan = QPushButton("Refresh devices")
        self.rescan.clicked.connect(self.refresh_sound)
        folder = QPushButton("Open recordings")
        folder.clicked.connect(lambda: open_path(paths.RECORDINGS))
        row.addWidget(self.rescan)
        row.addWidget(folder)
        row.addStretch()
        box.addLayout(row)
        box.addStretch()
        self.source_changed()
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(tab)
        return scroll

    def _text_panel(self):
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(8, 0, 0, 0)
        top = QHBoxLayout()
        self.title = QLabel("Transcript")
        top.addWidget(self.title, 1)
        self.timecodes = QCheckBox("Timestamps")
        self.timecodes.setChecked(self.cfg["timecodes"])
        self.timecodes.toggled.connect(self.timecodes_changed)
        top.addWidget(self.timecodes)
        box.addLayout(top)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText("The transcript will appear here")
        box.addWidget(self.text, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Save as:"))
        for f in export.FORMATS:
            check = QCheckBox(f.upper())
            check.setChecked(f in self.cfg["formats"])
            check.toggled.connect(lambda on, f=f: self.format_changed(f, on))
            row.addWidget(check)
        row.addStretch()
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        folder = QPushButton("Open transcripts")
        folder.clicked.connect(self.open_transcripts)
        row.addWidget(copy)
        row.addWidget(folder)
        box.addLayout(row)
        return panel

    # ---------- настройки ----------

    def refresh_models(self):
        have = self.known_models = models.installed()
        names = [f for f, _ in have]
        current = self.cfg["model"]
        if current not in names:
            current = models.PREFERRED if models.PREFERRED in names else (names[-1] if names else "")
            self.cfg.put("model", current)
        fill(self.model, [(t, f) for f, t in have] or [("No models", "")], current)

    def changeEvent(self, event):
        # модель могли положить в папку, пока окно было неактивно
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "known_models") \
                and models.installed() != self.known_models:
            self.refresh_models()
        super().changeEvent(event)

    def show_models(self):
        self.refresh_models()
        self.models_dialog.reload()
        self.models_dialog.show()
        self.models_dialog.raise_()

    def ask_model(self):
        self.show_models()
        self.models_dialog.suggest()

    def models_changed(self):
        self.refresh_models()
        if self.cfg["model"]:
            self.next_file()

    def _probe_gpus(self):
        self.bridge.gpus.emit(devices.find_gpus())

    def set_gpus(self, gpus):
        self.gpus, self.probing = gpus, False
        n = engine.pick_gpu("auto", gpus)
        name = next((g["name"] for g in gpus if g["index"] == n), "CPU")
        self.set_devices(f"Auto ({name})")
        self.next_file()

    def set_devices(self, auto):
        rows = [(auto, "auto"), ("CPU", "cpu")]
        rows += [(g["name"], f"gpu:{g['index']}") for g in self.gpus]
        fill(self.device, rows, self.cfg["device"])

    def refresh_sound(self):
        def work():
            try:
                self.bridge.sound.emit(*audio.list_devices(), "")
            except Exception as e:
                self.bridge.sound.emit([], [], str(e))
        self.rescan.setEnabled(False)
        threading.Thread(target=work, daemon=True).start()

    def set_sound(self, mics, speakers, error):
        fill(self.mic, [("Default", "")] + [(n, i) for i, n in mics], self.cfg["mic"])
        fill(self.speaker, [("Default", "")] + [(n, i) for i, n in speakers], self.cfg["speaker"])
        self.sound_error, self.no_mic = error, not mics
        self.check_sound()
        self.refresh_buttons()

    def check_sound(self):
        if not self.recorder:
            missing = self.no_mic and self.cfg["source"] != "desktop"
            self.record_warning.setText(self.sound_error or ("No microphone found" if missing else ""))

    def source_changed(self):
        value = self.source.currentData()
        self.cfg.put("source", value)
        self.mic.setEnabled(value != "desktop")
        self.speaker.setEnabled(value != "mic")
        self.record_source.setText(self.source.currentText())
        self.check_sound()

    def format_changed(self, fmt, on):
        chosen = set(self.cfg["formats"]) | {fmt} if on else set(self.cfg["formats"]) - {fmt}
        self.cfg.put("formats", [f for f in export.FORMATS if f in chosen])

    def busy(self):
        return bool(self.job or self.recorder or self.live)

    def refresh_buttons(self):
        can_start = self.rows("new", "wait", "stopped") and not (self.live or self.live_soon or self.probing)
        self.go.setText("Stop" if self.job else "Start")
        self._danger(self.go, bool(self.job))
        self.go.setEnabled(not self.stopping if self.job else bool(can_start))
        self.rec.setText("Stop recording" if self.recorder else
                         "Don't wait, transcribe later" if self.live else "Record")
        self.rec.setIcon(QIcon() if self.recorder or self.live else self.dot)
        self._danger(self.rec, bool(self.recorder))
        for w in (self.source, self.rescan, self.live_on):
            w.setEnabled(not self.recorder and not self.live)
        self.redo.setEnabled(self.live_on.isEnabled() and self.live_on.isChecked())
        kind = self.source.currentData()
        free = not self.recorder and not self.live
        self.mic.setEnabled(free and kind != "desktop")
        self.speaker.setEnabled(free and kind != "mic")
        keep_awake(self.busy())

    @staticmethod
    def _danger(button, on):
        if bool(button.property("danger")) != on:
            button.setProperty("danger", on)
            button.style().unpolish(button)
            button.style().polish(button)

    # ---------- текст ----------

    def show_segments(self, segments, title):
        self.segments = segments
        self.title.setText(title)
        text = export.timed(segments) if self.cfg["timecodes"] else export.plain(segments).rstrip("\n")
        self.text.setPlainText(text)
        self.paragraph = len(text) - text.rfind("\n") - 1  # append_segment продолжит этот же абзац

    def append_segment(self, seg):
        """Дописывает в конец, не сбивая выделение и прокрутку."""
        prev = self.segments[-1] if self.segments else None
        self.segments.append(seg)
        if self.cfg["timecodes"]:
            piece = export.timed([seg])
            self.paragraph = 0
        else:
            if not prev:
                self.paragraph = 0
                piece = seg[2]
            elif export.paragraph_break(prev, seg, self.paragraph):
                self.paragraph = 0
                piece = "\n\n" + seg[2]
            else:
                piece = " " + seg[2]
            self.paragraph += len(seg[2])
        bar = self.text.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        cursor = QTextCursor(self.text.document())
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(piece)
        if follow:
            bar.setValue(bar.maximum())

    paragraph = 0

    def tidy(self):
        """По ходу дела фразы с временем идут обрывками, в конце показываем их ровно."""
        if self.cfg["timecodes"]:
            bar = self.text.verticalScrollBar()
            at_end, place = bar.value() >= bar.maximum() - 4, bar.value()
            self.show_segments(self.segments, self.title.text())
            bar.setValue(bar.maximum() if at_end else place)

    def timecodes_changed(self, on):
        self.cfg.put("timecodes", on)
        self.show_segments(self.segments, self.title.text())

    def show_item(self, row):
        self.shown = row
        segments, title = row.segments, row.path.name
        if row.draft and not (row is self.item and segments):  # чистового текста ещё нет
            segments, title = row.draft.segments, f"{title} (draft)"
        if self.segments is not segments or self.title.text() != title:
            self.show_segments(segments, title)

    def add_segment(self, row, seg):
        """Очередная фраза этой строки."""
        if self.shown is not row:
            row.segments.append(seg)
            return
        if self.segments is not row.segments:  # на экране черновик, дальше показываем чистовой текст
            self.show_segments(row.segments, row.path.name)
        self.append_segment(seg)               # дописывает в тот же список

    def beside(self, source):
        """Папка исходного файла, если текст надо класть рядом с ним. Записей с микрофона это не касается."""
        folder = Path(source).parent if source and self.cfg["beside"] else paths.RECORDINGS
        return None if folder == paths.RECORDINGS else folder

    def save(self, segments, name, source=None):
        """Возвращает пути сохранённых файлов. Рядом с файлом писать нельзя (диск только для чтения,
        флешку вынули) - кладём в transcriptions, чтобы текст не пропал."""
        folder = self.beside(source)
        if folder:
            try:
                return self._write(folder, segments, name)
            except OSError:
                pass
        return self._write(paths.TRANSCRIPTS, segments, name)

    def _write(self, folder, segments, name):
        base = paths.unique(folder / f"{name}.txt", ["." + f for f in export.FORMATS])
        saved = []
        try:
            for fmt in self.cfg["formats"] or ["txt"]:
                path = base.with_name(f"{base.stem}.{fmt}")
                # "x": только новый файл, чужой не затрётся, даже если появился секунду назад
                with open(path, "x", encoding="utf-8-sig" if fmt == "txt" and paths.WINDOWS else "utf-8") as f:
                    saved.append(path)
                    f.write(export.FORMATS[fmt](segments))
        except Exception:
            for path in saved:  # не оставляем половину
                path.unlink(missing_ok=True)
            raise
        return saved

    def told(self, files, source=None):
        names = ", ".join(f.name for f in files)
        if files[0].parent != paths.TRANSCRIPTS:
            return f"{names} next to the file"
        return names + (" in the transcriptions folder, could not write next to the file" if self.beside(source) else "")

    def save_partial(self, segments, name, source=None):
        if segments:
            try:
                return self.save(list(segments), f"{name} (incomplete)", source)
            except OSError:
                pass
        return []

    def open_transcripts(self):
        text = self.transcript(self.shown) if self.shown else None
        open_path(text.parent if text else paths.TRANSCRIPTS)

    def transcript(self, row):
        """Файл с текстом этой строки: готовый или, пока идёт чистовой прогон, черновик."""
        files = [row.saved] if row.saved else []
        return next((f for f in files + list(row.draft.files if row.draft else []) if f.is_file()), None)

    def show_row(self, row):
        if path := self.transcript(row) or (row.path if row.path.is_file() else None):
            show_in_folder(path)

    def row_menu(self, row):
        text, source = self.transcript(row), row.path
        menu = QMenu(self)
        chosen = [r for r in {row, *self.queue.selectedItems()} if r.state in ("new", "stopped", "done", "error")]
        again = row.state in ("done", "error")
        menu.addAction("Transcribe again" if again else "Transcribe",
                       lambda: self.transcribe(chosen)).setEnabled(row in chosen)
        menu.addSeparator()

        def add(title, path, act):
            action = menu.addAction(title, lambda: act(path))
            action.setEnabled(bool(path) and path.is_file())
        add("Open transcript", text, open_path)
        add("Open file", source, open_path)
        menu.addSeparator()
        add("Show transcript in folder", text, show_in_folder)
        add("Show file in folder", source, show_in_folder)
        return menu

    def open_row_menu(self, point):
        if item := self.queue.itemAt(point):
            menu = self.row_menu(item)
            menu.exec(self.queue.viewport().mapToGlobal(point))
            menu.deleteLater()

    # ---------- очередь файлов ----------

    def rows(self, *states):
        every = (self.queue.topLevelItem(i) for i in range(self.queue.topLevelItemCount()))
        return [row for row in every if row.state in states]

    def add_files(self, files, start=False):
        """Папки просматриваются в фоне: они бывают огромными."""
        files = [Path(f) for f in files]
        folders = [f for f in files if f.is_dir()]
        if folders:
            self.file_status.setText("Looking for media files in the folder")
            threading.Thread(target=self._scan, args=(folders, start), daemon=True).start()
        added = [Row(f, "wait" if start or self.job else "new") for f in files if f not in folders]
        if added:
            self.queue.addTopLevelItems(added)
            self.tabs.setCurrentIndex(0)
        if start:
            self.next_file()
        self.refresh_buttons()

    def _scan(self, folders, start):
        found = []
        for folder in folders:
            for where, _, names in os.walk(folder):
                if self.closing:
                    return
                found += [os.path.join(where, n) for n in names if os.path.splitext(n)[1].lower() in MEDIA]
        self.bridge.found.emit(sorted(found), start)

    def folder_scanned(self, found, start):
        if not self.job:
            self.file_status.setText(f"Added {len(found)} files" if found else "No video or audio in this folder")
        self.add_files(found, start)

    def choose_files(self):
        pattern = " ".join("*" + e for e in sorted(MEDIA))
        folder = self.cfg["folder"]
        if not Path(folder or "?").is_dir():
            folder = QStandardPaths.writableLocation(QStandardPaths.MoviesLocation)
        files, _ = QFileDialog.getOpenFileNames(self, "Add files", folder,
                                                f"Video and audio ({pattern});;All files (*)",
                                                options=QFileDialog.HideNameFilterDetails)
        if files:
            self.cfg.put("folder", str(Path(files[0]).parent))
            self.add_files(files)

    def remove_files(self):
        for row in self.queue.selectedItems():
            if row.state not in ("run", "record"):
                self.remove_row(row)
        self.refresh_buttons()

    def remove_row(self, row):
        if self.shown is row:
            self.shown = None
            self.show_segments([], "Transcript")
        self.queue.takeTopLevelItem(self.queue.indexOfTopLevelItem(row))

    def toggle_queue(self):
        if self.job:
            self.stopping = "stopped"
            self.job.cancel()
            self.refresh_buttons()
        else:
            self.transcribe(self.rows("new", "stopped"))

    def transcribe(self, rows):
        for row in rows:
            row.mark("wait", "Waiting")
        self.next_file(follow=True)

    def next_file(self, follow=False):
        """Берёт в работу первую ждущую строку, если движок свободен. Звать можно в любой момент.
        follow: показать её текст. Иначе на экране остаётся то, что читает пользователь."""
        rows = self.rows("wait")
        if rows and not self.job:
            if self.live or self.live_soon:  # живой текст важнее, продолжит live_done
                self.file_status.setText("Files will be transcribed after the recording")
            elif self.probing:  # продолжит set_gpus
                self.file_status.setText("Checking the GPU")
            elif not self.cfg["model"]:  # продолжит models_changed
                self.file_status.setText("Download a model, then transcription will start")
                self.ask_model()
            else:
                self.start_file(rows[0], follow or not self.shown)
        self.refresh_buttons()

    def start_file(self, row, follow):
        self.item = row
        row.mark("run", "Running")
        row.segments = []
        if follow:
            self.queue.setCurrentItem(row)
        if follow or self.shown is row:
            self.show_item(row)
        self.started = time.monotonic()
        self.fraction = 0.0
        self.stage = ""
        self.pace_time, self.pace_from = self.started, None
        self.job = engine.FileJob(row.path, self.cfg, self.gpus, self)
        self.job.segment.connect(lambda seg: self.add_segment(row, seg))
        self.job.progress.connect(self.file_progress)
        self.job.status.connect(self.file_stage)
        self.job.restarted.connect(self.file_restarted)
        self.job.done.connect(self.file_done)
        self.job.start()

    def file_stage(self, text):
        self.stage = text
        if text == "Transcribing":  # прогноз считаем отсюда, без загрузки модели и поиска речи
            self.pace_time, self.pace_from = time.monotonic(), None
        self.file_status.setText(text)

    def file_progress(self, value):
        self.fraction = max(self.fraction, value)
        self.bar.setValue(int(self.fraction * 1000))
        self.item.setText(1, f"{int(self.fraction * 100)}%")
        left = ""
        if self.stage == "Transcribing":
            if self.pace_from is None:
                self.pace_from = self.fraction
            spent, passed = time.monotonic() - self.pace_time, self.fraction - self.pace_from
            if spent > 8 and passed > 0.01:
                left = f", about {export.clock(spent * (1 - self.fraction) / passed)} left"
        self.file_status.setText(self.stage + left)

    def file_restarted(self):
        self.fraction = 0.0
        self.bar.setValue(0)
        self.item.segments = []
        if self.shown is self.item:
            self.show_item(self.item)

    def file_done(self, segments, error):
        if self.closing:  # всё сохраняет closeEvent
            return
        job, row, stopping = self.job, self.item, self.stopping
        self.job, self.item, self.stopping = None, None, ""
        job.wait()
        job.deleteLater()
        if stopping == "stopped":  # Stop останавливает всю очередь, а не один файл
            for other in self.rows("wait"):
                other.mark("new", "Waiting")
        self.bar.setValue(0)
        watching, recording = self.shown is row, row.path.parent == paths.RECORDINGS
        try:
            state, text, message = self.file_outcome(row, segments, job.segments, error, stopping)
        except Exception as e:  # что бы ни случилось, очередь должна идти дальше
            log.exception("could not save the transcript of %s", row.path)
            state, text, message = "error", "Not saved", f"Could not save the transcript: {e}"
        row.mark(state, text, message)
        self.file_status.setText(message)
        if watching:
            self.show_item(row)  # чистового текста не вышло: вернётся черновик
            self.tidy()
        if recording and not self.recorder and not self.live:
            self.record_status.setText("")  # про чистовой прогон уже написано выше
        self.next_file(follow=watching and not recording)  # готовую запись с экрана не убираем

    def file_outcome(self, row, segments, partial, error, stopping):
        """Сохраняет то, что получилось. Возвращает (состояние, статус строки, сообщение)."""
        name = row.path.stem
        if segments is None:
            if stopping == "wait":
                return "wait", "Waiting", "Will continue after the recording"
            if row.draft:  # черновик полнее, чем недоделанный чистовик
                return "stopped", "Stopped", "Stopped. The draft text is kept"
            if files := self.save_partial(partial, name, row.path):
                row.saved = files[0]
                return "stopped", "Stopped", f"Stopped. Text so far is saved: {self.told(files, row.path)}"
            return "stopped", "Stopped", "Stopped"
        if error:
            return "error", "Error", error
        if not segments:
            return "done", "No speech", "No speech found. If it is quiet, turn off Skip silence."
        files = self.save(segments, name, row.path)
        row.saved = files[0]
        self.drop_draft(row)
        return "done", "Done", f"Done in {export.clock(time.monotonic() - self.started)}. " \
                               f"Saved: {self.told(files, row.path)}"

    def drop_draft(self, row):
        """Чистовой текст сохранён, черновик больше не нужен. Если его успели поправить руками, не трогаем."""
        draft, row.draft = row.draft, None
        for path, data in draft.files.items() if draft else ():
            try:
                if path.read_bytes() == data:
                    path.unlink()
            except OSError:
                pass

    # ---------- запись ----------

    def toggle_record(self):
        if self.recorder:
            self.rec.setEnabled(False)
            self.recorder.stop()
        elif self.live:
            self.rec.setEnabled(False)
            self.live.cancel()
        else:
            self.start_record()

    def start_record(self):
        live = self.live_on.isChecked() and bool(self.cfg["model"])
        if live and self.job and self.item.draft and not self.stopping:
            self.stopping = "wait"  # чистовой прогон прошлой записи уступает живому тексту новой
            self.job.cancel()
        self.live_soon = live and (not self.job or bool(self.stopping))
        path = paths.unique(paths.RECORDINGS / time.strftime("Recording %Y-%m-%d %H-%M.wav"))
        row = self.recording = Row(path, "record", "Recording")
        later = self.rows("run", "wait") if self.live_soon else self.rows("wait")
        self.queue.insertTopLevelItem(self.queue.indexOfTopLevelItem(later[0]) if later else
                                      self.queue.topLevelItemCount(), row)
        self.recorder = audio.Recorder(path, self.cfg["source"], self.cfg["mic"], self.cfg["speaker"], self)
        self.recorder.level.connect(lambda v: self.meter.setValue(int(min(1, v ** 0.5) * 100)))
        self.recorder.elapsed.connect(lambda s: self.clock.setText(export.clock(s)))
        self.recorder.warning.connect(self.record_warning.setText)
        self.recorder.done.connect(self.record_done)
        self.clock.setText("0:00:00")
        self.record_warning.setText("")
        self.recorder.start()
        if self.live_soon:
            self.queue.setCurrentItem(row)
            self.show_item(row)
            QTimer.singleShot(500, self.start_live)
        else:
            self.record_status.setText("Recording. The text will appear after you stop.")
        self.refresh_buttons()

    def start_live(self):
        """Ждёт, пока появится файл записи, найдутся видеокарты и остановится прошлый прогон."""
        if not self.live_soon:
            return
        if self.probing:  # без видеокарты весь текст считал бы процессор
            self.record_status.setText("Recording. Checking the GPU")
        if self.job or self.probing or not self.recording.path.exists():
            QTimer.singleShot(200, self.start_live)
            return
        self.live_soon = False
        row = self.recording
        self.live = engine.LiveJob(row.path, self.cfg, self.gpus, self)
        self.live.segment.connect(lambda seg: self.add_segment(row, seg))
        self.live.status.connect(self.record_status.setText)
        self.live.lag.connect(self.live_lag)
        self.live.done.connect(self.live_done)
        self.live.start()
        self.refresh_buttons()

    def live_lag(self, sec):
        if self.recorder:
            self.record_status.setText(f"Listening, text is {int(sec)} s behind" if sec > 30 else
                                       "Listening, new text every 10 seconds")
        else:
            self.record_status.setText(f"Finishing the last {int(sec)} s")

    def record_done(self, error):
        if self.closing:  # всё сохраняет closeEvent
            return
        self.recorder.wait()
        self.recorder.deleteLater()
        self.recorder = None
        self.live_soon = False
        self.rec.setEnabled(True)
        self.meter.setValue(0)
        self.check_sound()  # предупреждения этой записи больше не нужны
        if error:
            self.record_warning.setText(f"Recording failed: {error}")
        path = self.recording.path
        empty = not path.exists() or path.stat().st_size <= 44
        if empty:
            path.unlink(missing_ok=True)
        if self.live:
            self.recording.setText(1, "Finishing")
            self.live.cancel() if empty else self.live.finish()
            self.refresh_buttons()
        else:
            self.recording_ready(follow=True)

    def live_done(self, segments, error):
        if self.closing:  # всё сохраняет closeEvent
            return
        self.live.wait()
        self.live.deleteLater()
        self.live = None
        self.rec.setEnabled(True)
        row, redo = self.recording, self.cfg["redo"]
        if self.shown is row:
            self.tidy()
        if self.recorder:  # движок упал посреди записи, сама запись продолжается
            self.record_warning.setText(f"Live text stopped: {error} Recording continues and will be transcribed at the end.")
            self.refresh_buttons()
        elif segments is None or error:
            self.recording_ready()
        elif not segments and redo:
            self.recording_ready("No speech heard so far. Checking the whole recording")
        elif not segments:
            self.recording_over("No speech", "No speech heard. The audio is saved in the recordings folder.")
        else:
            try:
                files = self.save(segments, row.path.stem + (" (draft)" if redo else ""))
                row.draft = Draft(segments, {f: f.read_bytes() for f in files})
            except Exception as e:
                log.exception("could not save the live text of %s", row.path)
                self.record_warning.setText(f"Could not save the live text: {e}")
                row.draft = Draft(segments, {})
                return self.recording_ready()
            if redo:
                return self.recording_ready("Draft saved. Redoing the whole recording for a clean text")
            row.draft, row.saved = None, files[0]
            self.recording_over("Done", f"Saved: {self.told(files)}")

    def recording_ready(self, message="Recording saved and added to the queue", follow=False):
        """Готового текста у записи ещё нет: распознаём её целиком, как обычный файл."""
        row, self.recording = self.recording, None
        if row.path.exists():
            row.segments = []
            row.mark("wait", "Waiting")
            self.record_status.setText(message)
            if self.shown is row:
                self.show_item(row)
        else:  # ничего не записалось
            self.remove_row(row)
            self.record_status.setText("")
        self.next_file(follow)

    def recording_over(self, text, message):
        """Живой текст и есть окончательный."""
        row, self.recording = self.recording, None
        row.mark("done", text, message)
        self.record_status.setText(message)
        self.next_file()

    # ---------- окно ----------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        self.add_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def closeEvent(self, event):
        if self.busy():
            text = "Recording is in progress. Stop it and exit? The audio and the text so far will be saved." if self.recorder else \
                "Transcription is still running. Stop it and exit? The text so far will be saved."
            if QMessageBox.question(self, "Exit", text) != QMessageBox.Yes:
                return event.ignore()
        self.closing = True
        self.models_dialog.stop()
        for worker in (self.recorder, self.live, self.job):
            if worker:
                worker.stop() if worker is self.recorder else worker.cancel()
                worker.wait(20000)
        if self.recording:
            self.save_partial(self.live.segments if self.live else self.recording.segments, self.recording.path.stem)
        if self.job and not self.item.draft:
            self.save_partial(self.job.segments, self.item.path.stem, self.item.path)
        for row in self.rows("run", "wait", "stopped", "new", "error"):
            if row.draft and not row.draft.files:  # черновик не удалось сохранить сразу
                self.save_partial(row.draft.segments, row.path.stem)
        keep_awake(False)
        event.accept()
