import os
import subprocess
import threading
import time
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


SAVED = Qt.UserRole + 1      # файл с текстом этой строки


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
        self.job = self.item = None          # текущий файл
        self.recorder = self.live = None
        self.record_path = None
        self.segments = []                   # то, что показано справа
        self.shown = None                    # строка очереди, чей текст показан
        self.results = {}                    # id(строки) -> сегменты
        self.closing = False
        self.drafts = {}                     # запись -> (черновик живого текста, {файл: содержимое})
        self.resume = False                  # чистовой прогон уступил место новой записи
        self.sound_error, self.no_mic = "", False
        self.waits_for_model = None          # что запустить, когда скачается первая модель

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
        if self.waits_for_model and self.cfg["model"]:
            first, = self.waits_for_model
            self.next_file(first)

    def _probe_gpus(self):
        self.bridge.gpus.emit(devices.find_gpus())

    def set_gpus(self, gpus):
        self.gpus, self.probing = gpus, False
        n = engine.pick_gpu("auto", gpus)
        name = next((g["name"] for g in gpus if g["index"] == n), "CPU")
        self.set_devices(f"Auto ({name})")
        self.refresh_buttons()
        if getattr(self, "start_when_ready", False):
            self.start_when_ready = False
            self.next_file(self.start_first)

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
        waiting = any(self._state(i) in ("wait", "stopped") for i in range(self.queue.topLevelItemCount()))
        self.go.setText("Stop" if self.job else "Start")
        self._danger(self.go, bool(self.job))
        self.go.setEnabled(bool(self.job) or (waiting and not self.live and not self.probing))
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
        self.text.setPlainText((export.timed if self.cfg["timecodes"] else export.plain)(segments))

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

    def show_item(self, item):
        if self.live or self.recorder:
            return
        self.shown = item
        draft = self.drafts.get(item.data(0, Qt.UserRole))
        if draft and not (item is self.item and self.results[id(item)]):  # чистового текста ещё нет
            return self.show_segments(draft[0], f"{item.text(0)} (draft)")
        self.show_segments(self.results.setdefault(id(item), []), item.text(0))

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
        except OSError:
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

    def transcript(self, item):
        """Файл с текстом этой строки: готовый или, пока идёт чистовой прогон, черновик."""
        draft = self.drafts.get(item.data(0, Qt.UserRole))
        files = [Path(item.data(0, SAVED))] if item.data(0, SAVED) else []
        return next((f for f in files + list(draft[1] if draft else []) if f.is_file()), None)

    def show_row(self, item):
        source = Path(item.data(0, Qt.UserRole))
        if path := self.transcript(item) or (source if source.is_file() else None):
            show_in_folder(path)

    def row_menu(self, item):
        text, source = self.transcript(item), Path(item.data(0, Qt.UserRole))
        menu = QMenu(self)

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

    def _state(self, i):
        return self.queue.topLevelItem(i).data(1, Qt.UserRole)

    def add_files(self, files, start=False):
        """Возвращает первую добавленную строку. Папки просматриваются в фоне: они бывают огромными."""
        files = [Path(f) for f in files]
        folders = [f for f in files if f.is_dir()]
        if folders:
            self.file_status.setText("Looking for media files in the folder")
            threading.Thread(target=self._scan, args=(folders, start), daemon=True).start()
        added = None
        for p in files:
            if p in folders:
                continue
            item = QTreeWidgetItem([p.name, "Waiting"])
            item.setToolTip(0, str(p))
            item.setData(0, Qt.UserRole, str(p))
            item.setData(1, Qt.UserRole, "wait")
            self.queue.addTopLevelItem(item)
            added = added or item
        if added and not self.live and not self.recorder:
            self.tabs.setCurrentIndex(0)
        self.refresh_buttons()
        if start and added and not self.job and not self.live:
            self.next_file(added)
        return added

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
        for item in self.queue.selectedItems():
            if item is not self.item:
                self.results.pop(id(item), None)
                if self.shown is item:
                    self.shown = None
                    self.show_segments([], "Transcript")
                self.queue.takeTopLevelItem(self.queue.indexOfTopLevelItem(item))
        self.refresh_buttons()

    def toggle_queue(self):
        if self.job:
            self.go.setEnabled(False)
            self.job.cancel()
        else:
            for i in range(self.queue.topLevelItemCount()):
                if self._state(i) == "stopped":
                    self.queue.topLevelItem(i).setData(1, Qt.UserRole, "wait")
            self.next_file()

    def next_file(self, first=None, follow=True):
        """follow: показать текст этого файла. Иначе на экране остаётся то, что читает пользователь."""
        if self.job or self.live:
            return
        if self.probing:  # видеокарты ещё ищутся, начнём сразу после
            self.start_when_ready = True
            self.start_first = first
            self.file_status.setText("Checking the GPU")
            return
        rows = [self.queue.topLevelItem(i) for i in range(self.queue.topLevelItemCount()) if self._state(i) == "wait"]
        if not rows:
            self.refresh_buttons()
            return
        if not self.cfg["model"]:
            self.waits_for_model = (first,)
            self.file_status.setText("Download a model, then transcription will start")
            self.ask_model()
            self.refresh_buttons()
            return
        self.waits_for_model = None
        self.resume = False
        item = self.item = first if first in rows else rows[0]
        item.setData(1, Qt.UserRole, "run")
        item.setText(1, "Running")
        self.results[id(item)] = []
        if follow and not self.recorder:
            self.queue.setCurrentItem(item)
            self.show_item(item)
        self.started = time.monotonic()
        self.fraction = 0.0
        self.stage = ""
        self.pace_time, self.pace_from = self.started, None
        self.job = engine.FileJob(item.data(0, Qt.UserRole), self.cfg, self.gpus, self)
        self.job.segment.connect(self.file_segment)
        self.job.progress.connect(self.file_progress)
        self.job.status.connect(self.file_stage)
        self.job.restarted.connect(self.file_restarted)
        self.job.done.connect(self.file_done)
        self.job.start()
        self.refresh_buttons()

    def file_segment(self, seg):
        text = self.results[id(self.item)]
        if self.shown is self.item:
            if self.segments is not text:  # на экране черновик, дальше показываем чистовой текст
                self.show_segments(text, self.item.text(0))
            self.append_segment(seg)       # дописывает в тот же список
        else:
            text.append(seg)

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
        self.results[id(self.item)].clear()
        if self.shown is self.item:
            self.show_item(self.item)

    def file_done(self, segments, error):
        if self.closing:  # всё сохраняет closeEvent
            return
        self.job.wait()
        partial = self.job.segments
        source = self.item.data(0, Qt.UserRole)
        item, self.item, self.job = self.item, None, None
        recording, watching = Path(source).parent == paths.RECORDINGS, self.shown is item
        if watching:
            self.tidy()
        self.bar.setValue(0)
        cancelled = segments is None
        if cancelled:
            state, text, message = "stopped", "Stopped", "Stopped"
            if self.resume:
                state, text, message = "wait", "Waiting", "Will continue after the recording"
            elif source in self.drafts:  # черновик полнее, чем недоделанный чистовик
                message = "Stopped. The draft text is kept"
            elif files := self.save_partial(partial, Path(source).stem, source):
                item.setData(0, SAVED, str(files[0]))
                message = f"Stopped. Text so far is saved: {self.told(files, source)}"
        elif error:
            state, text, message = "error", "Error", error
        elif not segments:
            state, text, message = "done", "No speech", "No speech found. If it is quiet, turn off Skip silence."
        else:
            try:
                files = self.save(segments, Path(source).stem, source)
                item.setData(0, SAVED, str(files[0]))
                if source in self.drafts:
                    self.drop_draft(source)
                state, text = "done", "Done"
                message = f"Done in {export.clock(time.monotonic() - self.started)}. Saved: {self.told(files, source)}"
            except OSError as e:
                state, text, message = "error", "Not saved", f"Could not save the transcript: {e}"
        item.setData(1, Qt.UserRole, state)
        item.setText(1, text)
        item.setToolTip(1, message)
        self.file_status.setText(message)
        if watching and source in self.drafts:  # чистового текста не вышло, возвращаем черновик
            self.show_item(item)
        if recording and not self.recorder and not self.live:
            self.record_status.setText("")  # про чистовой прогон уже написано выше
        if not cancelled and not self.closing and not self.resume:
            self.next_file(follow=watching and not recording)  # готовую запись с экрана не убираем
        self.refresh_buttons()
        self.resume_queue()

    def drop_draft(self, source):
        """Чистовой текст сохранён, черновик больше не нужен. Если его успели поправить руками, не трогаем."""
        for path, data in self.drafts.pop(source)[1].items():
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
        self.record_path = paths.unique(paths.RECORDINGS / time.strftime("Recording %Y-%m-%d %H-%M.wav"))
        self.recorder = audio.Recorder(self.record_path, self.cfg["source"], self.cfg["mic"],
                                       self.cfg["speaker"], self)
        self.recorder.level.connect(lambda v: self.meter.setValue(int(min(1, v ** 0.5) * 100)))
        self.recorder.elapsed.connect(lambda s: self.clock.setText(export.clock(s)))
        self.recorder.warning.connect(self.record_warning.setText)
        self.recorder.done.connect(self.record_done)
        self.clock.setText("0:00:00")
        self.record_warning.setText("")
        self.recorder.start()
        self.live_failed = ""
        if self.job and self.live_on.isChecked() and self.item.data(0, Qt.UserRole) in self.drafts:
            self.resume = True  # живой текст новой записи важнее, чистовой прогон прошлой продолжим потом
            self.job.cancel()
        if self.live_on.isChecked() and (self.resume or not self.job) and self.cfg["model"]:
            self.shown = None
            self.show_segments([], self.record_path.stem)
            QTimer.singleShot(500, self.start_live)  # файл уже создан
        else:
            self.record_status.setText("Recording. The text will appear after you stop.")
        self.refresh_buttons()

    def start_live(self):
        if not self.recorder or self.live or (self.job and not self.resume):
            return
        if self.job:  # прошлая запись ещё останавливается
            QTimer.singleShot(200, self.start_live)
            return
        if self.probing or not self.record_path.exists():  # без видеокарты весь текст считал бы процессор
            self.record_status.setText("Recording. Checking the GPU")
            QTimer.singleShot(200, self.start_live)
            return
        self.live = engine.LiveJob(self.record_path, self.cfg, self.gpus, self)
        self.live.segment.connect(self.append_segment)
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
        self.recorder = None
        self.meter.setValue(0)
        if error:
            self.record_warning.setText(f"Recording failed: {error}")
        empty = not self.record_path.exists() or self.record_path.stat().st_size <= 44
        if empty:
            self.record_path.unlink(missing_ok=True)
        if self.live:
            self.live.cancel() if empty else self.live.finish()
        elif not empty:
            self.queue_recording()
        else:
            self.record_status.setText("")
        self.rec.setEnabled(True)
        self.refresh_buttons()
        self.resume_queue()

    def resume_queue(self):
        if self.resume and not self.recorder and not self.live and not self.job:
            self.resume = False
            self.next_file(follow=self.shown is None)

    def live_done(self, segments, error):
        if self.closing:  # всё сохраняет closeEvent
            return
        self.live.wait()
        self.live = None
        self.tidy()
        if self.recorder:  # движок упал посреди записи, сама запись продолжается
            self.live_failed = error
            self.record_warning.setText(f"Live text stopped: {error} Recording continues and will be transcribed at the end.")
        elif not self.record_path.exists():
            self.record_status.setText("")
        elif segments is None or error:
            self.queue_recording()
        elif segments:
            try:
                redo = self.cfg["redo"]
                files = self.save(segments, self.record_path.stem + (" (draft)" if redo else ""))
                if redo:
                    self.drafts[str(self.record_path)] = list(segments), {f: f.read_bytes() for f in files}
                    self.queue_recording()
                    self.record_status.setText("Draft saved. Redoing the whole recording for a clean text")
                else:
                    item = self.add_files([self.record_path])
                    item.setData(0, SAVED, str(files[0]))
                    item.setData(1, Qt.UserRole, "done")
                    item.setText(1, "Done")
                    self.results[id(item)] = list(segments)
                    self.queue.setCurrentItem(item)
                    self.record_status.setText(f"Saved: {self.told(files)}")
            except OSError as e:
                self.record_warning.setText(f"Could not save the transcript: {e}")
        else:
            self.record_status.setText("No speech heard. The audio is saved in the recordings folder.")
        self.rec.setEnabled(True)
        self.refresh_buttons()
        self.resume_queue()

    def queue_recording(self):
        """Запись распознаётся целиком, как обычный файл."""
        self.record_status.setText("Recording saved and added to the queue")
        if not self.closing:
            self.add_files([self.record_path], start=True)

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
        if self.live:
            self.save_partial(self.live.segments, self.record_path.stem)
        source = self.item.data(0, Qt.UserRole) if self.job else None
        if source and source not in self.drafts:
            self.save_partial(self.job.segments, Path(source).stem, source)
        keep_awake(False)
        event.accept()
