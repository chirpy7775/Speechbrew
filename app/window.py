"""The program's window: file queue and recording."""
import logging
import os
import threading
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSplitter, QTabWidget, QVBoxLayout,
    QWidget)

import api
import audio
import devices
import export
import file_job
import live_job
import models
import paths
import warm_up
from api_tab import ApiTab
from engine import pick_gpu
from models_dialog import ModelsDialog
from progress import Progress
from queue_list import QueueList, Row
from saving import Draft, Saver
from settings import Settings
from settings_tab import SettingsTab
from transcript_panel import TranscriptPanel
from wav import HEADER
from widgets import Bar, Note, keep_awake, open_path, red_dot, set_danger

log = logging.getLogger("window")

MEDIA = {"." + e for e in (
    "mp3 wav m4a aac ogg oga opus flac wma amr aiff aif ac3 mka caf "
    "mp4 mkv avi mov webm wmv flv m4v mpg mpeg ts mts m2ts 3gp ogv vob").split()}

PREPARING = "Preparing the GPU. This takes a while only the first time"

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


class Window(QWidget):
    """There is one engine: it is busy either with a file (job) or with live text (live). Live text matters more.
    What to do next is always decided by next_file. API requests have their own engine, run by Api itself."""
    gpus_found = Signal(object)
    folder_scanned = Signal(object, bool)

    def __init__(self):
        super().__init__()
        self.cfg = Settings()
        self.saver = Saver(self.cfg)
        self.gpus, self.probing = [], True   # GPUs are still being looked for
        self.warm = None                     # the GPU is being prepared for its first work
        self.job = self.item = None          # the file being transcribed and its row
        self.stopping = ""                   # transcription is being stopped, the row will go to this state
        self.recorder = self.live = None     # recording and live text
        self.recording = None                # the recording's row until it is decided what to do with it next
        self.live_soon = False               # live text is waiting for the engine, do not give it to other files
        self.draft = None                    # the phrase of the recording still being said
        self.shown = None                    # the queue row whose text is shown
        self.dismissed = False               # the user deselected it, so the next file does not open its text by itself
        self.closing = False

        self.setWindowTitle(f"Speechbrew {paths.VERSION}")
        icon = Path(__file__).with_name("icon.png")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        self.resize(1040, 680)
        self.settings = SettingsTab(self.cfg)
        self.panel = TranscriptPanel(self.cfg)
        self.api = api.Api(self.cfg, lambda: None if self.probing or self.warm else self.gpus,
                           lambda: self.job or self.live, self)
        self.api_tab = ApiTab(self.cfg, self.api)
        self.models_dialog = ModelsDialog(self, lambda: self.busy() or self.api.busy())
        self._build()

        self.settings.models_asked.connect(self.show_models)
        self.settings.fast_asked.connect(self.ask_fast)
        self.settings.sound_changed.connect(self.check_sound)
        self.settings.engine_changed.connect(self.prepare_gpu)
        self.panel.folder_asked.connect(self.open_transcripts)
        self.models_dialog.changed.connect(self.models_changed)
        self.models_dialog.moved.connect(self.show_download)
        self.gpus_found.connect(self.set_gpus)
        self.folder_scanned.connect(self.add_found)
        self.check_sound()
        self.refresh_buttons()
        threading.Thread(target=lambda: self.gpus_found.emit(devices.find_gpus()), daemon=True).start()

    # ---------- layout ----------

    def _build(self):
        self.tabs = QTabWidget()
        self.tabs.addTab(self._queue_tab(), "Queue")
        self.tabs.addTab(self.settings, "Settings")
        self.tabs.addTab(self.api_tab, "API")
        split = QSplitter()
        split.addWidget(self.tabs)
        split.addWidget(self.panel)
        split.setSizes([430, 610])
        split.setChildrenCollapsible(False)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addWidget(split, 1)
        root.addWidget(self._download_strip())

    def _download_strip(self):
        """The Models window may be closed, so a model download is visible here too, on any tab."""
        self.loading = QWidget()
        box = QVBoxLayout(self.loading)
        box.setContentsMargins(0, 0, 0, 0)
        self.loading_bar = Bar(1000)
        box.addWidget(self.loading_bar)
        row = QHBoxLayout()
        self.loading_text = QLabel()
        self.loading_text.setWordWrap(True)
        row.addWidget(self.loading_text, 1)
        manage = QPushButton("Models…")
        manage.clicked.connect(self.show_models)
        row.addWidget(manage)
        box.addLayout(row)
        self.loading.hide()
        return self.loading

    def _queue_tab(self):
        tab = QWidget()
        box = QVBoxLayout(tab)
        hint = QLabel("Drop video, audio or a whole folder here")
        hint.setAlignment(Qt.AlignCenter)
        hint.setMinimumHeight(44)
        box.addWidget(hint)
        self.queue = QueueList()
        self.queue.row_chosen.connect(self.show_row)
        self.queue.transcribe_asked.connect(self.transcribe)
        box.addWidget(self.queue, 1)
        self.bar = Bar(1000)
        box.addWidget(self.bar)
        self.file_status = Note()
        box.addWidget(self.file_status)
        row = QHBoxLayout()
        add = QPushButton("Add…")
        add.clicked.connect(self.choose_files)
        remove = QPushButton("Remove")
        remove.setToolTip("Removes the row from the queue. Files stay on the disk.")
        remove.clicked.connect(self.remove_files)
        self.go = QPushButton("Start")
        self.go.setObjectName("main")
        self.go.clicked.connect(self.toggle_queue)
        row.addWidget(add)
        row.addWidget(remove)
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
        self.meter = Bar(100)
        row.addWidget(self.rec)
        row.addWidget(self.clock)
        row.addWidget(self.meter, 1)
        box.addLayout(row)
        self.record_source = QLabel()        # what exactly is recorded, so as not to record a lecture from the wrong source
        box.addWidget(self.record_source)
        self.record_status = Note()
        box.addWidget(self.record_status)
        self.record_warning = Note("warn")
        box.addWidget(self.record_warning)
        return tab

    # ---------- models, GPUs, sound ----------

    def changeEvent(self, event):
        # a model may have been put in the folder while the window was inactive
        if event.type() == QEvent.ActivationChange and self.isActiveWindow():
            self.settings.refresh_models()
        super().changeEvent(event)

    def show_models(self):
        self.settings.refresh_models()
        self.models_dialog.reload()
        self.models_dialog.show()
        self.models_dialog.raise_()
        self.hide_download()

    def show_download(self, text, fraction):
        going = bool(self.models_dialog.download)
        self.loading_text.setText(text)
        self.loading_bar.setValue(int(fraction * 1000))
        self.loading_bar.setVisible(fraction >= 0)
        self.loading.setVisible(going or not self.models_dialog.isVisible())  # the Models window tells how it ended
        if not going and fraction >= 0:  # an error stays until the Models window is opened
            QTimer.singleShot(10_000, self.hide_download)

    def hide_download(self):
        if not self.models_dialog.download:
            self.loading.hide()

    def ask_model(self):
        self.show_models()
        self.models_dialog.suggest()

    def ask_fast(self):
        """Nemotron was turned on but is not downloaded yet."""
        dialog = self.models_dialog
        if dialog.download and dialog.download.model is models.FAST:
            return
        if dialog.download:
            QMessageBox.information(self, "Nemotron", "Another model is being downloaded. "
                                    "Turn this on again when it is ready.")
        elif QMessageBox.question(self, "Nemotron", "This needs one more model, Nemotron. "
                                  f"Download {models.human(models.FAST.size)} now?") == QMessageBox.Yes:
            self.show_models()
            dialog.select(models.FAST.file)
            return dialog.toggle_download()
        self.settings.fast.setChecked(False)

    def models_changed(self):
        self.settings.refresh_models()
        self.settings.check_fast()
        self.prepare_gpu()
        if self.cfg["model"]:
            self.next_file()

    def set_gpus(self, gpus):
        self.gpus, self.probing = gpus, False
        self.settings.show_gpus(gpus)
        self.prepare_gpu()
        self.next_file()

    def prepare_gpu(self):
        """The GPU's first work with a new model starts slowly, so we do it in advance."""
        gpu = pick_gpu(self.cfg["device"], self.gpus)
        wanted = gpu is not None and self.cfg["model"] and warm_up.mark(self.cfg, gpu, self.gpus)
        if self.warm:
            if self.warm.mark != wanted:  # another one was chosen, gpu_prepared will continue
                self.warm.cancel()
        elif wanted and wanted not in self.cfg["prepared"] and not (self.busy() or self.api.busy() or self.closing):
            self.warm = warm_up.WarmUp(self.cfg, gpu, self.gpus, self)
            self.warm.done.connect(self.gpu_prepared)
            self.warm.start()
            self.file_status.setText(PREPARING)

    def gpu_prepared(self, finished):
        if self.closing:
            return
        self.warm.wait()
        self.warm.deleteLater()
        if finished:
            self.cfg.put("prepared", (self.cfg["prepared"] + [self.warm.mark])[-20:])
        self.warm = None
        if self.file_status.text() == PREPARING:
            self.file_status.setText("")
        self.prepare_gpu()
        self.next_file()

    def check_sound(self):
        self.record_source.setText(self.settings.source.currentText())
        if not self.recorder:
            self.record_warning.setText(self.settings.sound_problem())

    def busy(self):
        return bool(self.job or self.recorder or self.live)

    def refresh_buttons(self):
        can_start = self.queue.rows("new", "wait", "stopped") and not (self.live or self.live_soon or self.probing)
        self.go.setText("Stop" if self.job else "Start")
        set_danger(self.go, bool(self.job))
        self.go.setEnabled(not self.stopping if self.job else bool(can_start))
        self.rec.setText("Stop recording" if self.recorder else
                         "Don't wait, transcribe later" if self.live else "Record")
        self.rec.setIcon(QIcon() if self.recorder or self.live else self.dot)
        set_danger(self.rec, bool(self.recorder))
        self.settings.lock(bool(self.recorder or self.live))
        keep_awake(self.busy())

    # ---------- text ----------

    def show_row(self, row):
        self.shown, self.dismissed = row, row is None
        if row is None:
            self.panel.clear()
        elif row.draft and not (row is self.item and row.segments):  # there is no final text yet
            self.panel.show_segments(row.draft.segments, f"{row.path.name} (draft)")
        else:
            self.panel.show_segments(row.segments, row.path.name)
            self.panel.show_draft(self.draft if row is self.recording else None)

    def add_segment(self, row, seg):
        """The next phrase of this row."""
        if self.shown is row:
            self.panel.show_segments(row.segments, row.path.name)  # the draft may have been on the screen until now
            self.panel.append(seg)                                 # adds to the same list
        else:
            row.segments.append(seg)

    def open_transcripts(self):
        text = self.shown.transcript() if self.shown else None
        open_path(text.parent if text else paths.TRANSCRIPTS)

    # ---------- file queue ----------

    def add_files(self, files, start=False):
        """Folders are scanned in the background: they can be huge."""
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
        self.folder_scanned.emit(sorted(found), start)

    def add_found(self, found, start):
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
        self.queue.drop(row)

    def toggle_queue(self):
        if self.job:
            self.stopping = "stopped"
            self.job.cancel()
            self.refresh_buttons()
        else:
            self.transcribe(self.queue.rows("new", "stopped"))

    def transcribe(self, rows):
        for row in rows:
            row.mark("wait", "Waiting")
        self.dismissed = False
        self.next_file(follow=True)

    def next_file(self, follow=False):
        """Starts the first waiting row if the engine is free. Can be called at any time.
        follow: show its text. Otherwise the screen keeps what the user is reading."""
        rows = self.queue.rows("wait")
        if rows and not self.job:
            if self.live or self.live_soon:  # live text matters more, live_done will continue
                self.file_status.setText("Files will be transcribed after the recording")
            elif self.probing:  # set_gpus will continue
                self.file_status.setText("Checking the GPU")
            elif self.warm:  # gpu_prepared will continue
                self.file_status.setText(PREPARING)
            elif not self.cfg["model"]:  # models_changed will continue
                self.file_status.setText("Download a model, then transcription will start")
                self.ask_model()
            else:
                self.start_file(rows[0], follow or not (self.shown or self.dismissed))
        self.refresh_buttons()

    def start_file(self, row, follow):
        self.item = row
        row.mark("run", "Running")
        row.segments = []
        if follow:
            self.queue.setCurrentItem(row)
        if follow or self.shown is row:
            self.show_row(row)
        self.progress = Progress()
        self.job = file_job.FileJob(row.path, self.cfg, self.gpus, self)
        self.job.segment.connect(self.file_segment)
        self.job.progress.connect(self.file_progress)
        self.job.status.connect(self.file_stage)
        self.job.restarted.connect(self.file_restarted)
        self.job.done.connect(self.file_done)
        self.job.start()

    def file_segment(self, seg):
        self.add_segment(self.item, seg)

    def file_stage(self, text):
        self.progress.enter(text)
        self.file_status.setText(text)

    def file_progress(self, fraction):
        self.file_status.setText(self.progress.update(fraction))
        self.bar.setValue(int(self.progress.fraction * 1000))
        self.item.setText(1, f"{int(self.progress.fraction * 100)}%")

    def file_restarted(self):
        self.progress.fraction = 0.0
        self.bar.setValue(0)
        self.item.segments = []
        if self.shown is self.item:
            self.show_row(self.item)

    def file_done(self, segments, error):
        if self.closing:  # closeEvent saves everything
            return
        job, row, stopping = self.job, self.item, self.stopping
        self.job, self.item, self.stopping = None, None, ""
        job.wait()
        job.deleteLater()
        if stopping == "stopped":  # Stop stops the whole queue, not just one file
            for other in self.queue.rows("wait"):
                other.mark("new", "Waiting")
        self.bar.setValue(0)
        watching, recording = self.shown is row, row.path.parent == paths.RECORDINGS
        if segments:
            row.segments = segments  # the second listening adds phrases in the middle
        try:
            state, text, message = self.file_outcome(row, segments, job.segments, error, stopping)
        except Exception as e:  # whatever happens, the queue must go on
            log.exception("could not save the transcript of %s", row.path)
            state, text, message = "error", "Not saved", f"Could not save the transcript: {e}"
        row.mark(state, text, message)
        self.file_status.setText(message)
        if watching:
            self.show_row(row)  # no final text came out: the draft comes back
            self.panel.tidy()
        if recording and not self.recorder and not self.live:
            self.record_status.setText("")  # the final pass is already mentioned above
        self.next_file(follow=watching and not recording)  # a finished recording stays on the screen

    def file_outcome(self, row, segments, partial, error, stopping):
        """Saves what came out. Returns (state, row status, message)."""
        name = row.path.stem
        if segments is None:
            if stopping == "wait":
                return "wait", "Waiting", "Will continue after the recording"
            return "stopped", "Stopped", f"Stopped. {self.keep_partial(row, partial)}".strip()
        if error:
            return "error", "Error", f"{error} {self.keep_partial(row, partial)}".strip()
        if not segments and row.draft:
            return "done", "Draft only", "No speech found in the whole recording. The draft text is kept"
        if not segments:
            return "done", "No speech", "No speech found. If it is quiet, turn off Skip silence."
        files = self.saver.save(segments, name, row.path)
        row.saved = files[0]
        message = f"Done in {self.progress.spent()}. Saved: {self.saver.told(files, row.path)}"
        if row.draft and row.draft.much_longer_than(segments):
            message += ". The draft has more text, so it is kept too"
            if not row.draft.files:
                self.saver.save_partial(row.draft.segments, name)
        elif row.draft:
            row.draft.discard()
        row.draft = None
        return "done", "Done", message

    def keep_partial(self, row, partial):
        """The file was not transcribed to the end. Returns what became of the text."""
        if row.draft:  # the draft is more complete than the unfinished final text
            return "The draft text is kept"
        if files := self.saver.save_partial(partial, row.path.stem, row.path):
            row.saved = files[0]
            return f"Text so far is saved: {self.saver.told(files, row.path)}"
        return ""

    # ---------- recording ----------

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
        live = self.cfg["live"] and bool(self.cfg["model"])
        if live and self.job and self.item.draft and not self.stopping:
            self.stopping = "wait"  # the final pass of the previous recording gives way to the live text of the new one
            self.job.cancel()
        if self.warm:  # recording matters more, the GPU will get prepared on it
            self.warm.cancel()
        self.live_soon = live
        after_file = live and self.job and not self.stopping  # the file is finished first, live text starts right after it
        path = paths.unique(paths.RECORDINGS / time.strftime("Recording %Y-%m-%d %H-%M-%S.wav"))
        row = self.recording = Row(path, "record", "Recording")
        self.queue.put_before(("run", "wait") if live and not after_file else ("wait",), row)
        self.recorder = audio.Recorder(path, self.cfg["source"], self.cfg["mic"], self.cfg["speaker"], self)
        self.recorder.level.connect(self.record_level)
        self.recorder.elapsed.connect(self.record_time)
        self.recorder.warning.connect(self.record_warning.setText)
        self.recorder.done.connect(self.record_done)
        self.clock.setText("0:00:00")
        self.record_warning.setText("")
        self.recorder.start()
        if not live:
            self.record_status.setText("Recording. The text will appear after you stop.")
        elif after_file:
            self.record_status.setText("Recording. The text will start after the current file.")
        else:
            self.queue.setCurrentItem(row)
            self.show_row(row)
        if live:
            QTimer.singleShot(500, self.start_live)
        self.refresh_buttons()

    def record_level(self, peak):
        self.meter.setValue(int(min(1, peak ** 0.5) * 100))  # square root, so that quiet speech is visible too

    def record_time(self, sec):
        self.clock.setText(export.clock(sec))

    def start_live(self):
        """Waits until the recording file appears, the GPUs are found and the engine is free."""
        if not self.live_soon:
            return
        if self.probing:  # without a GPU the CPU would do all the text
            self.record_status.setText("Recording. Checking the GPU")
        if self.job or self.probing or self.warm or not self.recording.path.exists():
            QTimer.singleShot(200, self.start_live)
            return
        self.live_soon = False
        self.live = live_job.LiveJob(self.recording.path, self.cfg, self.gpus, self)
        self.live.segment.connect(self.live_segment)
        self.live.draft.connect(self.live_draft)
        self.live.status.connect(self.record_status.setText)
        self.live.lag.connect(self.live_lag)
        self.live.done.connect(self.live_done)
        self.live.start()
        self.refresh_buttons()

    def live_segment(self, seg):
        self.draft = None
        self.add_segment(self.recording, seg)

    def live_draft(self, seg):
        self.draft = seg
        if self.shown is self.recording:
            self.show_row(self.recording)

    def live_lag(self, sec):
        if self.recorder:
            self.record_status.setText(f"Listening, text is {int(sec)} s behind" if sec > 30 else "Listening")
        else:
            self.record_status.setText(f"Finishing the last {int(sec)} s")

    def record_done(self, error):
        if self.closing:  # closeEvent saves everything
            return
        self.recorder.wait()
        self.recorder.deleteLater()
        self.recorder = None
        self.live_soon = False
        self.rec.setEnabled(True)
        self.meter.setValue(0)
        self.check_sound()  # warnings of this recording are no longer needed
        if error:
            self.record_warning.setText(f"Recording failed: {error}")
        path = self.recording.path
        empty = not path.exists() or path.stat().st_size <= HEADER
        if empty:
            path.unlink(missing_ok=True)
        if self.live:
            self.recording.setText(1, "Finishing")
            if empty:
                self.live.cancel()
            else:
                self.live.finish()
            self.refresh_buttons()
        else:
            self.recording_ready(follow=True)

    def live_done(self, segments, error):
        if self.closing:  # closeEvent saves everything
            return
        self.live.wait()
        self.live.deleteLater()
        self.live = None
        self.live_draft(None)
        self.rec.setEnabled(True)
        row, redo = self.recording, self.cfg["redo"]
        if self.shown is row:
            self.panel.tidy()
        if self.recorder:  # the engine crashed during recording, the recording itself goes on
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
                files = self.saver.save(segments, row.path.stem + (" (draft)" if redo else ""))
                row.draft = Draft(segments, {f: f.read_bytes() for f in files})
            except Exception as e:
                log.exception("could not save the live text of %s", row.path)
                self.record_warning.setText(f"Could not save the live text: {e}")
                row.draft = Draft(segments)
                return self.recording_ready()
            if redo:
                return self.recording_ready("Draft saved. Redoing the whole recording for a clean text")
            row.draft, row.saved = None, files[0]
            self.recording_over("Done", f"Saved: {self.saver.told(files)}")

    def recording_ready(self, message="Recording saved and added to the queue", follow=False):
        """The recording has no finished text yet: transcribe it as a whole, like a regular file."""
        row, self.recording = self.recording, None
        if row.path.exists():
            row.segments = []
            row.mark("wait", "Waiting")
            self.record_status.setText(message)
            if self.shown is row:
                self.show_row(row)
        else:  # nothing was recorded
            self.remove_row(row)
            self.record_status.setText("")
        self.next_file(follow)

    def recording_over(self, text, message):
        """The live text is the final one."""
        row, self.recording = self.recording, None
        row.mark("done", text, message)
        self.record_status.setText(message)
        self.next_file()

    # ---------- window ----------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        self.add_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def closeEvent(self, event):
        if self.busy() or self.api.busy():
            text = "Transcription is still running. Stop it and exit? The text so far will be saved."
            if not self.busy():
                text = "Another program is waiting for its text from the API. Stop and exit?"
            if self.recorder:
                text = "Recording is in progress. Stop it and exit? The audio and the text so far will be saved."
            if QMessageBox.question(self, "Exit", text) != QMessageBox.Yes:
                return event.ignore()
        self.closing, self.live_soon = True, False
        self.models_dialog.stop()
        self.api.close()
        if self.recorder:
            self.recorder.stop()
            self.recorder.wait(20000)
        for job in (self.live, self.job, self.warm):
            if job:
                job.cancel()
                job.wait(20000)
        if self.recording:
            text = list(self.live.segments if self.live else self.recording.segments)
            self.saver.save_partial(text + [self.draft] * bool(self.draft), self.recording.path.stem)
        if self.job and not self.item.draft:
            self.saver.save_partial(self.job.segments, self.item.path.stem, self.item.path)
        for row in self.queue.rows("run", "wait", "stopped", "new", "error", "done"):
            if row.draft and not row.draft.files:  # the draft could not be saved right away
                self.saver.save_partial(row.draft.segments, row.path.stem)
        keep_awake(False)
        event.accept()
