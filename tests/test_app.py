import contextlib
import hashlib
import io
import itertools
import json
import re
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import common
from common import HOME, audio, np, paths, spin, until
from PySide6.QtCore import QEvent, QPoint, Qt, QThread, Signal
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import QAbstractButton, QLabel, QMessageBox

import devices
import engine
import export
import fast_draft
import file_job
import keeper
import live_job
import models
import queue_list
import wav
import whisper_server
import window

GPU = [{"index": 0, "name": "Test GPU", "discrete": True}]


HEARD = (0, 1, "Первая фраза."), (1, 2, "Вторая фраза.")
CFG = {"model": "m", "language": "ru", "accurate": True, "skip_silence": True, "device": "auto"}


class FakeRecorder(QThread):
    level, elapsed, warning, done = Signal(float), Signal(float), Signal(str), Signal(str)

    def __init__(self, path, *args):
        super().__init__(args[-1])
        self.path, self.stopped = path, False

    def stop(self):
        self.stopped = True

    def run(self):
        wav = audio.WavFile(self.path)
        while not self.stopped:
            wav.write(np.full(1600, 5000, np.int16))
            self.elapsed.emit(65)
            time.sleep(.02)
        wav.close()
        self.done.emit("")


class FakeJob(QThread):
    """Stands in for FileJob and LiveJob: gives two phrases and waits."""
    segment, progress, status = Signal(object), Signal(float), Signal(str)
    draft = Signal(object)
    lag, done = Signal(float), Signal(object, str)
    made, hold = [], True
    heard, clean = HEARD, None  # what the first pass hears and what all later ones hear (None - the same)

    def __init__(self, source, cfg, keeper, parent):
        super().__init__(parent)
        self.source, self.segments, self.end, self.error = Path(source), [], None, ""
        self.paused = False
        self.words = FakeJob.heard if FakeJob.clean is None or not FakeJob.made else FakeJob.clean
        FakeJob.made.append(self)

    def cancel(self):
        self.end = "cancel"

    def finish(self):
        self.end = "finish"

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def run(self):
        for seg in self.words:
            self.segments.append(seg)
            self.segment.emit(seg)
        while (FakeJob.hold or self.paused) and not self.end:
            time.sleep(.02)
        self.done.emit(None if self.end == "cancel" else [] if self.error else self.segments, self.error)


class FakeServer:
    """Replaces the engine with the model: loads at once, but can take its time or fail on some GPU (None - on the CPU)."""
    made, hold, broken = [], False, ()

    def __init__(self, cfg, gpus):
        self.cfg, self.gpus, self.gpu, self.language, self.stopped = dict(cfg), gpus, None, "ru", False

    def start(self, gpu):
        self.gpu = gpu
        FakeServer.made.append((self.cfg["model"], gpu))
        while FakeServer.hold and not self.stopped:
            time.sleep(.02)
        if self.stopped:
            raise engine.Cancelled
        if gpu in FakeServer.broken:
            raise engine.Failure("Out of memory.")
        return self

    def stop(self):
        self.stopped = True

    def alive(self):
        return not self.stopped


class FakeDownload(QThread):
    """Replaces model download: puts the file in place at once or reports an error."""
    progress, done = Signal(str, float), Signal(str)
    error, hold = "", False

    def __init__(self, model, parent):
        super().__init__(parent)
        self.model = model

    def run(self):
        self.progress.emit("Half of it", .5)
        while FakeDownload.hold:
            time.sleep(.02)
        if not self.error:
            (paths.MODELS / self.model.file).write_bytes(b"x")
        self.done.emit(self.error)


class FakeNemo(threading.Thread):
    """Replaces the Nemotron engine: answers every half second of audio with a word, which is the time in the recording."""

    def __init__(self, until=1e9):
        super().__init__(daemon=True)
        self.server, self.until, self.asked = socket.create_server(("127.0.0.1", 0)), until, []
        self.port = self.server.getsockname()[1]
        self.start()

    def run(self):
        s, _ = self.server.accept()
        with self.server, s, s.makefile("rb") as f:
            def say(**event):
                data = json.dumps(event).encode()
                s.sendall(b"\x81\x7e" + len(data).to_bytes(2, "big") + data)
            while f.readline() not in (b"\r\n", b""):
                pass
            s.sendall(b"HTTP/1.1 101 Switching Protocols\r\n\r\n")
            heard = told = 0
            while len(head := f.read(2)) == 2 and heard < self.until * 32000:
                n = head[1] & 127
                data = f.read((int.from_bytes(f.read(2), "big") if n == 126 else n) + 4)[4:]
                if head[0] & 15 == 1:
                    self.asked.append(json.loads(data))
                    if self.asked[-1]["type"].endswith("clear"):
                        heard = told = 0
                        say(type="input_audio_buffer.cleared")
                    continue
                heard += len(data)
                while told + 16000 <= heard:
                    told += 16000
                    say(type=fast_draft.EVENT + "delta", delta=f" {told / 32000}", audio_processed=told / 32000)


class App(unittest.TestCase):
    def setUp(self):
        self.saved = audio.Recorder, file_job.FileJob, live_job.LiveJob, devices.find_gpus, QMessageBox.question
        audio.Recorder, file_job.FileJob, live_job.LiveJob = FakeRecorder, FakeJob, FakeJob
        real, keeper.WhisperServer = keeper.WhisperServer, FakeServer
        self.addCleanup(setattr, keeper, "WhisperServer", real)
        FakeServer.made, FakeServer.hold, FakeServer.broken = [], False, ()
        devices.find_gpus = lambda: GPU
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        FakeJob.made, FakeJob.hold, FakeJob.heard, FakeJob.clean = [], True, HEARD, None
        (paths.MODELS / "ggml-small-q5_1.bin").write_bytes(b"x")
        self.lesson = HOME / "занятие"
        self.lesson.mkdir(exist_ok=True)
        for folder in (paths.TRANSCRIPTS, paths.RECORDINGS, self.lesson):
            for f in folder.iterdir():
                f.unlink()
        (paths.DATA / "settings.json").unlink(missing_ok=True)

    def tearDown(self):
        self.w.close()
        spin(50)
        audio.Recorder, file_job.FileJob, live_job.LiveJob, devices.find_gpus, QMessageBox.question = self.saved

    def window(self, ready=True):
        self.w = window.Window()
        self.w.show()
        if ready:
            self.assertTrue(until(self.w.keeper.ready, 5))
        return self.w

    def texts(self, folder=paths.TRANSCRIPTS):
        return sorted(p.name for p in folder.iterdir())

    def test_closing_keeps_live_text(self):
        w = self.window()
        w.start_record()
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.close()
        spin(200)
        name = w.recording.path.stem
        self.assertEqual(self.texts(), [f"{name} (incomplete).srt", f"{name} (incomplete).txt"])
        self.assertIn("Вторая", (paths.TRANSCRIPTS / self.texts()[1]).read_text("utf-8-sig"))

    def test_stopping_keeps_text_and_file_can_restart(self):
        w = self.window()
        w.add_files([self.lesson / "lecture.mp3"], start=True)
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.toggle_queue()
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.texts(self.lesson), ["lecture (incomplete).srt", "lecture (incomplete).txt"])
        FakeJob.hold = False
        w.toggle_queue()
        self.assertTrue(until(lambda: "lecture.txt" in self.texts(self.lesson), 5))

    def transcribe(self, w, *files):
        FakeJob.hold = False
        w.add_files(files, start=True)
        spin(100)
        self.assertTrue(until(lambda: not w.job, 5))

    def test_text_is_saved_next_to_the_file_and_nothing_is_overwritten(self):
        video = self.lesson / "Лекция.mp4"
        video.write_bytes(b"video")
        (self.lesson / "Лекция.srt").write_text("чужие субтитры", "utf-8")
        w = self.window()
        self.transcribe(w, video)
        self.transcribe(w, video)
        self.assertEqual(self.texts(self.lesson), sorted([
            "Лекция.mp4", "Лекция.srt", "Лекция (2).srt", "Лекция (2).txt", "Лекция (3).srt", "Лекция (3).txt"]))
        self.assertEqual((self.lesson / "Лекция.srt").read_text("utf-8"), "чужие субтитры")
        self.assertEqual(video.read_bytes(), b"video")
        self.assertEqual(self.texts(), [])
        self.assertIn("next to the file", w.file_status.text())

    def test_row_opens_its_transcript_and_file(self):
        video = self.lesson / "Лекция.mp4"
        video.write_bytes(b"video")
        w = self.window()
        w.add_files([video])
        row, opened, saved = w.queue.topLevelItem(0), [], (queue_list.open_path, queue_list.show_in_folder)
        queue_list.open_path = lambda p: opened.append(("open", p.name))
        queue_list.show_in_folder = lambda p: opened.append(("show", p.name))
        actions = lambda: [a for a in w.queue.menu(row).actions() if not a.isSeparator()]
        try:
            self.assertEqual([a.isEnabled() for a in actions()], [True, False, True, False, True])  # there is no text yet
            w.queue.show_file(row)
            FakeJob.hold = False
            self.assertEqual(actions()[0].text(), "Transcribe")
            actions()[0].trigger()
            spin(100)
            self.assertTrue(until(lambda: not w.job, 5))
            w.queue.itemDoubleClicked.emit(row, 0)
            self.assertEqual(actions()[0].text(), "Transcribe again")
            for a in actions()[1:]:
                self.assertTrue(a.isEnabled())
                a.trigger()
        finally:
            queue_list.open_path, queue_list.show_in_folder = saved
        self.assertEqual(opened, [("show", "Лекция.mp4"), ("show", "Лекция.txt"), ("open", "Лекция.txt"),
                                  ("open", "Лекция.mp4"), ("show", "Лекция.txt"), ("show", "Лекция.mp4")])

    def test_option_off_uses_the_transcriptions_folder(self):
        w = self.window()
        w.cfg.put("beside", False)
        self.transcribe(w, self.lesson / "a.mp4")
        self.assertEqual((self.texts(), self.texts(self.lesson)), (["a.srt", "a.txt"], []))

    def test_unwritable_folder_falls_back(self):
        w = self.window()
        self.transcribe(w, HOME / "вынутая флешка" / "a.mp4")
        self.assertEqual(self.texts(), ["a.srt", "a.txt"])
        self.assertIn("could not write next to the file", w.file_status.text())

    def test_failed_save_leaves_no_half(self):
        w = self.window()
        srt, export.FORMATS["srt"] = export.FORMATS["srt"], lambda s: (_ for _ in ()).throw(OSError("disk full"))
        try:
            self.transcribe(w, self.lesson / "a.mp4")
        finally:
            export.FORMATS["srt"] = srt
        self.assertEqual((self.texts(), self.texts(self.lesson)), ([], []))
        self.assertIn("Could not save", w.file_status.text())

    def dictate(self, w):
        """Records a note with live text up to the start of the final pass."""
        w.start_record()
        self.assertTrue(until(lambda: w.live and len(w.panel.segments) == 2, 5))
        name = w.recording.path.stem
        w.toggle_record()
        self.assertTrue(until(lambda: w.job, 5))
        return name

    def test_clean_text_replaces_the_draft(self):
        w = self.window()
        name = self.dictate(w)
        self.assertEqual(self.texts(), [f"{name} (draft).srt", f"{name} (draft).txt"])
        self.assertEqual(w.item.transcript().name, f"{name} (draft).txt")
        FakeJob.hold = False
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.texts(), [f"{name}.srt", f"{name}.txt"])
        self.assertNotIn("(draft)", w.panel.title.text())
        self.assertEqual(w.shown.transcript().name, f"{name}.txt")
        self.assertEqual(len(w.panel.segments), 2)

    def test_poor_clean_text_does_not_replace_the_draft(self):
        for found, status in (((), "Draft only"), (((0, 1, "Да."),), "Done")):
            with self.subTest(status):
                FakeJob.made, FakeJob.hold, FakeJob.clean = [], True, found
                w = self.window()
                name = self.dictate(w)
                FakeJob.hold = False
                self.assertTrue(until(lambda: not w.job, 5))
                draft, clean = [f"{name} (draft).srt", f"{name} (draft).txt"], [f"{name}.srt", f"{name}.txt"]
                self.assertEqual(self.texts(), draft + (clean if found else []))
                self.assertEqual(w.queue.topLevelItem(0).text(1), status)
                self.assertIn("draft", w.file_status.text().lower())
                w.close()
                for f in (*paths.TRANSCRIPTS.iterdir(), *paths.RECORDINGS.iterdir()):
                    f.unlink()

    def test_clean_text_is_shown_while_it_is_made(self):
        FakeJob.clean = ()
        w = self.window()
        name = self.dictate(w)
        self.assertEqual(w.panel.title.text(), f"{name}.wav (draft)")
        self.assertIn("Первая", w.panel.text.toPlainText())
        w.job.segment.emit((0, 1, "Чистая фраза."))
        spin(50)
        self.assertEqual((w.panel.title.text(), w.panel.text.toPlainText()), (f"{name}.wav", "Чистая фраза."))
        w.job.segment.emit((1, 2, "И ещё одна."))
        spin(50)
        self.assertEqual(w.panel.text.toPlainText(), "Чистая фраза. И ещё одна.")
        w.toggle_queue()  # the pass is stopped, the full text is only in the draft
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(w.panel.title.text(), f"{name}.wav (draft)")
        self.assertIn("Первая", w.panel.text.toPlainText())

    def test_unfinished_phrase_is_grey_and_corrected(self):
        w = self.window()
        w.start_record()
        self.assertTrue(until(lambda: w.live and len(w.panel.segments) == 2, 5))
        ready = w.panel.text.toPlainText()

        def say(text):
            w.live.draft.emit((2, 3, text) if text else None)
            spin(50)
            return w.panel.text.toPlainText()

        def colour(place):
            cursor = w.panel.text.textCursor()
            cursor.setPosition(place)
            return cursor.charFormat().foreground().color().name(QColor.HexArgb)
        self.assertEqual(say("Привет, меня"), ready + " Привет, меня")
        self.assertEqual(say("Привет, меняю работу"), ready + " Привет, меняю работу")
        self.assertNotEqual(colour(len(ready)), colour(len(ready) + 3))
        w.panel.timecodes.setChecked(True)
        self.assertTrue(w.panel.text.toPlainText().endswith("\nПривет, меняю работу"))
        w.panel.timecodes.setChecked(False)
        self.assertEqual(w.panel.text.toPlainText(), ready + " Привет, меняю работу")

        w.add_files([self.lesson / "1.mp3"])  # go to another row and come back
        w.queue.setCurrentItem(w.queue.topLevelItem(1))
        self.assertEqual(say("Привет, меняю работу на"), "")
        w.queue.setCurrentItem(w.recording)
        self.assertEqual(w.panel.text.toPlainText(), ready + " Привет, меняю работу на")
        w.live.segment.emit((2, 3, "Привет! Меняю работу."))
        spin(50)
        self.assertEqual(w.panel.text.toPlainText(), ready + " Привет! Меняю работу.")
        self.assertEqual(colour(len(ready)), colour(len(ready) + 3))
        say("Ещё")
        w.toggle_record()
        self.assertTrue(until(lambda: w.job, 5))
        self.assertNotIn("Ещё", w.panel.text.toPlainText())

    def test_unfinished_phrase_is_saved_on_exit(self):
        w = self.window()
        w.start_record()
        self.assertTrue(until(lambda: w.live and len(w.panel.segments) == 2, 5))
        w.live.draft.emit((2, 3, "Недосказанное"))
        spin(50)
        QMessageBox.question = lambda *_: QMessageBox.Yes
        w.close()
        text = next(f for f in paths.TRANSCRIPTS.iterdir() if f.suffix == ".txt").read_text("utf-8-sig")
        self.assertTrue(text.strip().endswith("Недосказанное"), text)

    def test_finished_recording_stays_on_screen(self):
        w = self.window()
        name = self.dictate(w)
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"])  # the engine is already running, the files come next
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(self.texts(self.lesson)) == 4 and not w.job, 8))
        self.assertEqual((w.panel.title.text(), len(w.panel.segments)), (f"{name}.wav", 2))
        self.assertEqual(w.queue.currentItem().text(0), f"{name}.wav")

    def test_stopped_or_edited_draft_is_kept(self):
        w = self.window()
        name = self.dictate(w)
        w.toggle_queue()
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.texts(), [f"{name} (draft).srt", f"{name} (draft).txt"])
        (paths.TRANSCRIPTS / f"{name} (draft).txt").write_text("мои правки", "utf-8")
        FakeJob.hold = False
        w.toggle_queue()
        spin(100)
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.texts(), [f"{name} (draft).txt", f"{name}.srt", f"{name}.txt"])

    def test_new_recording_goes_before_the_clean_pass(self):
        w = self.window()
        self.dictate(w)
        first, job = w.item, w.job
        w.start_record()
        self.assertTrue(until(lambda: w.live, 5))
        self.assertEqual((w.job, job.paused, first.text(1)), (None, True, "Paused, 0%"))
        w.toggle_record()
        self.assertTrue(until(lambda: not w.live and w.job, 5))
        self.assertIsNot(w.item, first)  # the newest recording is finished first
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(self.texts()) == 4 and not w.job and not w.live, 8))
        self.assertFalse([t for t in self.texts() if "draft" in t])
        self.assertEqual(len(FakeJob.made), 4)  # the paused pass went on, it was not started again

    def test_redo_depends_on_live_text(self):
        w = self.window()
        self.assertTrue(w.settings.redo.isChecked() and w.settings.redo.isEnabled())
        w.settings.live.setChecked(False)
        self.assertFalse(w.settings.redo.isEnabled())
        w.settings.live.setChecked(True)
        w.settings.redo.setChecked(False)
        w.start_record()
        self.assertTrue(until(lambda: w.live, 5))
        name = w.recording.path.stem
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.toggle_record()
        self.assertTrue(until(lambda: not w.live and not w.recorder, 5))
        self.assertIsNone(w.job)
        self.assertEqual(self.texts(), [f"{name}.srt", f"{name}.txt"])
        row = w.queue.topLevelItem(0)
        self.assertEqual((row.text(0), row.text(1), len(w.panel.segments)), (f"{name}.wav", "Done", 2))
        self.assertEqual(row.transcript().name, f"{name}.txt")
        self.assertFalse(w.go.isEnabled())

    def test_faster_text_needs_its_model(self):
        file, real = paths.MODELS / models.FAST.file, models.Download
        paths.NEMO.parent.mkdir(parents=True, exist_ok=True)
        paths.NEMO.write_bytes(b"x")
        models.Download = FakeDownload
        try:
            w = self.window()
            box, dialog = w.settings.fast, w.models_dialog
            self.assertFalse(box.isChecked())
            QMessageBox.question = lambda *_: QMessageBox.No
            box.setChecked(True)
            self.assertEqual((box.isChecked(), w.cfg["fast_live"], dialog.isVisible()), (False, False, False))
            QMessageBox.question = lambda *_: QMessageBox.Yes
            for FakeDownload.error in ("no internet", ""):
                box.setChecked(True)
                self.assertEqual(dialog.current(), models.FAST.file)
                self.assertTrue(until(lambda: not dialog.download, 5))
                self.assertEqual((box.isChecked(), w.cfg["fast_live"]), (not FakeDownload.error,) * 2)
            self.assertEqual(w.settings.model.findData(models.FAST.file), -1)  # it cannot transcribe files
            self.assertTrue(fast_draft.ready(w.cfg))
            self.assertFalse(fast_draft.ready({**w.cfg, "language": "kk"}))
            w.settings.live.setChecked(False)
            self.assertFalse(box.isEnabled())
            dialog.select(models.FAST.file)
            dialog.delete()
            self.assertEqual((file.exists(), box.isChecked(), w.cfg["fast_live"]), (False, False, False))
        finally:
            models.Download, FakeDownload.error = real, ""
            paths.NEMO.unlink()
            file.unlink(missing_ok=True)

    def test_download_is_visible_in_the_main_window(self):
        real, models.Download = models.Download, FakeDownload
        file = paths.MODELS / "ggml-tiny-q5_1.bin"
        try:
            w = self.window()
            dialog = w.models_dialog

            def download(error="", closed=True):
                FakeDownload.error, FakeDownload.hold = error, True
                w.show_models()
                dialog.select(file.name)
                dialog.toggle_download()
                self.assertTrue(until(lambda: w.loading_text.text() == "Half of it", 5))
                for tab in range(w.tabs.count()):
                    w.tabs.setCurrentIndex(tab)
                    self.assertTrue(w.loading_bar.isVisible())
                self.assertEqual((w.loading_bar.value(), dialog.bar.value(), dialog.message.text()), (500, 500, "Half of it"))
                self.assertTrue(dialog.bar.isVisible())
                if closed:
                    dialog.close()
                FakeDownload.hold = False
                self.assertTrue(until(lambda: not dialog.download, 5))
                self.assertFalse(dialog.bar.isVisible())
                return w.loading.isVisible() and w.loading_text.text()
            self.assertFalse(w.loading.isVisible())
            self.assertFalse(download("no internet", closed=False))  # the Models window has told it already
            self.assertEqual(download("no internet"), "no internet")
            self.assertFalse(w.loading_bar.isVisible())
            w.show_models()
            self.assertFalse(w.loading.isVisible())
            self.assertEqual(dialog.message.text(), "no internet")
            self.assertEqual(download(), "Tiny downloaded")
            w.hide_download()  # in 10 s it goes away by itself
            self.assertFalse(w.loading.isVisible())
        finally:
            models.Download, FakeDownload.error, FakeDownload.hold = real, "", False
            file.unlink(missing_ok=True)

    def test_recording_does_not_need_another_tab(self):
        w = self.window()
        for widget in (w.queue, w.rec, w.go):
            self.assertTrue(widget.isVisible())
        w.settings.source.setCurrentIndex(w.settings.source.findData("mic"))
        self.assertEqual(w.record_source.text(), "Microphone only")
        name = self.dictate(w)
        self.assertEqual(w.tabs.currentIndex(), 0)
        self.assertEqual(w.queue.topLevelItem(0).text(0), f"{name}.wav")
        self.assertIn("Redoing", w.record_status.text())
        FakeJob.hold = False
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertFalse(w.record_status.isVisible())

    def test_missing_microphone_matters_only_when_it_is_used(self):
        w = self.window()
        w.settings._show_sound([], [], "")
        self.assertIn("No microphone", w.record_warning.text())
        w.settings.source.setCurrentIndex(w.settings.source.findData("desktop"))
        self.assertEqual(w.record_warning.text(), "")

    def test_nothing_starts_until_the_model_is_loaded(self):
        devices.find_gpus = lambda: time.sleep(.5) or GPU
        FakeServer.hold = True
        w = self.window(ready=False)
        w.add_files([self.lesson / "1.mp3"], start=True)
        w.add_files([self.lesson / "2.mp3"])
        for _ in "looking for GPUs", "loading":
            self.assertEqual((w.rec.isEnabled(), w.go.isEnabled(), w.job), (False, False, None))
            self.assertEqual((w.file_status.text(), w.settings.model.isEnabled()), (window.LOADING, True))
            self.assertTrue(until(lambda: FakeServer.made, 5))
        self.assertFalse(w.busy())
        FakeServer.hold = False
        self.assertTrue(until(lambda: w.job, 5))
        self.assertTrue(w.rec.isEnabled())
        self.assertNotIn("Loading", w.file_status.text())
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 1 and not w.job, 5))
        FakeJob.hold = True
        self.dictate(w)
        FakeJob.hold = False
        self.assertTrue(until(lambda: not w.busy(), 5))
        self.assertEqual(FakeServer.made, [("ggml-small-q5_1.bin", 0)])  # loaded once for everything
        server = w.keeper.server
        w.close()
        self.assertTrue(server.stopped)

    def test_settings_load_another_model(self):
        base = paths.MODELS / "ggml-base-q5_1.bin"
        base.write_bytes(b"x")
        self.addCleanup(base.unlink)
        w = self.window()
        small, model, device = w.keeper.server, w.settings.model, w.settings.device
        FakeServer.hold = True
        model.setCurrentIndex(model.findData(base.name))
        self.assertEqual((w.rec.isEnabled(), w.file_status.text()), (False, window.LOADING))
        device.setCurrentIndex(device.findData("cpu"))  # changed their mind while it was loading
        FakeServer.hold = False
        self.assertTrue(until(w.keeper.ready, 5))
        self.assertEqual((w.keeper.server.cfg["model"], w.keeper.server.gpu, small.stopped), (base.name, None, True))
        self.assertTrue(w.rec.isEnabled())
        FakeServer.made = []
        w.settings.live.setChecked(False)
        w.cfg.put("accurate", False)
        w.next_file()
        self.assertEqual((FakeServer.made, w.keeper.ready()), ([], True))  # these are sent with each request

        w.add_files([self.lesson / "1.mp3"], start=True)
        self.assertTrue(until(lambda: w.job, 5))
        device.setCurrentIndex(device.findData("auto"))
        spin(200)
        self.assertEqual((FakeServer.made, w.job.isRunning()), ([], True))  # work is not interrupted for this
        w.job.finish()
        self.assertTrue(until(lambda: FakeServer.made == [(base.name, 0)] and w.keeper.ready(), 5))
        w.keeper.server.stop()  # crashed
        w.next_file()
        self.assertTrue(until(lambda: len(FakeServer.made) == 2 and w.keeper.ready(), 5))
        w.settings.live.setChecked(True)

    def test_gpu_failure(self):
        FakeServer.broken = (0,)
        w = self.window()
        self.assertEqual(FakeServer.made, [("ggml-small-q5_1.bin", 0), ("ggml-small-q5_1.bin", None)])
        self.assertIn("runs on the CPU", w.file_status.text())
        w.next_file()
        self.assertEqual((len(FakeServer.made), w.keeper.ready()), (2, True))  # it does not try again and again
        w.close()

        FakeServer.made, FakeServer.broken = [], ()
        w = self.window()
        broken = w.keeper.server
        self.assertTrue(w.keeper.to_cpu(broken))  # failed in the middle of work
        self.assertEqual((w.keeper.server.gpu, broken.stopped, w.keeper.to_cpu(broken)), (None, True, True))
        self.assertFalse(w.keeper.to_cpu(w.keeper.server))
        w.next_file()
        self.assertTrue(until(w.keeper.ready, 5))
        self.assertEqual([gpu for _, gpu in FakeServer.made], [0, None, 0])  # another chance

    def test_model_that_does_not_load(self):
        FakeServer.broken = (0, None)
        with self.assertLogs("engine", "ERROR"):
            w = self.window()
        self.assertEqual((w.file_status.text(), w.rec.isEnabled()), ("Out of memory.", True))  # audio can still be recorded
        with self.assertRaisesRegex(engine.Failure, "Out of memory"):
            w.keeper.whisper()
        FakeServer.made, FakeServer.broken = [], ()
        w.add_files([self.lesson / "1.mp3"])
        w.toggle_queue()  # Start tries again
        self.assertTrue(until(lambda: w.job, 5))
        self.assertEqual((len(FakeServer.made), w.keeper.whisper().gpu), (1, 0))

    def test_nemotron_is_loaded_when_it_is_on(self):
        nemo = mock.Mock(**{"alive.return_value": True})
        with mock.patch.object(fast_draft, "Nemo", return_value=nemo) as made, \
                mock.patch.object(fast_draft, "ready", lambda cfg: cfg["fast_live"]):
            w = self.window()
            server = w.keeper.server
            self.assertEqual((made.call_count, w.keeper.nemo), (0, None))
            with mock.patch.object(models, "fast_installed", lambda: True):
                w.settings.fast.setChecked(True)
                self.assertTrue(until(w.keeper.ready, 5))
                self.assertEqual((made.call_count, w.keeper.nemo, nemo.stop.called), (1, nemo, False))
                self.assertIs(w.keeper.server, server)  # Whisper is not loaded again
                w.settings.fast.setChecked(False)
                self.assertTrue(until(w.keeper.ready, 5))
            self.assertEqual((w.keeper.nemo, nemo.stop.called, w.keeper.server), (None, True, server))

            nemo.alive.return_value = False  # it crashes every time
            with mock.patch.object(models, "fast_installed", lambda: True):
                w.settings.fast.setChecked(True)
                self.assertTrue(until(w.keeper.ready, 5))
                spin(200)
            self.assertEqual((made.call_count, w.keeper.nemo, w.keeper.ready(), w.rec.isEnabled()), (2, None, True, True))

    def test_new_recording_goes_before_stopped_file(self):
        w = self.window()
        w.settings.live.setChecked(False)
        w.add_files([self.lesson / "old.mp3"], start=True)
        until(lambda: w.job, 5)
        w.toggle_queue()
        until(lambda: not w.job, 5)
        w.start_record()
        spin(300)
        w.toggle_record()
        self.assertTrue(until(lambda: w.job, 5))
        self.assertIn("Recording", FakeJob.made[-1].source.name)
        w.settings.live.setChecked(True)

    def test_phrases_added_at_the_end_of_work_take_their_place(self):
        class Again(FakeJob):
            def run(self):
                for seg in (HEARD[0], (50, 60, "Конец.")):
                    self.segments.append(seg)
                    self.segment.emit(seg)
                self.segments = [HEARD[0], (20, 30, "Середина."), (50, 60, "Конец.")]
                self.done.emit(self.segments, "")
        file_job.FileJob = Again
        w = self.window()
        self.transcribe(w, self.lesson / "again.mp3")
        for text in (w.panel.text.toPlainText(), (self.lesson / "again.txt").read_text("utf-8-sig")):
            self.assertRegex(text, r"(?s)^Первая.*Середина\..*Конец\.")

    def test_unexpected_error_does_not_stop_the_queue(self):
        w, real, calls = self.window(), export.FORMATS["srt"], []

        def broken(segments):
            calls.append(1)
            return real(segments) if len(calls) > 1 else 1 / 0
        export.FORMATS["srt"] = broken
        try:
            with self.assertLogs("window"):
                self.transcribe(w, self.lesson / "1.mp3", self.lesson / "2.mp3")
        finally:
            export.FORMATS["srt"] = real
        self.assertEqual([r.text(1) for r in w.queue.rows("error", "done")], ["Not saved", "Done"])
        self.assertEqual(self.texts(self.lesson), ["2.srt", "2.txt"])  # and not even half of the first one is left
        self.assertEqual(w.go.text(), "Start")

    def test_recording_without_draft_still_gets_its_text(self):
        for trouble in ("draft cannot be saved", "live text heard nothing"):
            with self.subTest(trouble):
                w = self.window()
                save, heard = w.saver.save, FakeJob.heard
                if "draft" in trouble:
                    w.saver.save = lambda segments, name, source=None: 1 / 0
                    log = self.assertLogs("window")
                else:
                    FakeJob.heard, log = (), contextlib.nullcontext()
                with log:
                    w.start_record()
                    self.assertTrue(until(lambda: w.live, 5))
                    spin(100)
                    name = w.recording.path.stem
                    w.toggle_record()
                    self.assertTrue(until(lambda: w.job, 5))
                w.saver.save, FakeJob.hold = save, False
                if "draft" in trouble:
                    self.assertIn("Первая", w.panel.text.toPlainText())  # the live text is visible even though it is not saved
                    self.assertTrue(until(lambda: not w.job, 5))
                    self.assertEqual(self.texts(), [f"{name}.srt", f"{name}.txt"])
                else:
                    self.assertTrue(until(lambda: not w.job, 5))
                    self.assertEqual([r.text(1) for r in w.queue.rows("done")], ["No speech"])
                FakeJob.heard, FakeJob.hold = heard, True
                w.close()

    def test_text_survives_a_failed_engine(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3"], start=True)
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.job.error = "The engine stopped with an error (code 5)."
        w.job.finish()
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.texts(self.lesson), ["1 (incomplete).srt", "1 (incomplete).txt"])
        self.assertEqual(w.queue.topLevelItem(0).text(1), "Error")
        self.assertIn("code 5). Text so far is saved: 1 (incomplete).txt", w.file_status.text())

    def test_unsaved_draft_is_saved_on_exit(self):
        FakeJob.clean = ()  # and the final pass finds nothing
        w = self.window()
        save, w.saver.save = w.saver.save, lambda *a: (_ for _ in ()).throw(OSError("disk full"))
        with self.assertLogs("window"):
            name = self.dictate(w)
        w.saver.save = save
        FakeJob.hold = False
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual((w.queue.topLevelItem(0).text(1), self.texts()), ("Draft only", []))
        w.close()
        self.assertEqual(self.texts(), [f"{name} (incomplete).srt", f"{name} (incomplete).txt"])

    def test_recording_goes_ahead_of_waiting_files(self):
        w = self.window()
        w.add_files([self.lesson / f"{n}.mp3" for n in "123"], start=True)
        self.assertTrue(until(lambda: w.job, 5))
        w.start_record()
        spin(300)
        w.toggle_record()
        self.assertTrue(until(lambda: not w.recorder, 5))
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 4, 8))
        self.assertEqual([j.source.stem[:9] for j in FakeJob.made], ["1", "Recording", "2", "3"])

    def test_file_is_paused_for_a_recording(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: w.job and len(w.panel.segments) == 2, 5))
        file, job = w.item, w.job
        job.progress.emit(.4)
        w.start_record()
        self.assertEqual((w.job, job.paused, file.state, file.text(1)), (None, True, "paused", "Paused, 40%"))
        self.assertEqual((w.bar.value(), w.file_status.text(), w.go.isEnabled()), (0, window.PAUSED, False))
        job.segment.emit((2, 3, "Долетела."))  # was already on its way when the file was paused
        job.progress.emit(.5)
        self.assertEqual((file.text(1), w.bar.value()), ("Paused, 40%", 0))
        self.assertTrue(until(lambda: w.live and len(w.panel.segments) == 2, 5))  # the text comes at once
        file.setSelected(True)
        w.remove_files()
        self.assertEqual(w.queue.topLevelItemCount(), 3)
        w.toggle_record()
        self.assertTrue(until(lambda: w.job, 5))
        self.assertIsNot(w.job, job)  # first the clean pass of the recording
        self.assertTrue(job.paused)
        w.job.finish()
        self.assertTrue(until(lambda: w.job is job, 5))
        self.assertEqual((job.paused, file.state, file.text(1), w.bar.value()), (False, "run", "50%", 500))
        self.assertEqual(len(file.segments), 3)  # goes on, nothing is lost or started again
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 3, 5))
        self.assertEqual([j.source.stem[:9] for j in FakeJob.made], ["1", "Recording", "Recording", "2"])

    def test_recording_without_live_text_also_goes_first(self):
        w = self.window()
        w.settings.live.setChecked(False)
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: w.job, 5))
        job = w.job
        w.start_record()
        spin(300)
        self.assertEqual((w.job, job.paused), (job, False))  # the engine is not needed for it yet
        w.toggle_record()
        self.assertTrue(until(lambda: w.job is not job and w.job, 5))
        self.assertTrue(job.paused and w.is_recording(w.item))
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 3, 5))
        w.settings.live.setChecked(True)

    def test_paused_file_can_be_stopped(self):
        for how in "Stop", "exit":
            with self.subTest(how):
                w = self.window()
                w.add_files([self.lesson / "1.mp3"], start=True)
                self.assertTrue(until(lambda: w.job and len(w.panel.segments) == 2, 5))
                self.dictate(w)
                if how == "Stop":
                    w.toggle_queue()
                    self.assertTrue(until(lambda: not w.job, 5))
                    spin(200)
                    self.assertEqual([row.text(1) for row in w.queue.rows("stopped")], ["Stopped", "Stopped"])
                    self.assertFalse(w.busy())
                w.close()
                self.assertEqual(self.texts(self.lesson), ["1 (incomplete).srt", "1 (incomplete).txt"])
                for f in self.lesson.iterdir():
                    f.unlink()

    def test_recording_name_has_seconds(self):
        w = self.window()
        w.start_record()
        self.assertRegex(w.recording.path.name, r"^Recording \d{4}-\d\d-\d\d \d\d-\d\d-\d\d\.wav$")

    def test_only_started_files_are_transcribed(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"])
        FakeJob.hold = False
        w.start_record()
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        self.assertEqual(w.clock.text(), "0:01:05")
        w.toggle_record()
        self.assertTrue(until(lambda: w.queue.rows("done"), 5))
        spin(300)
        self.assertEqual(w.clock.text(), "0:00:00")
        self.assertEqual((len(w.queue.rows("new")), self.texts(self.lesson)), (2, []))
        self.assertTrue(w.go.isEnabled())
        w.toggle_queue()
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 3, 5))

    def test_stop_stops_the_whole_queue(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: w.job, 5))
        w.toggle_queue()
        self.assertFalse(w.go.isEnabled())
        self.assertTrue(until(lambda: not w.job, 5))
        self.dictate(w)
        FakeJob.hold = False
        self.assertTrue(until(lambda: not w.job, 5))
        spin(200)
        self.assertEqual((len(w.queue.rows("stopped")), len(w.queue.rows("new")), len(w.queue.rows("done"))), (1, 1, 1))

    def test_other_rows_can_be_read_while_recording(self):
        w = self.window()
        self.transcribe(w, self.lesson / "1.mp3")
        FakeJob.hold = True
        w.start_record()
        self.assertTrue(until(lambda: len(w.panel.segments) == 2 and w.live, 5))
        old, new = w.queue.topLevelItem(0), w.recording
        self.assertEqual((new.text(1), w.shown), ("Recording", new))
        w.queue.setCurrentItem(old)
        self.assertEqual(w.panel.title.text(), "1.mp3")
        w.live.segment.emit((2, 3, "Третья."))
        spin(50)
        self.assertNotIn("Третья", w.panel.text.toPlainText())
        w.queue.setCurrentItem(new)
        w.live.segment.emit((3, 4, "Четвёртая."))
        spin(50)
        self.assertEqual(w.panel.text.toPlainText(), "Первая фраза. Вторая фраза. Третья. Четвёртая.")
        new.setSelected(True)
        w.remove_files()  # the row of a running recording cannot be removed
        self.assertEqual(w.queue.topLevelItemCount(), 2)

    def test_empty_recording_leaves_nothing(self):
        class Dead(FakeRecorder):
            def run(self):
                self.done.emit("no microphone found")
        audio.Recorder = Dead
        w = self.window()
        w.start_record()
        self.assertTrue(until(lambda: not w.recorder, 5))
        spin(700)
        self.assertEqual((w.queue.topLevelItemCount(), w.live, w.recording), (0, None, None))
        self.assertIn("no microphone found", w.record_warning.text())
        self.assertEqual(list(paths.RECORDINGS.iterdir()), [])

    def test_folder_is_scanned_without_freezing(self):
        folder = HOME / "курс"
        (folder / "неделя 1").mkdir(parents=True, exist_ok=True)
        for n in ("а.mp4", "неделя 1/б.MP3", "конспект.docx"):
            (folder / n).write_bytes(b"x")
        w = self.window()
        walk = window.os.walk
        window.os.walk = lambda p: time.sleep(1) or walk(p)
        try:
            start = time.monotonic()
            w.add_files([folder])
            self.assertLess(time.monotonic() - start, .3)
            self.assertTrue(until(lambda: w.queue.topLevelItemCount() == 2, 5))
        finally:
            window.os.walk = walk

    def test_all_formats_share_one_name(self):
        w = self.window()
        (paths.TRANSCRIPTS / "Лекция.txt").write_text("старое", "utf-8")
        self.assertEqual([f.name for f in w.saver.save([(0, 1, "а")], "Лекция")], ["Лекция (2).txt", "Лекция (2).srt"])
        self.assertEqual((paths.TRANSCRIPTS / "Лекция.txt").read_text("utf-8"), "старое")

    def test_first_start_offers_a_model(self):
        small = paths.MODELS / "ggml-small-q5_1.bin"
        small.unlink()
        w = self.window()
        w.add_files([self.lesson / "lecture.mp3"], start=True)
        self.assertTrue(w.models_dialog.isVisible())
        self.assertEqual(w.models_dialog.current(), models.PREFERRED)
        self.assertTrue(w.models_dialog.get.isEnabled())
        self.assertIsNone(w.job)
        small.write_bytes(b"x")
        w.models_dialog.changed.emit()  # the model has been downloaded
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.models_dialog.close()

    def test_added_model_appears(self):
        w = self.window()
        mine = paths.MODELS / "mine.bin"
        mine.write_bytes(b"x")
        w.show_models()
        self.assertGreaterEqual(w.settings.model.findData("mine.bin"), 0)
        w.models_dialog.close()
        mine.unlink()

    def test_each_row_shows_its_own_text(self):
        FakeJob.hold = False
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: len(self.texts(self.lesson)) == 4 and not w.job, 5))
        w.queue.setCurrentItem(w.queue.topLevelItem(0))
        self.assertEqual((w.panel.title.text(), len(w.panel.segments)), ("1.mp3", 2))

    def click(self, row=None, keys=Qt.NoModifier):
        """Clicks a queue row, or the empty space below the rows."""
        view = self.w.queue.viewport()
        place = self.w.queue.visualItemRect(row).center() if row else view.rect().bottomLeft() + QPoint(20, -5)
        for kind, held in ((QEvent.MouseButtonPress, Qt.LeftButton), (QEvent.MouseButtonRelease, Qt.NoButton)):
            common.app.sendEvent(view, QMouseEvent(kind, place, view.mapToGlobal(place), Qt.LeftButton, held, keys))

    def seen(self):
        return self.w.panel.title.text(), self.w.panel.text.toPlainText()

    def test_nothing_selected_shows_nothing(self):
        FakeJob.hold = False
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 2, 5))
        one, two = w.queue.rows("done")
        text, nothing = "Первая фраза. Вторая фраза.", ("Transcript", "")
        self.click(one)
        self.assertEqual(self.seen(), ("1.mp3", text))
        self.click()
        self.assertEqual((self.seen(), w.shown), (nothing, None))
        w.panel.timecodes.setChecked(True)
        w.panel.timecodes.setChecked(False)
        self.assertEqual(self.seen(), nothing)
        self.click(one)  # the same row again
        self.assertEqual(self.seen(), ("1.mp3", text))
        self.click(one, Qt.ControlModifier)
        self.assertEqual(self.seen(), nothing)
        self.click(one)
        self.click(two, Qt.ControlModifier)
        self.assertEqual(self.seen()[0], "2.mp3")
        self.click(two, Qt.ControlModifier)  # the other one is still selected
        self.assertEqual(self.seen()[0], "1.mp3")
        w.remove_files()
        self.assertEqual((self.seen(), w.queue.topLevelItemCount()), (nothing, 1))
        self.click(two)
        self.assertEqual(self.seen(), ("2.mp3", text))

    def test_deselected_text_does_not_come_back_by_itself(self):
        w = self.window()
        w.add_files([self.lesson / f"{n}.mp3" for n in "123"], start=True)
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        self.click()
        w.job.finish()
        self.assertTrue(until(lambda: w.item and w.item.path.stem == "2" and len(w.item.segments) == 2, 5))
        self.assertEqual((self.seen(), w.queue.selectedItems()), (("Transcript", ""), []))
        self.click(w.item)
        self.assertEqual(self.seen(), ("2.mp3", "Первая фраза. Вторая фраза."))
        w.job.finish()
        self.assertTrue(until(lambda: w.shown.path.stem == "3" and len(w.panel.segments) == 2, 5))  # followed again
        self.click()
        w.toggle_queue()
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(self.seen()[0], "Transcript")
        w.toggle_queue()  # Start shows what it starts
        self.assertEqual(self.seen()[0], "3.mp3")

    def test_recording_can_be_deselected(self):
        w = self.window()
        w.start_record()
        self.assertTrue(until(lambda: w.live and len(w.panel.segments) == 2, 5))
        self.click()
        w.live.segment.emit((2, 3, "Третья."))
        w.live.draft.emit((3, 4, "Четвёртая"))
        spin(50)
        self.assertEqual(self.seen(), ("Transcript", ""))
        self.click(w.recording)
        self.assertEqual(self.seen()[1], "Первая фраза. Вторая фраза. Третья. Четвёртая")
        self.click()
        w.toggle_record()
        self.assertTrue(until(lambda: w.job, 5))
        self.assertEqual(self.seen(), ("Transcript", ""))  # the final pass does not open it either
        w.job.finish()
        self.assertTrue(until(lambda: w.queue.rows("done"), 5))
        self.assertEqual(self.seen(), ("Transcript", ""))

    def test_interface_is_english(self):
        w = self.window()
        shown = [x.text() for kind in (QLabel, QAbstractButton) for x in w.findChildren(kind)]
        self.assertEqual([t for t in shown if re.search("[А-Яа-яЁё]", t)], [])


class Pure(unittest.TestCase):
    def test_subtitle_lines(self):
        text = "Отдельные умы уже задолго до революции ясно видели ошибочность этих начал"
        lines = export.two_lines(text).split("\n")
        self.assertEqual((len(lines), " ".join(lines)), (2, text))
        self.assertLess(max(map(len, lines)), 43)

    def test_cut_prefers_pauses(self):
        rng = np.random.default_rng(0)
        noise = lambda sec, amp: rng.normal(0, amp, int(sec * 16000)).astype(np.int16)
        for loud, quiet in ((3000, 20), (100, 4)):
            cut = live_job.find_cut(np.concatenate([noise(6, loud), noise(.6, quiet), noise(2, loud)]), False) / 16000
            self.assertTrue(6 < cut < 6.6, cut)
        gap = np.concatenate([noise(7, 3000), noise(.15, 300), noise(3, 3000)])  # speech without pauses
        self.assertAlmostEqual(live_job.find_cut(gap, False) / 16000, 7.075, delta=.05)

    def test_phrase_ends_with_a_pause(self):
        rng = np.random.default_rng(0)
        noise = lambda sec, amp: rng.normal(0, amp, int(sec * 16000)).astype(np.int16)
        end = lambda *parts: live_job.phrase_end(np.concatenate([noise(*p) for p in parts])) / 16000
        self.assertEqual(end((5, 3000)), 0)                                 # talking without pauses
        self.assertEqual(end((2, 20), (4, 3000)), 0)                        # the pause was before the phrase
        self.assertEqual(end((4, 3000), (.4, 20), (4, 3000)), 0)            # a breath in the middle of a phrase
        self.assertAlmostEqual(end((4, 3000), (.8, 20)), 4.4, delta=.1)
        self.assertAlmostEqual(end((4, 3000), (.8, 20), (1, 3000)), 4.4, delta=.1)
        self.assertAlmostEqual(end((4, 3000), (.8, 20), (3, 3000), (1, 20)), 8.3, delta=.1)

    def live(self, sound, think=0, sketch=None, nemo=None):
        """Dictates five times faster than normal. Returns final pieces [(start, length, how much is recorded so far)],
        drafts [(start, end)] and everything given out, in order. sketch - how many seconds to think about a draft,
        nemo - the engine that writes drafts instead of Whisper."""
        path, asked, drafts, shown, out = HOME / "steady.wav", [], [], [], []
        path.unlink(missing_ok=True)

        class Whisper:
            gpu = 0

            def clean(self, pcm, offset, call, **fields):
                asked.append((offset, len(pcm) / 16000, (path.stat().st_size - 44) / 32000))
                time.sleep(think)
                return [(offset, offset + len(pcm) / 16000, "Раз, два!")]

        class Job(live_job.LiveJob):
            def _sketch(self, pcm, offset):
                drafts.append((offset, offset + len(pcm) / 16000))
                time.sleep(sketch)
                return (offset, offset + len(pcm) / 16000, "раз два три")
        wav = audio.WavFile(path)
        job = self.job = Job(path, CFG, SimpleNamespace(whisper=Whisper, nemo=nemo))
        job.drafting = sketch is not None
        job.done.connect(lambda s, e: out.append(e), Qt.DirectConnection)
        job.segment.connect(shown.append, Qt.DirectConnection)
        job.draft.connect(shown.append, Qt.DirectConnection)
        job.start()
        for i in range(0, len(sound), 3200):
            wav.write(sound[i:i + 3200])
            time.sleep(.04)
        wav.close()
        job.finish()
        self.assertTrue(job.wait(20000))
        self.assertEqual(out, [""])
        end = 0
        for start, length, _ in asked:  # nothing is skipped or repeated
            self.assertAlmostEqual(start, end, places=3)
            end = start + length
        self.assertAlmostEqual(end, len(sound) / 16000, places=2)
        return asked, drafts, shown

    @staticmethod
    def speech(*parts):
        rng = np.random.default_rng(0)
        return np.concatenate([rng.normal(0, amp, int(sec * 16000)).astype(np.int16) for sec, amp in parts])

    def test_phrase_is_drafted_while_spoken(self):
        asked, drafts, shown = self.live(self.speech((8, 3000), (1, 20), (6, 3000), (1, 20), (3, 3000)), sketch=0)
        self.assertEqual(len(asked), 3, asked)
        self.assertAlmostEqual(asked[1][0], 8.4, delta=.4)  # cut at the pauses
        self.assertAlmostEqual(asked[2][0], 15.4, delta=.4)
        for start, _, _ in asked[:2]:
            ends = [b for a, b in drafts if a == start]
            self.assertGreaterEqual(len(ends), 3, drafts)   # the phrase was shown while it was being said
            self.assertEqual(ends, sorted(ends))
        self.assertIsNone(shown[-1])                        # no grey text is left at the end

    def test_speech_without_pauses(self):
        asked, _, _ = self.live(self.speech((40, 3000)), sketch=0)
        self.assertGreaterEqual(len(asked), 3)
        self.assertLess(max(length for _, length, _ in asked), 16)

    def test_words_after_the_cut_do_not_blink(self):
        """Cut in the middle of speech: the words after the cut stay grey until a new draft."""
        _, _, shown = self.live(self.speech((9, 3000), (.4, 20), (11, 3000)), sketch=0)
        first = next(i for i, seg in enumerate(shown) if seg[2] == "Раз, два!")
        self.assertAlmostEqual(shown[first][1], 9.2, delta=.2)
        self.assertEqual((shown[first + 1][0], shown[first + 1][2]), (shown[first][1], "три"))

    def test_faster_text_goes_on_after_the_clean_one(self):
        """Whisper spends half a second on each final piece, and the grey text does not stand still meanwhile."""
        nemo = FakeNemo()
        asked, drafts, shown = self.live(self.speech((8, 3000), (1, 20), (6, 3000), (1, 20), (3, 3000)), .5, 0, nemo)
        self.assertEqual((len(asked), drafts, self.job.fast.failed), (3, [], False), asked)
        self.assertEqual(nemo.asked[0]["session"], {"sample_rate": 16000, "language": "ru-RU"})
        self.assertIsNone(shown[-1])
        for i, seg in enumerate(shown[:-1]):
            if seg and seg[2] == "Раз, два!" and shown[i + 1]:  # only what was said later is still grey
                words = [float(t) for t in shown[i + 1][2].split()]
                self.assertTrue(0 < words[0] - seg[1] < 1, (seg, words))
                self.assertAlmostEqual(shown[i + 1][0], seg[1])
        grey = [s[2].split() for s in shown if s and s[2] != "Раз, два!"]
        self.assertGreater(len(grey), 25)

    def test_broken_fast_engine_is_replaced_by_whisper(self):
        with self.assertLogs("engine") as logged:
            asked, drafts, shown = self.live(self.speech((20, 3000)), 0, 0, FakeNemo(until=6))
        self.assertIn("fast live text stopped", logged.output[0])
        self.assertTrue(self.job.fast.failed)
        self.assertGreater(len(drafts), 3)
        self.assertIsNone(shown[-1])

    def test_fast_engine_skips_what_is_already_clean(self):
        """The recording has been going for a while and its start is transcribed: no need to catch up on it."""
        path, shown, nemo = HOME / "long.wav", [], FakeNemo()
        path.unlink(missing_ok=True)
        wav = audio.WavFile(path)
        wav.write(self.speech((60, 3000)))
        wav.close()
        try:
            fast = fast_draft.FastDraft(nemo, path, "auto", shown.append, threading.RLock())
            fast.cut(50.0)
            fast.start()
            self.assertTrue(until(lambda: shown and shown[-1][2].endswith("10.0"), 5), shown[-1:])
        finally:
            fast.stop()
        fast.join(5)
        self.assertEqual([e["type"].split(".")[-1] for e in nemo.asked], ["update", "clear"])
        self.assertEqual((shown[0], shown[-1][:2]), ((50.0, 50.5, "0.5"), (50.0, 60.0)))

    def test_words_come_in_parts(self):
        shown = []
        fast = fast_draft.FastDraft(None, "", "ru", shown.append, threading.RLock())

        def hear(kind, at, text):
            fast._hear({"type": fast_draft.EVENT + kind, "audio_processed": at,
                        "delta" if kind == "delta" else "transcript": text})
            return fast.text()
        hear("delta", 1, "Он прие")
        self.assertEqual(hear("delta", 1.5, "хал на"), (0, 1.5, "Он приехал на"))
        self.assertEqual(hear("delta", 2, ""), (0, 1.5, "Он приехал на"))
        self.assertEqual(hear("completed", 3, "Он приехал на охоту."), (0, 3, "Он приехал на охоту."))
        self.assertEqual(hear("delta", 4, "Учитель"), (0, 4, "Он приехал на охоту. Учитель"))
        self.assertEqual(fast.cut(.8), (.8, 4, "на охоту. Учитель"))  # the rest of a cut word is not shown
        self.assertEqual(fast.cut(3), (3, 4, "Учитель"))
        self.assertIsNone(fast.cut(4))
        count = len(shown)
        hear("delta", 4.2, " же")     # a late word: the final text already has it
        self.assertEqual(len(shown), count)
        self.assertEqual(hear("delta", 5, " гимназии"), (4, 5, "гимназии"))

    def test_end_of_draft_is_found(self):
        self.assertEqual(live_job.unsaid("он жил у города и приехал на", "Он жил около города."), "и приехал на")
        self.assertEqual(live_job.unsaid("он жил", "Он жил."), "")
        self.assertEqual(live_job.unsaid("совсем другое", "Он жил."), "")

    def test_repeats_are_dropped(self):
        clean = live_job.without_loops
        self.assertEqual(clean("Рассказывали разные истории. " * 5 + "Конец."), "Рассказывали разные истории. Конец.")
        self.assertEqual(clean("Он жил у реки, у реки, да"), "Он жил у реки, у реки, да")  # people repeat two words as well
        self.assertEqual(clean("Он в пехотных пехотных пехотных пехотных"), "Он в пехотных")
        self.assertEqual(clean("раз два три раз два четыре"), "раз два три раз два четыре")

        server = whisper_server.WhisperServer(CFG, [])
        said = ((0, 5, " Усами сидел снаружи"), (5, 9, " и курил трубку."), (9, 9.1, " Сидел снаружи и курил"),
                (9, 9.1, " Да."), (9.1, 10, " Продолжение следует..."))
        server.ask = lambda *_, **__: {"segments": [dict(start=a, end=b, text=t) for a, b, t in said]}
        self.assertEqual([t for _, _, t in server.clean(np.zeros(160000, np.int16), 0, None)],
                         ["Усами сидел снаружи", "и курил трубку.", "Да."])

    def test_listens_again_when_there_is_too_little_text(self):
        def clean(seconds, *answers):
            server, asked, left = whisper_server.WhisperServer(CFG, []), [], list(answers)

            def ask(pcm, call, audio_ctx, **fields):
                asked.append(audio_ctx)
                text = left.pop(0)
                return {"segments": [{"start": 0, "end": seconds, "text": text}] if text else []}
            server.ask = ask
            return "".join(t for _, _, t in server.clean(np.zeros(int(seconds * 16000), np.int16), 0, None)), asked
        phrase = "Отдельные умы уже задолго до революции ясно видели ошибочность этих начал."
        self.assertEqual(clean(10, phrase), (phrase, [1024]))
        self.assertEqual(clean(10, "Субтитры сделал DimaTorzok", phrase), (phrase, [1024, 0]))
        self.assertEqual(clean(10, "Духовных начал", phrase), (phrase, [1024, 0]))
        self.assertEqual(clean(20, "Духовных начал", "Да"), ("Духовных начал", [1152, 0]))
        self.assertEqual(clean(3, "Да"), ("Да", [1024]))
        self.assertEqual(clean(20, ""), ("", [1152]))  # no speech at all

    def test_slow_computer_goes_without_drafts(self):
        slow, live_job.SLOW = live_job.SLOW, .05
        try:
            asked, drafts, shown = self.live(self.speech((60, 3000)), sketch=.1)
        finally:
            live_job.SLOW = slow
        self.assertLessEqual(len(drafts), 3)
        moments = [t for _, _, t in asked]
        for a, b in zip(moments[1:], moments[2:-1]):
            self.assertTrue(4 < b - a < 14, moments)

    def test_slow_computer_takes_bigger_pieces(self):
        for sketch in (None, 0):
            lengths = [length for _, length, _ in self.live(self.speech((60, 3000)), 3, sketch)[0]]
            self.assertGreater(max(lengths[:-1]), 13)  # each piece takes 15 s of recording
            self.assertLessEqual(max(lengths), 28)

    def test_tracks(self):
        line = "  Stream #0:{}{}: Audio: aac (LC), 48000 Hz\n"
        self.assertEqual(file_job.mix_args(line.format(1, "")), [])
        self.assertIn("amix=inputs=2", file_job.mix_args(line.format(1, "") + line.format("2[0x3]", "(und)"))[1])
        self.assertEqual(file_job.mix_args(line.format(1, "(rus)") + line.format(2, "(eng)")), [])

    def test_time_of_each_stage(self):
        stages = engine.Stages()
        for name, sec in (("Loading model", .2), ("First text", 0), ("Transcribing", .1)):
            stages.enter(name)
            time.sleep(sec)
        self.assertRegex(stages.told(), r"^Loading model 0\.[2-4] s, First text 0\.[01] s, Transcribing 0\.[1-3] s$")

    def test_damaged_model_does_not_blame_the_gpu(self):
        def fail(line):
            asked = []

            def work(gpu):
                asked.append(gpu)
                raise engine.explain(3, [line, "error: failed to initialize whisper context"], gpu)
            with self.assertRaises(engine.Failure) as e, self.assertLogs("engine") as logged:
                engine.gpu_then_cpu(work, 0, lambda: asked.append("switch"))
            self.assertIn(line, logged.output[0])
            return asked, str(e.exception)
        for line in ("whisper_model_load: invalid model data (bad magic)",
                     "whisper_model_load: ERROR not all tensors loaded from model file - expected 479, got 216"):
            asked, message = fail(line)
            self.assertEqual(asked, [0])
            self.assertIn("damaged", message)
        self.assertEqual(fail("vk::Queue::submit: ErrorDeviceLost")[0], [0, "switch", None])

    def test_no_space_for_audio(self):
        info = "  Duration: 02:30:00.50, start: 0.000000, bitrate: 128 kb/s"
        real, file_job.shutil.disk_usage = file_job.shutil.disk_usage, lambda p: SimpleNamespace(free=300_000_000)
        try:
            with self.assertRaisesRegex(engine.Failure, "338 MB needed, 300 MB free"):
                file_job.check_space(info, HOME)
            file_job.check_space(info.replace("02:30", "01:30"), HOME)
            file_job.check_space("  Duration: N/A, bitrate: N/A", HOME)
        finally:
            file_job.shutil.disk_usage = real

    def test_finds_speech_without_text(self):
        full, speech = "слово " * 10, [(0, 5), (6, 12), (20, 26), (40, 44), (60, 62)]
        first, thin, tail = (0, 5, full), (6, 12, "Аминь."), (20, 26, full)
        self.assertEqual(file_job.unheard([first, (6, 12, full), tail, (40, 44, full)], speech), [])  # 2 s are not worth it
        self.assertEqual(file_job.unheard([first, thin, tail], speech), [(6, 12, [thin]), (26, 62, [])])
        self.assertEqual(file_job.unheard([first, tail], speech), [(5, 20, []), (26, 62, [])])
        self.assertEqual(file_job.unheard([(3, 5, full), thin], [(0, 12)]), [(0, 3, []), (5, 12, [thin])])
        self.assertEqual(file_job.unheard([], speech), [(0, 62, [])])
        self.assertEqual(file_job.unheard([(0, 5, "我们今天开始上课吧大家好")], [(0, 5)]), [])
        self.assertEqual(file_job.unheard([first], []), [])  # Skip silence is off: where the speech is, nobody knows

    def test_pieces_fit_into_one_go(self):
        self.assertEqual(file_job.pieces(5, 20, [(0, 5), (6, 12), (13, 19), (30, 40)]), [[5.8, 19.2]])
        self.assertEqual(file_job.pieces(0, 90, [(1, 20), (22, 40), (41, 45)]), [[.8, 20.2], [21.8, 45.2]])
        self.assertEqual(file_job.pieces(0, 70, [(0, 70)]), [[0, 28], [28, 56], [56, 70]])

    def sound(self, seconds, amp=0):
        """A file where each second has its own volume, so that a place can be recognized. Every tenth one is silent."""
        sound = audio.WavFile(HOME / f"{time.monotonic_ns()}.wav")
        sound.write(np.repeat(np.arange(seconds, dtype=np.int16) * (np.arange(seconds) % 10 > 0) * amp, 16000).astype(np.int16))
        sound.close()
        self.addCleanup(sound.path.unlink)
        return sound.path

    def listen_again(self, answer):
        """A file where the engine lost the second of three phrases."""
        before, after = (0, 9, "Начало."), (20, 30, "Конец.")

        class Whisper:
            gpu = None

            def clean(self, pcm, offset, call, language, **fields):
                return answer(job, len(pcm) / 16000, offset, language)
        path = self.sound(30)
        job = file_job.FileJob(path, CFG, SimpleNamespace(whisper=Whisper))
        job.segments = [before, (10, 19, "Да."), after]
        job._listen_again(path, [(10, 19, [job.segments[1]])], [(10, 19)])
        self.assertEqual((job.segments[0], job.segments[-1]), (before, after))
        return job.segments[1:-1]

    def read(self, seconds, act=lambda n, job: None, **cfg):
        """Transcribes a file with an engine that hears a word in every second but the silent ones: its number. After each word
        act(how many words there have been, job) may do something to the job. Returns (job, how many seconds each request had)."""
        asked, count = [], itertools.count(1)

        class Whisper:
            gpu, gpus, language, cfg = 0, GPU, "de", CFG

            def read(self, pcm, call, listener, **fields):
                asked.append((round(len(pcm) / 16000), fields["language"]))
                listener.voice(0, len(pcm) / 16000)
                edges = [0, *(np.flatnonzero(np.diff(pcm)) + 1), len(pcm)]
                for start, end in zip(edges, edges[1:]):
                    if call.dropped:
                        raise whisper_server.Dropped
                    if pcm[start]:
                        listener.heard((start / 16000, end / 16000, f"слово{pcm[start] // 20}"))
                        act(next(count), job)
        path = self.sound(seconds, 20)
        job = file_job.FileJob(path, {**CFG, **cfg}, SimpleNamespace(whisper=Whisper, to_cpu=lambda broken: True))
        job.total = seconds * 16000
        with mock.patch.object(file_job, "PART", 60 * 16000):
            job._transcribe(path)
        self.assertEqual([(round(a, 3), round(b, 3), t) for a, b, t in job.segments],
                         [(i, i + 1, f"слово{i}") for i in range(seconds) if i % 10])
        return job, asked

    def test_file_goes_on_after_a_pause(self):
        def act(n, job):
            if n in (5, 6, 30):
                job.pause()
                threading.Timer(.1, job.resume).start()
        self.assertEqual([length for length, _ in self.read(40)[1]], [40])
        job, asked = self.read(40, act, language="auto")
        self.assertEqual(asked, [(40, "auto"), (34, "de"), (33, "de"), (6, "de")])  # the language is recognized once
        self.assertRegex(job.stages.told(), "Paused 0.1 s")

    def test_long_file_is_read_in_parts(self):
        fields = self.read(150, language="auto")[1]
        self.assertEqual((fields[0][1], {language for _, language in fields[1:]}), ("auto", {"de"}))  # recognized only once
        self.assertTrue(all(32 <= length <= 60 for length, _ in fields[:-1]), fields)
        self.assertGreaterEqual(sum(length for length, _ in fields), 150)

    def test_file_survives_a_gpu_failure(self):
        def act(n, job):
            if n == 7:
                raise engine.Failure("The device is lost.")
        job, asked = self.read(20, act)
        self.assertEqual([length for length, _ in asked], [20, 12])

    def test_late_messages_of_a_dropped_request_are_ignored(self):
        server, heard = whisper_server.WhisperServer(CFG, []), []
        listener = whisper_server.Listener(heard.append, voice=lambda *a: heard.append(a), share=heard.append)
        listener.name = "2.wav"
        server._listener = listener
        phrase = "[00:00:01.500 --> 01:00:02.000]   Привет."
        server._read_text(io.BytesIO(f"Received request: 1.wav\n{phrase}\nReceived request: 2.wav\n{phrase}\n".encode()))
        server._read_log(io.BytesIO("""main: processing '1.wav' (1 samples)
whisper_print_progress_callback: progress =  50%
main: processing '2.wav' (1 samples)
x: VAD segment 0: start = 1.50, end = 2.25 (duration: 0.75)
whisper_full_with_state: auto-detected language: en (p = 0.9)
whisper_print_progress_callback: progress = 100%""".encode()))
        self.assertEqual((heard, listener.count), ([(1.5, 3602.0, "Привет."), (1.5, 2.25), 1.0], 1))
        self.assertEqual((server.language, len(server.lines)), ("en", 3))

    def test_second_listening_only_adds(self):
        def answer(text):
            return lambda job, length, offset, language: [(offset, offset + length, text)] if text else []
        self.assertEqual(self.listen_again(answer("Середина.")), [(10, 19, "Середина.")])
        self.assertEqual(self.listen_again(answer("Э")), [(10, 19, "Да.")])
        self.assertEqual(self.listen_again(answer("")), [(10, 19, "Да.")])

    def test_second_listening_can_fail_or_be_cancelled(self):
        def crash(job, *a):
            raise engine.Failure("The engine stopped.")
        with self.assertLogs("engine", "ERROR"):
            self.assertEqual(self.listen_again(crash), [(10, 19, "Да.")])

        def cancel(job, *a):
            job.cancel()
            raise whisper_server.Dropped
        with self.assertRaises(engine.Cancelled), self.assertNoLogs("engine", "ERROR"):
            self.listen_again(cancel)

    def test_download_shows_time_left_and_resumes(self):
        data = bytes(range(256)) * 8192  # 2 MB, in 8 blocks
        asked, stop_at = [], [None]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                start = int((self.headers["Range"] or "bytes=0-")[6:-1])
                asked.append(start)
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                for i in range(start, len(data), 1 << 18):
                    if i == stop_at[0]:
                        return  # the connection drops
                    self.wfile.write(data[i:i + (1 << 18)])
                    self.wfile.flush()
                    time.sleep(.6)

            def log_message(self, *a):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        file = paths.MODELS / "test.bin"
        self.addCleanup(lambda: file.unlink(missing_ok=True))

        def download(sha=None):
            job = models.Download(models.Model(file.name, "Test", len(data), sha or hashlib.sha256(data).hexdigest(), "",
                                               f"http://127.0.0.1:{server.server_address[1]}/"))
            shown, out = [], []
            job.progress.connect(lambda *a: shown.append(a), Qt.DirectConnection)
            job.done.connect(out.append, Qt.DirectConnection)
            job.start()
            self.assertTrue(job.wait(20000))
            return shown, out[0]
        stop_at[0] = 1 << 19
        shown, error = download()
        self.assertTrue(error)
        self.assertFalse(file.exists())
        self.assertEqual(shown[0], ("Downloading Test: 0 MB of 2 MB", 0))
        stop_at[0] = None
        shown, error = download()
        self.assertEqual((error, asked, file.read_bytes() == data), ("", [0, 1 << 19], True))
        self.assertEqual(shown[0], ("Downloading Test: 1 MB of 2 MB", .25))
        self.assertEqual(shown[-1], ("Checking Test", 1))
        self.assertRegex(shown[-2][0], r"^Downloading Test: 2 MB of 2 MB, about 0:00:0[01] left$")
        self.assertEqual([f for _, f in shown], sorted(f for _, f in shown))
        file.unlink()
        self.assertIn("damaged", download("0" * 64)[1])
        self.assertEqual(list(paths.MODELS.glob("test*")), [])

    def test_time_left_of_a_download(self):
        job, now = models.Download(models.Model("x", "Big", 3_000_000_000, "", "")), [0]
        shown = []
        job.progress.connect(lambda text, f: shown.append(text), Qt.DirectConnection)
        with mock.patch.object(models.time, "monotonic", lambda: now[0]):
            have = 0
            for now[0] in range(100):  # 10 MB/s, then it slows down to 1
                have += 10_000_000 if now[0] < 50 else 1_000_000
                job._tell(have)
            self.assertEqual(shown[1], "Downloading Big: 20 MB of 3.0 GB")
            self.assertEqual(shown[40], "Downloading Big: 410 MB of 3.0 GB, about 0:04:19 left")
            self.assertEqual(shown[99], "Downloading Big: 550 MB of 3.0 GB, about 0:40:50 left")
            now[0] += 60  # it hung for a while
            job._tell(have)
            job._tell(have + 5)  # not more often than twice a second
            self.assertEqual(shown[100:], ["Downloading Big: 550 MB of 3.0 GB"])

    def test_quiet_speech_gets_louder(self):
        loud, quiet = (np.sin(np.arange(20 * 16000) / 20) * volume for volume in (15000, 150))
        pcm = np.concatenate([loud, quiet, loud]).astype(np.int16)
        path = HOME / "uneven.wav"
        sound = audio.WavFile(path)
        sound.write(pcm)
        sound.close()
        self.addCleanup(path.unlink)
        wav.level_file(path)
        even = np.fromfile(path, np.int16, offset=wav.HEADER)
        self.assertEqual(len(even), len(pcm))

        def peak(second):
            return int(np.abs(even[second * 16000:(second + 1) * 16000].astype(int)).max())
        for second, expected in ((5, 16000), (30, 1500), (55, 16000)):
            self.assertAlmostEqual(peak(second), expected, delta=expected / 50)
        self.assertLess(max(peak(i) for i in range(60)), 17000)  # the loud part next to the quiet one is not distorted
        for n in (1, 5000):  # shorter than anything it looks at
            short = np.full(n, -100, np.int16)
            wav.level(short)
            self.assertTrue((short < -900).all())

    def test_made_up_credits(self):
        for text, fake in (("Субтитры сделал DimaTorzok", True), ("Сделаем субтитры к лекции", False)):
            self.assertEqual(engine.is_credits(text), fake)


if __name__ == "__main__":
    unittest.main()
