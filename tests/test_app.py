import contextlib
import re
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import common
from common import HOME, audio, np, paths, spin, until
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QAbstractButton, QLabel, QMessageBox

import devices
import engine
import export
import file_job
import live_job
import models
import queue_list
import window

GPU = [{"index": 0, "name": "Test GPU", "discrete": True}]


HEARD = (0, 1, "Первая фраза."), (1, 2, "Вторая фраза.")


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
            time.sleep(.02)
        wav.close()
        self.done.emit("")


class FakeJob(QThread):
    """Стоит вместо FileJob и LiveJob: выдаёт две фразы и ждёт."""
    segment, progress, status, restarted = Signal(object), Signal(float), Signal(str), Signal()
    lag, done = Signal(float), Signal(object, str)
    made, hold = [], True
    heard, clean = HEARD, None  # что услышит первый прогон и все следующие (None - то же самое)

    def __init__(self, source, cfg, gpus, parent):
        super().__init__(parent)
        self.source, self.gpus, self.segments, self.end = Path(source), gpus, [], None
        self.words = FakeJob.heard if FakeJob.clean is None or not FakeJob.made else FakeJob.clean
        FakeJob.made.append(self)

    def cancel(self):
        self.end = "cancel"

    def finish(self):
        self.end = "finish"

    def run(self):
        for seg in self.words:
            self.segments.append(seg)
            self.segment.emit(seg)
        while FakeJob.hold and not self.end:
            time.sleep(.02)
        self.done.emit(None if self.end == "cancel" else self.segments, "")


class App(unittest.TestCase):
    def setUp(self):
        self.saved = audio.Recorder, file_job.FileJob, live_job.LiveJob, devices.find_gpus, QMessageBox.question
        audio.Recorder, file_job.FileJob, live_job.LiveJob = FakeRecorder, FakeJob, FakeJob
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
            self.assertTrue(until(lambda: not self.w.probing, 5))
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
            self.assertEqual([a.isEnabled() for a in actions()], [True, False, True, False, True])  # текста ещё нет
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
        """Записывает заметку с живым текстом до начала чистового прогона."""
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
        w.toggle_queue()  # прогон остановлен, полный текст есть только в черновике
        self.assertTrue(until(lambda: not w.job, 5))
        self.assertEqual(w.panel.title.text(), f"{name}.wav (draft)")
        self.assertIn("Первая", w.panel.text.toPlainText())

    def test_finished_recording_stays_on_screen(self):
        w = self.window()
        name = self.dictate(w)
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"])  # движок уже работает, файлы идут следом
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
        first = w.item
        w.start_record()
        self.assertTrue(until(lambda: w.live, 5))
        self.assertIsNone(w.job)
        self.assertEqual(first.text(1), "Waiting")
        w.toggle_record()
        self.assertTrue(until(lambda: not w.live and w.job, 5))
        FakeJob.hold = False
        self.assertTrue(until(lambda: len(self.texts()) == 4 and not w.job and not w.live, 8))
        self.assertFalse([t for t in self.texts() if "draft" in t])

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

    def test_live_waits_for_gpu(self):
        devices.find_gpus = lambda: time.sleep(1.5) or GPU
        w = self.window(ready=False)
        w.start_record()
        self.assertTrue(until(lambda: w.live, 5))
        self.assertEqual(w.live.gpus, GPU)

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
        self.assertEqual(self.texts(self.lesson), ["2.srt", "2.txt"])  # и половины от первого не осталось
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
                    self.assertIn("Первая", w.panel.text.toPlainText())  # живой текст виден, хоть и не сохранён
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
        w.job.done.disconnect(w.file_done)
        w.job.end = "finish"
        w.file_done([], "The engine stopped with an error (code 5).")
        self.assertEqual(self.texts(self.lesson), ["1 (incomplete).srt", "1 (incomplete).txt"])
        self.assertEqual(w.queue.topLevelItem(0).text(1), "Error")
        self.assertIn("code 5). Text so far is saved: 1 (incomplete).txt", w.file_status.text())

    def test_unsaved_draft_is_saved_on_exit(self):
        FakeJob.clean = ()  # и чистовой прогон ничего не найдёт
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

    def test_live_text_starts_after_the_current_file(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"], start=True)
        self.assertTrue(until(lambda: w.job, 5))
        w.start_record()
        spin(700)
        self.assertIn("after the current file", w.record_status.text())
        self.assertEqual((w.live, w.shown.path.stem), (None, "1"))
        w.job.finish()
        self.assertTrue(until(lambda: w.live and len(w.recording.segments) == 2, 5))
        self.assertEqual((w.job, len(w.queue.rows("done")), len(w.queue.rows("wait"))), (None, 1, 1))
        self.assertEqual(w.shown.path.stem, "1")  # готовый текст с экрана не убираем
        FakeJob.hold = False
        w.toggle_record()
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 3, 5))
        self.assertEqual([j.source.stem[:9] for j in FakeJob.made], ["1", "Recording", "Recording", "2"])

    def test_only_started_files_are_transcribed(self):
        w = self.window()
        w.add_files([self.lesson / "1.mp3", self.lesson / "2.mp3"])
        FakeJob.hold = False
        w.start_record()
        self.assertTrue(until(lambda: len(w.panel.segments) == 2, 5))
        w.toggle_record()
        self.assertTrue(until(lambda: w.queue.rows("done"), 5))
        spin(300)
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
        w.remove_files()  # строку идущей записи убрать нельзя
        self.assertEqual(w.queue.topLevelItemCount(), 2)

    def test_live_text_goes_before_files_while_gpu_is_searched(self):
        devices.find_gpus = lambda: time.sleep(1.5) or GPU
        w = self.window(ready=False)
        w.add_files([self.lesson / "1.mp3"], start=True)
        w.start_record()
        self.assertTrue(until(lambda: w.live, 5))
        self.assertIsNone(w.job)
        self.assertNotIn("Checking", w.file_status.text())
        FakeJob.hold = False
        w.toggle_record()
        self.assertTrue(until(lambda: len(w.queue.rows("done")) == 2, 5))
        self.assertEqual(self.texts(self.lesson), ["1.srt", "1.txt"])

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
        w.models_dialog.changed.emit()  # модель скачалась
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
        gap = np.concatenate([noise(7, 3000), noise(.15, 300), noise(3, 3000)])  # речь без пауз
        self.assertAlmostEqual(live_job.find_cut(gap, False) / 16000, 7.075, delta=.05)

    def live(self, seconds, think):
        """Диктует без пауз впятеро быстрее обычного. Возвращает [(начало, длина, сколько уже записано)]."""
        path, asked, out = HOME / "steady.wav", [], []
        path.unlink(missing_ok=True)

        class Job(live_job.LiveJob):
            def _serve(self, gpu):
                return ""

            def _ask(self, url, chunk, offset):
                asked.append((offset, len(chunk) / 16000, (path.stat().st_size - 44) / 32000))
                time.sleep(think)
                return []
        wav = audio.WavFile(path)
        job = Job(path, {"device": "cpu"}, [])
        job.done.connect(lambda s, e: out.append(e), Qt.DirectConnection)
        job.start()
        speech = np.random.default_rng(0).normal(0, 3000, seconds * 16000).astype(np.int16)
        for i in range(0, len(speech), 3200):
            wav.write(speech[i:i + 3200])
            time.sleep(.04)
        wav.close()
        job.finish()
        self.assertTrue(job.wait(20000))
        self.assertEqual(out, [""])
        end = 0
        for start, length, _ in asked:  # ничего не пропущено и не повторено
            self.assertAlmostEqual(start, end, places=3)
            end = start + length
        self.assertAlmostEqual(end, seconds, places=2)
        return asked

    def test_live_text_comes_every_ten_seconds(self):
        moments = [t for _, _, t in self.live(45, 0)]
        self.assertGreaterEqual(len(moments), 4)
        for a, b in zip([0] + moments, moments[:-1]):
            self.assertTrue(9.5 < b - a < 14, moments)

    def test_slow_computer_takes_bigger_pieces(self):
        lengths = [length for _, length, _ in self.live(90, 3)]  # на кусок уходит 15 с записи
        self.assertGreater(max(lengths[:-1]), 13)
        self.assertLessEqual(max(lengths), 28)

    def test_tracks(self):
        line = "  Stream #0:{}{}: Audio: aac (LC), 48000 Hz\n"
        self.assertEqual(file_job.mix_args(line.format(1, "")), [])
        self.assertIn("amix=inputs=2", file_job.mix_args(line.format(1, "") + line.format("2[0x3]", "(und)"))[1])
        self.assertEqual(file_job.mix_args(line.format(1, "(rus)") + line.format(2, "(eng)")), [])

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

    def test_made_up_credits(self):
        for text, fake in (("Субтитры сделал DimaTorzok", True), ("Сделаем субтитры к лекции", False)):
            self.assertEqual(engine.is_credits(text), fake)


if __name__ == "__main__":
    unittest.main()
