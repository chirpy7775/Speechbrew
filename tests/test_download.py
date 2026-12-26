"""First launch without models: a real download of the smallest one and transcription, then Nemotron. Needs the internet
and a built program (the Speechbrew folder next to the sources, or its path in SPEECHBREW_BUILD)."""
import os
import shutil
import unittest
from pathlib import Path

import common
from common import HOME, SOURCE, paths, until
from PySide6.QtWidgets import QMessageBox

import live_job
import models
import window

BUILD = Path(os.environ.get("SPEECHBREW_BUILD") or SOURCE.parent / "Speechbrew")


@unittest.skipUnless((BUILD / "engine").exists(), "no built program")
class FirstStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.copytree(BUILD / "engine", paths.ENGINE, dirs_exist_ok=True)

    def test_download_then_transcribe(self):
        shutil.copy(BUILD / "models" / paths.VAD_MODEL.name, paths.VAD_MODEL)
        lesson = HOME / "занятие"
        lesson.mkdir()
        shutil.copy(SOURCE / "tests" / "speech_ru.mp3", lesson)
        w = window.Window()
        w.show()
        w.add_files([lesson / "speech_ru.mp3"], start=True)
        dialog = w.models_dialog
        self.assertTrue(until(dialog.isVisible, 60))
        dialog.table.setCurrentItem(dialog.table.topLevelItem(0))
        self.assertEqual(dialog.current(), "ggml-tiny-q5_1.bin")
        dialog.toggle_download()
        self.assertTrue(until(lambda: not dialog.download, 120))
        self.assertIn("downloaded", dialog.message.text())
        text = lesson / "speech_ru.txt"
        self.assertTrue(until(lambda: text.exists() and not w.job, 120))
        self.assertGreater(len(text.read_text("utf-8-sig")), 100)

        # fast live text: the checkbox downloads the model for it by itself
        QMessageBox.question = lambda *_: QMessageBox.Yes
        w.settings.fast.setChecked(True)
        self.assertTrue(dialog.download)
        self.assertTrue(until(lambda: not dialog.download, 600))
        self.assertTrue(models.fast_installed() and w.cfg["fast_live"], dialog.message.text())
        job = live_job.LiveJob(HOME / "live.wav", {**w.cfg, "device": "cpu"}, [])
        shown, (segments, error) = common.dictate(job, SOURCE / "tests" / "speech_ru.mp3")
        self.assertEqual((error, job.fast.failed), ("", False))
        grey = [s[2] for s in shown if s and s not in segments]
        print(len(grey), grey[-1])
        self.assertGreater(len(grey), 5)
        self.assertIsNone(shown[-1])
        w.close()


if __name__ == "__main__":
    unittest.main()
