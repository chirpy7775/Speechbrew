"""Первый запуск без моделей: настоящая загрузка самой маленькой и распознавание. Нужны интернет
и собранная программа (папка Speechbrew рядом с исходниками или путь к ней в SPEECHBREW_BUILD)."""
import os
import shutil
import unittest
from pathlib import Path

import common
from common import HOME, SOURCE, paths, until

import window

BUILD = Path(os.environ.get("SPEECHBREW_BUILD") or SOURCE.parent / "Speechbrew")


@unittest.skipUnless((BUILD / "engine").exists(), "нет собранной программы")
class FirstStart(unittest.TestCase):
    def test_download_then_transcribe(self):
        shutil.copytree(BUILD / "engine", paths.ENGINE, dirs_exist_ok=True)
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
        w.close()


if __name__ == "__main__":
    unittest.main()
