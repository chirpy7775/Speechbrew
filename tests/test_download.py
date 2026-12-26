"""First launch without models: a real download of the smallest one and transcription. Needs the internet and a built
program (the Speechbrew folder next to the sources, or its path in SPEECHBREW_BUILD)."""
import http.client
import os
import shutil
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from common import HOME, SOURCE, paths, until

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
        w.close()


class Links(unittest.TestCase):
    def test_all_models_are_in_place(self):
        """Big models are not downloaded for a test: the server tells the size and the checksum by itself."""
        for m in [*models.CATALOG, models.FAST]:
            with self.subTest(m.title):
                link = urlsplit(m.url + m.file)
                server = http.client.HTTPSConnection(link.netloc, timeout=30)
                self.addCleanup(server.close)
                server.request("HEAD", link.path)
                head = server.getresponse().headers
                self.assertEqual((head["X-Linked-Size"], head["X-Linked-Etag"]), (str(m.size), f'"{m.sha256}"'))


if __name__ == "__main__":
    unittest.main()
