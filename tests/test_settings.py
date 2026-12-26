import json
import unittest

import common  # noqa: F401  path to app
from settings import DEFAULTS, Settings


class Stored(unittest.TestCase):
    def setUp(self):
        self.path = Settings().path
        self.path.unlink(missing_ok=True)

    tearDown = setUp

    def test_values_survive_restart(self):
        Settings().put("language", "en")
        self.assertEqual(Settings()["language"], "en")
        self.assertEqual([p.name for p in self.path.parent.glob("settings*")], ["settings.json"])

    def test_wrong_values_are_replaced_by_defaults(self):
        wrong = {"formats": ["txt", "docx"], "device": "gpu:first", "source": "radio", "language": "xx",
                 "threads": -1, "accurate": "yes", "unknown": 1, "prepared": [1], "api": 1, "api_port": 70000, "api_key": "ключ"}
        self.path.write_text(json.dumps({**wrong, "model": "mine.bin"}), "utf-8")
        self.assertEqual(Settings(), {**DEFAULTS, "model": "mine.bin"})
        for text in ('{"language": "en', "[]", "", '{"formats": [["txt"]]}'):
            self.path.write_text(text, "utf-8")
            self.assertEqual(Settings(), DEFAULTS)

    def test_failed_write_keeps_the_old_file(self):
        cfg = Settings()
        cfg.put("language", "en")
        cfg["folder"] = object()  # saving will fail halfway
        with self.assertRaises(TypeError):
            cfg.put("model", "x.bin")
        self.assertEqual(Settings()["language"], "en")


if __name__ == "__main__":
    unittest.main()
