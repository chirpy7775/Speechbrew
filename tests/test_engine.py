"""Настоящее распознавание. Нужна собранная программа: папка Speechbrew рядом с исходниками
или путь к ней в переменной SPEECHBREW_BUILD."""
import os
import shutil
import subprocess
import time
import unittest
import wave
from pathlib import Path

import common
from common import HOME, SOURCE, Qt, audio, np, paths

import devices
import engine
import export
import file_job
import live_job

BUILD = Path(os.environ.get("SPEECHBREW_BUILD") or SOURCE.parent / "Speechbrew")
SPEECH = SOURCE / "tests" / "speech_ru.mp3"
MODEL = "ggml-small-q5_1.bin"


@unittest.skipUnless((BUILD / "models" / MODEL).exists(), "нет собранной программы")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.copytree(BUILD / "engine", paths.ENGINE, dirs_exist_ok=True)
        for m in (MODEL, paths.VAD_MODEL.name):
            if not (paths.MODELS / m).exists():
                try:
                    os.link(BUILD / "models" / m, paths.MODELS / m)
                except OSError:
                    shutil.copy(BUILD / "models" / m, paths.MODELS / m)
        cls.gpus = devices.find_gpus()
        print("\nвидеокарты:", [g["name"] for g in cls.gpus])
        cls.cfg = dict(model=MODEL, language="ru", device="auto", accurate=True, skip_silence=True, threads=0)

    def run_job(self, job):
        out = []
        job.done.connect(lambda s, e: out.append((s, e)), Qt.DirectConnection)
        job.start()
        return out

    def file(self, path, **cfg):
        job = file_job.FileJob(path, {**self.cfg, **cfg}, self.gpus)
        out = self.run_job(job)
        job.wait(150000)
        self.assertEqual(out[0][1], "")
        return out[0][0]

    def check(self, segments):
        text = " ".join(s[2] for s in segments).lower()
        for word in ("святыню", "общественная", "революции", "ошибочность"):
            self.assertIn(word, text)

    def ffmpeg(self, *args):
        subprocess.run([paths.FFMPEG, "-v", "error", "-y", *map(str, args)], check=True, stdin=subprocess.DEVNULL)

    def test_file_on_gpu_or_auto(self):
        segments = self.file(SPEECH)
        self.check(segments)
        for start, end, text in segments:  # субтитры читаемой длины
            self.assertLessEqual(len(text), engine.CUE + 5)
            self.assertLess(end - start, 12)
        self.assertNotRegex(export.plain(segments), r"\w-?\n\w")

    def test_file_on_cpu(self):
        self.check(self.file(SPEECH, device="cpu", accurate=False))

    def test_speech_on_second_track(self):
        video = HOME / "obs.mkv"
        self.ffmpeg("-i", SPEECH, "-filter_complex", "anullsrc=r=48000:cl=stereo:d=20[silence]",
                    "-map", "[silence]", "-map", "0:a", "-c:a", "aac", video)
        self.check(self.file(video))

    def test_live(self):
        source = HOME / "speech.wav"
        self.ffmpeg("-i", SPEECH, "-ar", "16000", "-ac", "1", source)
        with wave.open(str(source)) as f:
            pcm = np.frombuffer(f.readframes(10 ** 9), np.int16)
        path = HOME / "live.wav"
        wav = audio.WavFile(path)
        job = live_job.LiveJob(path, self.cfg, self.gpus)
        shown = []
        job.segment.connect(shown.append, Qt.DirectConnection)
        job.draft.connect(shown.append, Qt.DirectConnection)
        out = self.run_job(job)
        for i in range(0, len(pcm), 1600):
            wav.write(pcm[i:i + 1600])
            time.sleep(.1)
        wav.close()
        job.finish()
        job.wait(60000)
        self.assertEqual(out[0][1], "")
        self.check(out[0][0])
        self.assertLessEqual(max(len(s[2]) for s in out[0][0]), engine.CUE + 5)
        if self.gpus:  # на процессоре сборочной машины черновики могут не успевать
            self.assertNotIn(shown[0], out[0][0])
        self.assertIsNone(shown[-1])

    def test_damaged_model(self):
        (paths.MODELS / "cut.bin").write_bytes((paths.MODELS / MODEL).read_bytes()[:50_000_000])
        switched = []
        for job in (file_job.FileJob(SPEECH, {**self.cfg, "model": "cut.bin"}, self.gpus),
                    live_job.LiveJob(SPEECH, {**self.cfg, "model": "cut.bin"}, self.gpus)):
            job.status.connect(switched.append, Qt.DirectConnection)
            out = self.run_job(job)
            job.wait(60000)
            self.assertIn("The model file is damaged", out[0][1])
        self.assertFalse([s for s in switched if "GPU" in s])

    def test_broken_file(self):
        bad = HOME / "bad.mp3"
        bad.write_bytes(b"garbage" * 500)
        job = file_job.FileJob(bad, self.cfg, self.gpus)
        out = self.run_job(job)
        job.wait(30000)
        self.assertIn("Could not read the file", out[0][1])


if __name__ == "__main__":
    unittest.main()
