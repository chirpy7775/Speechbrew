"""Real transcription. Needs a built program: the Speechbrew folder next to the sources
or its path in the SPEECHBREW_BUILD variable."""
import http.client
import json
import os
import shutil
import subprocess
import time
import unittest
from pathlib import Path
from unittest import mock

import common
from common import HOME, SOURCE, Qt, paths

import api
import devices
import engine
import export
import file_job
import live_job
import models
import warm_up

BUILD = Path(os.environ.get("SPEECHBREW_BUILD") or SOURCE.parent / "Speechbrew")
SPEECH = SOURCE / "tests" / "speech_ru.mp3"
MODEL = "ggml-small-q5_1.bin"


@unittest.skipUnless((BUILD / "models" / MODEL).exists(), "no built program")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.copytree(BUILD / "engine", paths.ENGINE, dirs_exist_ok=True)
        for m in (MODEL, paths.VAD_MODEL.name, models.FAST.file):
            if (BUILD / "models" / m).exists() and not (paths.MODELS / m).exists():
                try:
                    os.link(BUILD / "models" / m, paths.MODELS / m)
                except OSError:
                    shutil.copy(BUILD / "models" / m, paths.MODELS / m)
        cls.gpus = devices.find_gpus()
        print("\nGPUs:", [g["name"] for g in cls.gpus])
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
        with self.assertLogs("engine", "INFO") as logged:
            segments = self.file(SPEECH)
        print(logged.output[-1])
        self.assertRegex(logged.output[-1], "Extracting audio .* Loading model .* Finding speech .* "
                                            "First text .* Transcribing ")
        self.check(segments)
        for start, end, text in segments:  # subtitles of a readable length
            self.assertLessEqual(len(text), engine.CUE + 5)
            self.assertLess(end - start, 12)
        self.assertNotRegex(export.plain(segments), r"\w-?\n\w")

    def test_file_on_cpu(self):
        self.check(self.file(SPEECH, device="cpu", accurate=False))

    def test_preparing_the_gpu(self):
        gpu, out = engine.pick_gpu("auto", self.gpus), []
        job = warm_up.WarmUp(self.cfg, gpu, self.gpus)
        job.done.connect(out.append, Qt.DirectConnection)
        with self.assertLogs("engine", "INFO") as logged:
            job.start()
            job.wait(150000)
        print(logged.output, warm_up.drivers())
        self.assertEqual(out, [True])
        self.assertRegex(logged.output[-1], r"Loading model [\d.]+ s, First run [\d.]+ s$")
        self.assertEqual(list(paths.TMP.iterdir()), [])

    def test_stages_without_silence_search(self):
        shown, job = [], file_job.FileJob(SPEECH, {**self.cfg, "skip_silence": False}, self.gpus)
        job.status.connect(shown.append, Qt.DirectConnection)
        job.start()
        job.wait(150000)
        self.assertEqual(shown, ["Extracting audio", "Loading model", "Transcribing", "Transcribing"])

    def test_second_listening(self):
        """The first pass lost everything: all its phrases look like made-up credits."""
        with mock.patch.object(file_job, "is_credits", lambda text: True):
            segments = self.file(SPEECH)
        self.check(segments)
        self.assertEqual(segments, sorted(segments))
        self.assertEqual(list(paths.TMP.iterdir()), [])

    def test_speech_on_second_track(self):
        video = HOME / "obs.mkv"
        self.ffmpeg("-i", SPEECH, "-filter_complex", "anullsrc=r=48000:cl=stereo:d=20[silence]",
                    "-map", "[silence]", "-map", "0:a", "-c:a", "aac", video)
        self.check(self.file(video))

    def test_live(self):
        shown, (segments, error) = common.dictate(live_job.LiveJob(HOME / "live.wav", self.cfg, self.gpus), SPEECH)
        self.assertEqual(error, "")
        self.check(segments)
        self.assertLessEqual(max(len(s[2]) for s in segments), engine.CUE + 5)
        if self.gpus:  # on the build machine's CPU the drafts may not keep up
            self.assertNotIn(shown[0], segments)
        self.assertIsNone(shown[-1])

    @unittest.skipUnless((BUILD / "models" / models.FAST.file).exists(), "Nemotron is not downloaded")
    def test_live_with_nemotron(self):
        job = live_job.LiveJob(HOME / "fast.wav", {**self.cfg, "fast_live": True}, self.gpus)
        shown, (segments, error) = common.dictate(job, SPEECH)
        self.assertEqual((error, job.fast.failed), ("", False))
        self.check(segments)
        grey = [s[2] for s in shown if s and s not in segments]
        print(len(grey), grey[-1])
        self.assertGreater(len(grey), 5)
        self.assertIsNone(shown[-1])

    def test_api_alongside_a_file(self):
        """Real requests over the network while a queue file is being transcribed."""
        cfg = {**self.cfg, "accurate": False, "api": True, "api_network": False, "api_key": "k", "api_port": 0}
        server = api.Api({**cfg, "language": "auto"}, lambda: self.gpus, lambda: job)
        server.listen()
        self.addCleanup(server.close)
        job = None

        def ask(**fields):
            head = '--b\r\nContent-Disposition: form-data; name='
            body = "".join(f'{head}"{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()) + f'{head}"file"; filename="a.mp3"\r\n\r\n'
            body = body.encode() + SPEECH.read_bytes() + b"\r\n--b--\r\n"
            c = http.client.HTTPConnection("127.0.0.1", server.server.server_address[1], timeout=300)
            c.request("POST", "/v1/audio/transcriptions", body,
                      {"Content-Type": "multipart/form-data; boundary=b", "Authorization": "Bearer k"})
            return c.getresponse().read().decode()
        long = HOME / "long.wav"
        self.ffmpeg("-stream_loop", "4", "-i", SPEECH, long)
        job = file_job.FileJob(long, cfg, self.gpus)
        out = self.run_job(job)
        answer = json.loads(ask(response_format="verbose_json"))
        together = job.isRunning()
        self.check([(s["start"], s["end"], s["text"]) for s in answer["segments"]])
        self.assertEqual(answer["language"], "ru")
        self.assertAlmostEqual(answer["duration"], 20, delta=5)
        answer = ask(response_format="srt", prompt="Революция. Блюла святыню. Полувека.")
        self.assertRegex(answer, r"^1\n00:00:0\d,\d+ --> ")
        self.check([(0, 0, answer)])  # with this prompt Whisper used to lose the start of the recording
        began = time.monotonic()
        self.check([(0, 0, ask(response_format="text"))])
        print("20 s of speech, model already in memory:", round(time.monotonic() - began, 1), "s")
        job.wait(300000)
        self.assertEqual(out[0][1], "")
        self.check(out[0][0])
        self.assertTrue(together, "the file finished before the request")
        self.assertEqual(list(paths.TMP.iterdir()), [])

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
