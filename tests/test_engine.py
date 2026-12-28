"""Real transcription. Needs a built program: the Speechbrew folder next to the sources
or its path in the SPEECHBREW_BUILD variable."""
import difflib
import http.client
import json
import os
import shutil
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import common
from common import HOME, SOURCE, Qt, paths

import api
import api_job
import devices
import engine
import export
import file_job
import keeper
import live_job
import models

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
        cls.cfg = dict(model=MODEL, language="ru", device="auto", accurate=True, skip_silence=True, threads=0,
                       live=True, fast_live=False)
        cls.keeper = cls.load()

    @classmethod
    def tearDownClass(cls):
        cls.keeper.stop()

    @classmethod
    def load(cls, **cfg):
        """The engine, loaded the way the program does it."""
        k = keeper.Keeper({**cls.cfg, **cfg})
        k.gpus = cls.gpus
        k.refresh()
        assert common.until(k.ready, 150)
        return k

    def run_job(self, job):
        out = []
        job.done.connect(lambda s, e: out.append((s, e)), Qt.DirectConnection)
        job.start()
        return out

    def file(self, path, keeper=None, **cfg):
        job = file_job.FileJob(path, {**self.cfg, **cfg}, keeper or self.keeper)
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
        self.assertRegex(logged.output[-1], "Extracting audio .* Finding speech .* "
                                            "First text .* Transcribing ")
        self.check(segments)
        for start, end, text in segments:  # subtitles of a readable length
            self.assertLessEqual(len(text), engine.CUE + 5)
            self.assertLess(end - start, 12)
        self.assertNotRegex(export.plain(segments), r"\w-?\n\w")

    def test_file_on_cpu(self):
        on_cpu = self.load(device="cpu")
        self.addCleanup(on_cpu.stop)
        self.assertIsNone(on_cpu.server.gpu)
        self.check(self.file(SPEECH, on_cpu, accurate=False))

    def test_pause(self):
        """A recording and a request take the engine from a file in the middle, then the file goes on."""
        long = HOME / "long.wav"
        self.ffmpeg("-stream_loop", "5", "-i", SPEECH, long)
        whole = self.file(long)
        job = file_job.FileJob(long, self.cfg, self.keeper)
        out, server = self.run_job(job), self.keeper.server
        waits = []
        for heard in 0, 1, 8:
            self.assertTrue(common.until(lambda: len(job.segments) >= heard, 200))
            if not heard:
                time.sleep(1)  # while it is looking for speech or listening for the first time
            job.pause()
            began = time.monotonic()
            if heard == 1:
                live = live_job.LiveJob(HOME / "over.wav", self.cfg, self.keeper)
                segments, error = common.dictate(live, SPEECH)[1]
            else:
                segments, error = self.short(), ""
            waits.append(round(time.monotonic() - began, 1))
            self.assertEqual(error, "")
            self.check(segments)
            time.sleep(.3)
            count = len(job.segments)
            time.sleep(.7)
            self.assertEqual(len(job.segments), count)  # it really stands still
            job.resume()
        job.wait(300000)
        print("waited for the engine and the answer:", waits, "s")
        self.assertEqual(out[0][1], "")
        texts = [" ".join(t for _, _, t in found).lower() for found in (whole, out[0][0])]
        self.assertGreaterEqual(texts[1].count("святыню"), texts[0].count("святыню"))
        self.assertGreater(difflib.SequenceMatcher(None, *(t.split() for t in texts), autojunk=False).ratio(), .8)
        self.assertEqual(out[0][0], sorted(out[0][0]))
        self.assertIs(self.keeper.server, server)
        self.assertEqual(list(paths.TMP.iterdir()), [])

    def short(self):
        """The same speech as a short API request."""
        job = api_job.ApiJob(SPEECH, self.cfg, self.keeper)
        out = self.run_job(job)
        job.wait(150000)
        self.assertEqual(out[0][1], "")
        return out[0][0]

    def test_engine_that_died_is_replaced(self):
        doomed = self.load()
        self.addCleanup(doomed.stop)
        doomed.server._proc.kill()
        doomed.server._proc.wait()
        if doomed.server.gpu is None:  # there is nothing to switch to
            job = file_job.FileJob(SPEECH, self.cfg, doomed)
            out = self.run_job(job)
            with self.assertLogs("engine", "ERROR"):
                job.wait(150000)
            self.assertIn("stopped", out[0][1])
        else:
            with self.assertLogs("engine", "ERROR"):
                self.check(self.file(SPEECH, doomed))
            self.assertIsNone(doomed.server.gpu)
        self.assertFalse(doomed.suits())
        doomed.refresh()
        self.assertTrue(common.until(doomed.ready, 150) and doomed.suits())
        self.check(self.file(SPEECH, doomed))

    def test_stages_without_silence_search(self):
        shown, job = [], file_job.FileJob(SPEECH, {**self.cfg, "skip_silence": False}, self.keeper)
        job.status.connect(shown.append, Qt.DirectConnection)
        job.start()
        job.wait(150000)
        self.assertEqual(shown, ["Extracting audio", "Transcribing", "Transcribing"])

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
        shown, (segments, error) = common.dictate(live_job.LiveJob(HOME / "live.wav", self.cfg, self.keeper), SPEECH)
        self.assertEqual(error, "")
        self.check(segments)
        self.assertLessEqual(max(len(s[2]) for s in segments), engine.CUE + 5)
        if self.gpus:  # on the build machine's CPU the drafts may not keep up
            self.assertNotIn(shown[0], segments)
        self.assertIsNone(shown[-1])

    @unittest.skipUnless((BUILD / "models" / models.FAST.file).exists(), "Nemotron is not downloaded")
    def test_live_with_nemotron(self):
        paths.NEMO.exists() or self.skipTest("no Nemotron engine")
        both = self.load(fast_live=True)
        self.addCleanup(both.stop)
        for name in "fast.wav", "again.wav":  # one engine serves several recordings
            self.dictate_with_nemotron(both, name)

    def dictate_with_nemotron(self, both, name):
        job = live_job.LiveJob(HOME / name, {**self.cfg, "fast_live": True}, both)
        shown, (segments, error) = common.dictate(job, SPEECH)
        self.assertEqual((error, job.fast.failed), ("", False))
        self.check(segments)
        grey = [s[2] for s in shown if s and s not in segments]
        print(len(grey), grey[-1])
        self.assertGreater(len(grey), 5)
        self.assertIsNone(shown[-1])

    def test_api(self):
        """Real requests over the network. A file takes the engine in the middle of one of them."""
        cfg = {**self.cfg, "accurate": False, "api": True, "api_network": False, "api_key": "k", "api_port": 0}
        free = threading.Event()
        server = api.Api({**cfg, "language": "auto"}, self.keeper, free.is_set)
        server.listen()
        self.addCleanup(server.close)

        def ask(sound=SPEECH, **fields):
            head = '--b\r\nContent-Disposition: form-data; name='
            body = "".join(f'{head}"{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()) + f'{head}"file"; filename="a.mp3"\r\n\r\n'
            body = body.encode() + sound.read_bytes() + b"\r\n--b--\r\n"
            c = http.client.HTTPConnection("127.0.0.1", server.server.server_address[1], timeout=300)
            c.request("POST", "/v1/audio/transcriptions", body,
                      {"Content-Type": "multipart/form-data; boundary=b", "Authorization": "Bearer k"})
            return c.getresponse().read().decode()
        long, answers = HOME / "request.wav", []
        self.ffmpeg("-stream_loop", "3", "-i", SPEECH, long)
        request = threading.Thread(target=lambda: answers.append(json.loads(ask(long, response_format="verbose_json"))))
        request.start()
        time.sleep(1)
        self.assertEqual(answers, [])  # not its turn yet
        free.set()
        time.sleep(3)
        free.clear()
        time.sleep(.2)
        self.check(self.file(SPEECH))  # the queue goes first
        free.set()
        request.join(300)
        answer = answers[0]
        self.check([(s["start"], s["end"], s["text"]) for s in answer["segments"]])
        self.assertEqual(" ".join(s["text"] for s in answer["segments"]).lower().count("святыню"), 4)
        self.assertEqual(answer["language"], "ru")
        self.assertAlmostEqual(answer["duration"], 80, delta=20)
        answer = ask(response_format="srt", prompt="Революция. Блюла святыню. Полувека.")
        self.assertRegex(answer, r"^1\n00:00:0\d,\d+ --> ")
        self.check([(0, 0, answer)])  # with this prompt Whisper used to lose the start of the recording
        began = time.monotonic()
        self.check([(0, 0, ask(response_format="text"))])
        print("20 s of speech:", round(time.monotonic() - began, 1), "s")
        self.assertEqual(list(paths.TMP.iterdir()), [])

    def test_damaged_model(self):
        (paths.MODELS / "cut.bin").write_bytes((paths.MODELS / MODEL).read_bytes()[:50_000_000])
        with self.assertLogs("engine", "ERROR"):
            damaged = self.load(model="cut.bin")
        self.addCleanup(damaged.stop)
        self.assertIn("The model file is damaged", damaged.error)
        self.assertFalse(damaged.switched)  # the GPU is not to blame
        for job in (file_job.FileJob(SPEECH, self.cfg, damaged), live_job.LiveJob(SPEECH, self.cfg, damaged)):
            out = self.run_job(job)
            job.wait(60000)
            self.assertIn("The model file is damaged", out[0][1])

    def test_broken_file(self):
        bad = HOME / "bad.mp3"
        bad.write_bytes(b"garbage" * 500)
        job = file_job.FileJob(bad, self.cfg, self.keeper)
        out = self.run_job(job)
        job.wait(30000)
        self.assertIn("Could not read the file", out[0][1])


if __name__ == "__main__":
    unittest.main()
