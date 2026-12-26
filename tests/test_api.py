"""The API without the real engine: parsing requests, responses, the queue and the tab."""
import contextlib
import http.client
import io
import json
import random
import socket
import subprocess
import sys
import threading
import time
import unittest
from email.message import Message
from types import SimpleNamespace

import common
from common import HOME, audio, np, paths, spin, until
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QMessageBox

import api
import api_job
import devices
import engine
import file_job
import live_job
import test_app
import warm_up
import window

SMALL, BASE = "ggml-small-q5_1.bin", "ggml-base-q5_1.bin"
HEARD = [(0.0, 1.5, "Первая фраза."), (1.5, 3.0, "Вторая фраза.")]


class Job(QThread):
    """Replaces FileJob and ApiJob. Holds queue files (queue) and requests (api) separately while their name is in hold."""
    segment, progress, status, restarted = Signal(object), Signal(float), Signal(str), Signal()
    done = Signal(object, str)
    made, going, hold, failure, cpu_engine = [], [], set(), None, None

    def __init__(self, source, cfg, gpus, owner):  # the window for FileJob, the model keeper for ApiJob
        super().__init__(owner if isinstance(owner, window.Window) else None)
        self.kind = "api" if str(source).endswith(".upload") else "queue"
        self.cfg, self.gpus, self.segments, self.ended = dict(cfg), gpus, [], False
        self.sound = open(source, "rb").read() if self.kind == "api" else b""
        self.language, self.duration = "ru", 3.0
        Job.made.append(self)

    def cancel(self):
        self.ended = True

    def run(self):
        Job.going.append(self.kind)
        self.status.emit("Transcribing")
        self.progress.emit(.4)
        while self.kind in Job.hold and not self.ended:
            time.sleep(.01)
        failure = Job.failure if self.kind == "api" else None
        self.failure = failure
        self.segments = [] if failure or self.ended or self.sound == b"silence" else list(HEARD)
        Job.going.remove(self.kind)
        self.done.emit(None if self.ended else self.segments, str(failure or ""))


def form(fields=(), sound=b"sound", name='filename="a.mp3"', boundary="xYz"):
    """The request body. fields are pairs because names may repeat."""
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields]
    if sound is not None:
        parts.insert(len(parts) // 2, f'--{boundary}\r\nContent-Disposition: form-data; name="file"; {name}\r\n'
                     f'Content-Type: audio/mpeg\r\n\r\n'.encode() + sound + b"\r\n")
    return b"".join(parts) + f"--{boundary}--\r\n".encode()


class Server(unittest.TestCase):
    def setUp(self):
        for where, name, fake in ((audio, "Recorder", test_app.FakeRecorder), (file_job, "FileJob", Job),
                                  (api_job, "ApiJob", Job), (live_job, "LiveJob", test_app.FakeJob),
                                  (warm_up, "WarmUp", test_app.FakeWarmUp),
                                  (devices, "find_gpus", lambda: test_app.GPU),
                                  (QMessageBox, "question", staticmethod(self.question))):
            self.addCleanup(setattr, where, name, getattr(where, name))
            setattr(where, name, fake)
        test_app.FakeWarmUp.made, test_app.FakeWarmUp.hold = [], False
        test_app.FakeJob.made, test_app.FakeJob.hold = [], True
        Job.made, Job.hold, Job.failure, self.asked = [], set(), None, []
        for m in (SMALL, BASE):
            (paths.MODELS / m).write_bytes(b"x")
        for f in (*paths.TMP.iterdir(), *paths.RECORDINGS.iterdir(), *paths.TRANSCRIPTS.iterdir()):
            f.unlink()
        with socket.create_server(("127.0.0.1", 0)) as s:
            self.port = s.getsockname()[1]
        (paths.DATA / "settings.json").write_text(json.dumps(
            {"model": SMALL, "api": True, "api_port": self.port}), "utf-8")
        self.w = window.Window()
        self.w.show()
        self.addCleanup(self.shut)
        self.assertTrue(until(lambda: not self.w.probing and not self.w.warm, 5))
        self.tab = self.w.api_tab

    def question(self, *a, **k):
        self.asked.append(a[2])
        return QMessageBox.Yes

    def shut(self):
        self.w.close()
        spin(50)
        (paths.MODELS / BASE).unlink(missing_ok=True)

    def ask(self, method="POST", path="/v1/audio/transcriptions", body=None, headers=(), port=None):
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=20)
        with contextlib.closing(c):
            kind = {"Content-Type": "multipart/form-data; boundary=xYz"} if method == "POST" else {}
            c.request(method, path, body, {**kind, **dict(headers)})
            return self.answer(c)

    @staticmethod
    def answer(c):
        r = c.getresponse()
        text = r.read().decode()
        return r.status, json.loads(text) if "json" in r.getheader("Content-Type") else text

    def send(self, sound=b"sound", headers=(), **fields):
        return self.ask(body=form(fields.items(), sound), headers=headers)

    def later(self, **fields):
        """A request in the background. Returns the list the answer will go to."""
        out = []

        def work():
            try:
                out.append(self.send(**fields))
            except Exception as e:
                out.append(e)
        threading.Thread(target=work, daemon=True).start()
        return out

    def rows(self):
        spin(50)
        items = [self.tab.list.topLevelItem(i) for i in range(self.tab.list.topLevelItemCount())]
        return [(i.text(0), i.text(1)) for i in items]

    def refused(self, answer, status, words, param=None):
        self.assertEqual(answer[0], status, answer)
        self.assertRegex(answer[1]["error"]["message"], words)
        self.assertEqual(answer[1]["error"]["param"], param)

    # ---------- responses ----------

    def test_every_format(self):
        said = "Первая фраза. Вторая фраза."
        self.assertEqual(self.send(), (200, {"text": said}))
        self.assertEqual(self.send(response_format="json"), (200, {"text": said}))
        self.assertEqual(self.send(response_format="text"), (200, said + "\n"))
        self.assertIn("1\n00:00:00,000 --> ", self.send(response_format="srt")[1])
        self.assertTrue(self.send(response_format="vtt")[1].startswith("WEBVTT\n\n00:00:00.000 --> "))
        self.assertEqual(self.send(response_format="verbose_json")[1], {
            "task": "transcribe", "language": "ru", "duration": 3.0, "text": said,
            "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": "Первая фраза."},
                         {"id": 1, "start": 1.5, "end": 3.0, "text": "Вторая фраза."}]})
        self.assertEqual(self.send(b"silence"), (200, {"text": ""}))
        self.assertEqual(self.send(b"silence", response_format="srt"), (200, ""))
        self.assertEqual({job.sound for job in Job.made}, {b"sound", b"silence"})
        self.assertEqual(list(paths.TMP.iterdir()), [])
        self.assertEqual(list(paths.TRANSCRIPTS.iterdir()), [])
        self.assertEqual(self.rows()[0], ("a.mp3", "No speech"))
        self.assertRegex(self.rows()[-1][1], r"^Done in 0:00:0\d$")

    def test_request_settings(self):
        self.send()
        self.assertEqual([Job.made[-1].cfg[k] for k in ("model", "language")], [SMALL, "ru"])
        self.assertEqual(Job.made[-1].gpus, test_app.GPU)
        self.send(model="base-q5_1", language="EN", prompt="Speechbrew, Влад", temperature="0.2", stream="true",
                  **{"timestamp_granularities[]": "segment", "unknown": "x"})
        self.assertEqual(Job.made[-1].cfg, {**self.w.cfg, "model": BASE, "language": "en"})  # the rest has no effect
        self.send(model=BASE, language="", temperature="", response_format="")
        self.assertEqual([Job.made[-1].cfg[k] for k in ("model", "language")], [BASE, "ru"])
        self.assertEqual((self.w.cfg["model"], self.w.cfg["language"]), (SMALL, "ru"))  # the shared settings are untouched

    def test_models(self):
        status, answer = self.ask("GET", "/v1/models")
        self.assertEqual((status, answer["object"]), (200, "list"))
        self.assertEqual([m["id"] for m in answer["data"]], ["whisper-1", "base-q5_1", "small-q5_1"])
        self.refused(self.send(model="gpt-4o"), 404, "'gpt-4o' does not exist. Available: whisper-1, base-q5_1, small", "model")
        for m in (SMALL, BASE):
            (paths.MODELS / m).unlink()
        self.w.settings.refresh_models()
        self.assertEqual(self.ask("GET", "/v1/models")[1]["data"], [])
        self.refused(self.send(), 404, "No model yet", "model")

    def test_wrong_requests(self):
        for param, value in (("response_format", "docx"), ("language", "russian"), ("language", "-m")):
            self.refused(self.send(**{param: value}), 400, f"Unknown {param} '{value}'", param)
        self.refused(self.send(**{"timestamp_granularities[]": "word"}), 400, "Word timestamps", "timestamp_granularities")
        self.refused(self.send(None), 400, "'file' field", "file")
        self.refused(self.ask(body=b"{}", headers={"Content-Type": "application/json"}), 400, "multipart/form-data")
        self.refused(self.ask(body=b"garbage"), 400, "ended too early")
        self.refused(self.ask(body=form()[:-20]), 400, "ended too early")
        self.refused(self.send(x="y" * (api.FIELDS + 1)), 413, "too long")
        self.refused(self.ask(path="/v1/audio/translations", body=form()), 404, "Unknown address /v1/audio/translations")
        self.refused(self.ask("GET", "/v1/audio/transcriptions"), 405, "Use POST")
        self.refused(self.ask("PUT", "/v1/models"), 501, "Unsupported")
        for start in api.PLAYLISTS:
            self.refused(self.send(start + b" version 1.0\nfile 'C:/secret.mp3'"), 400, "Playlists", "file")
        self.assertEqual((Job.made, list(paths.TMP.iterdir()), self.w.api.active), ([], [], set()))
        self.assertIn(("/v1/audio/translations", "Error"), self.rows())
        self.assertEqual(self.send()[0], 200)  # still works after all this

    def test_not_http(self):
        for raw in (b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03\r\n\r\n", b"GET\r\n\r\n", b"POST / HTTP/9\r\n\r\n",
                    b"POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
                    b"POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=xYz\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\nzz\r\n", b"\r\n", b""):
            with socket.create_connection(("127.0.0.1", self.port), 5) as s:
                s.sendall(raw)
                s.shutdown(socket.SHUT_WR)
                with contextlib.suppress(ConnectionError):
                    while s.recv(1000):
                        pass
        self.assertEqual(self.send()[0], 200)

    def test_failures(self):
        Job.failure = engine.BadInput("The file has no audio track")
        self.refused(self.send(), 400, "no audio track")
        Job.failure = engine.Failure("Out of memory. Choose a smaller model.")
        answer = self.send()
        self.refused(answer, 500, "Out of memory")
        self.assertEqual(answer[1]["error"]["type"], "server_error")
        self.assertEqual([status for _, status in self.rows()], ["Error", "Error"])
        self.assertIn("Out of memory", self.tab.list.topLevelItem(0).toolTip(1))

    def test_disk_is_not_filled(self):
        real = api.shutil.disk_usage
        self.addCleanup(setattr, api.shutil, "disk_usage", real)
        api.shutil.disk_usage = lambda p: SimpleNamespace(
            free=api.RESERVE + 100_000 - sum(f.stat().st_size for f in paths.TMP.iterdir()))
        self.assertEqual(self.send(b"x" * 50_000)[0], 200)
        self.refused(self.send(b"x" * 300_000), 507, "Not enough disk space")
        self.assertEqual(list(paths.TMP.iterdir()), [])

    # ---------- upload ----------

    def test_names(self):
        for name, shown in (('filename="Лекция 1.m4a"', "Лекция 1.m4a"), (r'filename="C:\Files\a \"b\".mp3"', 'a "b".mp3'),
                            ("filename*=utf-8''%D0%B0%20%D0%B1.ogg", "а б.ogg"), ('filename="../../x.wav"', "x.wav"),
                            ("", "audio")):
            self.assertEqual(self.ask(body=form(name=name))[0], 200)
            self.assertEqual(self.rows()[0][0], shown)

    def test_chunked_upload(self):
        sound = random.Random(1).randbytes(300_000)
        body = form([("response_format", "text")], sound)
        pieces = [body[i:i + 7001] for i in range(0, len(body), 7001)]
        self.assertEqual(self.ask(body=iter(pieces))[0], 200)
        self.assertEqual(Job.made[-1].sound, sound)

    def test_parsing_does_not_depend_on_pieces(self):
        dice = random.Random(2)
        headers = Message()
        headers["Content-Type"] = 'multipart/form-data; boundary="xYz"'
        for _ in range(300):  # the audio itself may contain parts of the boundary
            sound = b"".join(dice.choice([b"\r\n--xY", b"\r\n--", b"\r", b"\n", b"--xYz", b"a", b"\0"]) for _ in range(12))
            if b"\r\n--xYz" in sound:
                continue
            left = io.BytesIO(form([("a", "1"), ("b", "2"), ("a", "3")], sound))
            body, out = SimpleNamespace(read=lambda left=left: left.read(dice.randint(1, 40))), io.BytesIO()
            out.close = lambda: None
            fields = api.read_form(body, headers, lambda name, out=out: contextlib.nullcontext(out))
            self.assertEqual((fields, out.getvalue()), ({"a": ["1", "3"], "b": ["2"]}, sound))

    def test_one_connection_for_many_requests(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        for _ in range(3):
            c.request("POST", "/v1/audio/transcriptions", form(), {"Content-Type": "multipart/form-data; boundary=xYz"})
            self.assertEqual(self.answer(c)[0], 200)
            sock = c.sock
        self.assertIs(c.sock, sock)
        self.tab.on.setChecked(False)
        c.request("GET", "/v1/models")
        self.refused(self.answer(c), 503, "turned off")
        c.close()

    # ---------- key ----------

    def test_key(self):
        self.assertEqual(self.ask("GET", "/v1/models", headers={"Authorization": "Bearer anything"})[0], 200)
        self.tab.key.setText("s3cret")
        for sent in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"}, {"Authorization": "Bearer s3cret2"}):
            answer = self.ask("GET", "/v1/models", headers=sent)
            self.refused(answer, 401, "API key")
            self.assertEqual(answer[1]["error"]["code"], "invalid_api_key")
        # the answer is visible even if the client sends the whole file first
        self.refused(self.send(b"x" * 20_000_000, {"Authorization": "Bearer wrong"}), 401, "API key")
        self.assertEqual((Job.made, list(paths.TMP.iterdir())), ([], []))
        self.assertEqual(self.send(headers={"Authorization": "bearer s3cret"})[0], 200)
        self.assertEqual(self.ask("GET", "/")[0], 200)  # checking that the program responds needs no key
        self.assertEqual(self.w.cfg["api_key"], "s3cret")
        self.assertEqual(self.tab.key.validator().validate("ключ", 0)[0].name, "Invalid")

    # ---------- together with the rest of the program ----------

    def test_works_alongside_the_queue(self):
        Job.hold = {"queue"}
        self.w.add_files([HOME / "long.mp3"], start=True)
        self.assertTrue(until(lambda: self.w.job, 5))
        for _ in range(3):
            self.assertEqual(self.send()[0], 200)
        self.assertTrue(self.w.job.isRunning())  # the file was being transcribed all this time
        spin(50)
        self.assertEqual((self.w.file_status.text(), self.w.queue.topLevelItem(0).text(1)), ("Transcribing", "40%"))
        Job.hold = {"api"}  # and the other way round: the file ends while the request is still running
        out = self.later()
        self.assertTrue(until(lambda: not self.w.job and Job.going == ["api"], 5))
        self.assertEqual(self.w.queue.topLevelItem(0).text(1), "Done")
        self.assertEqual((out, self.rows()[0]), ([], ("a.mp3", "40%")))
        self.w.add_files([HOME / "next.mp3"], start=True)
        self.assertTrue(until(lambda: self.w.queue.topLevelItem(1).text(1) == "Done", 5))
        Job.hold = set()
        self.assertTrue(until(lambda: out, 5))
        self.assertEqual(out[0][0], 200)

    def test_works_alongside_a_recording(self):
        self.w.start_record()
        self.assertTrue(until(lambda: self.w.live, 5))
        self.assertEqual(self.send()[0], 200)
        self.assertTrue(self.w.live.isRunning() and self.w.recorder.isRunning())

    def test_requests_go_one_by_one(self):
        Job.hold, outs = {"api"}, []
        for i in range(4):
            outs.append(self.later(sound=b"%d" % i))
            self.assertTrue(until(lambda: len(self.rows()) == i + 1 and self.rows()[0][1] != "Receiving", 5))
        self.assertEqual([status for _, status in self.rows()], ["Waiting"] * 3 + ["40%"])
        self.assertEqual(len(Job.made), 1)
        Job.hold = set()
        self.assertTrue(until(lambda: all(outs), 10))
        self.assertEqual([job.sound for job in Job.made], [b"0", b"1", b"2", b"3"])
        self.assertEqual({out[0][0] for out in outs}, {200})

    def test_waits_for_the_gpu(self):
        test_app.FakeWarmUp.hold = True
        self.w.settings.model.setCurrentIndex(self.w.settings.model.findData(BASE))
        self.assertTrue(self.w.warm)
        out = self.later()
        spin(500)
        self.assertEqual((out, Job.made, self.rows()), ([], [], [("a.mp3", "Waiting")]))
        test_app.FakeWarmUp.hold = False
        self.assertTrue(until(lambda: out, 5))
        self.assertEqual((out[0][0], Job.made[0].cfg["model"]), (200, BASE))

    def test_client_that_left_is_not_served(self):
        Job.hold, body = {"api"}, form()
        head = ("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=xYz\r\n"
                f"Content-Length: {len(body)}\r\n\r\n").encode()
        first, second = (socket.create_connection(("127.0.0.1", self.port)) for _ in range(2))
        first.sendall(head + body)
        self.assertTrue(until(lambda: Job.made, 5))
        second.sendall(head + body)
        third = socket.create_connection(("127.0.0.1", self.port))
        third.sendall(head + body[:50])
        self.assertTrue(until(lambda: len(self.w.api.line) == 2 and len(self.w.api.active) == 3, 5))
        for s in (third, second, first):  # still sending, waiting for its turn, being transcribed
            s.close()
        self.assertTrue(until(lambda: not self.w.api.active, 5))
        self.assertTrue(Job.made[0].ended)
        self.assertEqual((len(Job.made), list(paths.TMP.iterdir())), (1, []))
        Job.hold = set()
        self.assertEqual(self.send()[0], 200)

    def test_turning_off_stops_requests(self):
        Job.hold = {"api"}
        outs = [self.later(), self.later()]
        self.assertTrue(until(lambda: len(self.w.api.line) == 2, 5))
        self.tab.on.setChecked(False)
        self.assertTrue(until(lambda: all(outs), 5))
        for out in outs:
            self.refused(out[0], 503, "turned off")
        with self.assertRaises(ConnectionError):
            self.ask("GET", "/")
        self.assertFalse(self.tab.address.isEnabled())
        Job.hold = set()
        self.tab.on.setChecked(True)
        self.assertEqual(self.send()[0], 200)

    def test_closing_the_program(self):
        Job.hold = {"api"}
        out = self.later()
        self.assertTrue(until(lambda: Job.made, 5))
        self.w.close()
        self.assertRegex(self.asked[0], "Another program is waiting")
        self.assertTrue(until(lambda: out, 5))
        self.assertEqual((list(paths.TMP.iterdir()), self.w.api.active), ([], set()))
        with self.assertRaises(ConnectionError):
            self.ask("GET", "/")

    def test_model_in_use_cannot_be_deleted(self):
        Job.hold = {"api"}
        self.later()
        self.assertTrue(until(lambda: Job.made, 5))
        self.assertTrue(self.w.models_dialog.busy())
        self.assertFalse(self.w.busy())  # but the queue and recording are free
        Job.hold = set()
        self.assertTrue(until(lambda: not self.w.models_dialog.busy(), 5))

    # ---------- tab ----------

    def test_moving_to_another_port_keeps_started_requests(self):
        Job.hold = {"api"}
        out = self.later()
        self.assertTrue(until(lambda: Job.made, 5))
        with socket.create_server(("127.0.0.1", 0)) as s:
            other = s.getsockname()[1]
        self.tab.port.setValue(other)
        self.assertEqual(self.tab.address.text(), f"http://127.0.0.1:{other}/v1")
        self.assertEqual(self.ask("GET", "/", port=other)[0], 200)
        self.tab.port.setValue(self.port)  # back again, although an old connection on it is still alive
        self.assertEqual((self.tab.warning.text(), self.ask("GET", "/")[0]), ("", 200))
        Job.hold = set()
        self.assertTrue(until(lambda: out, 5))
        self.assertEqual(out[0][0], 200)

    def test_busy_port(self):
        for network, host in enumerate(("127.0.0.1", "0.0.0.0")):
            with socket.create_server((host, 0)) as s:
                self.tab.network.setCurrentIndex(network)
                self.tab.port.setValue(s.getsockname()[1])
                self.assertRegex(self.tab.warning.text(), r"^Port \d+ is taken by another program")
                self.assertFalse(self.tab.address.isEnabled())
        self.tab.network.setCurrentIndex(0)
        self.tab.port.setValue(self.port)
        self.assertEqual((self.tab.warning.text(), self.ask("GET", "/")[0]), ("", 200))

    def test_local_network(self):
        self.assertEqual(self.w.api.server.server_address[0], "127.0.0.1")
        self.addCleanup(setattr, api, "addresses", api.addresses)
        mine = api.addresses()
        for host in mine[:1]:
            with self.assertRaises(OSError):
                socket.create_connection((host, self.port), 3)
        api.addresses = lambda: ["192.168.1.5", "172.17.0.1"]
        self.tab.network.setCurrentIndex(1)
        self.assertEqual(self.w.api.server.server_address[0], "0.0.0.0")
        self.assertEqual(self.tab.address.text(), f"http://192.168.1.5:{self.port}/v1")
        self.assertIn("172.17.0.1", self.tab.note.text())
        self.assertIn("set an API key", self.tab.warning.text())
        self.tab.key.setText("k")
        self.assertEqual(self.tab.warning.text(), "")
        for host in ["127.0.0.1", *mine[:1]]:
            socket.create_connection((host, self.port), 3).close()
        api.addresses = lambda: []
        self.tab.refresh()
        self.assertIn("not connected", self.tab.warning.text())
        self.tab.network.setCurrentIndex(0)
        self.assertEqual((self.tab.warning.text(), self.tab.note.text()), ("", ""))

    def test_settings_survive_restart(self):
        self.tab.key.setText("k1")
        self.tab.port.setValue(self.port)
        self.w.close()
        self.w = window.Window()
        self.assertEqual((self.w.api_tab.on.isChecked(), self.w.api_tab.key.text(), self.w.api_tab.port.value()),
                         (True, "k1", self.port))
        self.assertEqual(self.ask("GET", "/")[1]["name"], "Speechbrew")
        self.w.api_tab.on.setChecked(False)
        self.w.close()
        self.w = window.Window()
        self.assertIsNone(self.w.api.server)

    def test_list_keeps_last_requests(self):
        for i in range(130):
            self.w.api.told.emit(1000 + i, f"{i}.mp3", "Done", "")
        self.assertEqual((len(self.rows()), self.rows()[0][0], len(self.tab.rows)), (100, "129.mp3", 100))


class Default(unittest.TestCase):
    def test_off_until_asked(self):
        (paths.DATA / "settings.json").unlink(missing_ok=True)
        self.assertEqual({k: v for k, v in window.Settings().items() if k.startswith("api")},
                         {"api": False, "api_network": False, "api_port": 8484, "api_key": ""})

    def test_turns_on_the_cpu(self):
        """Real counter processes instead of engines: only one runs at any moment, and none is left frozen."""
        self.addCleanup(setattr, api_job, "SLICE", api_job.SLICE)
        api_job.SLICE = .6

        def engine_(name):
            code = f"import time\nwhile True: open({str(HOME / name)!r}, 'ab').write(b'x'); time.sleep(.01)"
            p = subprocess.Popen([sys.executable, "-c", code])
            self.addCleanup(lambda: (p.kill(), p.wait()))
            self.assertTrue(until((HOME / name).exists, 5))
            return SimpleNamespace(cpu_engine=p)

        def moving(turns, sec=.3):
            for _ in range(3):
                turns.tick()
                time.sleep(.05)
            before = [(HOME / n).stat().st_size for n in ("own", "file")]
            time.sleep(sec)
            return [(HOME / n).stat().st_size > b for n, b in zip(("own", "file"), before)]
        own, file = engine_("own"), engine_("file")
        turns = api_job.Turns(own, lambda: rival)
        rival = None
        self.assertEqual(moving(turns), [True, True])  # there is no rival
        rival = file
        self.assertEqual(moving(turns), [True, False])  # the request goes first
        time.sleep(.3)
        self.assertEqual(moving(turns), [False, True])  # then they swap
        time.sleep(.3)
        self.assertEqual(moving(turns), [True, False])
        turns.end()
        self.assertEqual(moving(SimpleNamespace(tick=int)), [True, True])
        rival = SimpleNamespace(cpu_engine=file.cpu_engine, asking=True)  # live text matters more than a request
        self.assertEqual(moving(turns), [False, True])
        rival.asking = False
        self.assertEqual(moving(turns), [True, True])
        rival.asking = True
        self.assertEqual(moving(turns), [False, True])
        file.cpu_engine.kill()  # the rival crashed or was stopped
        file.cpu_engine.wait()
        self.assertEqual(moving(turns), [True, False])
        rival = SimpleNamespace(cpu_engine=None)  # it is on the GPU, nothing to share
        self.assertEqual(moving(turns), [True, False])

    def test_model_stays_loaded_for_a_while(self):
        started = []

        class Loaded(api_job.Loaded):
            def _serve(self, gpu):
                self._proc = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
                self.lines, self.language = ["error: device lost"], "en"
                started.append((self.cfg["model"], gpu, self))
                return "http://x"

            def _ask(self, url, pcm, **fields):
                if Loaded.crash:
                    Loaded.crash = False
                    raise ConnectionResetError
                return {"segments": [{"start": 0, "end": 1, "text": f"{fields['language']} {len(pcm)}"}]}
        Loaded.crash = False
        self.addCleanup(setattr, api_job, "Loaded", api_job.Loaded)
        api_job.Loaded = Loaded
        keeper, wav = api_job.Keeper(), HOME / "short.wav"
        self.addCleanup(keeper.drop)
        wav.unlink(missing_ok=True)
        sound = audio.WavFile(wav)
        sound.write(np.zeros(32000, np.int16))
        sound.close()
        cfg = {"model": SMALL, "language": "ru", "accurate": True, "threads": 0, "skip_silence": True, "device": "auto"}

        def ask(gpu=0, **change):
            job = api_job.ApiJob(wav, {**cfg, **change}, [], keeper)
            return job._whisper(wav, 2.0, gpu)[0][2], job.language
        self.assertEqual([ask(), ask(language="de"), ask(language="auto")],
                         [("ru 32000", "ru"), ("de 32000", "de"), ("auto 32000", "en")])
        self.assertEqual(len(started), 1)  # the language can be changed without a restart
        ask(model=BASE)
        self.assertEqual([s[0] for s in started], [SMALL, BASE])
        self.assertIsNotNone(started[0][2]._proc.poll())  # the previous one is closed
        keeper.drop(after=60)
        self.assertIsNone(started[1][2]._proc.poll())  # it may still be useful
        Loaded.crash = True
        with self.assertRaises(engine.Failure), self.assertLogs("engine", "ERROR"):
            ask(model=BASE)  # gpu_then_cpu will then retry on the CPU
        ask(None, model=BASE)
        self.assertEqual([s[:2] for s in started], [(SMALL, 0), (BASE, 0), (BASE, None)])
        keeper.drop()
        self.assertTrue(all(s[2]._proc.poll() is not None for s in started))


if __name__ == "__main__":
    unittest.main()
