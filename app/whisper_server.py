"""The engine with the model in memory. There is one for the whole program: live text, files and the API share it.
It takes one request at a time, and a request can be dropped halfway to let something more important through."""
import http.client
import io
import itertools
import json
import logging
import re
import socket
import subprocess
import threading
import time
import wave

import numpy as np

import paths
from engine import DETECTED, Cancelled, Failure, common_args, explain, gpu_name, is_credits
from processes import kill, spawn
from wav import RATE, level

log = logging.getLogger("engine")
SEGMENT = re.compile(r"^\[(\d+):(\d+):(\d+)\.(\d+) --> (\d+):(\d+):(\d+)\.(\d+)\]\s*(.*)$")
SPEECH = re.compile(r"VAD segment \d+: start = ([\d.]+), end = ([\d.]+)")
SHARE = re.compile(r"progress =\s*(\d+)%")
FEW = 5  # letters per second, people say 10-15. The first 3 s do not count: there may be pauses


def window(pcm, least):
    """How much audio Whisper should listen to. By default it always computes 30 s, but a phrase only needs its own length
    plus a margin, which is 1.5-3 times faster. Too short a window makes it repeat itself. 50 units per second."""
    return min(1500, max(least, -(-(len(pcm) + 2 * RATE) * 50 // RATE // 64) * 64))


def spoken(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def letters(segments):
    """A Chinese or Japanese character takes as long to say as about three letters."""
    return sum(3 if char > "\u2e80" else 1 for _, _, text in segments for char in text)


def invented(text):
    """Phrases that Whisper makes up in pauses."""
    return is_credits(text) or spoken(text) == "продолжение следует"


def options(cfg, language=""):
    """What can be different in every request, without loading the model again."""
    beam = 5 if cfg["accurate"] else 1  # how many variants of each phrase to compare
    return dict(language=language or cfg["language"], beam_size=beam, best_of=beam,
                vad="true" if cfg["skip_silence"] and paths.VAD_MODEL.exists() else "false")


class Dropped(Exception):
    """The request was dropped halfway."""


class Call:
    """A request that can be dropped from another thread. The engine notices the closed connection and stops computing."""

    def __init__(self):
        self.dropped, self._socket, self._lock = False, None, threading.Lock()

    def drop(self):
        with self._lock:
            self.dropped = True
            self._hang_up()

    def connected(self, sock):
        with self._lock:
            self._socket = sock
            if self.dropped:
                self._hang_up()

    def _hang_up(self):
        try:
            if self._socket:
                self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # it is over already


class Listener:
    """What the engine reports while working on a long request. Everything is optional except heard."""

    def __init__(self, heard, voice=None, share=None, searched=None):
        """heard((start, end, text)) - the next phrase; voice(start, end) - where there is speech;
        share(fraction) - how much is done; searched() - the search for speech is over."""
        self.heard, self.voice, self.share, self.searched = heard, voice, share, searched
        self.count, self.name = 0, ""


class WhisperServer:
    def __init__(self, cfg, gpus):
        self.cfg, self.gpus = dict(cfg), gpus
        self.gpu = None           # which GPU it runs on. None - the CPU
        self.language = ""        # the last language it recognized by itself
        self.lines = []           # its latest messages
        self._proc, self._port = None, 0
        self._stopped = threading.Event()
        self._turn = threading.Lock()     # one request at a time
        self._hearing = threading.Lock()  # guards _listener
        self._listener = None
        self._names = itertools.count(1)

    def alive(self):
        return bool(self._proc) and self._proc.poll() is None

    def stop(self):
        self._stopped.set()
        kill(self._proc)

    def start(self, gpu):
        """Loads the model and does the first, slow work, so that the first real request is as fast as the others."""
        self.gpu = gpu
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self._port = s.getsockname()[1]
        began = time.monotonic()
        p = self._proc = spawn([paths.WHISPER_SERVER, *common_args(self.cfg, gpu), "-nlp", "-pr", "-pp",
                                "--host", "127.0.0.1", "--port", self._port],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._reader = threading.Thread(target=self._read_log, args=(p.stderr,), daemon=True)
        self._reader.start()
        threading.Thread(target=self._read_text, args=(p.stdout,), daemon=True).start()
        while not self._healthy():
            if self._stopped.is_set():
                raise Cancelled
            if p.poll() is not None:
                raise self._broken()
            time.sleep(0.1)
        loaded = time.monotonic()
        # The first time, the driver compiles the engine's programs for the GPU, which can take a minute
        silence = np.zeros(2 * RATE, np.int16)
        self._post(silence, Call(), vad="false", temperature_inc=0)
        if paths.VAD_MODEL.exists():
            self._post(silence, Call(), vad="true")
        log.info("%s is ready on %s: loading %.1f s, first run %.1f s", self.cfg["model"], gpu_name(gpu, self.gpus),
                 loaded - began, time.monotonic() - loaded)
        return self

    def _healthy(self):
        c = http.client.HTTPConnection("127.0.0.1", self._port, timeout=2)
        try:
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            c.close()

    def _broken(self):
        if self._stopped.is_set():
            return Cancelled()
        self._proc.wait()
        self._reader.join(2)
        return explain(self._proc.returncode, self.lines, self.gpu)

    # ---------- what the engine says while it works ----------

    def _tell(self, name, what, *args):
        """Messages about a dropped request may still be on their way, nobody needs them."""
        with self._hearing:
            to = self._listener
            if to and to.name == name and (act := getattr(to, what)):
                to.count += what == "heard"
                act(*args)

    def _read_text(self, pipe):
        name = ""
        for raw in pipe:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("Received request: "):
                name = line.rpartition(" ")[2]
            elif m := SEGMENT.match(line):
                h1, m1, s1, f1, h2, m2, s2, f2 = map(int, m.groups()[:8])
                self._tell(name, "heard", (h1 * 3600 + m1 * 60 + s1 + f1 / 1000,
                                           h2 * 3600 + m2 * 60 + s2 + f2 / 1000, m[9].strip()))
        pipe.close()

    def _read_log(self, pipe):
        name = ""
        for raw in pipe:
            line = raw.decode("utf-8", "replace").rstrip()
            if m := SHARE.search(line):
                self._tell(name, "share", int(m[1]) / 100)
            elif m := SPEECH.search(line):
                self._tell(name, "voice", float(m[1]), float(m[2]))
            elif "Reduced audio" in line:
                self._tell(name, "searched")
            else:
                if ": processing '" in line:
                    name = line.split("'")[1]
                elif m := DETECTED.search(line):
                    self.language = m[1]
                self.lines.append(line)
                del self.lines[:-200]
        pipe.close()

    # ---------- requests ----------

    def _post(self, pcm, call, listener=None, **fields):
        name = f"{next(self._names)}.wav"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        fields.setdefault("response_format", "verbose_json")
        body = ("".join(f'--sound\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
                + f'--sound\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f'Content-Type: audio/wav\r\n\r\n').encode() + buf.getvalue() + b"\r\n--sound--\r\n"
        with self._turn:
            if call.dropped:
                raise Dropped
            c = http.client.HTTPConnection("127.0.0.1", self._port)  # no time limit: the CPU can take very long
            try:
                if listener:
                    with self._hearing:
                        listener.name, listener.count, self._listener = name, 0, listener
                c.connect()
                call.connected(c.sock)
                c.request("POST", "/inference", body, {"Content-Type": "multipart/form-data; boundary=sound"})
                r = c.getresponse()
                answer = r.read()
            except (OSError, http.client.HTTPException) as e:
                if call.dropped:
                    raise Dropped from None
                time.sleep(0.2)  # a crashed process does not end at once
                if self._stopped.is_set() or not self.alive():
                    raise self._broken() from e
                raise Failure(f"The engine did not answer: {e}") from e
            finally:
                c.close()
                with self._hearing:
                    self._listener = None
        if call.dropped:
            raise Dropped
        if r.status != 200:
            raise Failure(f"The engine could not process the audio (status {r.status}).")
        return json.loads(answer.decode("utf-8", "replace"))

    def read(self, pcm, call, listener, **fields):
        """A long piece of audio: the engine splits it into windows itself and reports phrases as they are ready."""
        answer = self._post(pcm, call, listener, **fields)
        for s in answer.get("segments", [])[listener.count:]:  # the last ones may not have been read from the pipe yet
            listener.heard((s["start"], s["end"], s["text"].strip()))

    def ask(self, pcm, call, **fields):
        """A short piece of audio."""
        peak = int(np.abs(pcm.astype(np.int32)).max(initial=0))
        if peak <= 60:  # complete silence
            return {}
        pcm = np.array(pcm)
        level(pcm)
        # Whisper handles fragments shorter than a second badly
        if len(pcm) < RATE * 5 // 4:
            pcm = np.pad(pcm, (0, RATE * 5 // 4 - len(pcm)))
        return self._post(pcm, call, **fields)

    def clean(self, pcm, offset, call, **fields):
        """The phrases of a short piece of audio. Once in a while Whisper writes a couple of words or made-up credits
        instead of a long phrase. With another window it usually hears the phrase, so when there is too little text
        it listens again, and the longer text wins."""
        length = max(len(pcm) / RATE, 1.25)
        best, most = [], -1
        for size in (window(pcm, 1024), 0):  # 0 is the full 30 s: slower, and on the first try no better
            answer = self.ask(pcm, call, audio_ctx=size, **fields)
            found = list(self._phrases(answer, length, offset))
            if letters(found) > most:
                best, most = found, letters(found)
            if not answer.get("segments") or letters(found) >= FEW * (length - 3):
                break
        return best

    @staticmethod
    def _phrases(answer, length, offset):
        said = ""
        for s in answer.get("segments", []):
            text, start, end = s["text"].strip(), min(s["start"], length), min(s["end"], length)
            if end - start < 0.2 and spoken(text) in said:
                continue  # a repeat of what was already said, with no room for it in the audio
            said += spoken(text) + " "
            if text and not invented(text):
                yield (offset + start, offset + end, text)
