"""An engine that keeps the model in memory and answers quickly on short pieces of audio.
Used by live text and by short API requests."""
import io
import json
import logging
import re
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np

import paths
from engine import DETECTED, Cancelled, common_args, explain, gpu_name, is_credits
from processes import kill, spawn
from wav import RATE, gain_for

log = logging.getLogger("engine")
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


class WhisperServer:
    """Expects cfg, gpus and _cancelled from the subclass."""
    purpose = "live text"   # for the log
    drafting = False        # speech detection will be needed even if Skip silence is off
    answered = False        # the engine's first answer can be slow, its time goes to the log
    asking = False          # computing right now
    language = ""           # the language it heard if none was set
    cpu_engine = None       # the engine process if it runs on the CPU
    _proc = None

    def _serve(self, gpu):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        lines = self.lines = []
        if self._cancelled.is_set():
            raise Cancelled
        args = common_args(self.cfg, gpu)
        if self.drafting and "-vm" not in args:
            args += ["-vm", paths.rel(paths.VAD_MODEL)]
        began = time.monotonic()
        p = self._proc = spawn([paths.WHISPER_SERVER, *args, "-nlp", "--host", "127.0.0.1", "--port", port],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        def read_log():
            for raw in p.stderr:
                lines.append(raw.decode("utf-8", "replace").rstrip())
                if m := DETECTED.search(lines[-1]):
                    self.language = m[1]
                del lines[:-200]
            p.stderr.close()
        self.cpu_engine = p if gpu is None else None
        reader = threading.Thread(target=read_log, daemon=True)
        reader.start()
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{port}"
        while True:
            if self._cancelled.is_set():
                raise Cancelled
            if p.poll() is not None:
                reader.join(2)
                raise explain(p.returncode, lines, gpu)
            try:
                with self._http.open(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        log.info("%s on %s with %s: loading model %.1f s", self.purpose, gpu_name(gpu, self.gpus),
                                 self.cfg["model"], time.monotonic() - began)
                        return url
            except OSError:
                pass
            time.sleep(0.2)

    def _clean(self, url, pcm, offset, **fields):
        """Once in a while Whisper writes a couple of words or made-up credits instead of a long phrase. With another
        window it usually hears the phrase, so when there is too little text it listens again, and the longer text wins."""
        length = max(len(pcm) / RATE, 1.25)
        best, most = [], -1
        for size in (window(pcm, 1024), 0):  # 0 is the full 30 s: slower, and on the first try no better
            answer = self._ask(url, pcm, audio_ctx=size, response_format="verbose_json", **fields)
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

    def _ask(self, url, pcm, **fields):
        peak = int(np.abs(pcm.astype(np.int32)).max(initial=0))
        if peak <= 60:  # complete silence
            return {}
        pcm = (pcm * gain_for(peak)).astype(np.int16)
        # Whisper handles fragments shorter than a second badly
        if len(pcm) < RATE * 5 // 4:
            pcm = np.pad(pcm, (0, RATE * 5 // 4 - len(pcm)))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        b = uuid.uuid4().hex
        body = ("".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
                + f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                f'Content-Type: audio/wav\r\n\r\n').encode() + buf.getvalue() + f"\r\n--{b}--\r\n".encode()
        request = urllib.request.Request(url + "/inference", body,
                                         {"Content-Type": f"multipart/form-data; boundary={b}"})
        began, self.asking = time.monotonic(), True
        try:
            with self._http.open(request, timeout=900) as r:
                answer = json.loads(r.read().decode("utf-8", "replace"))
        finally:
            self.asking = False
        if not self.answered:
            self.answered = True
            log.info("%s: the first answer took %.1f s", self.purpose, time.monotonic() - began)
        return answer


class Loaded(WhisperServer):
    """An engine with the model loaded, on its own."""

    def __init__(self, cfg, gpus, purpose):
        self.cfg, self.gpus, self.purpose, self._cancelled = cfg, gpus, purpose, threading.Event()

    def stop(self):
        self._cancelled.set()
        kill(self._proc)
