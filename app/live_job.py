"""Текст во время записи: whisper-server получает звук кусками около 10 секунд."""
import io
import json
import logging
import os
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np
from PySide6.QtCore import QThread, Signal

import paths
from engine import Cancelled, common_args, explain, gpu_then_cpu, is_credits, pick_gpu
from processes import kill, spawn
from wav import HEADER, RATE, gain_for

log = logging.getLogger("engine")

FRAME = RATE * 30 // 1000
STEP, MAX_CUT = 10 * RATE, 28 * RATE  # как часто обновлять текст и сколько звука брать за раз


def find_cut(pcm, final):
    """Где отрезать кусок, чтобы не разорвать слово: в последней паузе второй половины,
    а если говорят без пауз, то в самом тихом её месте."""
    if final and len(pcm) < MAX_CUT:
        return len(pcm)
    n = len(pcm) // FRAME
    half = n // 2
    rms = np.sqrt((pcm[:n * FRAME].reshape(n, FRAME).astype(np.float32) ** 2).mean(axis=1))
    floor, loud = np.percentile(rms, (10, 90))
    quiet = rms < max(12.0, min(floor * 2, loud / 4))  # тише фона и заметно тише речи
    run = 0
    best = 0
    for i, q in enumerate(quiet):
        run = run + 1 if q else 0
        if run >= 10 and i - run // 2 >= half:  # пауза от 0,3 с
            best = i - run // 2
    smooth = np.convolve(rms[half:], np.ones(5) / 5, "valid")
    return (best or half + int(smooth.argmin()) + 2) * FRAME


class LiveJob(QThread):
    """Читает растущий WAV с диска, поэтому отставание не копится в памяти."""
    segment = Signal(object)
    status = Signal(str)
    lag = Signal(float)
    done = Signal(object, str)

    def __init__(self, wav, cfg, gpus, parent=None):
        super().__init__(parent)
        self.wav, self.cfg, self.gpus = wav, dict(cfg), gpus
        self._finish = threading.Event()
        self._cancelled = threading.Event()
        self._proc = None
        self.segments = []

    def finish(self):
        """Запись окончена: дораспознать остаток и завершиться."""
        self._finish.set()

    def cancel(self):
        self._cancelled.set()
        self._finish.set()
        kill(self._proc)

    def run(self):
        segments = self.segments
        try:
            self.status.emit("Loading model")
            url = gpu_then_cpu(self._serve, pick_gpu(self.cfg["device"], self.gpus),
                               lambda: self.status.emit("The GPU failed, switching to the CPU"))
            self.status.emit("Listening")
            self._loop(url, segments)
            self.done.emit(segments, "")
        except Cancelled:
            self.done.emit(None, "")
        except Exception as e:
            if self._cancelled.is_set():
                self.done.emit(None, "")
            else:
                log.exception("live text stopped")
                self.done.emit(segments, str(e) or "Transcription was interrupted")
        finally:
            kill(self._proc)

    def _serve(self, gpu):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        lines = []
        if self._cancelled.is_set():
            raise Cancelled
        p = self._proc = spawn([paths.WHISPER_SERVER, *common_args(self.cfg, gpu), "-nlp",
                                "--host", "127.0.0.1", "--port", port],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        def read_log():
            for raw in p.stderr:
                lines.append(raw.decode("utf-8", "replace").rstrip())
                del lines[:-200]
            p.stderr.close()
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
                        return url
            except OSError:
                pass
            time.sleep(0.2)

    def _loop(self, url, segments):
        pos, due = 0, STEP
        with open(self.wav, "rb") as f:
            while not self._cancelled.is_set():
                final = self._finish.is_set()  # проверяем до чтения, чтобы не потерять хвост
                total = (f.seek(0, os.SEEK_END) - HEADER) // 2
                self.lag.emit(max(0, total - pos) / RATE)
                if not final and total < due and total - pos < 2 * STEP:
                    self._finish.wait(0.3)
                    continue
                due = total + STEP
                f.seek(HEADER + pos * 2)
                raw = f.read(MAX_CUT * 2)
                pcm = np.frombuffer(raw[:len(raw) // 2 * 2], np.int16)
                if not len(pcm):
                    return
                cut = find_cut(pcm, final)
                chunk = pcm[:cut]
                peak = int(np.abs(chunk.astype(np.int32)).max())
                if peak > 60:  # не полная тишина
                    chunk = (chunk * gain_for(peak)).astype(np.int16)
                    for seg in self._ask(url, chunk, pos / RATE):
                        segments.append(seg)
                        self.segment.emit(seg)
                pos += cut
        raise Cancelled

    def _ask(self, url, chunk, offset):
        # Whisper плохо работает с обрывками короче секунды
        if len(chunk) < RATE * 5 // 4:
            chunk = np.pad(chunk, (0, RATE * 5 // 4 - len(chunk)))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(chunk.tobytes())
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'
                f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                f'Content-Type: audio/wav\r\n\r\n').encode() + buf.getvalue() + f"\r\n--{b}--\r\n".encode()
        request = urllib.request.Request(url + "/inference", body,
                                         {"Content-Type": f"multipart/form-data; boundary={b}"})
        with self._http.open(request, timeout=900) as r:
            answer = json.loads(r.read().decode("utf-8", "replace"))
        length = len(chunk) / RATE
        for s in answer.get("segments", []):
            text = s["text"].strip()
            if text and not is_credits(text):
                yield (offset + min(s["start"], length), offset + min(s["end"], length), text)
