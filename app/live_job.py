"""Текст во время записи. Пока фраза звучит, whisper-server снова и снова распознаёт её с начала, это черновик.
Когда она закончилась, распознаёт начисто, и к ней больше не возвращаемся."""
import difflib
import io
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np
from PySide6.QtCore import QThread, Signal

import fast_draft
import paths
from engine import Cancelled, common_args, explain, gpu_name, gpu_then_cpu, is_credits, pick_gpu
from processes import kill, spawn
from wav import HEADER, RATE, gain_for

log = logging.getLogger("engine")

FRAME = RATE * 30 // 1000
STEP, MAX_CUT = 10 * RATE, 28 * RATE  # без черновиков: как часто обновлять текст; сколько звука брать за раз
PHRASE, LONG = 3 * RATE, 12 * RATE    # короче не заканчиваем, а длиннее режем и без паузы
PAUSE = 0.6     # с, после такой паузы фраза закончена
SLOW = 5        # с, если черновик готовится дольше, компьютер не успевает и толку от него нет


def loudness(pcm):
    """Громкость по кадрам и какие из них тише фона и заметно тише речи."""
    n = len(pcm) // FRAME
    rms = np.sqrt((pcm[:n * FRAME].reshape(n, FRAME).astype(np.float32) ** 2).mean(axis=1))
    floor, loud = np.percentile(rms, (10, 90))
    return rms, rms < max(12.0, min(floor * 2, loud / 4))


def phrase_end(pcm):
    """Где кончилась последняя договорённая фраза: середина паузы после неё. 0, если такой нет."""
    if len(pcm) < FRAME:
        return 0
    need = round(PAUSE * RATE / FRAME)
    run = best = 0
    for i, q in enumerate(loudness(pcm)[1]):
        run = run + 1 if q else 0
        if run >= need and run <= i:  # тишина с самого начала фразой не считается
            best = i + 1 - run // 2
    return best * FRAME


def window(pcm, least):
    """Сколько звука слушать Whisper. Обычно он всегда считает 30 с, но фразе хватит её длины с запасом, это быстрее
    в 1,5-3 раза. Слишком короткое окно нельзя: он начинает повторять одно и то же. 50 делений на секунду."""
    return min(1500, max(least, -(-(len(pcm) + 2 * RATE) * 50 // RATE // 64) * 64))


def without_loops(text):
    """На коротком окне Whisper иногда повторяет одно и то же подряд. Оставляем один раз."""
    text = re.sub(r"(?<!\S)(\S+(?: \S+){2,}?)(?: \1)+(?!\S)", r"\1", text)
    return re.sub(r"(?<!\S)(\S+(?: \S+)?)(?: \1){2,}(?!\S)", r"\1", text)  # слово-два подряд повторяют и люди


def spoken(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def invented(text):
    """Фразы, которые Whisper выдумывает в паузах."""
    return is_credits(text) or spoken(text) == "продолжение следует"


def unsaid(draft, clean):
    """Конец черновика, которого ещё нет в чистовом тексте."""
    words = draft.split()
    match = difflib.SequenceMatcher(None, [spoken(w) for w in words], spoken(clean).split(), autojunk=False)
    last = [b for b in match.get_matching_blocks() if b.size]
    return " ".join(words[last[-1].a + last[-1].size:]) if last else ""


def find_cut(pcm, final):
    """Где отрезать кусок, чтобы не разорвать слово: в последней паузе второй половины,
    а если говорят без пауз, то в самом тихом её месте."""
    if final and len(pcm) < MAX_CUT:
        return len(pcm)
    rms, quiet = loudness(pcm)
    half = len(rms) // 2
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
    draft = Signal(object)  # начало фразы, которую ещё говорят, вместо прошлого черновика. None - его нет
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
        self.fast = None  # отдельный движок для черновиков, если он включён
        self.answered = False  # первый ответ движка бывает долгим, его время пишем в журнал
        self.lock = threading.RLock()  # чтобы его черновик не обогнал чистовой текст той же фразы
        self.drafting = paths.VAD_MODEL.exists()  # без поиска речи черновик выдумывает фразы на тишине
        self.cost = 2.0  # с, сколько занимает чистовое распознавание фразы
        self.rest = 1.5  # следующий черновик не раньше, чем через столько времён прошлого
        self.tries = 2   # после стольких медленных черновиков подряд обходимся без них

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
            if fast_draft.ready(self.cfg):
                self.fast = fast_draft.FastDraft(self.wav, self.cfg["language"], self.draft.emit, self.lock)
                self.fast.start()
            url = gpu_then_cpu(self._serve, pick_gpu(self.cfg["device"], self.gpus),
                               lambda: self.status.emit("The GPU failed, switching to the CPU"))
            self.status.emit("Listening")
            self._loop(url, segments)
            self._stop_fast()
            self.draft.emit(None)
            self.done.emit(segments, "")
        except Cancelled:
            self._stop_fast()
            self.done.emit(None, "")
        except Exception as e:
            self._stop_fast()  # его черновик не должен прийти после done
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
        # процессору нужнее отдых, на нём и всё остальное. А видеокарта первый раз разогревается
        self.rest, self.tries = (3, 1) if gpu is None else (1.5, 2)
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
                        log.info("live text on %s with %s: loading model %.1f s", gpu_name(gpu, self.gpus),
                                 self.cfg["model"], time.monotonic() - began)
                        return url
            except OSError:
                pass
            time.sleep(0.2)

    def _loop(self, url, segments):
        pos = due = slow = 0
        draft = None  # то, что сейчас показано серым
        with open(self.wav, "rb") as f:
            while not self._cancelled.is_set():
                final = self._finish.is_set()  # проверяем до чтения, чтобы не потерять хвост
                total = (f.seek(0, os.SEEK_END) - HEADER) // 2
                self.lag.emit(max(0, total - pos) / RATE)
                pcm = self._read(f, pos)
                if final and not len(pcm):
                    return
                fast = self._fast()
                if fast:
                    draft = None
                if cut := self._cut(pcm, final):
                    began = time.monotonic()
                    found = list(self._clean(url, pcm[:cut], pos / RATE))
                    self.cost = time.monotonic() - began
                    pos += cut
                    if draft and not final:  # могли быть слова и после разреза, оставляем их до нового черновика
                        text = unsaid(draft[2], " ".join(text for _, _, text in found))
                        draft = (pos / RATE, draft[1], text) if text and draft[1] > pos / RATE else None
                    with self.lock:
                        rest = self.fast.cut(pos / RATE) if fast else None if final else draft
                        for seg in found:
                            segments.append(seg)
                            self.segment.emit(seg)
                        self.draft.emit(rest)
                    due = 0
                elif self.drafting and not fast and total >= due and len(pcm) >= RATE:
                    began = time.monotonic()
                    draft = self._sketch(url, pcm, pos / RATE)
                    self.draft.emit(draft)
                    took = time.monotonic() - began
                    due = total + int(max(0.5, self.rest * took) * RATE)
                    slow = slow + 1 if took > SLOW else 0
                    if slow == self.tries:
                        self.drafting = False
                        draft = None
                        self.draft.emit(None)
                else:
                    self._finish.wait(0.2)
        raise Cancelled

    def _stop_fast(self):
        if self.fast:
            self.fast.stop()

    def _fast(self):
        return bool(self.fast) and self.fast.works()

    @staticmethod
    def _read(f, pos):
        f.seek(HEADER + pos * 2)
        raw = f.read(MAX_CUT * 2)
        return np.frombuffer(raw[:len(raw) // 2 * 2], np.int16)

    def _cut(self, pcm, final):
        """Сколько звука пора распознать начисто. 0 - фразу ещё говорят."""
        if final or len(pcm) >= MAX_CUT:
            return find_cut(pcm, final)
        if not self.drafting and not self._fast():
            return find_cut(pcm, False) if len(pcm) >= STEP else 0
        least = max(PHRASE, int(1.5 * self.cost * RATE))  # чаще компьютер не успеет
        if len(pcm) < least:
            return 0
        return phrase_end(pcm) or (find_cut(pcm, False) if len(pcm) >= max(LONG, least) else 0)

    def _sketch(self, url, pcm, offset):
        """Черновик: быстро и без времени слов."""
        answer = self._ask(url, pcm, audio_ctx=window(pcm, 512), vad="true", no_timestamps="true",
                           token_timestamps="false", beam_size=1, best_of=1, temperature_inc=0)
        text = without_loops(" ".join(answer.get("text", "").split()))
        return (offset, offset + len(pcm) / RATE, text) if text and not invented(text) else None

    def _clean(self, url, pcm, offset):
        length = max(len(pcm) / RATE, 1.25)
        answer = self._ask(url, pcm, audio_ctx=window(pcm, 1024), response_format="verbose_json")
        said = ""
        for s in answer.get("segments", []):
            text, start, end = s["text"].strip(), min(s["start"], length), min(s["end"], length)
            if end - start < 0.2 and spoken(text) in said:
                continue  # повтор уже сказанного, для которого в звуке нет места
            said += spoken(text) + " "
            if text and not invented(text):
                yield (offset + start, offset + end, text)

    def _ask(self, url, pcm, **fields):
        peak = int(np.abs(pcm.astype(np.int32)).max(initial=0))
        if peak <= 60:  # полная тишина
            return {}
        pcm = (pcm * gain_for(peak)).astype(np.int16)
        # Whisper плохо работает с обрывками короче секунды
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
        began = time.monotonic()
        with self._http.open(request, timeout=900) as r:
            answer = json.loads(r.read().decode("utf-8", "replace"))
        if not self.answered:
            self.answered = True
            log.info("live text: the first answer took %.1f s", time.monotonic() - began)
        return answer
