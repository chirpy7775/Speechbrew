"""Запуск whisper.cpp: whisper-cli для файлов, whisper-server для текста на лету."""
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

import paths

RATE = 16000
CUE = 80  # знаков во фразе: больше не помещается в один субтитр
# Титры, которые Whisper выдумывает на тишине и музыке.
CREDITS = re.compile(r"dimatorzok|^\W*(редактор субтитров|субтитры (сделал|создавал|подогнал|делал))", re.I)
SEGMENT = re.compile(r"^\[(\d+):(\d+):(\d+)\.(\d+) --> (\d+):(\d+):(\d+)\.(\d+)\]\s*(.*)$")


log = logging.getLogger("engine")


class Failure(Exception):
    pass


class BadModel(Failure):
    """Модели нет или её файл испорчен. Видеокарта ни при чём, повторять на процессоре незачем."""


class Cancelled(Exception):
    pass


# ---------- процессы ----------

_job = None


def _bind_to_us(proc):
    """Windows: если программу убьют, движок завершится вместе с ней."""
    global _job
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    if _job is None:
        class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [("t1", ctypes.c_int64), ("t2", ctypes.c_int64), ("flags", w.DWORD),
                        ("min", ctypes.c_size_t), ("max", ctypes.c_size_t), ("active", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("sched", w.DWORD),
                        ("io", ctypes.c_uint64 * 6), ("mem", ctypes.c_size_t * 4)]
        _job = k.CreateJobObjectW(None, None)
        limits = Limits(flags=0x2000)  # KILL_ON_JOB_CLOSE
        k.SetInformationJobObject(_job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    k.AssignProcessToJobObject(_job, int(proc._handle))


def spawn(args, **kw):
    kw.setdefault("stdin", subprocess.DEVNULL)
    if paths.WINDOWS:
        # без окна консоли и с пониженным приоритетом, чтобы компьютер не тормозил
        kw["creationflags"] = 0x08000000 | 0x00004000
    proc = subprocess.Popen([str(a) for a in args], cwd=str(paths.ROOT), **kw)
    if paths.WINDOWS:
        try:
            _bind_to_us(proc)
        except (OSError, AttributeError):
            pass
    return proc


def kill(proc):
    if proc and proc.poll() is None:
        proc.kill()
        proc.wait()


# ---------- параметры ----------

def physical_cores():
    if paths.WINDOWS:
        import ctypes
        query = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
        size = ctypes.c_ulong(0)
        query(0, None, ctypes.byref(size))  # 0 = RelationProcessorCore, одна запись на ядро
        buf = ctypes.create_string_buffer(size.value)
        if not query(0, buf, ctypes.byref(size)):
            return 0
        count = pos = 0
        while pos < size.value:
            pos += int.from_bytes(buf.raw[pos + 4:pos + 8], "little")
            count += 1
        return count
    files = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")
    return len({f.read_text() for f in files})


def auto_threads():
    try:
        cores = physical_cores()
    except (OSError, AttributeError):
        cores = 0
    return max(1, min(12, cores or os.cpu_count() or 4))


def pick_gpu(device, gpus):
    """Номер видеокарты или None, если считать на процессоре."""
    if device == "cpu" or not gpus:
        return None
    if device.startswith("gpu:") and any(g["index"] == int(device[4:]) for g in gpus):
        return int(device[4:])
    return max(gpus, key=lambda g: g["discrete"])["index"]


def common_args(cfg, gpu):
    model = paths.MODELS / cfg["model"]
    if not cfg["model"] or not model.exists():
        raise BadModel("Model not found. Open Models and download one.")
    beam = "5" if cfg["accurate"] else "1"
    args = ["-m", paths.rel(model), "-l", cfg["language"], "-t", cfg["threads"] or auto_threads(),
            "-bs", beam, "-bo", beam, "-mc", "0",
            "-ml", CUE, "-sow"]
    args += ["-ng"] if gpu is None else ["-dev", gpu]
    if cfg["skip_silence"] and paths.VAD_MODEL.exists():
        args += ["--vad", "-vm", paths.rel(paths.VAD_MODEL)]
    return args


def explain(code, lines, gpu):
    """Ошибка для пользователя по выводу упавшего движка. Сам вывод остаётся в журнале."""
    tail = "\n".join(lines[-40:])
    log.error("whisper stopped with code %s on %s\n%s", code, "the CPU" if gpu is None else f"GPU {gpu}", tail)
    text = tail.lower()
    if "bad magic" in text or "tensors loaded from model file" in text:
        return BadModel("The model file is damaged. Open Models, delete it and download it again.")
    if code in (-9, 137) or "bad_alloc" in text or "failed to allocate" in text or "out of memory" in text:
        return Failure("Out of memory. Choose a smaller model.")
    if "failed to initialize whisper context" in text:
        return Failure("The model failed to load. There may be not enough memory.")
    last = next((line for line in reversed(lines) if line.strip()), "")
    return Failure(f"The engine stopped with an error (code {code}). {last}".strip())


def gpu_then_cpu(work, gpu, on_switch):
    """Если видеокарта подвела, повторяет работу на процессоре."""
    try:
        return work(gpu)
    except BadModel:
        raise
    except Failure:
        if gpu is None:
            raise
    on_switch()
    return work(None)


# ---------- файлы ----------

DURATION = re.compile(r"^\s*Duration: (\d+):(\d+):(\d+)", re.M)
AUDIO_TRACK = re.compile(r"^\s*Stream #\d+:\d+(?:\[\w+\])?(?:\((\w+)\))?: Audio:", re.M)


def mix_args(info):
    """OBS пишет микрофон и звук компьютера отдельными дорожками, их надо сложить.
    Дорожки на разных языках (дубляж фильма) не складываем: ffmpeg возьмёт основную."""
    tracks = AUDIO_TRACK.findall(info)
    if len(tracks) < 2 or len(set(tracks) - {"", "und"}) > 1:
        return []
    chain = "".join(f"[0:a:{i}]aresample={RATE}:async=1:first_pts=0[a{i}];" for i in range(len(tracks)))
    inputs = "".join(f"[a{i}]" for i in range(len(tracks)))
    return ["-filter_complex", f"{chain}{inputs}amix=inputs={len(tracks)}:duration=longest[mix]", "-map", "[mix]"]


def check_space(info, folder):
    """Извлечённый звук занимает 115 МБ в час. Лучше сказать заранее, чем упасть на середине."""
    if m := DURATION.search(info):
        need = (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])) * RATE * 2 + 50_000_000
        free = shutil.disk_usage(folder).free
        if free < need:
            raise Failure(f"Not enough disk space: {need // 1_000_000} MB needed, {free // 1_000_000} MB free.")


class FileJob(QThread):
    segment = Signal(object)
    progress = Signal(float)
    status = Signal(str)
    restarted = Signal()          # начали заново на процессоре, прежние сегменты не нужны
    done = Signal(object, str)    # сегменты, ошибка ("" = успех, None-сегменты = отмена)

    def __init__(self, source, cfg, gpus, parent=None):
        super().__init__(parent)
        self.source, self.cfg, self.gpus = str(source), dict(cfg), gpus
        self._cancelled = False
        self._proc = None
        self.segments = []  # доступно и после отмены, чтобы сохранить уже распознанное

    def cancel(self):
        self._cancelled = True
        kill(self._proc)

    def _start(self, args, **kw):
        if self._cancelled:
            raise Cancelled
        self._proc = spawn(args, **kw)
        if self._cancelled:  # отмена пришла между проверкой и запуском
            kill(self._proc)
        return self._proc

    def run(self):
        wav = paths.TMP / f"{uuid.uuid4().hex}.wav"
        try:
            self.status.emit("Extracting audio")
            duration = self._extract(wav)
            result = gpu_then_cpu(lambda gpu: self._whisper(wav, duration, gpu),
                                  pick_gpu(self.cfg["device"], self.gpus), self._switched_to_cpu)
            self.done.emit(result, "")
        except Cancelled:
            self.done.emit(None, "")
        except Exception as e:  # иначе окно навсегда останется в состоянии «идёт»
            log.exception("could not transcribe %s", self.source)
            self.done.emit([], str(e) or type(e).__name__)
        finally:
            try:
                wav.unlink(missing_ok=True)
            except OSError:
                pass

    def _switched_to_cpu(self):
        self.restarted.emit()
        self.status.emit("The GPU failed, switching to the CPU")

    def _extract(self, wav):
        ffmpeg = paths.FFMPEG
        info = self._start([ffmpeg, "-nostdin", "-hide_banner", "-i", self.source],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE).communicate()[1].decode("utf-8", "replace")
        check_space(info, wav.parent)
        p = self._start([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", self.source,
                         *mix_args(info), "-vn", "-sn", "-dn", "-ac", "1", "-ar", RATE, "-c:a", "pcm_s16le",
                         "-fflags", "+bitexact", "-flags", "+bitexact", "-map_metadata", "-1", wav],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err = p.communicate()[1].decode("utf-8", "replace").strip()
        if self._cancelled:
            raise Cancelled
        if p.returncode or not wav.exists():
            if "does not contain any stream" in err or "matches no streams" in err:
                raise Failure("The file has no audio track")
            raise Failure("Could not read the file. " + (err.splitlines()[-1] if err else ""))
        duration = (wav.stat().st_size - 44) / 2 / RATE
        if duration < 0.1:
            raise Failure("The file has no audio")
        boost_file(wav)
        return duration

    def _whisper(self, wav, duration, gpu):
        self.status.emit("Loading model")
        p = self._start([paths.WHISPER_CLI, *common_args(self.cfg, gpu), "-pp", "-f", paths.rel(wav)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lines = []

        def read_log():
            for raw in p.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if m := re.search(r"progress =\s*(\d+)%", line):
                    self.progress.emit(int(m[1]) / 100)
                else:
                    lines.append(line)
                    del lines[:-200]
            p.stderr.close()
        reader = threading.Thread(target=read_log, daemon=True)
        reader.start()

        segments = self.segments = []
        self.status.emit("Finding speech" if self.cfg["skip_silence"] else "Transcribing")
        for raw in p.stdout:
            m = SEGMENT.match(raw.decode("utf-8", "replace").strip())
            if not m:
                continue
            h1, m1, s1, f1, h2, m2, s2, f2 = map(int, m.groups()[:8])
            text = m[9].strip()
            if text and not CREDITS.search(text):
                seg = (h1 * 3600 + m1 * 60 + s1 + f1 / 1000, h2 * 3600 + m2 * 60 + s2 + f2 / 1000, text)
                if not segments:
                    self.status.emit("Transcribing")
                segments.append(seg)
                self.segment.emit(seg)
                self.progress.emit(min(1.0, seg[1] / duration))
        code = p.wait()
        reader.join(5)
        p.stdout.close()
        if self._cancelled:
            raise Cancelled
        if code:
            raise explain(code, lines, gpu)
        return segments


# ---------- текст на лету ----------

FRAME = RATE * 30 // 1000
STEP, MAX_CUT = 10 * RATE, 28 * RATE  # как часто обновлять текст и сколько звука брать за раз


def gain_for(peak):
    """Во сколько раз усилить тихую запись, чтобы поиск речи её не пропустил."""
    return min(10.0, max(1.0, 16000 / max(1, peak)))


def boost_file(wav):
    pcm = np.memmap(wav, np.int16, "r+", offset=44)
    step = RATE * 60
    peak = max(int(np.abs(pcm[i:i + step].astype(np.int32)).max()) for i in range(0, len(pcm), step))
    gain = gain_for(peak)
    if gain > 1.5:
        for i in range(0, len(pcm), step):
            pcm[i:i + step] = (pcm[i:i + step] * gain).astype(np.int16)
        pcm.flush()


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
                total = (f.seek(0, os.SEEK_END) - 44) // 2
                self.lag.emit(max(0, total - pos) / RATE)
                if not final and total < due and total - pos < 2 * STEP:
                    self._finish.wait(0.3)
                    continue
                due = total + STEP
                f.seek(44 + pos * 2)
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
            if text and not CREDITS.search(text):
                yield (offset + min(s["start"], length), offset + min(s["end"], length), text)
