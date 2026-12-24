"""Запись микрофона и звука компьютера в WAV 16 кГц моно."""
import errno
import os
import queue
import shutil
import struct
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

RATE = 16000
BLOCK = 1600                 # 0,1 с
BUFFER = 2                   # с звука хранит система, если нам не дали вовремя его забрать
STALL = 5                    # с без ответа от устройства: считаем его отключённым
MAX_AHEAD = RATE * 3         # столько один источник может обгонять другой
SILENT_PEAK = 0.0003         # тише этого живой микрофон не бывает, у него есть свой шум
SILENT_AFTER = 10            # с тишины до предупреждения
LOW_DISK = 300_000_000

_sc = None
_error = ""
_ready = threading.Event()


def _host():
    """soundcard включает в своём потоке COM в режиме, несовместимом с окнами Qt
    (ломается перетаскивание файлов). Поэтому он живёт в отдельном вечном потоке."""
    global _sc, _error
    try:
        import warnings
        import soundcard
        warnings.filterwarnings("ignore", category=soundcard.SoundcardRuntimeWarning)
        _sc = soundcard
    except Exception as e:  # нет звуковой системы: остальная программа должна работать
        _error = str(e) or type(e).__name__
    _ready.set()
    threading.Event().wait()


threading.Thread(target=_host, daemon=True, name="audio-host").start()


def library():
    _ready.wait(20)
    if _sc is None:
        raise RuntimeError(f"Audio is unavailable: {_error or 'the system is not responding'}")
    return _sc


def _in_thread(fn):
    """Вызов вне потока окна: в нём COM настроен иначе."""
    box = queue.Queue()

    def work():
        try:
            box.put((fn(), None))
        except Exception as e:
            box.put((None, e))
    threading.Thread(target=work, daemon=True).start()
    try:
        value, error = box.get(timeout=10)
    except queue.Empty:
        raise RuntimeError("The audio system is not responding") from None
    if error:
        raise error
    return value


def list_devices():
    """(микрофоны, колонки) списками [(id, имя)]."""
    def work():
        sc = library()
        return ([(str(m.id), m.name) for m in sc.all_microphones()],
                [(str(s.id), s.name) for s in sc.all_speakers()])
    return _in_thread(work)


def _default(find, what):
    try:
        return find()
    except Exception:
        raise RuntimeError(f"no {what} found") from None


def _find(kind, wanted):
    """Устройство, с которого сейчас надо писать. Если выбранное отключили, берём основное."""
    sc = library()
    if kind == "mic":
        mics = sc.all_microphones()
        return next((m for m in mics if str(m.id) == wanted), None) or \
            _default(sc.default_microphone, "microphone")
    speaker = next((s for s in sc.all_speakers() if str(s.id) == wanted), None) or \
        _default(sc.default_speaker, "audio output (speakers or headphones)")
    loops = [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
    # Linux: id монитора = id колонок + ".monitor"; Windows: id совпадает
    for m in loops:
        if str(m.id) in (str(speaker.id), f"{speaker.id}.monitor"):
            return m
    raise RuntimeError("cannot capture computer audio")


class _Capture:
    """Чтение устройства без вставок тишины внутрь речи.

    Пока на компьютере ничего не играет, Windows не присылает звук вообще, и паузу надо
    дополнять самим. soundcard делает это по времени ожидания и ошибается, когда программе
    не дали процессор: добавляет тишину, хотя звук уже лежит в буфере. Здесь тишина
    добавляется, только если буфер точно пуст, и ровно столько, сколько не хватает по часам."""
    IDLE = 0.08      # с без звука, после которых это тишина, а не ожидание очередной порции
    MARGIN = 0.03    # с: столько звука может быть ещё в пути

    def __init__(self, rec):
        self.rec = rec
        self.begin = self.fresh = time.perf_counter()
        self.got = 0

    def read(self):
        if not hasattr(self.rec, "_capture_available_frames"):  # Linux: PulseAudio сам шлёт тишину
            return self.rec.record(BLOCK)
        parts = []
        while len(parts) < 200 and self.rec._capture_available_frames():
            parts.append(self.rec._record_chunk())
        now = time.perf_counter()
        if parts:
            self.fresh = now
        elif now - self.fresh > self.IDLE:
            missing = int((now - self.begin - self.MARGIN) * RATE) - self.got
            if missing > 0:
                parts.append(np.zeros(missing, np.float32))
        if not parts:
            time.sleep(0.01)
            return np.zeros(0, np.float32)
        data = np.concatenate(parts)
        self.got += len(data)
        return data


class _Source(threading.Thread):
    def __init__(self, kind, wanted, stop):
        super().__init__(daemon=True)
        self.kind, self.wanted, self.stop_event = kind, wanted, stop
        self.lock = threading.Lock()
        self.chunks, self.available = [], 0
        self.error = ""
        self.opened = False
        self.reopen = threading.Event()
        self.device_id = self.device_name = ""
        self.last = self.heard = self.switched = 0.0

    def alive(self):
        return self.opened and time.monotonic() - self.last < STALL

    def run(self):
        while not self.stop_event.is_set():
            try:
                device = _find(self.kind, self.wanted)
                with device.recorder(RATE, channels=1, blocksize=RATE * BUFFER) as rec:
                    capture = _Capture(rec)
                    now = time.monotonic()
                    if self.device_id and self.device_id != str(device.id):
                        self.switched = now
                    self.device_id, self.device_name = str(device.id), str(device.name)
                    self.last = self.heard = now
                    self.error = ""
                    self.reopen.clear()
                    self.opened = True
                    while not self.stop_event.is_set() and not self.reopen.is_set():
                        self._read(capture)
            except Exception as e:  # устройство отключили: ждём и пробуем снова
                self.error = str(e) or type(e).__name__
            self.opened = False
            if self.error:
                self.stop_event.wait(2)

    def _read(self, capture):
        data = capture.read()
        self.last = time.monotonic()
        if not len(data):
            return
        data = (data.mean(axis=1) if data.ndim > 1 else data).astype(np.float32)
        with self.lock:
            self.chunks.append(data)
            self.available += len(data)
        if float(np.abs(data).max()) > SILENT_PEAK:
            self.heard = self.last

    def follow(self):
        """Подключили наушники или сменили устройство: переходим на него вслед за системой."""
        if self.opened:
            try:
                if str(_find(self.kind, self.wanted).id) != self.device_id:
                    self.reopen.set()
            except Exception:
                pass  # список устройств как раз меняется, проверим через секунду

    def take(self, n):
        """n отсчётов; если источник отстал или отвалился, недостающее дополняется тишиной."""
        with self.lock:
            data = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
            out, rest = data[:n], data[n:]
            self.chunks, self.available = ([rest] if len(rest) else []), len(rest)
        return out if len(out) == n else np.pad(out, (0, n - len(out)))


class WavFile:
    """WAV, который остаётся читаемым, даже если программу убили посреди записи.
    Раз в SYNC секунд звук уходит на сам диск: при отключении света пропадёт только хвост."""
    SYNC = 10

    def __init__(self, path):
        self.path = path
        self.f = open(path, "xb")
        self.bytes = 0
        self._header()

    @staticmethod
    def header(size):
        return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVE", b"fmt ", 16,
                           1, 1, RATE, RATE * 2, 2, 16, b"data", size)

    def _header(self):
        self.synced = self.bytes
        self.f.seek(0)
        self.f.write(self.header(self.bytes))
        self.f.seek(0, 2)
        self.f.flush()
        os.fsync(self.f.fileno())

    def write(self, pcm):
        self.f.write(pcm.tobytes())
        self.bytes += pcm.nbytes
        if self.bytes - self.synced >= self.SYNC * RATE * 2:
            self._header()
        else:
            self.f.flush()

    def close(self):
        """Не бросает ошибок: на полном диске надо сохранить то, что уже записано."""
        try:
            self.f.close()
        except OSError:
            pass
        try:
            size = (os.path.getsize(self.path) - 44) // 2 * 2
            if size >= 0:
                with open(self.path, "r+b") as f:
                    f.write(self.header(size))
                    f.flush()
                    os.fsync(f.fileno())
        except OSError:
            pass


def explain(error):
    if isinstance(error, OSError) and (error.errno == errno.ENOSPC or getattr(error, "winerror", 0) in (39, 112)):
        return "The disk is full. Everything recorded before that is saved."
    return str(error) or type(error).__name__


class Recorder(QThread):
    level = Signal(float)      # 0..1
    elapsed = Signal(float)
    warning = Signal(str)
    done = Signal(str)         # "" = успех, иначе ошибка

    NAMES = {"mic": "microphone", "desktop": "computer audio"}

    def __init__(self, path, source, mic, speaker, parent=None):
        super().__init__(parent)
        self.path = path
        self._stop = threading.Event()
        kinds = ("mic", "desktop") if source == "both" else (source,)
        self.sources = [_Source(k, mic if k == "mic" else speaker, self._stop) for k in kinds]

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            wav = WavFile(self.path)
        except OSError as e:
            return self.done.emit(f"cannot create the file. {explain(e)}")
        error = ""
        try:
            for s in self.sources:
                s.start()
            self._wait_for_first()
            threading.Thread(target=self._watch, daemon=True).start()
            self._mix(wav)
        except Exception as e:  # что бы ни случилось, окно должно узнать об этом
            error = explain(e)
        finally:
            self._stop.set()
            wav.close()
        self.done.emit(error)

    def _wait_for_first(self):
        """Пишем, как только открылся первый источник. Второй присоединится, когда будет готов."""
        deadline = time.monotonic() + 20
        while not self._stop.is_set() and not any(s.opened for s in self.sources):
            if all(s.error for s in self.sources) or time.monotonic() > deadline:
                raise RuntimeError(self.sources[0].error or "the audio system is not responding")
            time.sleep(0.02)

    def _watch(self):
        while not self._stop.wait(1):
            for s in self.sources:
                s.follow()

    def _mix(self, wav):
        begin, written, shown = time.monotonic(), 0, None
        while True:
            stopping = self._stop.wait(0.1)
            ready = [s.available for s in self.sources if s.alive()]
            if ready:
                # Берём столько, сколько успели прислать все. Опоздавший звук ждём:
                # вставленная вместо него тишина порвала бы слова.
                n = min(ready)
                if max(ready) - n > MAX_AHEAD:  # кто-то совсем отстал: дополняем его, а не режем другого
                    n = max(ready) - RATE // 5
            else:  # всё отключилось: пишем тишину, чтобы время в записи не съехало
                n = int((time.monotonic() - begin) * RATE) - written
            if n > 0:
                mixed = sum(s.take(n) for s in self.sources)
                wav.write((np.clip(mixed, -1, 1) * 32767).astype(np.int16))
                written += n
                self.level.emit(float(np.abs(mixed).max()))
                self.elapsed.emit(written / RATE)
            text = self._problems()
            if text != shown:
                self.warning.emit(text)
                shown = text
            if stopping:
                return

    def _problems(self):
        now, out = time.monotonic(), []
        for s in self.sources:
            name = self.NAMES[s.kind]
            if s.error:
                out.append(f"Not recording: {name}. Trying to reconnect.")
            elif s.kind == "mic" and s.opened and now - s.heard > SILENT_AFTER:
                out.append("The microphone is silent. Check that it is not muted.")
            elif s.switched and now - s.switched < 10:
                out.append(f"Switched {name} to {s.device_name}.")
        free = shutil.disk_usage(os.path.dirname(self.path)).free
        if free < LOW_DISK:
            out.append(f"Low disk space: {free // 1_000_000} MB left.")
        return " ".join(out)
