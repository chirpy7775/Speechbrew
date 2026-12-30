"""Records the microphone and computer sound to 16 kHz mono WAV."""
import errno
import logging
import os
import queue
import shutil
import struct
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from wav import RATE, WavFile

BLOCK = 1600                 # 0.1 s
BUFFER = 2                   # s of audio the system keeps if we were not given a chance to take it in time
STALL = 5                    # s without a response from the device: treat it as disconnected
MAX_AHEAD = RATE * 3         # how far one source may run ahead of the other
SILENT_PEAK = 0.0003         # a live microphone is never quieter than this, it has its own noise
SILENT_AFTER = 10            # s of silence before the warning
LOW_DISK = 300_000_000

log = logging.getLogger("audio")
_sc = None
_error = ""
_ready = threading.Event()


def _open_any_format(self, ptr, samplerate, channels, blocksize, isloopback, exclusive_mode=False):
    """Replaces soundcard's own way of opening a device. That one refuses devices whose format is not exactly what it
    expects, for example some USB microphones. But Windows converts the audio itself, so we just ask for what we need."""
    mf = _sc.mediafoundation
    self._ptr, self.channelmap, self.samplerate, self._idle_start_time = ptr, list(range(channels)), samplerate, None
    frame = channels * 4  # bytes, float32. In WAVEFORMATEX it is number 3
    wanted = mf._ffi.new("char[]", struct.pack("<HHIIHHH", 3, channels, samplerate, samplerate * frame, frame, 32, 0))
    flags = 0x80000000 | 0x08000000 | 0x00100000 | 0x00080000  # convert the format, with good quality; do not save the volume
    if isloopback:
        flags |= 0x00020000
    mf._com.check_error(ptr[0][0].lpVtbl.Initialize(
        ptr[0], 0, flags, int(blocksize / samplerate * 10_000_000), 0,
        mf._ffi.cast("WAVEFORMATEXTENSIBLE *", wanted), mf._ffi.NULL))


def _host():
    """soundcard initializes COM in its thread in a mode incompatible with Qt windows
    (dragging files breaks). So it lives in a separate thread that never ends."""
    global _sc, _error
    try:
        import warnings
        import soundcard
        warnings.filterwarnings("ignore", category=soundcard.SoundcardRuntimeWarning)
        _sc = soundcard
        if hasattr(soundcard, "mediafoundation"):  # Windows
            soundcard.mediafoundation._AudioClient.__init__ = _open_any_format
    except Exception as e:  # no sound system: the rest of the program must still work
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
    """A call outside the window's thread, where COM is set up differently."""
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
    """(microphones, speakers) as lists of [(id, name)]."""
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
    """The device to record from right now. If the chosen one is disconnected, the default one is used."""
    sc = library()
    if kind == "mic":
        mics = sc.all_microphones()
        return next((m for m in mics if str(m.id) == wanted), None) or \
            _default(sc.default_microphone, "microphone")
    speaker = next((s for s in sc.all_speakers() if str(s.id) == wanted), None) or \
        _default(sc.default_speaker, "audio output (speakers or headphones)")
    loops = [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
    # Linux: monitor id = speaker id + ".monitor"; Windows: the ids are the same
    for m in loops:
        if str(m.id) in (str(speaker.id), f"{speaker.id}.monitor"):
            return m
    raise RuntimeError("cannot capture computer audio")


class _Capture:
    """Reads a device without inserting silence inside speech.

    While nothing is playing on the computer, Windows sends no audio at all, and we have to fill the pause
    ourselves. soundcard does it at once and tears speech apart when the program did not get the CPU or the
    device itself froze in the middle of a word (this happens over remote desktop: it continues from the same
    place). Here silence is added only when there has been no audio for a while, and exactly as much as is missing."""
    IDLE = 1.5       # s without audio after which it is silence and not a hiccup
    MARGIN = 0.03    # s: this much audio may still be on its way

    def __init__(self, rec):
        self.rec = rec
        self.fresh = time.perf_counter()    # when audio last came
        self.filled = 0                     # how many samples of silence have been added since then

    def read(self):
        if not hasattr(self.rec, "_capture_available_frames"):  # Linux: PulseAudio sends silence itself
            return self.rec.record(BLOCK)
        parts = []
        while len(parts) < 200 and self.rec._capture_available_frames():
            parts.append(self.rec._record_chunk())
        now = time.perf_counter()
        if parts:
            self.fresh, self.filled = now, 0
            return np.concatenate(parts)
        if now - self.fresh > self.IDLE:
            missing = int((now - self.fresh - self.MARGIN) * RATE) - self.filled
            if missing > 0:
                self.filled += missing
                return np.zeros(missing, np.float32)
        time.sleep(0.01)
        return np.zeros(0, np.float32)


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
                    log.info("recording %s from %s", self.kind, self.device_name)
                    self.reopen.clear()
                    self.opened = True
                    while not self.stop_event.is_set() and not self.reopen.is_set():
                        self._read(capture)
            except Exception as e:  # the device was disconnected: wait and try again
                error = str(e) or type(e).__name__
                if error != self.error:  # it is tried every 2 s, one line in the log is enough
                    log.warning("cannot record %s: %s", self.kind, error, exc_info=True)
                self.error = error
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
        """Headphones were plugged in or the device was changed: follow the system to the new one."""
        if self.opened:
            try:
                if str(_find(self.kind, self.wanted).id) != self.device_id:
                    self.reopen.set()
            except Exception:
                pass  # the device list is changing right now, check again in a second

    def take(self, n):
        """n samples; if the source fell behind or dropped out, the missing part is filled with silence."""
        with self.lock:
            data = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
            out, rest = data[:n], data[n:]
            self.chunks, self.available = ([rest] if len(rest) else []), len(rest)
        return out if len(out) == n else np.pad(out, (0, n - len(out)))


def explain(error):
    if isinstance(error, OSError) and (error.errno == errno.ENOSPC or getattr(error, "winerror", 0) in (39, 112)):
        return "The disk is full. Everything recorded before that is saved."
    return str(error) or type(error).__name__


class Recorder(QThread):
    level = Signal(float)      # 0..1
    elapsed = Signal(float)
    warning = Signal(str)
    done = Signal(str)         # "" = success, otherwise an error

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
        except Exception as e:  # whatever happens, the window must learn about it
            error = explain(e)
        finally:
            self._stop.set()
            wav.close()
        self.done.emit(error)

    def _wait_for_first(self):
        """Starts writing as soon as the first source opens. The second one joins when it is ready."""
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
                # Take as much as all of them have managed to send. Late audio is waited for:
                # silence inserted in its place would tear words apart.
                n = min(ready)
                if max(ready) - n > MAX_AHEAD:  # one is far behind: pad it instead of cutting the other
                    n = max(ready) - RATE // 5
            else:  # everything is disconnected: write silence so that the time in the recording does not shift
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
