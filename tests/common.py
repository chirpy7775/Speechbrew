"""Shared setup: a separate temporary program folder, so that real recordings are not touched."""
import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent
HOME = Path(tempfile.mkdtemp(prefix="speechbrew-test-"))
os.environ["SPEECHBREW_HOME"] = str(HOME)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(SOURCE / "app"))
atexit.register(shutil.rmtree, HOME, True)

import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

import audio
import paths

paths.prepare()
app = QApplication.instance() or QApplication([])
find_device = audio._find


def spin(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def until(condition, seconds):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        spin(50)
    return condition()


def dictate(job, source):
    """Dictates a file to live text at the speed of speech. Returns (everything shown, in order; the result)."""
    subprocess.run([paths.FFMPEG, "-v", "error", "-y", "-i", source, "-ar", "16000", "-ac", "1", HOME / "speech.wav"],
                   check=True, stdin=subprocess.DEVNULL)
    with wave.open(str(HOME / "speech.wav")) as f:
        pcm = np.frombuffer(f.readframes(10 ** 9), np.int16)
    wav, shown, out = audio.WavFile(job.wav), [], []
    job.segment.connect(shown.append, Qt.DirectConnection)
    job.draft.connect(shown.append, Qt.DirectConnection)
    job.done.connect(lambda s, e: out.append((s, e)), Qt.DirectConnection)
    job.start()
    for i in range(0, len(pcm), 1600):
        wav.write(pcm[i:i + 1600])
        time.sleep(.1)
    wav.close()
    job.finish()
    job.wait(60000)
    return shown, out[0]


class Device:
    """A sound device that delivers a constant level in real time."""

    def __init__(self, name, level=0.2, open_delay=0.0, fail=lambda: False):
        self.id = self.name = name
        self.level, self.open_delay, self.fail = level, open_delay, fail

    def recorder(self, *_, **__):
        return self

    def __enter__(self):
        time.sleep(self.open_delay)
        self.start, self.sent = time.monotonic(), 0
        return self

    def __exit__(self, *_):
        pass

    def record(self, n):
        if self.fail():
            raise RuntimeError("unplugged")
        self.sent += n
        time.sleep(max(0, self.start + self.sent / audio.RATE - time.monotonic()))
        return np.full((n, 1), self.level, np.float32)


class WindowsDevice(Device):
    """Like WASAPI: delivers audio in 10 ms portions, stores only one buffer, sends nothing during silence.
    The audio here is a growing counter, so any insertion or loss is visible."""
    STEP = audio.RATE // 100

    def recorder(self, rate, channels, blocksize):
        self.buffer = blocksize
        return self

    def playing(self, i):
        return True

    def played(self):
        return time.monotonic() - self.start

    def _capture_available_frames(self):
        now = int(self.played() * audio.RATE)
        self.sent = max(self.sent, now - self.buffer)
        while self.sent + self.STEP <= now:
            if self.playing(self.sent):
                return self.STEP
            self.sent += self.STEP
        return 0

    def _record_chunk(self):
        i, self.sent = self.sent, self.sent + self.STEP
        return (np.arange(i, i + self.STEP) % 20000 + 5000).astype(np.float32) / 32767


def record(find, seconds, source="both", name="r.wav", during=None):
    """Records through the real Recorder. Returns (levels 0..1, warnings, result)."""
    audio._find = find
    (paths.RECORDINGS / name).unlink(missing_ok=True)
    warnings, done = [], []
    r = audio.Recorder(paths.RECORDINGS / name, source, "", "")
    r.warning.connect(warnings.append, Qt.DirectConnection)
    r.done.connect(done.append, Qt.DirectConnection)
    r.start()
    if during:
        during()
    time.sleep(seconds)
    r.stop()
    r.wait(10000)
    audio._find = find_device
    raw = (paths.RECORDINGS / name).read_bytes()
    return np.frombuffer(raw[44:], np.int16) / 32767, [w for w in warnings if w], done, raw
