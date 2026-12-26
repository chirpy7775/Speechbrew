"""Audio the way Whisper expects it: WAV, 16 kHz, mono, 16 bit."""
import os
import struct

import numpy as np

RATE = 16000
HEADER = 44  # bytes before the audio itself
BLOCK = RATE // 4


class WavFile:
    """A WAV that stays readable even if the program is killed in the middle of a recording.
    Every SYNC seconds the audio is flushed to the disk itself: a power cut only loses the tail."""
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
        """Raises no errors: on a full disk, what is already written must be kept."""
        try:
            self.f.close()
        except OSError:
            pass
        try:
            size = (os.path.getsize(self.path) - HEADER) // 2 * 2
            if size >= 0:
                with open(self.path, "r+b") as f:
                    f.write(self.header(size))
                    f.flush()
                    os.fsync(f.fileno())
        except OSError:
            pass


def level(pcm):
    """Evens out the volume, in place: quiet stretches get up to 10 times louder. Next to loud speech Whisper misses
    quiet speech completely, for example a question from the back row next to the teacher's microphone."""
    peaks = [np.abs(pcm[i:i + BLOCK].astype(np.int32)).max() for i in range(0, len(pcm), BLOCK)]
    near = np.lib.stride_tricks.sliding_window_view(np.pad(peaks, 8), 17).max(axis=1)  # the loudest within 2 s
    gains = np.clip(16000 / np.maximum(near, 1), 1, 10)
    gains = np.convolve(np.pad(gains, 7, "edge"), np.ones(15) / 15, "valid")  # no sudden jumps
    for i in range(0, len(pcm), 60 * RATE):  # by the minute, to save memory
        part = pcm[i:i + 60 * RATE]
        at = (i + np.arange(len(part))) / BLOCK - .5
        part[:] = np.clip(part * np.interp(at, np.arange(len(gains)), gains), -32768, 32767)


def level_file(wav):
    pcm = np.memmap(wav, np.int16, "r+", offset=HEADER)
    level(pcm)
    pcm.flush()
