"""Audio the way Whisper expects it: WAV, 16 kHz, mono, 16 bit."""
import os
import struct

import numpy as np

RATE = 16000
HEADER = 44  # bytes before the audio itself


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


def gain_for(peak):
    """How many times to amplify a quiet recording so that speech detection does not miss it."""
    return min(10.0, max(1.0, 16000 / max(1, peak)))


def boost_file(wav):
    pcm = np.memmap(wav, np.int16, "r+", offset=HEADER)
    step = RATE * 60
    peak = max(int(np.abs(pcm[i:i + step].astype(np.int32)).max()) for i in range(0, len(pcm), step))
    gain = gain_for(peak)
    if gain > 1.5:
        for i in range(0, len(pcm), step):
            pcm[i:i + step] = (pcm[i:i + step] * gain).astype(np.int16)
        pcm.flush()
