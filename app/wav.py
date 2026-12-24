"""Звук в том виде, в каком его ждёт Whisper: WAV 16 кГц, моно, 16 бит."""
import os
import struct

import numpy as np

RATE = 16000
HEADER = 44  # байт до самого звука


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
            size = (os.path.getsize(self.path) - HEADER) // 2 * 2
            if size >= 0:
                with open(self.path, "r+b") as f:
                    f.write(self.header(size))
                    f.flush()
                    os.fsync(f.fileno())
        except OSError:
            pass


def gain_for(peak):
    """Во сколько раз усилить тихую запись, чтобы поиск речи её не пропустил."""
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
