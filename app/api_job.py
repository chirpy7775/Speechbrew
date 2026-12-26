"""Transcription for the API: like a regular file, but a short phrase does not wait for the model to load."""
import logging
import threading
import time

import numpy as np

from engine import Cancelled, Failure, explain, gpu_name
from file_job import SHORT, FileJob
from processes import freeze
from wav import HEADER
from whisper_server import Loaded

log = logging.getLogger("engine")
KEEP = 300   # s, how long to keep the model in memory after the last short request
SLICE = 20   # s, how often a long request and a file swap places on the CPU


class Keeper:
    """Keeps the model in memory between short requests."""

    def __init__(self):
        self.lock = threading.Lock()
        self.server = self.suits = None  # suits - the settings it was started for
        self.used = 0.0

    def take(self, cfg, gpu, gpus):
        """The engine with the right model, possibly not started yet: its address is in url, while that is empty call _serve."""
        with self.lock:
            suits = gpu, *(cfg[k] for k in ("model", "accurate", "skip_silence", "threads"))
            alive = self.server and self.server._proc and self.server._proc.poll() is None
            if not alive or self.suits != suits:
                self._drop()
                self.server, self.suits = Loaded(cfg, gpus, "API"), suits
                self.server.url = ""
            self.used = time.monotonic()
            return self.server

    def drop(self, after=0):
        """Frees the memory if the engine has not been needed for `after` seconds."""
        with self.lock:
            if self.server and time.monotonic() - self.used >= after:
                self._drop()

    def _drop(self):
        if self.server:
            self.server.stop()
        self.server = None


class ApiJob(FileJob):
    def __init__(self, source, cfg, gpus, keeper):
        super().__init__(source, cfg, gpus)
        self.keeper = keeper

    def _whisper(self, wav, duration, gpu):
        if duration > SHORT:
            self.keeper.drop()  # no point in having two models in memory
            return super()._whisper(wav, duration, gpu)
        server = self.server = self.keeper.take(self.cfg, gpu, self.gpus)
        if self._cancelled:
            server.stop()
        try:
            if not server.url:
                self._stage("Loading model")
                server.url = server._serve(gpu)
            self.cpu_engine = server.cpu_engine
            self._stage("Transcribing")
            pcm = np.fromfile(wav, np.int16, offset=HEADER)
            self.segments = list(server._clean(server.url, pcm, 0, language=self.cfg["language"]))
        except (Failure, OSError) as e:
            if self._cancelled:
                raise Cancelled from None
            if isinstance(e, Failure):
                raise
            server.stop()
            raise explain(server._proc.returncode, server.lines, gpu) from e
        if self.cfg["language"] == "auto":
            self.language = server.language or "auto"
        self.keeper.used = time.monotonic()
        log.info("transcribed %.0f s of audio on %s with %s: %s", duration, gpu_name(gpu, self.gpus),
                 self.cfg["model"], self.stages.told())
        return self.segments


class Turns:
    """Two engines never get the CPU at once: together they almost stall. So without a GPU they take turns.
    A short request goes straight through, with a long one the file swaps every SLICE seconds. Live text matters more
    than any request: a request only runs in its gaps."""

    def __init__(self, job, rival):
        """rival() - what the program itself is busy with: FileJob, LiveJob or None."""
        self.job, self.rival = job, rival
        self.frozen, self.mine, self.since = None, True, 0.0

    def tick(self):
        rival, own, now = self.rival(), self.job.cpu_engine, time.monotonic()
        other = rival and rival.cpu_engine
        if not (own and other and own.poll() is None and other.poll() is None):
            self.mine, self.since, stop = True, now, None
        elif hasattr(rival, "asking"):  # live text, its engine idles by itself until asked
            stop = own if rival.asking else None
        else:
            if now - self.since > SLICE:
                self.mine, self.since = not self.mine, now
            stop = other if self.mine else own
        self._freeze(stop)

    def _freeze(self, proc):
        if proc is not self.frozen:
            freeze(self.frozen, False)
            freeze(proc, True)
            self.frozen = proc

    def end(self):
        self._freeze(None)
