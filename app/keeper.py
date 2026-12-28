"""Keeps in memory what the settings ask for: Whisper and, if it is turned on, Nemotron. Loads it when the program
starts and when the settings change. Everything that transcribes takes the engine from here."""
import logging
import threading
import time

from PySide6.QtCore import QObject, Signal

import fast_draft
import paths
from engine import Cancelled, Failure, gpu_then_cpu, pick_gpu
from whisper_server import WhisperServer

log = logging.getLogger("engine")


class Keeper(QObject):
    changed = Signal()              # everything is loaded, or it did not work out and error says why
    _loaded = Signal(object, str)

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.gpus = None            # None - still being looked for
        self.server = self.nemo = None
        self.have = None, False     # what is loaded: Whisper with its settings, Nemotron
        self.loading = None         # the same about what is being loaded now
        self.error = ""
        self.switched = False       # the GPU failed, so the model is on the CPU
        self._fresh = []            # engines being started
        self._lock = threading.Lock()
        self._closed = False
        self._loaded.connect(self._finish)

    def wanted(self):
        """The file's size and time are here because a damaged model may have been downloaded again."""
        whisper, file = None, paths.MODELS / self.cfg["model"]
        if self.cfg["model"]:
            stat = file.stat() if file.exists() else None
            whisper = (self.cfg["model"], stat and (stat.st_size, stat.st_mtime),
                       pick_gpu(self.cfg["device"], self.gpus or []), self.cfg["threads"])
        return whisper, bool(self.cfg["live"] and fast_draft.ready(self.cfg))

    def ready(self):
        """Nothing is being looked for or loaded. If loading failed, that is ready too: there is nothing to wait for."""
        return self.gpus is not None and not self.loading

    def suits(self):
        """What the settings ask for is loaded and has not crashed."""
        return self.have == self.wanted() and all(engine.alive() for engine in (self.server, self.nemo) if engine)

    def refresh(self, again=False):
        """Loads what is missing and unloads what is not needed. again - try once more what failed the last time.
        Not to be called while something is being transcribed."""
        if self.gpus is None or self._closed:
            return
        want = self.wanted()
        if self.loading:
            if self.loading != want:  # the user has changed their mind, _finish will continue
                self._abandon()
        elif not self.suits() or (again and self.error):
            self.loading, self.error, self.switched = want, "", False
            threading.Thread(target=self._load, args=(want, again), daemon=True).start()

    def _abandon(self):
        for engine in self._fresh:
            engine.stop()

    def _load(self, want, again):
        (whisper, nemo), error = want, ""
        if self.nemo and not (nemo and self.nemo.alive()):
            self.nemo.stop()
            self.nemo = None
        if nemo and not self.nemo:  # both load at the same time
            fresh = fast_draft.Nemo()
            self._fresh.append(fresh)
            try:
                fresh.launch()
                self.nemo = fresh
            except OSError as e:
                log.warning("Nemotron did not start: %s", e)
        try:
            if whisper != self.have[0] or not self.server or not self.server.alive() or again:
                if self.server:
                    self.server.stop()
                    self.server = None
                if whisper:
                    self.server = gpu_then_cpu(self._start, whisper[2], self._switch)
        except Cancelled:
            pass
        except Exception as e:
            log.exception("could not load the model")
            error = str(e) or type(e).__name__
        if self.nemo:
            self.nemo.wait()
            if not self.nemo.alive():  # Whisper will write the grey text, there is no point in trying again and again
                self.nemo = None
        self._loaded.emit(want, error)

    def _start(self, gpu):
        fresh = WhisperServer(self.cfg, self.gpus)
        self._fresh.append(fresh)
        if self._closed or self.loading != self.wanted():
            raise Cancelled
        return fresh.start(gpu)

    def _switch(self):
        self.switched = True

    def _finish(self, want, error):
        self._fresh, self.loading, self.have, self.error = [], None, want, error
        if self._closed:
            return self.stop()
        if want != self.wanted():
            self.have = (self.have[0] if self.server else None), bool(self.nemo)
            self.refresh()
        else:
            self.changed.emit()

    def whisper(self):
        """The loaded engine. For the threads that transcribe, so it can wait."""
        while self.loading and not self._closed:
            time.sleep(.05)
        with self._lock:
            if not self.server:
                raise Failure(self.error or "Model not found. Open Models and download one.")
            return self.server

    def to_cpu(self, broken):
        """The GPU failed halfway: loads the model on the CPU so that the work can go on. Returns False if there is
        nowhere else to go. The GPU gets another chance after this work: `have` no longer matches the settings."""
        with self._lock:
            if self.server is not broken:
                return True  # already replaced
            if broken.gpu is None or self._closed:
                return False
            broken.stop()
            self.have = None, self.have[1]
            self.server = WhisperServer(self.cfg | {"model": broken.cfg["model"]}, self.gpus)
            self.server.start(None)
            return True

    def stop(self):
        self._closed = True
        self._abandon()
        for engine in (self.server, self.nemo):
            if engine:
                engine.stop()
