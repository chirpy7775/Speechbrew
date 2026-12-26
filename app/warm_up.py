"""Prepares the GPU. On first use the driver compiles the engine's programs for it, which can take a minute,
and then keeps them ready. We do it in advance on two seconds of silence while the user is choosing a file."""
import hashlib
import logging
import os
import subprocess
import threading
import uuid

import numpy as np
from PySide6.QtCore import QThread, Signal

import paths
from audio import WavFile
from engine import Stages, common_args, gpu_name
from processes import kill, spawn
from wav import RATE

log = logging.getLogger("engine")
LIMIT = 300  # s, do not wait longer: a file may be in the queue


def drivers():
    """GPU driver versions: a new driver compiles everything again."""
    if not paths.WINDOWS:
        return []
    import winreg
    found = []
    for i in range(20):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Class"
                                rf"\{{4d36e968-e325-11ce-bfc1-08002be10318}}\{i:04}") as card:
                found.append(winreg.QueryValueEx(card, "DriverVersion")[0])
        except OSError:
            pass
    return found


def mark(cfg, gpu, gpus):
    """A mark of what is prepared. The program's folder may be moved to another computer, where it all starts over."""
    what = [paths.VERSION, os.environ.get("COMPUTERNAME"), gpu_name(gpu, gpus), drivers(), cfg["model"]]
    return hashlib.sha256(repr(what).encode()).hexdigest()[:16]


class WarmUp(QThread):
    done = Signal(bool)  # False - cancelled, has to start over next time

    def __init__(self, cfg, gpu, gpus, parent=None):
        super().__init__(parent)
        self.cfg, self.gpu, self.gpus = {**cfg, "skip_silence": False}, gpu, gpus  # otherwise silence is skipped
        self.mark = mark(cfg, gpu, gpus)
        self._cancelled = False
        self._proc = None

    def cancel(self):
        self._cancelled = True
        kill(self._proc)

    def run(self):
        """A failure here does no harm: the real work will report it and switch to the CPU."""
        wav = paths.TMP / f"{uuid.uuid4().hex}.wav"
        stages, last, code = Stages(), "", None
        try:
            sound = WavFile(wav)
            sound.write(np.zeros(2 * RATE, np.int16))
            sound.close()
            args = [paths.WHISPER_CLI, *common_args(self.cfg, self.gpu), "-nf", "-f", paths.rel(wav)]
            if not self._cancelled:
                stages.enter("Loading model")
                p = self._proc = spawn(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if self._cancelled:  # cancelled between the check and the start
                    kill(p)
                limit = threading.Timer(LIMIT, p.kill)
                limit.start()
                for raw in p.stderr:
                    last = raw.decode("utf-8", "replace").strip() or last
                    if ": processing '" in last and stages.name == "Loading model":
                        stages.enter("First run")
                p.stderr.close()
                code = p.wait()
                limit.cancel()
        except Exception:
            log.exception("could not prepare the GPU")
        kill(self._proc)
        try:
            wav.unlink(missing_ok=True)
        except OSError:
            pass  # the next launch will clean it up
        if not self._cancelled:
            log.info("prepared %s for %s: %s%s", gpu_name(self.gpu, self.gpus), self.cfg["model"], stages.told(),
                     f", stopped with code {code}. {last}" if code else "")
        self.done.emit(not self._cancelled)
