"""Подготовка видеокарты. При первом обращении драйвер собирает для неё программы движка, это может занять минуту,
а потом хранит их готовыми. Делаем это заранее на двух секундах тишины, пока человек выбирает файл."""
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
LIMIT = 300  # с, дольше не ждём: файл может стоять в очереди


def drivers():
    """Версии драйверов видеокарт: новый драйвер собирает всё заново."""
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
    """Метка того, что подготовлено. Папку программы могут перенести на другой компьютер, там всё с начала."""
    what = [paths.VERSION, os.environ.get("COMPUTERNAME"), gpu_name(gpu, gpus), drivers(), cfg["model"]]
    return hashlib.sha256(repr(what).encode()).hexdigest()[:16]


class WarmUp(QThread):
    done = Signal(bool)  # False - отменили, в другой раз надо начать заново

    def __init__(self, cfg, gpu, gpus, parent=None):
        super().__init__(parent)
        self.cfg, self.gpu, self.gpus = {**cfg, "skip_silence": False}, gpu, gpus  # иначе тишину пропустят
        self.mark = mark(cfg, gpu, gpus)
        self._cancelled = False
        self._proc = None

    def cancel(self):
        self._cancelled = True
        kill(self._proc)

    def run(self):
        """Сбой здесь не страшен: о нём скажет настоящая работа, она же перейдёт на процессор."""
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
                if self._cancelled:  # отмена пришла между проверкой и запуском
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
            pass  # уберёт следующий запуск
        if not self._cancelled:
            log.info("prepared %s for %s: %s%s", gpu_name(self.gpu, self.gpus), self.cfg["model"], stages.told(),
                     f", stopped with code {code}. {last}" if code else "")
        self.done.emit(not self._cancelled)
