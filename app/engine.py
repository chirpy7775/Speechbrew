"""Общее для распознавания файлов и живого текста: параметры whisper.cpp и разбор его ошибок."""
import logging
import re
import time

import paths
from processes import auto_threads

log = logging.getLogger("engine")
CUE = 80  # знаков во фразе: больше не помещается в один субтитр
# Титры, которые Whisper выдумывает на тишине и музыке.
CREDITS = re.compile(r"dimatorzok|^\W*(редактор субтитров|субтитры (сделал|создавал|подогнал|делал))", re.I)


class Failure(Exception):
    pass


class BadModel(Failure):
    """Модели нет или её файл испорчен. Видеокарта ни при чём, повторять на процессоре незачем."""


class Cancelled(Exception):
    pass


def is_credits(text):
    return bool(CREDITS.search(text))


def pick_gpu(device, gpus):
    """Номер видеокарты или None, если считать на процессоре."""
    if device == "cpu" or not gpus:
        return None
    if device.startswith("gpu:") and any(g["index"] == int(device[4:]) for g in gpus):
        return int(device[4:])
    return max(gpus, key=lambda g: g["discrete"])["index"]


def gpu_name(gpu, gpus):
    return next((g["name"] for g in gpus if g["index"] == gpu), "CPU")


class Stages:
    """Сколько занял каждый этап. Для журнала: по нему видно, где программа долго думала."""

    def __init__(self):
        self.began, self.name, self.spent = time.monotonic(), "", []

    def enter(self, name):
        now = time.monotonic()
        if self.name:
            self.spent.append(f"{self.name} {now - self.began:.1f} s")
        self.began, self.name = now, name

    def told(self):
        self.enter("")
        return ", ".join(self.spent)


def common_args(cfg, gpu):
    """Параметры, одинаковые для whisper-cli и whisper-server."""
    model = paths.MODELS / cfg["model"]
    if not cfg["model"] or not model.exists():
        raise BadModel("Model not found. Open Models and download one.")
    beam = "5" if cfg["accurate"] else "1"  # сколько вариантов каждой фразы сравнивать
    args = ["-m", paths.rel(model), "-l", cfg["language"], "-t", cfg["threads"] or auto_threads(),
            "-bs", beam, "-bo", beam,
            "-mc", "0",             # не оглядываться на прошлый текст: иначе фразы зацикливаются
            "-ml", CUE, "-sow"]     # короткие фразы, перенос только между словами
    args += ["-ng"] if gpu is None else ["-dev", gpu]
    if cfg["skip_silence"] and paths.VAD_MODEL.exists():
        args += ["--vad", "-vm", paths.rel(paths.VAD_MODEL)]
    return args


def explain(code, lines, gpu):
    """Ошибка для пользователя по выводу упавшего движка. Сам вывод остаётся в журнале."""
    tail = "\n".join(lines[-40:])
    log.error("whisper stopped with code %s on %s\n%s", code, "the CPU" if gpu is None else f"GPU {gpu}", tail)
    text = tail.lower()
    if "bad magic" in text or "tensors loaded from model file" in text:
        return BadModel("The model file is damaged. Open Models, delete it and download it again.")
    if code in (-9, 137) or "bad_alloc" in text or "failed to allocate" in text or "out of memory" in text:
        return Failure("Out of memory. Choose a smaller model.")
    if "failed to initialize whisper context" in text:
        return Failure("The model failed to load. There may be not enough memory.")
    last = next((line for line in reversed(lines) if line.strip()), "")
    return Failure(f"The engine stopped with an error (code {code}). {last}".strip())


def gpu_then_cpu(work, gpu, on_switch):
    """Если видеокарта подвела, повторяет работу на процессоре."""
    try:
        return work(gpu)
    except BadModel:
        raise
    except Failure:
        if gpu is None:
            raise
    on_switch()
    return work(None)
