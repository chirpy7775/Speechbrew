"""Shared by file and live transcription: whisper.cpp options and parsing of its errors."""
import logging
import re
import time

import paths
from processes import auto_threads

log = logging.getLogger("engine")
CUE = 80  # characters per phrase: a single subtitle holds no more
# Credits that Whisper makes up on silence and music.
CREDITS = re.compile(r"dimatorzok|^\W*(редактор субтитров|субтитры (сделал|создавал|подогнал|делал))", re.I)

DETECTED = re.compile(r"auto-detected language: (\w+)")


class Failure(Exception):
    pass


class BadModel(Failure):
    """The model is missing or its file is damaged. The GPU is not to blame, so there is no point in retrying on the CPU."""


class BadInput(Failure):
    """The file itself is the problem: another GPU or model will not help."""


class Cancelled(Exception):
    pass


def is_credits(text):
    return bool(CREDITS.search(text))


def pick_gpu(device, gpus):
    """GPU number, or None to run on the CPU."""
    if device == "cpu" or not gpus:
        return None
    if device.startswith("gpu:") and any(g["index"] == int(device[4:]) for g in gpus):
        return int(device[4:])
    return max(gpus, key=lambda g: g["discrete"])["index"]


def gpu_name(gpu, gpus):
    return next((g["name"] for g in gpus if g["index"] == gpu), "CPU")


class Stages:
    """How long each stage took. For the log: it shows where the program spent a long time."""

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
    """Options shared by whisper-cli and whisper-server."""
    model = paths.MODELS / cfg["model"]
    if not cfg["model"] or not model.exists():
        raise BadModel("Model not found. Open Models and download one.")
    beam = "5" if cfg["accurate"] else "1"  # how many variants of each phrase to compare
    args = ["-m", paths.rel(model), "-l", cfg["language"], "-t", cfg["threads"] or auto_threads(),
            "-bs", beam, "-bo", beam,
            "-mc", "0",             # do not look back at earlier text: otherwise phrases start looping
            "-ml", CUE, "-sow"]     # short phrases, broken only between words
    args += ["-ng"] if gpu is None else ["-dev", gpu]
    if cfg["skip_silence"] and paths.VAD_MODEL.exists():
        args += ["--vad", "-vm", paths.rel(paths.VAD_MODEL)]
    return args


def explain(code, lines, gpu):
    """An error for the user, based on the output of the crashed engine. The output itself stays in the log."""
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
    """If the GPU fails, repeats the work on the CPU."""
    try:
        return work(gpu)
    except BadModel:
        raise
    except Failure:
        if gpu is None:
            raise
    on_switch()
    return work(None)
