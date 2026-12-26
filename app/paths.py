"""All paths are relative to the program's folder, so that it can be moved as a whole."""
import os
import sys
import time
from pathlib import Path

VERSION = "1.1.0"
ROOT = Path(os.environ.get("SPEECHBREW_HOME") or Path(__file__).resolve().parent.parent)
WINDOWS = sys.platform == "win32"
_EXE = ".exe" if WINDOWS else ""

ENGINE = ROOT / "engine"
MODELS = ROOT / "models"
DATA = ROOT / "data"
TMP = DATA / "tmp"
TRANSCRIPTS = ROOT / "transcriptions"
RECORDINGS = ROOT / "recordings"

WHISPER_CLI = ENGINE / f"whisper-cli{_EXE}"
WHISPER_SERVER = ENGINE / f"whisper-server{_EXE}"
NEMO = ENGINE / "nemo" / f"nemo-speech{_EXE}"  # separate: it has its own ggml*.dll
FFMPEG = ENGINE / f"ffmpeg{_EXE}"
VAD_MODEL = MODELS / "ggml-silero-v6.2.0.bin"


def prepare():
    for d in (MODELS, DATA, TMP, TRANSCRIPTS, RECORDINGS):
        d.mkdir(parents=True, exist_ok=True)
    for f in TMP.iterdir():  # leftovers after a crash; recent ones may be in use by a second window
        try:
            if time.time() - f.stat().st_mtime > 86400:
                f.unlink()
        except OSError:
            pass


def rel(path):
    """Path relative to ROOT. The engine runs with cwd=ROOT and only sees
    relative Latin paths, so non-Latin letters in the path to the folder do no harm."""
    return Path(path).relative_to(ROOT).as_posix()


def unique(path, suffixes=None):
    """A free name: 'lecture.txt' -> 'lecture (2).txt', the old one is not overwritten.
    suffixes: the name must be free for all extensions at once, so that TXT and SRT have the same name."""
    path = Path(path)
    stem, n = path.stem, 2
    while any(path.with_name(stem + e).exists() for e in suffixes or [path.suffix]):
        stem = f"{path.stem} ({n})"
        n += 1
    return path.with_name(stem + path.suffix)
