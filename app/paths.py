"""Все пути считаются от папки программы, чтобы её можно было переносить целиком."""
import os
import sys
import time
from pathlib import Path

VERSION = "1.0.4"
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
NEMO = ENGINE / "nemo" / f"nemo-speech{_EXE}"  # отдельно: у него свои ggml*.dll
FFMPEG = ENGINE / f"ffmpeg{_EXE}"
VAD_MODEL = MODELS / "ggml-silero-v6.2.0.bin"


def prepare():
    for d in (MODELS, DATA, TMP, TRANSCRIPTS, RECORDINGS):
        d.mkdir(parents=True, exist_ok=True)
    for f in TMP.iterdir():  # хвосты после сбоя; свежие может использовать второе окно
        try:
            if time.time() - f.stat().st_mtime > 86400:
                f.unlink()
        except OSError:
            pass


def rel(path):
    """Путь относительно ROOT. Движок запускается с cwd=ROOT и видит только
    латинские относительные пути, поэтому кириллица в пути к папке не мешает."""
    return Path(path).relative_to(ROOT).as_posix()


def unique(path, suffixes=None):
    """Свободное имя: 'лекция.txt' -> 'лекция (2).txt', старое не затирается.
    suffixes: имя должно быть свободно сразу для всех расширений, чтобы TXT и SRT назывались одинаково."""
    path = Path(path)
    stem, n = path.stem, 2
    while any(path.with_name(stem + e).exists() for e in suffixes or [path.suffix]):
        stem = f"{path.stem} ({n})"
        n += 1
    return path.with_name(stem + path.suffix)
