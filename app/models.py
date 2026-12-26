"""The list of models and downloading them to the models folder."""
import hashlib
import shutil
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

import export
import paths
from paths import MODELS

URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"


@dataclass(frozen=True)
class Model:
    file: str
    title: str
    size: int  # bytes
    sha256: str
    note: str
    url: str = URL


CATALOG = [
    Model("ggml-tiny-q5_1.bin", "Tiny", 32_152_673,
          "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7",
          "Very fast, many mistakes"),
    Model("ggml-base-q5_1.bin", "Base", 59_707_625,
          "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
          "Fast, for slow computers"),
    Model("ggml-small-q5_1.bin", "Small", 190_085_487,
          "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
          "Decent quality, good for live text"),
    Model("ggml-medium-q5_0.bin", "Medium", 539_212_467,
          "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
          "Large v3 Turbo is usually a better choice"),
    Model("ggml-large-v3-turbo-q5_0.bin", "Large v3 Turbo", 574_041_195,
          "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
          "Best balance of quality and speed"),
    Model("ggml-large-v3-turbo.bin", "Large v3 Turbo (full)", 1_624_555_275,
          "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
          "Same model uncompressed, for a GPU"),
    Model("ggml-large-v3-q5_0.bin", "Large v3", 1_081_140_203,
          "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
          "Best quality, slow"),
    Model("ggml-large-v3.bin", "Large v3 (full)", 3_095_033_483,
          "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
          "Uncompressed, needs a powerful GPU"),
]
# Not for files: only grey text during recording, see fast_draft
FAST = Model("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf", "Nemotron", 742_090_464,
             "3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1",
             "Only for text while recording",
             "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/ea30d66debe3740a08b573244286791d423d6b3e/")
BY_FILE = {m.file: m for m in [*CATALOG, FAST]}
PREFERRED = "ggml-large-v3-turbo-q5_0.bin"


def installed():
    """[(file, name)]: the catalog in order, then models added by hand."""
    files = {p.name for p in MODELS.glob("*.bin") if "silero" not in p.name}
    known = [(m.file, m.title) for m in CATALOG if m.file in files]
    return known + [(f, f) for f in sorted(files - BY_FILE.keys())]


def fast_installed():
    return paths.NEMO.exists() and (MODELS / FAST.file).exists()


def human(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


class Download(QThread):
    progress = Signal(str, float)  # what to show and how much is done, from 0 to 1
    done = Signal(str)  # empty string = success, otherwise the error text

    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self._stop = threading.Event()
        self._marks = []  # [(when, bytes downloaded)] for the last 15 s

    def cancel(self):
        self._stop.set()

    def run(self):
        part = MODELS / (self.model.file + ".part")
        try:
            self._fetch(part)
            if self._stop.is_set():
                return self.done.emit("Download stopped. You can resume it later.")
            self.progress.emit(f"Checking {self.model.title}", 1)
            digest = hashlib.sha256()
            with open(part, "rb") as f:
                while block := f.read(1 << 20):
                    digest.update(block)
            if digest.hexdigest() != self.model.sha256:
                part.unlink()
                return self.done.emit("The file was damaged during download. Try again.")
            part.replace(MODELS / self.model.file)
            self.done.emit("")
        except urllib.error.URLError as e:
            self.done.emit(f"Cannot reach the model server: {e.reason}")
        except Exception as e:
            self.done.emit(f"Download failed: {e}")

    def _fetch(self, part):
        have = part.stat().st_size if part.exists() else 0
        if have > self.model.size:
            part.unlink()
            have = 0
        if have == self.model.size:
            return
        if shutil.disk_usage(MODELS).free < self.model.size - have + 300_000_000:
            raise OSError("not enough disk space")
        request = urllib.request.Request(self.model.url + self.model.file, headers={"User-Agent": "speechbrew"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        self._tell(have)
        with urllib.request.urlopen(request, timeout=10) as r:
            if have and r.status != 206:
                have = 0
            self._marks = []  # the time spent on connecting does not count
            self._tell(have)
            with open(part, "ab" if have else "wb") as f:
                while not self._stop.is_set() and (block := r.read(1 << 18)):
                    f.write(block)
                    have += len(block)
                    self._tell(have)
        if not self._stop.is_set() and have != self.model.size:
            raise OSError("the connection dropped, click Download again to resume")

    def _tell(self, have):
        """Twice a second. The time left comes from the speed of the last 15 s, because the network is not steady."""
        now, size = time.monotonic(), self.model.size
        if self._marks and now - self._marks[-1][0] < .5:
            return
        self._marks = ([m for m in self._marks if now - m[0] < 15] or self._marks[-1:]) + [(now, have)]
        spent, got = now - self._marks[0][0], have - self._marks[0][1]
        left = ""
        if spent > 2 and got:  # before that it is a guess
            left = f", about {export.clock(spent * (size - have) / got)} left"
        self.progress.emit(f"Downloading {self.model.title}: {human(have)} of {human(size)}{left}", have / size)
