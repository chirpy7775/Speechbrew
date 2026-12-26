"""Collects license texts into the licenses folder. Run after updating versions:
    python tools/licenses.py <folder for downloaded sources>
The file licenses/README.md is written by hand."""
import json
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QT = "6.12.1"
WHISPER = "v1.9.6"
PYTHON_BUILD = "20261215"
OUT = Path(__file__).resolve().parent.parent / "licenses"
RAW = "https://raw.githubusercontent.com"
GNU = f"{RAW}/FFmpeg/FFmpeg/n9.0.2"  # the same texts as on gnu.org

COPY = {
    "GPL-3.0.txt": f"{GNU}/COPYING.GPLv3",
    "LGPL-3.0.txt": f"{GNU}/COPYING.LGPLv3",
    "LGPL-2.1.txt": f"{GNU}/COPYING.LGPLv2.1",
}
JOIN = {
    "engine-third-party.txt": [
        ("whisper.cpp, ggml", f"{RAW}/ggml-org/whisper.cpp/{WHISPER}/LICENSE"),
        ("cpp-httplib", f"{RAW}/yhirose/cpp-httplib/v0.20.0/LICENSE"),
        ("JSON for Modern C++", f"{RAW}/nlohmann/json/v3.11.2/LICENSE.MIT"),
        ("miniaudio", f"{RAW}/mackron/miniaudio/master/LICENSE"),
        ("stb_vorbis", f"{RAW}/nothings/stb/master/LICENSE"),
        ("Vulkan-Headers", f"{RAW}/KhronosGroup/Vulkan-Headers/main/LICENSES/Apache-2.0.txt"),
        ("zlib (used by FFmpeg)", f"{RAW}/madler/zlib/v1.4/LICENSE"),
        ("LLVM runtime libraries: compiler-rt, libunwind, libc++", f"{RAW}/llvm/llvm-project/main/LICENSE.TXT"),
        ("MinGW-w64 runtime", f"{RAW}/mingw-w64/mingw-w64/master/COPYING.MinGW-w64-runtime/COPYING.MinGW-w64-runtime.txt"),
        ("winpthreads", f"{RAW}/mingw-w64/mingw-w64/master/mingw-w64-libraries/winpthreads/COPYING"),
    ],
    "models.txt": [
        ("Whisper models, (c) OpenAI, converted to ggml by the whisper.cpp project",
         f"{RAW}/openai/whisper/main/LICENSE"),
        ("Silero VAD, converted to ggml by the whisper.cpp project", f"{RAW}/snakers4/silero-vad/master/LICENSE"),
    ],
    "python-third-party.txt": [
        (n, f"{RAW}/astral-sh/python-build-standalone/{PYTHON_BUILD}/LICENSE.{n}.txt")
        for n in ("cpython", "openssl-3", "sqlite", "libffi", "liblzma", "bzip2", "mpdecimal", "expat",
                  "zlib-ng", "zlib", "zstd")
    ],
}
# Not part of the Windows build: other systems, tests, examples, build tools.
SKIP = ("cmake/", "tests/", "examples/", "util/", "src/testlib/", "src/testinternal/", "src/dbus/",
        "src/3rdparty/android/", "src/3rdparty/gradle/", "src/3rdparty/wasm/", "src/3rdparty/wayland/",
        "src/3rdparty/xcb/", "src/3rdparty/sqlite/", "src/plugins/platforms/cocoa/")
LINE = "=" * 78


def get(url):
    for last in (False, False, True):
        try:
            with urllib.request.urlopen(url, timeout=8) as r:
                return r.read().decode("utf-8", "replace").replace("\r\n", "\n").strip()
        except OSError as e:
            if last or getattr(e, "code", 0) == 404:
                sys.exit(f"{url}: {e}")


def write(name, parts):
    text = "\n\n".join(f"{LINE}\n{title}\n{LINE}\n\n{body}" for title, body in parts)
    (OUT / name).write_text(text + "\n", "utf-8", newline="\n")
    print(name, len(parts))


def qt(cache):
    """Qt keeps information about third-party code in qt_attribution.json files next to the code itself."""
    parts, common = [], {}
    for module in ("qtbase", "qtsvg", "qtimageformats"):
        name = f"{module}-everywhere-src-{QT}"
        archive = cache / f"{name}.tar.xz"
        if not archive.exists():
            minor = QT.rsplit(".", 1)[0]
            urllib.request.urlretrieve(
                f"https://download.qt.io/official_releases/qt/{minor}/{QT}/submodules/{name}.tar.xz", archive)
        small = {}
        with tarfile.open(archive) as t:
            for m in t:
                if m.isfile() and m.size < 300_000:
                    small[m.name.split("/", 1)[1]] = t.extractfile(m).read()
        common |= {Path(p).stem: b for p, b in small.items() if p.startswith("LICENSES/")}
        for path in sorted(p for p in small if p.endswith("qt_attribution.json") and not p.startswith(SKIP)):
            folder = path.rsplit("/", 1)[0]
            entries = json.loads(small[path].decode("utf-8"), strict=False)
            for e in entries if isinstance(entries, list) else [entries]:
                files = e.get("LicenseFiles") or [e[k] for k in ("LicenseFile",) if e.get(k)]
                texts = []
                for f in files:
                    full = str((Path("/") / folder / f).resolve().relative_to("/"))
                    if full not in small:
                        sys.exit(f"no license file {full}")
                    texts.append(small[full].decode("utf-8", "replace").strip())
                if not texts:
                    ids = [i for i in e["LicenseId"].replace("(", " ").replace(")", " ").split() if i in common]
                    texts = [common[i].decode("utf-8", "replace").strip() for i in ids]
                copyright_ = e.get("Copyright", "")
                copyright_ = "\n".join(copyright_) if isinstance(copyright_, list) else copyright_
                if not texts and "Public" not in e["License"]:
                    print("  no text:", e["Name"], "|", e["License"])
                head = f"License: {e['License']}\n{copyright_}".strip()
                parts.append((f"{e['Name']} {e.get('Version', '')}".strip(), "\n\n".join([head, *texts])))
    write("qt-third-party.txt", parts)


OUT.mkdir(exist_ok=True)
urls = [*COPY.values(), *(u for items in JOIN.values() for _, u in items)]
with ThreadPoolExecutor(8) as pool:
    texts = dict(zip(urls, pool.map(get, urls)))
for name, url in COPY.items():
    (OUT / name).write_text(texts[url] + "\n", "utf-8", newline="\n")
for name, items in JOIN.items():
    write(name, [(title, texts[url]) for title, url in items])
qt(Path(sys.argv[1]))
