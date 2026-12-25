# Third-party software

Speechbrew itself is under the GNU General Public License v3.0 (see `LICENSE` in the main folder). The program is distributed together with the components below, each under its own license.

| Component | Where | License | License text | Source code |
|---|---|---|---|---|
| Qt 6.12.1 (Core, Gui, Widgets, Svg, Network and plugins) | `runtime/python/Lib/site-packages/PySide6` | LGPL 3.0 | `LGPL-3.0.txt`, `GPL-3.0.txt` | [qtbase, qtsvg, qtimageformats](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) |
| PySide6 and Shiboken 6.12.1 | `PySide6`, `shiboken6` in the same place | LGPL 3.0 | `LGPL-3.0.txt`, `GPL-3.0.txt` | [pyside-setup](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/) |
| Code inside Qt (FreeType, HarfBuzz, libjpeg-turbo, libpng and others) | in the Qt libraries | permissive licenses, MPL 2.0 for the Public Suffix List | `qt-third-party.txt` | in the Qt source code |
| FFmpeg 9.0.2 with zlib 1.4 | `engine/ffmpeg` | LGPL 2.1 or later, zlib | `LGPL-2.1.txt`, `engine-third-party.txt` | `ffmpeg-source` folder |
| whisper.cpp and ggml 1.9.6 with cpp-httplib, JSON for Modern C++, miniaudio, stb_vorbis | `engine` | MIT, public domain | `engine-third-party.txt` | [whisper.cpp](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6) |
| NeMo-Speech.cpp 0.4.0 by NVIDIA with ggml, llama.cpp, cpp-httplib, SentencePiece, Protocol Buffers and others. `nemo-speech.exe` is modified: UTF-8 is turned on in its manifest | `engine/nemo` | Apache 2.0, MIT, BSD | `engine/nemo/licenses` | [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/v0.4.0) |
| LLVM and MinGW-w64 runtime libraries | in the files of `engine` and in `Speechbrew.exe` | Apache 2.0 with LLVM exception, MIT, public domain | `engine-third-party.txt` | [llvm-mingw](https://github.com/mstorsjo/llvm-mingw/tree/20261215) |
| Whisper speech models, converted to ggml. Not included: the program downloads them | `models/ggml-*.bin` | MIT | `models.txt` | [openai/whisper](https://github.com/openai/whisper) |
| Silero VAD, converted to ggml | `models/ggml-silero-*.bin` | MIT | `models.txt` | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| Nemotron 3.5 ASR Streaming 0.6B by NVIDIA. Not included: the program downloads it from NVIDIA when you turn on **Use Nemotron while recording (faster)** | `models/nemotron-*.gguf` | OpenMDW 1.1 | [openmdw.ai](https://openmdw.ai/license/1-1/) | [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) |
| Python 3.13.18 with OpenSSL, SQLite, libffi and others | `runtime/python` | PSF License and others | `python-third-party.txt`, `runtime/python/LICENSE.txt` | [python-build-standalone](https://github.com/astral-sh/python-build-standalone/tree/20261215) |
| NumPy 2.5.5 with OpenBLAS, SoundCard 0.4.6, cffi 2.1.1, pycparser 3.12 | `runtime/python/Lib/site-packages` | BSD, MIT and similar | `*.dist-info/licenses` folders next to each library | [PyPI](https://pypi.org) |
| Microsoft Visual C++ runtime | `msvcp140*.dll`, `vcruntime140*.dll` and similar files next to Python, Qt and NumPy, and in `engine/nemo` | Microsoft Distributable Code | `runtime/python/LICENSE.txt` | not open source |

## Replacing the LGPL libraries

You may modify Qt, PySide6 and FFmpeg and use your versions with Speechbrew. They are ordinary separate files: put a compatible build in place of the `.dll`, `.pyd` or `.exe` file. Reverse engineering for debugging such changes is allowed.

FFmpeg is used as a separate program and is built without GPL parts. The exact source archives and the build script `build_ffmpeg.sh` are in the `ffmpeg-source` folder of the ready program.

## Test recording

`tests/speech_ru.mp3` in the source code is an excerpt from a [LibriVox](https://librivox.org) recording, which is in the public domain.
