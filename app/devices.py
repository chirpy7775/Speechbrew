"""Finds GPUs. Runs as a separate process: a driver crash will not bring the program down."""
import ctypes
import json
import os
import subprocess
import sys

from paths import ENGINE, WINDOWS

SOFTWARE = ("llvmpipe", "lavapipe", "swiftshader", "microsoft basic render")


def _probe():
    if WINDOWS:
        os.add_dll_directory(str(ENGINE))
        base, main = ENGINE / "ggml-base.dll", ENGINE / "ggml.dll"
        if not main.exists():
            base, main = ENGINE / "libggml-base.dll", ENGINE / "libggml.dll"
    else:
        base = next(ENGINE.glob("libggml-base.so*"))
        main = next(ENGINE.glob("libggml.so*"))
    b, m = ctypes.CDLL(str(base)), ctypes.CDLL(str(main))
    m.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    m.ggml_backend_load_all_from_path(str(ENGINE).encode("utf-8"))
    m.ggml_backend_dev_count.restype = ctypes.c_size_t
    m.ggml_backend_dev_get.restype = ctypes.c_void_p
    m.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
    b.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
    b.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
    b.ggml_backend_dev_description.restype = ctypes.c_char_p
    gpus = []
    for i in range(m.ggml_backend_dev_count()):
        dev = m.ggml_backend_dev_get(i)
        kind = b.ggml_backend_dev_type(dev)  # 1 = discrete GPU, 2 = integrated
        if kind in (1, 2):
            name = b.ggml_backend_dev_description(dev).decode("utf-8", "replace")
            gpus.append({"index": len(gpus), "name": name, "discrete": kind == 1,
                         "software": any(s in name.lower() for s in SOFTWARE)})
    return gpus


def find_gpus():
    """[{index, name, discrete}]; index is the same as the engine's --device option."""
    try:
        out = subprocess.run([sys.executable, "-E", "-s", __file__], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=60,
                             creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0).stdout
        return [g for g in json.loads(out.decode("ascii").strip().splitlines()[-1]) if not g["software"]]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return []


if __name__ == "__main__":
    print(json.dumps(_probe()), flush=True)
    os._exit(0)
