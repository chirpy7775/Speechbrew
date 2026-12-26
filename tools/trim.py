"""Removes what the program does not need from the portable Python.
Usage: python trim.py <runtime/python folder>"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
site = next(root.glob("**/site-packages"))
qt = site / "PySide6"
if not (qt / "__init__.py").exists():
    sys.exit("PySide6 not found, leaving everything as is")


def drop(path):
    shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()


def size():
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink()) / 1e6


before = size()
for pattern in ("tcl", "include", "libs", "Scripts", "share", "DLLs/tcl*", "DLLs/tk*", "DLLs/_tkinter*",
                "Lib/idlelib", "Lib/tkinter", "Lib/ensurepip", "Lib/turtledemo", "Lib/pydoc_data", "Lib/test"):
    for p in root.glob(pattern):
        drop(p)
for name in ("pip", "pip-*.dist-info"):
    for p in site.glob(name):
        drop(p)

MODULES = {"QtCore", "QtGui", "QtWidgets"}
if (qt / "Qt6Core.dll").exists():  # Windows: the libraries are right inside PySide6
    keep = {f"Qt6{m}.dll" for m in ("Core", "Gui", "Widgets", "Svg", "Network")} | {f"{m}.pyd" for m in MODULES}
    keep |= {"plugins"}
    for p in list(qt.iterdir()):
        if p.name not in keep and p.suffix != ".py" and not p.name.startswith(("pyside6", "msvcp", "vcruntime", "concrt")):
            drop(p)
    plugins = qt / "plugins"
    for p in list(plugins.iterdir()):
        if p.name not in {"platforms", "imageformats", "iconengines", "styles"}:
            drop(p)
print(f"{before:.0f} MB -> {size():.0f} MB")
