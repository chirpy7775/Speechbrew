"""Packs the finished folder: python pack.py <Speechbrew folder> <archive.zip> <what to include>...
Includes only what is listed, so settings, recordings and texts do not get into the archive."""
import hashlib
import sys
import zipfile
from pathlib import Path

folder, archive, items = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
part = archive.with_suffix(".part")
with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for item in items:
        path = folder / item
        if not path.exists():
            sys.exit(f"Missing: {item}")
        for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if f.is_file() and "__pycache__" not in f.parts:
                packed = f.suffix in (".bin", ".xz")  # already compressed
                z.write(f, Path("Speechbrew") / f.relative_to(folder), zipfile.ZIP_STORED if packed else None)
part.replace(archive)
with open(archive, "rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n", "utf-8", newline="\n")
print(f"{archive} {archive.stat().st_size / 1e6:.0f} MB\n{digest}")
