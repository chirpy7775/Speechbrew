"""Where texts go and under what names. Old files and files of others are never overwritten."""
from dataclasses import dataclass, field
from pathlib import Path

import export
import paths


@dataclass
class Draft:
    """Live text of a recording until the final text is ready."""
    segments: list
    files: dict = field(default_factory=dict)  # draft file -> its contents, to notice the user's edits

    def much_longer_than(self, segments):
        """The final pass lost more than half of the text: such a draft must not be thrown away."""
        draft, clean = (sum(len(text) for _, _, text in s) for s in (self.segments, segments))
        return draft > clean * 2

    def discard(self):
        """The final text is saved, the draft is no longer needed. If the user has edited it, it is left alone."""
        for path, data in self.files.items():
            try:
                if path.read_bytes() == data:
                    path.unlink()
            except OSError:
                pass


class Saver:
    def __init__(self, cfg):
        self.cfg = cfg

    def save(self, segments, name, source=None):
        """Returns the paths of the saved files. If the file's folder is not writable (read-only disk,
        USB stick removed), they go to transcriptions so that the text is not lost."""
        folder = self._beside(source)
        if folder:
            try:
                return self._write(folder, segments, name)
            except OSError:
                pass
        return self._write(paths.TRANSCRIPTS, segments, name)

    def save_partial(self, segments, name, source=None):
        """Unfinished text. Returns an empty list if it could not be saved."""
        try:
            return self.save(list(segments), f"{name} (incomplete)", source) if segments else []
        except OSError:
            return []

    def told(self, files, source=None):
        """Where it was saved, in words for the user."""
        names = ", ".join(f.name for f in files)
        if files[0].parent != paths.TRANSCRIPTS:
            return f"{names} next to the file"
        if self._beside(source):
            return f"{names} in the transcriptions folder, could not write next to the file"
        return names

    def _beside(self, source):
        """The source file's folder, if the text should go next to it. Does not apply to recordings."""
        folder = Path(source).parent if source and self.cfg["beside"] else paths.RECORDINGS
        return None if folder == paths.RECORDINGS else folder

    def _write(self, folder, segments, name):
        base = paths.unique(folder / f"{name}.txt", ["." + f for f in export.FORMATS])
        saved = []
        try:
            for fmt in self.cfg["formats"] or ["txt"]:
                path = base.with_name(f"{base.stem}.{fmt}")
                # The old Notepad needs the UTF-8 mark, players stumble over it
                encoding = "utf-8-sig" if fmt == "txt" and paths.WINDOWS else "utf-8"
                # "x": only a new file, nothing is overwritten even if it appeared a second ago
                with open(path, "x", encoding=encoding) as f:
                    saved.append(path)
                    f.write(export.FORMATS[fmt](segments))
        except Exception:
            for path in saved:  # do not leave half of the files
                path.unlink(missing_ok=True)
            raise
        return saved
