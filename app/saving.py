"""Куда и под каким именем ложатся тексты. Чужие и старые файлы не затираются никогда."""
from dataclasses import dataclass, field
from pathlib import Path

import export
import paths


@dataclass
class Draft:
    """Живой текст записи, пока не готов чистовой."""
    segments: list
    files: dict = field(default_factory=dict)  # файл черновика -> содержимое, чтобы заметить правки пользователя

    def much_longer_than(self, segments):
        """Чистовой прогон потерял больше половины текста: такой черновик выбрасывать нельзя."""
        draft, clean = (sum(len(text) for _, _, text in s) for s in (self.segments, segments))
        return draft > clean * 2

    def discard(self):
        """Чистовой текст сохранён, черновик больше не нужен. Если его успели поправить руками, не трогаем."""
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
        """Возвращает пути сохранённых файлов. Рядом с файлом писать нельзя (диск только для чтения,
        флешку вынули) - кладём в transcriptions, чтобы текст не пропал."""
        folder = self._beside(source)
        if folder:
            try:
                return self._write(folder, segments, name)
            except OSError:
                pass
        return self._write(paths.TRANSCRIPTS, segments, name)

    def save_partial(self, segments, name, source=None):
        """Недоделанный текст. Не вышло сохранить - вернёт пустой список."""
        try:
            return self.save(list(segments), f"{name} (incomplete)", source) if segments else []
        except OSError:
            return []

    def told(self, files, source=None):
        """Куда сохранили, словами для пользователя."""
        names = ", ".join(f.name for f in files)
        if files[0].parent != paths.TRANSCRIPTS:
            return f"{names} next to the file"
        if self._beside(source):
            return f"{names} in the transcriptions folder, could not write next to the file"
        return names

    def _beside(self, source):
        """Папка исходного файла, если текст надо класть рядом с ним. Записей с микрофона это не касается."""
        folder = Path(source).parent if source and self.cfg["beside"] else paths.RECORDINGS
        return None if folder == paths.RECORDINGS else folder

    def _write(self, folder, segments, name):
        base = paths.unique(folder / f"{name}.txt", ["." + f for f in export.FORMATS])
        saved = []
        try:
            for fmt in self.cfg["formats"] or ["txt"]:
                path = base.with_name(f"{base.stem}.{fmt}")
                # Старому Блокноту нужна метка UTF-8, плееры на ней спотыкаются
                encoding = "utf-8-sig" if fmt == "txt" and paths.WINDOWS else "utf-8"
                # "x": только новый файл, чужой не затрётся, даже если появился секунду назад
                with open(path, "x", encoding=encoding) as f:
                    saved.append(path)
                    f.write(export.FORMATS[fmt](segments))
        except Exception:
            for path in saved:  # не оставляем половину
                path.unlink(missing_ok=True)
            raise
        return saved
