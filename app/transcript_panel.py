"""Правая половина окна: текст выбранной строки."""
from PySide6.QtCore import Signal
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

import export


class TranscriptPanel(QWidget):
    folder_asked = Signal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.segments = []   # то, что показано
        self.paragraph = 0   # знаков в последнем абзаце
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 0, 0, 0)
        top = QHBoxLayout()
        self.title = QLabel("Transcript")
        top.addWidget(self.title, 1)
        self.timecodes = QCheckBox("Timestamps")
        self.timecodes.setChecked(cfg["timecodes"])
        self.timecodes.toggled.connect(self._timecodes_changed)
        top.addWidget(self.timecodes)
        box.addLayout(top)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText("The transcript will appear here")
        box.addWidget(self.text, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Save as:"))
        for f in export.FORMATS:
            check = QCheckBox(f.upper())
            check.setChecked(f in cfg["formats"])
            check.toggled.connect(lambda on, f=f: self._format_changed(f, on))
            row.addWidget(check)
        row.addStretch()
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        folder = QPushButton("Open transcripts")
        folder.clicked.connect(self.folder_asked)
        row.addWidget(copy)
        row.addWidget(folder)
        box.addLayout(row)

    def show_segments(self, segments, title):
        """Список не копируется: append дописывает в него же. Уже показанное заново не рисуется."""
        if self.segments is not segments or self.title.text() != title:
            self.segments = segments
            self.title.setText(title)
            self._render()

    def clear(self):
        self.show_segments([], "Transcript")

    def append(self, seg):
        """Дописывает в конец, не сбивая выделение и прокрутку."""
        prev = self.segments[-1] if self.segments else None
        self.segments.append(seg)
        if self.cfg["timecodes"]:
            piece = export.timed([seg])
        else:
            new = bool(prev) and export.paragraph_break(prev, seg, self.paragraph)
            piece = ("\n\n" if new else " " if prev else "") + seg[2]
            self.paragraph = len(seg[2]) + (0 if new else self.paragraph)
        bar = self.text.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        cursor = QTextCursor(self.text.document())
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(piece)
        if follow:
            bar.setValue(bar.maximum())

    def tidy(self):
        """По ходу дела фразы с временем идут обрывками, в конце показываем их ровно."""
        if self.cfg["timecodes"]:
            bar = self.text.verticalScrollBar()
            at_end, place = bar.value() >= bar.maximum() - 4, bar.value()
            self._render()
            bar.setValue(bar.maximum() if at_end else place)

    def _render(self):
        timed = self.cfg["timecodes"]
        text = export.timed(self.segments) if timed else export.plain(self.segments).rstrip("\n")
        self.text.setPlainText(text)
        self.paragraph = len(text) - text.rfind("\n") - 1

    def _timecodes_changed(self, on):
        self.cfg.put("timecodes", on)
        self._render()

    def _format_changed(self, fmt, on):
        self.cfg.put("formats", [f for f in export.FORMATS if (on if f == fmt else f in self.cfg["formats"])])
