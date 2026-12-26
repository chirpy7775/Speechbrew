"""The right half of the window: the text of the selected row."""
from PySide6.QtCore import Signal
from PySide6.QtGui import QGuiApplication, QPalette, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

import export


class TranscriptPanel(QWidget):
    folder_asked = Signal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.segments = []   # what is shown
        self.paragraph = 0   # characters in the last paragraph
        self.draft = None    # the grey tail: the phrase still being said
        self.shown_draft = 0  # how many characters it takes at the end of the text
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
        self.text.setUndoRedoEnabled(False)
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
        """The list is not copied: append adds to the same one. What is already shown is not redrawn."""
        if self.segments is not segments or self.title.text() != title:
            self.segments, self.draft = segments, None
            self.title.setText(title)
            self._render()

    def clear(self):
        self.show_segments([], "Transcript")

    def append(self, seg):
        """Adds to the end. The draft of this phrase is no longer needed."""
        prev = self.segments[-1] if self.segments else None
        self.segments.append(seg)
        if self.cfg["timecodes"]:
            piece = export.timed([seg])
        else:
            new = bool(prev) and export.paragraph_break(prev, seg, self.paragraph)
            piece = ("\n\n" if new else " " if prev else "") + seg[2]
            self.paragraph = len(seg[2]) + (0 if new else self.paragraph)
        self.draft = None
        self._write(piece)

    def show_draft(self, seg):
        if seg != self.draft:
            self.draft = seg
            self._write("")

    def _write(self, piece):
        """Changes only the end, keeping the selection and scroll position: final text, then the draft in grey."""
        bar = self.text.verticalScrollBar()
        follow, place = bar.value() >= bar.maximum() - 4, bar.value()
        cursor = QTextCursor(self.text.document())
        cursor.beginEditBlock()
        cursor.movePosition(QTextCursor.End)
        cursor.movePosition(QTextCursor.Left, QTextCursor.KeepAnchor, self.shown_draft)
        cursor.removeSelectedText()
        cursor.insertText(piece, QTextCharFormat())
        tail = (" " if self.segments and not self.cfg["timecodes"] else "") + self.draft[2] if self.draft else ""
        grey = QTextCharFormat()
        grey.setForeground(self.text.palette().brush(QPalette.PlaceholderText))
        ready = cursor.position()
        cursor.insertText(tail, grey)
        self.shown_draft = cursor.position() - ready
        cursor.endEditBlock()
        bar.setValue(bar.maximum() if follow else place)

    def tidy(self):
        """While in progress, phrases with times come in scraps, at the end they are shown evenly."""
        if self.cfg["timecodes"]:
            bar = self.text.verticalScrollBar()
            at_end, place = bar.value() >= bar.maximum() - 4, bar.value()
            self._render()
            bar.setValue(bar.maximum() if at_end else place)

    def _render(self):
        timed = self.cfg["timecodes"]
        text = export.timed(self.segments) if timed else export.plain(self.segments).rstrip("\n")
        self.text.setPlainText(text)
        cursor = QTextCursor(self.text.document())
        cursor.select(QTextCursor.Document)
        cursor.setCharFormat(QTextCharFormat())  # otherwise the whole text would take on the grey color of the tail
        self.paragraph = len(text) - text.rfind("\n") - 1
        self.shown_draft = 0
        self._write("")

    def _timecodes_changed(self, on):
        self.cfg.put("timecodes", on)
        self._render()

    def _format_changed(self, fmt, on):
        self.cfg.put("formats", [f for f in export.FORMATS if (on if f == fmt else f in self.cfg["formats"])])
