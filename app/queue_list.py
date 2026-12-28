"""The queue list: files and recordings, their state and menu."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QMenu, QTreeWidget, QTreeWidgetItem

from widgets import open_path, show_in_folder


class Row(QTreeWidgetItem):
    """A queue row. States:
    new - added and waiting for Start; wait - will start by itself as soon as the engine is free;
    record - still being recorded; run - being transcribed; paused - will go on after something more important;
    stopped, done, error - finished."""

    __eq__, __hash__ = object.__eq__, object.__hash__  # Qt only defines "less than", for sorting

    def __init__(self, path, state, text="Waiting"):
        path = Path(path)
        super().__init__([path.name])
        self.setToolTip(0, str(path))
        self.path = path
        self.segments = []
        self.draft = None   # saving.Draft
        self.saved = None   # the file with the finished text
        self.job = self.progress = None  # file_job.FileJob while it is running or paused
        self.mark(state, text)

    def mark(self, state, text, hint=""):
        self.state = state
        self.setText(1, text)
        self.setToolTip(1, hint)

    def transcript(self):
        """The text file: the finished one or, while the final pass is running, the draft."""
        files = ([self.saved] if self.saved else []) + list(self.draft.files if self.draft else [])
        return next((f for f in files if f.is_file()), None)


class QueueList(QTreeWidget):
    row_chosen = Signal(object)  # None - nothing is selected
    transcribe_asked = Signal(list)

    def __init__(self):
        super().__init__()
        self.chosen = None
        self.setHeaderLabels(["Name", "Status"])
        self.setRootIsDecorated(False)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.currentItemChanged.connect(lambda *_: self._choose())
        self.itemSelectionChanged.connect(self._choose)
        self.itemDoubleClicked.connect(lambda row, _: self.show_file(row))
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu)

    def _choose(self):
        """Out of several selected rows takes the current one. Qt keeps a row current even after it is deselected."""
        rows, row = self.selectedItems(), self.currentItem()
        row = row if row in rows else rows[0] if rows else None
        if row is not self.chosen:
            self.chosen = row
            self.row_chosen.emit(row)

    def rows(self, *states):
        """Rows in these states, or all of them."""
        every = (self.topLevelItem(i) for i in range(self.topLevelItemCount()))
        return [row for row in every if row.state in states or not states]

    def put_before(self, states, row):
        """Puts the row before the first row in one of these states, or at the end if there are none."""
        later = self.rows(*states)
        self.insertTopLevelItem(self.indexOfTopLevelItem(later[0]) if later else self.topLevelItemCount(), row)

    def drop(self, row):
        self.takeTopLevelItem(self.indexOfTopLevelItem(row))

    def show_file(self, row):
        if path := row.transcript() or (row.path if row.path.is_file() else None):
            show_in_folder(path)

    def menu(self, row):
        menu = QMenu(self)
        chosen = [r for r in {row, *self.selectedItems()} if r.state in ("new", "stopped", "done", "error")]
        again = row.state in ("done", "error")
        menu.addAction("Transcribe again" if again else "Transcribe",
                       lambda: self.transcribe_asked.emit(chosen)).setEnabled(row in chosen)

        def add(title, path, act):
            menu.addAction(title, lambda: act(path)).setEnabled(bool(path) and path.is_file())
        menu.addSeparator()
        add("Open transcript", row.transcript(), open_path)
        add("Open file", row.path, open_path)
        menu.addSeparator()
        add("Show transcript in folder", row.transcript(), show_in_folder)
        add("Show file in folder", row.path, show_in_folder)
        return menu

    def _open_menu(self, point):
        if row := self.itemAt(point):
            menu = self.menu(row)
            menu.exec(self.viewport().mapToGlobal(point))
            menu.deleteLater()
