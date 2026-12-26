"""The Models window: download or delete a model."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

import models
import paths
from widgets import Bar, open_path


class ModelsDialog(QDialog):
    changed = Signal()
    moved = Signal(str, float)  # the download: what to show and how much is done, from 0 to 1. Less than 0 - it failed

    def __init__(self, parent, busy):
        """busy() - whether work is in progress: models cannot be deleted meanwhile."""
        super().__init__(parent)
        self.busy = busy
        self.setWindowTitle("Models")
        self.resize(820, 400)
        self.download = None
        box = QVBoxLayout(self)
        info = QLabel("Models are stored in the models folder next to the program and move with it. "
                      "You only need the internet to download them. You can also add your own "
                      "whisper.cpp model in .bin format.")
        info.setWordWrap(True)
        box.addWidget(info)
        self.table = QTreeWidget()
        self.table.setHeaderLabels(["Model", "Size", "Best for", "Status"])
        self.table.setRootIsDecorated(False)
        self.table.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.header().setStretchLastSection(False)
        self.table.itemSelectionChanged.connect(self.refresh_buttons)
        box.addWidget(self.table)
        self.bar = Bar(1000)
        self.bar.hide()
        box.addWidget(self.bar)
        self.message = QLabel()
        self.message.setWordWrap(True)
        box.addWidget(self.message)
        row = QHBoxLayout()
        self.get = QPushButton("Download")
        self.get.clicked.connect(self.toggle_download)
        self.remove = QPushButton("Delete")
        self.remove.clicked.connect(self.delete)
        folder = QPushButton("Open folder")
        folder.clicked.connect(lambda: open_path(paths.MODELS))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (self.get, self.remove, folder):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(close)
        box.addLayout(row)
        self.reload()

    def reload(self):
        selected = self.current()
        self.table.clear()
        have = dict(models.installed())
        for m in models.CATALOG + [models.FAST] * paths.NEMO.exists():
            status = "Installed" if (paths.MODELS / m.file).exists() else ""
            item = QTreeWidgetItem([m.title, models.human(m.size), m.note, status])
            item.setData(0, Qt.UserRole, m.file)
            self.table.addTopLevelItem(item)
        for name in have:
            if name not in models.BY_FILE:
                size = (paths.MODELS / name).stat().st_size
                item = QTreeWidgetItem([name, models.human(size), "Added manually", "Installed"])
                item.setData(0, Qt.UserRole, name)
                self.table.addTopLevelItem(item)
        self.select(selected)
        self.refresh_buttons()

    def suggest(self):
        """There are no models yet: suggest what to download."""
        if not self.download and not self.current():
            self.select(models.PREFERRED)
            self.message.setText("There are no models yet. Download one to start. Large v3 Turbo is the best choice, "
                                 "Small is faster on a computer without a good GPU.")

    def current(self):
        items = self.table.selectedItems()
        return items[0].data(0, Qt.UserRole) if items else None

    def refresh_buttons(self):
        name = self.current()
        exists = bool(name) and (paths.MODELS / name).exists()
        self.get.setText("Stop" if self.download else "Download")
        self.get.setEnabled(bool(self.download) or (name in models.BY_FILE and not exists))
        self.remove.setEnabled(exists and not self.download and not self.busy())

    def select(self, file):
        for i in range(self.table.topLevelItemCount()):
            if self.table.topLevelItem(i).data(0, Qt.UserRole) == file:
                self.table.setCurrentItem(self.table.topLevelItem(i))

    def toggle_download(self):
        if self.download:
            self.get.setEnabled(False)
            return self.download.cancel()
        model = models.BY_FILE[self.current()]
        self.download = models.Download(model, self)
        self.download.progress.connect(self.show_progress)
        self.download.done.connect(self.downloaded)
        self.show_progress(f"Downloading {model.title}", 0)
        self.download.start()
        self.refresh_buttons()

    def show_progress(self, text, fraction):
        self.message.setText(text)
        self.bar.setValue(int(fraction * 1000))
        self.bar.setVisible(bool(self.download))
        self.moved.emit(text, fraction)

    def downloaded(self, error):
        title = self.download.model.title
        self.download.wait()
        self.download = None
        self.show_progress(error or f"{title} downloaded", -1 if error else 1)
        self.reload()
        self.changed.emit()

    def delete(self):
        name = self.current()
        if QMessageBox.question(self, "Delete model", f"Delete {name}?") == QMessageBox.Yes:
            try:
                (paths.MODELS / name).unlink()
            except OSError as e:
                self.message.setText(f"Could not delete: {e}")
            self.reload()
            self.changed.emit()

    def stop(self):
        if self.download:
            self.download.cancel()
            self.download.wait(12000)
