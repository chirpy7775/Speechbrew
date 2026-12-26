"""Small things for windows."""
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QComboBox, QLabel, QProgressBar, QSizePolicy

import paths


def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def show_in_folder(path):
    """Opens the folder and selects the file in it."""
    if paths.WINDOWS:
        subprocess.Popen(f'explorer.exe /select,"{Path(path)}"')
    else:
        open_path(Path(path).parent)


def keep_awake(on):
    """Keeps Windows from going to sleep in the middle of a lecture."""
    if paths.WINDOWS:
        import ctypes
        continuous, system_required = 0x80000000, 0x1
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system_required if on else 0))


class Choice(QComboBox):
    """A drop-down list that does not stretch the window with long names."""

    def __init__(self):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def fill(self, rows, current):
        """rows = [(name, value)]. Replacing the list does not count as the user's choice."""
        self.blockSignals(True)
        self.clear()
        for title, value in rows:
            self.addItem(title, value)
        self.setCurrentIndex(max(0, self.findData(current)))
        self.blockSignals(False)


class Bar(QProgressBar):
    """A thin line without text."""

    def __init__(self, maximum):
        super().__init__()
        self.setRange(0, maximum)
        self.setTextVisible(False)
        self.setMaximumHeight(8)


class Note(QLabel):
    """A label that takes no space while it is empty."""

    def __init__(self, name=""):
        super().__init__()
        self.setObjectName(name)
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


def set_danger(button, on):
    """A red button: pressing it will stop something."""
    if bool(button.property("danger")) != on:
        button.setProperty("danger", on)
        button.style().unpolish(button)
        button.style().polish(button)


def red_dot():
    image = QPixmap(24, 24)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#cf3b3b"))
    painter.drawEllipse(3, 3, 18, 18)
    painter.end()
    return QIcon(image)
