"""Мелочи для окон."""
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QComboBox, QLabel, QSizePolicy

import paths


def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def show_in_folder(path):
    """Открывает папку и выделяет в ней файл."""
    if paths.WINDOWS:
        subprocess.Popen(f'explorer.exe /select,"{Path(path)}"')
    else:
        open_path(Path(path).parent)


def keep_awake(on):
    """Не даём Windows уснуть посреди лекции."""
    if paths.WINDOWS:
        import ctypes
        continuous, system_required = 0x80000000, 0x1
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system_required if on else 0))


class Choice(QComboBox):
    """Выпадающий список, который не растягивает окно длинными названиями."""

    def __init__(self):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def fill(self, rows, current):
        """rows = [(название, значение)]. Замена списка не считается выбором пользователя."""
        self.blockSignals(True)
        self.clear()
        for title, value in rows:
            self.addItem(title, value)
        self.setCurrentIndex(max(0, self.findData(current)))
        self.blockSignals(False)


class Note(QLabel):
    """Подпись, которая не занимает места, пока пуста."""

    def __init__(self, name=""):
        super().__init__()
        self.setObjectName(name)
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


def set_danger(button, on):
    """Красная кнопка: нажатие что-то остановит."""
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
