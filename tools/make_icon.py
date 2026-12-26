"""Draws the program's icon: app/icon.png and tools/icon.ico."""
import os
import struct
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QBuffer, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter

app = QGuiApplication([])
root = Path(__file__).resolve().parent.parent


def draw(size):
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.scale(size / 64, size / 64)
    p.setBrush(QColor("#2f6fde"))
    p.drawRoundedRect(QRectF(2, 2, 60, 60), 14, 14)
    p.setBrush(QColor("white"))
    for i, h in enumerate((14, 30, 42, 24, 10)):
        p.drawRoundedRect(QRectF(11 + i * 9, 32 - h / 2, 6, h), 3, 3)
    p.end()
    return img


def png(img):
    buf = QBuffer()
    buf.open(QBuffer.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


(root / "app" / "icon.png").write_bytes(png(draw(256)))
images = [(s, png(draw(s))) for s in (16, 24, 32, 48, 256)]
head, body, offset = struct.pack("<HHH", 0, 1, len(images)), b"", 6 + 16 * len(images)
for s, data in images:
    head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset + len(body))
    body += data
(root / "tools" / "icon.ico").write_bytes(head + body)
