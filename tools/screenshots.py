"""Снимает окно программы для README. Нужен Windows и собранная программа:
    ..\\Speechbrew\\runtime\\python\\python.exe -X utf8 -B -s tools\\screenshots.py <куда положить>"""
import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "windows"
SOURCE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SOURCE / "tests"))
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

from common import HOME, paths, spin, until
from PySide6.QtCore import Qt

import audio
import devices
import engine
import test_app
import ui

TEXT = ("Вехи. Сборник статей о русской интеллигенции.", "Эта запись сделана для проекта LibriVox.",
        "Революция 1905–1906 годов и последовавшие за нею события явились как бы всенародным испытанием "
        "тех ценностей, которые более полувека, как высшую святыню, блюла наша общественная мысль.",
        "Отдельные умы уже задолго до революции ясно видели ошибочность этих духовных начал.")
SEGMENTS = [(i * 6.0, i * 6.0 + 6, t) for i, t in enumerate(TEXT)]

devices.find_gpus = lambda: [{"index": 0, "name": "Intel(R) Iris(R) Xe Graphics", "discrete": False}]
audio.list_devices = lambda: ([("mic", "Microphone Array")], [("speaker", "Speakers")])
audio.Recorder, engine.FileJob, engine.LiveJob = test_app.FakeRecorder, test_app.FakeJob, test_app.FakeJob
for m in ("ggml-small-q5_1.bin", "ggml-large-v3-turbo-q5_0.bin"):
    (paths.MODELS / m).write_bytes(b"x")

w = ui.Window()
w.show()
until(lambda: not w.probing, 5)
spin(500)


def shot(name, window=w):
    spin(400)
    window.grab().save(str(OUT / f"{name}.png"))


def row(name, status, state):
    item = w.add_files([HOME / name])
    item.setText(1, status)
    item.setData(1, Qt.UserRole, state)
    return item


shot("en1_start")
w.show_models()
shot("en2_models", w.models_dialog)
w.models_dialog.close()

done = row("Лекция 1.mp4", "Done", "done")
w.results[id(done)] = list(SEGMENTS)
row("Recording 2026-12-24 14-05.wav", "40%", "run")
row("Семинар.mp3", "Waiting", "wait")
w.queue.setCurrentItem(done)
w.go.setText("Stop")
w._danger(w.go, True)
w.bar.setValue(400)
w.file_status.setText("Transcribing, about 0:00:12 left")
shot("en3_file")

w.queue.clear()
w._danger(w.go, False)
w.bar.setValue(0)
w.file_status.setText("")
w.start_record()
until(lambda: w.live, 5)
spin(300)
w.show_segments(list(SEGMENTS), w.record_path.stem)
w.clock.setText("0:12:34")
w.meter.setValue(60)
w.record_status.setText("Listening")
shot("en4_record")
w.recorder.stop()
until(lambda: w.job, 5)
w.job.cancel()
until(lambda: not w.busy(), 5)

w.shown = None
w.show_segments([], "Transcript")
w.tabs.setCurrentIndex(1)
shot("en5_settings")
w.close()
