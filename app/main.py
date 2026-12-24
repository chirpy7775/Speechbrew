import os
import sys

import paths


def main():
    try:
        paths.prepare()
        if sys.stderr is None:  # pythonw: консоли нет, пишем в файл
            sys.stdout = sys.stderr = open(paths.DATA / "log.txt", "w", encoding="utf-8", buffering=1)
        problem = ""
    except OSError as e:
        problem = f"Speechbrew cannot write to its own folder:\n{paths.ROOT}\n\n{e}\n\n" \
                  "Move it somewhere writable, such as the desktop or a USB drive."

    from PySide6.QtWidgets import QApplication, QMessageBox
    if paths.WINDOWS:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("speechbrew.portable")
    app = QApplication(sys.argv)
    app.setApplicationName("Speechbrew")
    if problem:
        QMessageBox.critical(None, "Speechbrew", problem)
        return 1

    import ui
    window = ui.Window()
    window.show()
    window.add_files([a for a in sys.argv[1:] if os.path.exists(a)], start=True)
    if not window.cfg["model"]:
        window.ask_model()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
