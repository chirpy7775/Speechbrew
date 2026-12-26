import logging
import os
import sys

import paths


def open_log():
    """The log is appended to, so that an error is not lost on the next launch."""
    path = paths.DATA / "log.txt"
    try:
        if path.stat().st_size > 1_000_000:
            path.replace(path.with_name("log.old.txt"))
    except OSError:
        pass  # there is no log yet, or a second window holds it
    return open(path, "a", encoding="utf-8", buffering=1)


def main():
    try:
        paths.prepare()
        if sys.stderr is None:  # pythonw: there is no console, write to a file
            sys.stdout = sys.stderr = open_log()
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        logging.info("Speechbrew %s started", paths.VERSION)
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

    from window import Window
    window = Window()
    window.show()
    window.add_files([a for a in sys.argv[1:] if os.path.exists(a)], start=True)
    if not window.cfg["model"]:
        window.ask_model()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
