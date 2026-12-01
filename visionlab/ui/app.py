"""Application entry point for the desktop UI."""
from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path

log = logging.getLogger("visionlab")


def main() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from visionlab.core.logging_setup import configure_logging
    from visionlab.core.settings import get_settings

    settings = get_settings()
    configure_logging(settings.log_level)
    log.info("Starting VisionLab (python %s)", sys.version.split()[0])
    if settings.hf_cache_dir:
        os.environ.setdefault("HF_HOME", settings.hf_cache_dir)

    if sys.platform == "win32":  # own taskbar identity/icon instead of the generic pythonw one
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionLab.App")
        except Exception:
            log.debug("Could not set AppUserModelID", exc_info=True)

    app = QApplication(sys.argv)
    app.setApplicationName("VisionLab")
    app.setOrganizationName("VisionLab")
    from PySide6.QtGui import QIcon

    icon_path = Path(__file__).with_name("assets") / "visionlab.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    from visionlab.ui.theme import apply_theme

    apply_theme(app)

    def excepthook(exc_type, exc, tb):  # keep the app alive on unexpected UI errors
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("Unhandled exception:\n%s", text)
        try:
            box = QMessageBox()
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("VisionLab - unexpected error")
            box.setText(f"{exc_type.__name__}: {exc}")
            box.setInformativeText("The error was logged. You can continue working.")
            box.setDetailedText(text)
            box.exec()
        except Exception:
            pass

    sys.excepthook = excepthook

    from visionlab.ui.main_window import MainWindow
    from visionlab.ui.state import app_state

    win = MainWindow()
    win.show()
    last = settings.last_project
    if last and Path(last, "project.sqlite").exists():
        try:
            app_state().open_project(last)
        except Exception:
            log.exception("Could not reopen last project %s", last)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
