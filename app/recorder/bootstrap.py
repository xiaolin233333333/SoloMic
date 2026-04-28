from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.recorder.ui.main_window import RawRecorderWindow
from app.utils.logger import configure_logging


def run() -> int:
    root_dir = Path(__file__).resolve().parent.parent.parent
    configure_logging(root_dir / "logs")

    app = QApplication(sys.argv)
    app.setApplicationName("SoloMic Raw Recorder")
    app.setOrganizationName("SoloMic")

    window = RawRecorderWindow(project_root=root_dir)
    window.show()

    return app.exec()
