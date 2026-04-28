from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.utils.logger import configure_logging


def run() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    configure_logging(root_dir / "logs")

    app = QApplication(sys.argv)
    app.setApplicationName("SoloMic")
    app.setOrganizationName("SoloMic")

    window = MainWindow(project_root=root_dir)
    window.show()

    return app.exec()
