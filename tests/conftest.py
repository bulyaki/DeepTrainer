"""Release the parent widgets before PySide tears down its C++ wrappers."""
import os
import sys
import tempfile
from pathlib import Path

# Optional checkpoints and generated reference results live outside the source tree.
os.environ.setdefault("DEEPTRAINER_BUILD_DIR", str(Path(tempfile.gettempdir()) / "deeptrainer-build"))
import pytest


@pytest.fixture(autouse=True)
def finish_widget_lifetimes():
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QDialog, QMainWindow
    app = QApplication.instance()
    if isinstance(app,QApplication):
        for window in app.topLevelWidgets():
            if isinstance(window,(QDialog,QMainWindow)) and window.parent() is None:
                if window.isVisible():
                    window.close()
                window.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
