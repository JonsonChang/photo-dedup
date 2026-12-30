"""啟動 GUI。"""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QSettings, QTranslator
from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    # 讓對話框的內建按鈕也顯示繁體中文。
    translator = QTranslator(app)
    translator.load(
        "qtbase_zh_TW", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    )
    app.installTranslator(translator)
    settings = QSettings(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, "photo-dedup", "photo-dedup"
    )
    cache_path = Path(os.environ["LOCALAPPDATA"]) / "photo-dedup" / "cache.sqlite"
    window = MainWindow(settings, cache_path)
    window.show()
    sys.exit(app.exec())
