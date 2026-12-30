"""啟動 GUI。"""

import sys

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
    window = MainWindow(settings)
    window.show()
    sys.exit(app.exec())
