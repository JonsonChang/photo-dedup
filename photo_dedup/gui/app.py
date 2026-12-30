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
    # 確認紀錄和設定放在一起而不是和快取放在一起，刪除快取時才不會遺失。
    decisions_path = Path(settings.fileName()).with_name("decisions.sqlite")
    window = MainWindow(settings, cache_path, decisions_path)
    window.show()
    sys.exit(app.exec())
