"""來源資料夾的加入、移除與排序。"""

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class SourcePanel(QWidget):
    changed = Signal()

    def __init__(self, sources: Sequence[Path]):
        super().__init__()
        self._list = QListWidget()
        self._list.addItems([str(source) for source in sources])
        self._list.currentRowChanged.connect(self._update_buttons)

        self._add_button = QPushButton("加入資料夾…")
        self._remove_button = QPushButton("移除")
        self._up_button = QPushButton("上移")
        self._down_button = QPushButton("下移")
        self._add_button.clicked.connect(self._choose_folder)
        self._remove_button.clicked.connect(self._remove)
        self._up_button.clicked.connect(lambda: self._move(-1))
        self._down_button.clicked.connect(lambda: self._move(1))

        buttons = QVBoxLayout()
        for button in (self._add_button, self._remove_button, self._up_button, self._down_button):
            buttons.addWidget(button)
        buttons.addStretch()
        content = QHBoxLayout()
        content.addWidget(self._list)
        content.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("來源資料夾（重複照片優先保留排在前面的）"))
        layout.addLayout(content)
        self._update_buttons()

    def sources(self) -> list[Path]:
        return [Path(self._list.item(row).text()) for row in range(self._list.count())]

    def add(self, folder: Path) -> None:
        if folder not in self.sources():
            self._list.addItem(str(folder))
            self._list.setCurrentRow(self._list.count() - 1)
            self._notify()

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "選擇來源資料夾")
        if folder:
            self.add(Path(folder))

    def _remove(self) -> None:
        self._list.takeItem(self._list.currentRow())
        self._notify()

    def _move(self, offset: int) -> None:
        row = self._list.currentRow()
        self._list.insertItem(row + offset, self._list.takeItem(row))
        self._list.setCurrentRow(row + offset)
        self._notify()

    def _notify(self) -> None:
        self._update_buttons()
        self.changed.emit()

    def _update_buttons(self) -> None:
        row = self._list.currentRow()
        self._remove_button.setEnabled(row >= 0)
        self._up_button.setEnabled(row > 0)
        self._down_button.setEnabled(0 <= row < self._list.count() - 1)
