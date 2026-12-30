"""在背景移走照片，讓視窗保持可操作。"""

from collections.abc import Sequence
from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Signal

from ..core import GroupSelection, MoveResult, move


class MoveThread(QThread):
    progressed = Signal(int, int)
    """參數為已處理與全部的張數。"""

    def __init__(
        self,
        selections: Sequence[GroupSelection],
        decisions_path: Path,
        location: Path | None,
        parent=None,
    ):
        super().__init__(parent)
        self._selections = selections
        self._decisions_path = decisions_path
        self._location = location
        self._stop = Event()
        self.result: MoveResult | None = None
        """完成後的結果；發生未預期的錯誤時為 None。"""

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        self.result = move(
            self._selections,
            decisions_path=self._decisions_path,
            location=self._location,
            on_progress=self.progressed.emit,
            stop=self._stop,
        )
