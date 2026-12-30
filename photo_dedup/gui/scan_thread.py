"""在背景執行掃描，讓視窗保持可操作。"""

import gc
from collections.abc import Sequence
from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Signal

from ..core import ScanResult, ScanStopped, Similarity, scan


class ScanThread(QThread):
    progressed = Signal(object)
    """參數為 ScanProgress。"""

    def __init__(
        self,
        sources: Sequence[Path],
        cache_path: Path,
        decisions_path: Path,
        similarity: Similarity,
        parent=None,
    ):
        super().__init__(parent)
        self._sources = sources
        self._cache_path = cache_path
        self._decisions_path = decisions_path
        self._similarity = similarity
        self._stop = Event()
        self.result: ScanResult | None = None
        """掃描完成後的結果；停止或發生錯誤時為 None。"""
        self.stopped = False

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        # 照片很多時，一次自動垃圾回收會讓整個程式停頓約一秒，因此掃描期間暫停。
        gc.disable()
        try:
            self.result = scan(
                self._sources,
                cache_path=self._cache_path,
                decisions_path=self._decisions_path,
                similarity=self._similarity,
                on_progress=self.progressed.emit,
                stop=self._stop,
            )
        except ScanStopped:
            self.stopped = True
        finally:
            gc.enable()
