"""掃描進度與預估剩餘時間。"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

_REPORT_INTERVAL = 0.1


class Stage(StrEnum):
    LISTING = "尋找照片"
    CONFIRMING = "確認重複照片"


@dataclass(frozen=True)
class ScanProgress:
    stage: Stage
    done: int
    """已處理的張數。"""
    total: int | None
    """這個階段的總張數，尚未得知時為 None。"""
    remaining_seconds: float | None
    """預估剩餘時間，尚無法估計時為 None。"""


class ProgressReporter:
    """回報一個階段的進度，並限制回報頻率以免拖慢介面。

    剩餘時間依位元組數估計，因為讀檔才是瓶頸，而照片大小差異很大。
    """

    def __init__(
        self,
        stage: Stage,
        on_progress: Callable[[ScanProgress], None],
        total: int | None = None,
        total_bytes: int = 0,
    ):
        self._stage = stage
        self._on_progress = on_progress
        self._total = total
        self._total_bytes = total_bytes
        self._done = 0
        self._done_bytes = 0
        self._started = time.monotonic()
        self._report()

    def advance(self, count: int = 1, size: int = 0) -> None:
        self._done += count
        self._done_bytes += size
        if time.monotonic() - self._reported >= _REPORT_INTERVAL:
            self._report()

    def finish(self) -> None:
        self._report()

    def _report(self) -> None:
        self._reported = time.monotonic()
        remaining = None
        if self._done_bytes:
            elapsed = self._reported - self._started
            remaining = elapsed / self._done_bytes * (self._total_bytes - self._done_bytes)
        self._on_progress(ScanProgress(self._stage, self._done, self._total, remaining))
