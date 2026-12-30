"""掃描進度、預估剩餘時間與中途停止。"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Event

_REPORT_INTERVAL = 0.1


class Stage(StrEnum):
    LISTING = "尋找照片"
    READING_HEADERS = "讀取照片資訊"
    MATCHING = "尋找可能相似的照片"
    READING_PHOTOS = "完整讀取可能成組的照片"
    GROUPING = "整理照片組"


class ScanStopped(Exception):
    """使用者停止了掃描。"""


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

    每次回報進展時檢查使用者是否要停止，要停止時引發 ScanStopped。
    剩餘時間依工作量估計。讀檔的階段以位元組數為工作量，因為照片大小差異很大。
    """

    def __init__(
        self,
        stage: Stage,
        on_progress: Callable[[ScanProgress], None],
        stop: Event,
        total: int | None = None,
        total_work: int = 0,
    ):
        self._stage = stage
        self._on_progress = on_progress
        self._stop = stop
        self._total = total
        self._total_work = total_work
        self._done = 0
        self._done_work = 0
        self._started = time.monotonic()
        self._report()
        self.check_stop()

    def advance(self, count: int = 1, work: int = 0) -> None:
        self._done += count
        self._done_work += work
        if time.monotonic() - self._reported >= _REPORT_INTERVAL:
            self._report()
        self.check_stop()

    def check_stop(self) -> None:
        if self._stop.is_set():
            raise ScanStopped

    def finish(self) -> None:
        self._report()

    def _report(self) -> None:
        self._reported = time.monotonic()
        remaining = None
        if self._done_work:
            elapsed = self._reported - self._started
            remaining = elapsed / self._done_work * (self._total_work - self._done_work)
        self._on_progress(ScanProgress(self._stage, self._done, self._total, remaining))


type StartStage = Callable[..., ProgressReporter]
"""開始一個階段，參數為 Stage 與 ProgressReporter 的 total、total_work。"""
