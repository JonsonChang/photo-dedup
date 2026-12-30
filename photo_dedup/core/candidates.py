"""第一階段：從輪廓與拍攝時間找出可能相似的照片。"""

from collections.abc import Callable, Sequence
from datetime import datetime

import numpy as np

from .progress import ProgressReporter, Stage
from .reading import PhotoInfo
from .similarity import MAX_ASPECT_DIFFERENCE, MIN_OUTLINE_MATCH, load_outline

_MAX_SECONDS_APART = 3600
_ROWS_AT_ONCE = 1024


def find_candidates(
    infos: Sequence[PhotoInfo], start_stage: Callable[..., ProgressReporter]
) -> np.ndarray:
    """傳回可能相似的照片，每列是兩張照片在 infos 中的位置。

    兩張都有拍攝時間時，相差超過 1 小時就不可能相似。
    """
    count = len(infos)
    progress = start_stage(Stage.MATCHING, total=count, total_work=count)
    if not count:
        return np.empty((0, 2), int)
    # 有拍攝時間的依時間排在前面，沒有的排在後面。
    times = np.array(
        [(i.taken_at - datetime.min).total_seconds() if i.taken_at else np.inf for i in infos]
    )
    order = np.argsort(times, kind="stable")
    times = times[order]
    timed = int(np.searchsorted(times, np.inf))
    aspects = np.array([infos[i].width / infos[i].height for i in order])
    outlines = np.stack([load_outline(infos[i].outline) for i in order])

    found = []
    for start, end in _chunks(0, timed) + _chunks(timed, count):
        # 只和排在後面的比對，每兩張照片才只會比對一次。
        columns = np.arange(start, count)
        if end <= timed:
            in_time = int(np.searchsorted(times, times[end - 1] + _MAX_SECONDS_APART, "right"))
            columns = np.concatenate([np.arange(start, in_time), np.arange(timed, count)])
        matched = outlines[start:end] @ outlines[columns].T >= MIN_OUTLINE_MATCH
        rows, matched_columns = np.nonzero(matched)
        first, second = rows + start, columns[matched_columns]
        possible = first < second
        possible &= np.abs(aspects[first] / aspects[second] - 1) <= MAX_ASPECT_DIFFERENCE
        both_timed = second < timed
        possible[both_timed] &= (
            times[second[both_timed]] - times[first[both_timed]] <= _MAX_SECONDS_APART
        )
        found.append(np.stack([first[possible], second[possible]], axis=1))
        progress.advance(end - start, work=end - start)
    progress.finish()
    return order[np.concatenate(found)]


def _chunks(start: int, end: int) -> list[tuple[int, int]]:
    return [(i, min(i + _ROWS_AT_ONCE, end)) for i in range(start, end, _ROWS_AT_ONCE)]
