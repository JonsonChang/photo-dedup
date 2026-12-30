"""把重複與相似的照片整理成照片組，並挑出保留照片。"""

import heapq
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .decisions import KeptTogether
from .models import GroupMember, Photo, PhotoGroup, Similarity
from .progress import Stage, StartStage
from .quality import Sharpness, is_blurred, round_sharpness
from .reading import FileId
from .similarity import (
    Picture,
    StoredPicture,
    are_similar,
    are_similar_allowing_movement,
    are_similar_after_regrading,
    is_regraded,
    load_picture,
    may_show_document,
)

_THREADS = 8
_PICTURES_IN_MEMORY = 500
# 拍攝時間相差在這個秒數以內，才可能是同一次連拍。
_MAX_BURST_SECONDS = 10


@dataclass(frozen=True)
class Analyzed:
    """已完整讀取的照片。"""

    digest: bytes
    file_id: FileId
    sharpness: Sharpness
    closed_eyes: int
    """主要人物閉眼的人數。"""
    maybe_closed_eyes: int
    """主要人物可能閉眼但無法確定的人數。"""
    too_small: int
    """主要人物中臉太小而無法判斷是否閉眼的人數。"""


class _Comparison(NamedTuple):
    """兩張照片比對的結果。"""

    is_similar: bool
    is_regraded: bool
    may_be_document: bool
    """允許微動後才相似，而且可能是內容不同的文件。"""


def _keeper_priority(photo: Photo, content: Analyzed, sources: Sequence[Path]) -> tuple:
    """挑選保留照片的依據，最小的優先保留。需要和同組照片相比的條件由 group_cluster 先行排除。

    重複照片的內容必然相同，因此由來源資料夾順序與修改時間決定。
    """
    return (
        content.closed_eyes,
        -_count_pixels(photo),
        -round_sharpness(content.sharpness.whole),
        -photo.size,
        sources.index(photo.source),
        photo.mtime_ns,
        photo.path,
    )


def _count_pixels(photo: Photo) -> int:
    return photo.width * photo.height


def group_photos(
    photos: Sequence[Photo],
    analyzed: Mapping[int, Analyzed],
    pairs: np.ndarray,
    *,
    read_picture: Callable[[int], StoredPicture],
    similarity: Similarity,
    kept_together: KeptTogether,
    sources: Sequence[Path],
    start_stage: StartStage,
) -> list[PhotoGroup]:
    """analyzed 與 pairs 都以照片在 photos 中的位置表示，pairs 是可能相似但還沒確認的照片。"""
    sharpness = {i: photo.sharpness for i, photo in analyzed.items()}
    ranked = sorted(analyzed, key=lambda i: _keeper_priority(photos[i], analyzed[i], sources))
    rank = {i: position for position, i in enumerate(ranked)}
    # 重複照片只需要比對一次，以其中最優先保留的那張代表。
    copies = _collect_copies(ranked, photos, analyzed)
    representative = {i: first for first, same in copies.items() for i in same}
    neighbors: dict[int, set[int]] = {i: set() for i in copies}
    for a, b in pairs.tolist():
        first, second = representative.get(a), representative.get(b)
        if first is not None and second is not None and first != second:
            neighbors[first].add(second)
            neighbors[second].add(first)

    def hides_closed_eyes(i: int, other: int) -> bool:
        """閉眼人數比解析度較高的 other 少，但有臉太小而無法判斷的人，加上他們就不一定比較少。"""
        fewer = analyzed[other].closed_eyes - analyzed[i].closed_eyes
        higher_resolution = _count_pixels(photos[other]) > _count_pixels(photos[i])
        return higher_resolution and 0 < fewer <= analyzed[i].too_small

    def count_maybe_closed(i: int) -> int:
        return analyzed[i].closed_eyes + analyzed[i].maybe_closed_eyes

    progress = start_stage(Stage.GROUPING, total=len(copies), total_work=len(copies))

    def group_cluster(cluster: set[int]) -> list[PhotoGroup]:
        """從最優先保留的照片開始，納入直接與它相似的照片，再對剩下的照片重複。

        還有清楚得多的相似照片時，明顯失焦的照片不能成為保留照片，要等那張照片歸入其他組後才再考慮。
        閉眼人數較少只是因為臉太小而無法判斷時，也要等解析度較高的那張照片。
        有些照片比較臉部、有些比較整個畫面，偶爾會互相等待，此時直接採用最優先的那張。
        """

        @lru_cache(_PICTURES_IN_MEMORY)
        def picture(i: int) -> Picture:
            return load_picture(read_picture(i))

        @cache
        def compare(first: int, second: int) -> _Comparison:
            progress.check_stop()
            a, b = picture(first), picture(second)
            regraded = is_regraded(a, b)
            similar = are_similar(a, b, similarity) or (
                regraded and are_similar_after_regrading(a, b, similarity)
            )
            moved = (
                not similar
                and _taken_together(photos[first], photos[second])
                and are_similar_allowing_movement(a, b, similarity)
            )
            return _Comparison(similar or moved, regraded, moved and may_show_document(a, b))

        def compare_ranked(a: int, b: int) -> _Comparison:
            return compare(*sorted((a, b), key=rank.__getitem__))

        def is_worse(i: int, other: int) -> bool:
            if is_blurred(sharpness[i], sharpness[other]):
                return True
            return hides_closed_eyes(i, other) and not is_blurred(sharpness[other], sharpness[i])

        def find_better(worse: int) -> int | None:
            for i in neighbors[worse] & remaining:
                if is_worse(worse, i) and compare_ranked(worse, i).is_similar:
                    return i
            return None

        remaining = set(cluster)
        waiting: defaultdict[int, list[int]] = defaultdict(list)
        queue = sorted(rank[i] for i in cluster)
        groups = []
        while queue or waiting:
            is_deadlocked = not queue
            if is_deadlocked:
                queue = sorted(rank[i] for worse in waiting.values() for i in worse)
                waiting.clear()
            keeper = ranked[heapq.heappop(queue)]
            if keeper not in remaining:
                continue
            if not is_deadlocked and (better := find_better(keeper)) is not None:
                waiting[better].append(keeper)
                continue
            remaining.remove(keeper)
            compared = {i: compare_ranked(keeper, i) for i in neighbors[keeper] & remaining}
            similar = [i for i, comparison in compared.items() if comparison.is_similar]
            duplicate = _Comparison(is_similar=False, is_regraded=False, may_be_document=False)
            others = {i: duplicate for i in copies[keeper][1:]}
            others |= {i: compared[first] for first in similar for i in copies[first]}
            grouped = [photos[i] for i in (keeper, *others)]
            # 都已確認過時不列出，其中的照片仍可與其他照片成組，才不會漏掉只與它們相似的新照片。
            if others and not kept_together.all_confirmed(grouped):
                remaining.difference_update(similar)
                groups.append(
                    PhotoGroup(
                        (
                            GroupMember(
                                photos[keeper],
                                True,
                                preselected=False,
                                is_similar=False,
                                closed_eyes=analyzed[keeper].closed_eyes,
                                maybe_closed_eyes=analyzed[keeper].maybe_closed_eyes,
                            ),
                            *(
                                GroupMember(
                                    photos[i],
                                    False,
                                    # 使用者刻意留下過的照片，不因為有新照片加入就建議移走。
                                    # 調色版由使用者決定要留哪個版本。
                                    # 連續拍攝的文件看起來像連拍，內容可能不同。
                                    # 保留照片可能有較多人閉眼時，使用者可能寧可留下這張。
                                    preselected=not kept_together.includes(photos[i])
                                    and not others[i].is_regraded
                                    and not others[i].may_be_document
                                    and count_maybe_closed(keeper) <= count_maybe_closed(i),
                                    is_similar=others[i].is_similar,
                                    is_regraded=others[i].is_regraded,
                                    is_blurred=any(
                                        is_blurred(sharpness[i], sharpness[other])
                                        for other in (keeper, *similar)
                                    ),
                                    closed_eyes=analyzed[i].closed_eyes,
                                    maybe_closed_eyes=analyzed[i].maybe_closed_eyes,
                                )
                                for i in sorted(others, key=rank.__getitem__)
                            ),
                        )
                    )
                )
            for i in {keeper, *similar} - remaining:
                for worse in waiting.pop(i, ()):
                    heapq.heappush(queue, rank[worse])
        return groups

    groups = []
    executor = ThreadPoolExecutor(_THREADS)
    try:
        tasks = {
            executor.submit(group_cluster, cluster): len(cluster)
            for cluster in _split_clusters(neighbors)
        }
        for task in as_completed(tasks):
            groups += task.result()
            progress.advance(tasks[task], work=tasks[task])
    finally:
        executor.shutdown(cancel_futures=True)
    progress.finish()
    return groups


def _taken_together(a: Photo, b: Photo) -> bool:
    """是否可能是同一次連拍；不知道拍攝時間時無法確定，視為不是。"""
    if a.taken_at is None or b.taken_at is None:
        return False
    return abs((a.taken_at - b.taken_at).total_seconds()) <= _MAX_BURST_SECONDS


def _collect_copies(
    ranked: Sequence[int], photos: Sequence[Photo], analyzed: Mapping[int, Analyzed]
) -> dict[int, list[int]]:
    """把重複照片收在一起，以排在最前面的那張為鍵。"""
    first_with: dict[bytes, int] = {}
    copies: dict[int, list[int]] = {}
    seen: set[tuple] = set()
    for i in ranked:
        photo = analyzed[i]
        # 同一個檔案若有多個路徑，移走任何一個都會讓檔案消失，因此只留一個。
        ids: set[tuple] = set()
        if number := photo.file_id.number:
            # 經由 NAS 的不同共用路徑看到時 device 可能不同，因此內容與修改時間也相同就視為同一個檔案。
            # 認錯時只是少列一組重複照片。
            ids = {photo.file_id, (photo.digest, number, photos[i].mtime_ns)}
        if seen.isdisjoint(ids):
            copies.setdefault(first_with.setdefault(photo.digest, i), []).append(i)
        seen |= ids
    return copies


def _split_clusters(neighbors: Mapping[int, set[int]]) -> Iterator[set[int]]:
    """把彼此沒有關聯的照片分開，各自可以同時處理。"""
    unvisited = set(neighbors)
    while unvisited:
        cluster = set()
        pending = [unvisited.pop()]
        while pending:
            i = pending.pop()
            cluster.add(i)
            found = neighbors[i] & unvisited
            unvisited -= found
            pending += found
        yield cluster
