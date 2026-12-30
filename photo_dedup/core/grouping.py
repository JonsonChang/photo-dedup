"""把重複與相似的照片整理成照片組，並挑出保留照片。"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .decisions import KeptTogether
from .models import GroupMember, Photo, PhotoGroup, Similarity
from .progress import ProgressReporter, Stage
from .reading import FileId
from .similarity import (
    Picture,
    StoredPicture,
    are_similar,
    are_similar_after_regrading,
    is_regraded,
    load_picture,
)

_THREADS = 8
_PICTURES_IN_MEMORY = 500


@dataclass(frozen=True)
class Confirmed:
    """已完整讀取的照片。"""

    digest: bytes
    file_id: FileId


def _keeper_priority(photo: Photo, sources: Sequence[Path]) -> tuple:
    """挑選保留照片的唯一依據，最小的優先保留。

    重複照片的解析度與大小必然相同，因此由來源資料夾順序與修改時間決定。
    """
    return (
        -photo.width * photo.height,
        -photo.size,
        sources.index(photo.source),
        photo.mtime_ns,
        photo.path,
    )


def group_photos(
    photos: Sequence[Photo],
    confirmed: Mapping[int, Confirmed],
    pairs: np.ndarray,
    *,
    read_picture: Callable[[int], StoredPicture],
    similarity: Similarity,
    kept_together: KeptTogether,
    sources: Sequence[Path],
    start_stage: Callable[..., ProgressReporter],
) -> list[PhotoGroup]:
    """confirmed 與 pairs 都以照片在 photos 中的位置表示，pairs 是可能相似但還沒確認的照片。"""
    ranked = sorted(confirmed, key=lambda i: _keeper_priority(photos[i], sources))
    rank = {i: position for position, i in enumerate(ranked)}
    # 重複照片只需要比對一次，以其中最優先保留的那張代表。
    copies = _collect_copies(ranked, confirmed)
    representative = {i: first for first, same in copies.items() for i in same}
    neighbors: dict[int, set[int]] = {i: set() for i in copies}
    for a, b in pairs.tolist():
        first, second = representative.get(a), representative.get(b)
        if first is not None and second is not None and first != second:
            neighbors[first].add(second)
            neighbors[second].add(first)

    progress = start_stage(Stage.GROUPING, total=len(copies), total_work=len(copies))

    def group_cluster(cluster: set[int]) -> list[PhotoGroup]:
        """從最優先保留的照片開始，納入直接與它相似的照片，再對剩下的照片重複。"""

        @lru_cache(_PICTURES_IN_MEMORY)
        def picture(i: int) -> Picture:
            return load_picture(read_picture(i))

        def compare(keeper: int, other: int) -> tuple[bool, bool]:
            """是否相似、是否為調色版。"""
            progress.check_stop()
            a, b = picture(keeper), picture(other)
            regraded = is_regraded(a, b)
            similar = are_similar(a, b, similarity) or (
                regraded and are_similar_after_regrading(a, b, similarity)
            )
            return similar, regraded

        remaining = set(cluster)
        groups = []
        for keeper in sorted(cluster, key=rank.__getitem__):
            if keeper not in remaining:
                continue
            remaining.remove(keeper)
            compared = {i: compare(keeper, i) for i in neighbors[keeper] & remaining}
            similar = [i for i, (is_similar, _) in compared.items() if is_similar]
            others = [(i, False, False) for i in copies[keeper][1:]]
            others += [(i, True, compared[first][1]) for first in similar for i in copies[first]]
            grouped = [photos[i] for i in (keeper, *(i for i, *_ in others))]
            # 都已確認過時不列出，其中的照片仍可與其他照片成組，才不會漏掉只與它們相似的新照片。
            if others and not kept_together.all_confirmed(grouped):
                remaining.difference_update(similar)
                chosen = kept_together.confirmed_among(grouped)
                others.sort(key=lambda other: rank[other[0]])
                groups.append(
                    PhotoGroup(
                        (
                            GroupMember(photos[keeper], True, preselected=False, is_similar=False),
                            *(
                                GroupMember(
                                    photos[i],
                                    False,
                                    # 使用者刻意留下過的照片，不因為有新照片加入就建議移走。
                                    # 調色版由使用者決定要留哪個版本。
                                    preselected=photos[i] not in chosen and not regraded,
                                    is_similar=similar,
                                    is_regraded=regraded,
                                )
                                for i, similar, regraded in others
                            ),
                        )
                    )
                )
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


def _collect_copies(
    ranked: Sequence[int], confirmed: Mapping[int, Confirmed]
) -> dict[int, list[int]]:
    """把重複照片收在一起，以排在最前面的那張為鍵。"""
    first_with: dict[bytes, int] = {}
    copies: dict[int, list[int]] = {}
    seen: set[FileId] = set()
    for i in ranked:
        photo = confirmed[i]
        # 同一個檔案若有多個路徑，移走任何一個都會讓檔案消失，因此只留一個。
        if photo.file_id not in seen:
            seen.add(photo.file_id)
            copies.setdefault(first_with.setdefault(photo.digest, i), []).append(i)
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
