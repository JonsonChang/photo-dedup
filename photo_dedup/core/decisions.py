"""記錄決定：記住使用者確認過都要留下的照片，之後掃描不再重複詢問。"""

import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from contextlib import closing
from itertools import combinations
from pathlib import Path

from .models import Photo, PhotoGroup

# 同一次決定（decision）中的照片彼此都已確認。
_SCHEMA = """
CREATE TABLE IF NOT EXISTS kept_photos (
    decision INTEGER NOT NULL,
    path BLOB NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
)
"""

type _Key = tuple[bytes, int, int]


class KeptTogether:
    """哪些照片彼此已確認都要留下。"""

    def __init__(self, decisions: dict[_Key, set[int]]):
        self._decisions = decisions

    def all_confirmed(self, photos: Collection[Photo]) -> bool:
        """是否每兩張都已確認過。"""
        found = [self._decisions.get(_key(photo), set()) for photo in photos]
        return not any(a.isdisjoint(b) for a, b in combinations(found, 2))

    def confirmed_among(self, photos: Collection[Photo]) -> set[Photo]:
        """其中與至少另一張確認過都要留下的照片。"""
        found = {photo: self._decisions.get(_key(photo), set()) for photo in photos}
        counts = Counter(decision for decisions in found.values() for decision in decisions)
        return {
            photo
            for photo, decisions in found.items()
            if any(counts[decision] > 1 for decision in decisions)
        }


class DecisionStore:
    """使用者的決定無法重新產生，因此與可以隨時刪除的分析結果快取分開存放。

    檔案位置、大小與修改時間都沒變時，才視為當初確認的同一張照片。
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def load(self) -> KeptTogether:
        decisions = defaultdict(set)
        for decision, *key in self._db.execute("SELECT * FROM kept_photos"):
            decisions[tuple(key)].add(decision)
        return KeptTogether(decisions)

    def record(self, photos: Sequence[Photo]) -> None:
        """記下這些照片彼此都要留下。只有一張時沒有可記的關係。"""
        if len(photos) < 2:
            return
        with self._db:
            [last] = self._db.execute("SELECT MAX(decision) FROM kept_photos").fetchone()
            self._db.executemany(
                "INSERT INTO kept_photos VALUES (?, ?, ?, ?)",
                [((last or 0) + 1, *_key(photo)) for photo in photos],
            )


def keep_all(group: PhotoGroup, *, decisions_path: Path) -> None:
    """把整組照片記為已確認都要留下，不移動任何檔案。"""
    with closing(DecisionStore(decisions_path)) as decisions:
        decisions.record([member.photo for member in group.members])


def _key(photo: Photo) -> _Key:
    # 檔名可能含有無法存成文字的字元，因此以位元組存放。
    return os.fsencode(photo.path), photo.size, photo.mtime_ns
