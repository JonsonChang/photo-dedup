"""把照片的分析結果快取在本機，再次掃描時不必重新讀取沒有變動的照片。"""

import os
import sqlite3
from datetime import datetime
from pathlib import Path

from .listing import FoundFile
from .reading import PhotoContent

# 每種分析結果各用一個表，都指向 photos。日後新增分析結果時加一個表即可，不影響既有的快取。
# 照片變動時刪除它在 photos 的資料，所有分析結果會一併清除。
_SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY,
    path BLOB NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS contents (
    photo_id INTEGER PRIMARY KEY REFERENCES photos ON DELETE CASCADE,
    digest BLOB NOT NULL,
    taken_at TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL
);
"""


class AnalysisCache:
    """檔案位置、大小與修改時間都沒變時，才視為同一張照片的分析結果。

    每次寫入都立即生效，程式意外關閉時已寫入的部分仍會保留。
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        # WAL 模式下逐張寫入不必每次等待磁碟，十萬張也不會拖慢掃描。
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def load_content(self, file: FoundFile) -> PhotoContent | None:
        row = self._db.execute(
            "SELECT digest, taken_at, width, height FROM contents JOIN photos ON photo_id = id"
            " WHERE path = ? AND size = ? AND mtime_ns = ?",
            _key(file),
        ).fetchone()
        if row is None:
            return None
        digest, taken_at, width, height = row
        return PhotoContent(digest, taken_at and datetime.fromisoformat(taken_at), width, height)

    def save_content(self, file: FoundFile, content: PhotoContent) -> None:
        taken_at = content.taken_at and content.taken_at.isoformat()
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO contents VALUES (?, ?, ?, ?, ?)",
                (self._photo_id(file), content.digest, taken_at, content.width, content.height),
            )

    def _photo_id(self, file: FoundFile) -> int:
        """照片在快取中的編號；照片變動過時，先清除舊的分析結果。"""
        key = _key(file)
        self._db.execute("DELETE FROM photos WHERE path = ? AND (size, mtime_ns) != (?, ?)", key)
        self._db.execute(
            "INSERT OR IGNORE INTO photos (path, size, mtime_ns) VALUES (?, ?, ?)", key
        )
        return self._db.execute("SELECT id FROM photos WHERE path = ?", key[:1]).fetchone()[0]


def _key(file: FoundFile) -> tuple[bytes, int, int]:
    # 檔名可能含有無法存成文字的字元，因此以位元組存放。
    return os.fsencode(file.path), file.size, file.mtime_ns
