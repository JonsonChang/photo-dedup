"""把照片的分析結果快取在本機，再次掃描時不必重新讀取沒有變動的照片。"""

import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock

from .listing import FoundFile, make_file_key
from .people import People
from .reading import PhotoContent, PhotoInfo
from .similarity import StoredPicture

# 每種分析結果各用一個表，都指向 photos。日後新增分析結果時加一個表即可，不影響既有的快取。
# 照片變動時刪除它在 photos 的資料，所有分析結果會一併清除。
_SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY,
    path BLOB NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS infos (
    photo_id INTEGER PRIMARY KEY REFERENCES photos ON DELETE CASCADE,
    taken_at TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    outline BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS full_contents (
    photo_id INTEGER PRIMARY KEY REFERENCES photos ON DELETE CASCADE,
    digest BLOB NOT NULL,
    image BLOB NOT NULL,
    faces BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS sharpness (
    photo_id INTEGER PRIMARY KEY REFERENCES photos ON DELETE CASCADE,
    sharpness REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS main_people (
    photo_id INTEGER PRIMARY KEY REFERENCES photos ON DELETE CASCADE,
    closed_eyes INTEGER NOT NULL,
    maybe_closed_eyes INTEGER NOT NULL,
    too_small INTEGER NOT NULL,
    face_sharpness REAL
);
"""


class AnalysisCache:
    """檔案位置、大小與修改時間都沒變時，才視為同一張照片的分析結果。

    每次寫入都立即生效，程式意外關閉時已寫入的部分仍會保留。
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # 整理照片組時由多個執行緒讀取，同一個連線同時查詢會拿到錯誤的結果，因此要輪流。
        self._lock = Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        # WAL 模式下逐張寫入不必每次等待磁碟，十萬張也不會拖慢掃描。
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def load_info(self, file: FoundFile) -> PhotoInfo | None:
        row = self._load("taken_at, width, height, outline", "infos", file)
        if row is None:
            return None
        taken_at, width, height, outline = row
        return PhotoInfo(taken_at and datetime.fromisoformat(taken_at), width, height, outline)

    def save_info(self, file: FoundFile, info: PhotoInfo) -> None:
        taken_at = info.taken_at and info.taken_at.isoformat()
        self._save("infos", file, taken_at, info.width, info.height, info.outline)

    def load_digest(self, file: FoundFile) -> bytes | None:
        row = self._load("digest", "full_contents", file)
        return row and row[0]

    def load_picture(self, file: FoundFile) -> StoredPicture:
        """照片必須已經完整讀取過。"""
        return StoredPicture(*self._load("image, faces", "full_contents", file))

    def save_content(self, file: FoundFile, content: PhotoContent) -> None:
        picture = content.picture
        self._save("full_contents", file, content.digest, picture.image, picture.faces)

    def load_sharpness(self, file: FoundFile) -> float | None:
        row = self._load("sharpness", "sharpness", file)
        return row and row[0]

    def save_sharpness(self, file: FoundFile, sharpness: float) -> None:
        self._save("sharpness", file, sharpness)

    def load_people(self, file: FoundFile) -> People | None:
        columns = "closed_eyes, maybe_closed_eyes, too_small, face_sharpness"
        row = self._load(columns, "main_people", file)
        return row and People(*row)

    def save_people(self, file: FoundFile, people: People) -> None:
        self._save(
            "main_people",
            file,
            people.closed_eyes,
            people.maybe_closed_eyes,
            people.too_small,
            people.face_sharpness,
        )

    def _load(self, columns: str, table: str, file: FoundFile) -> tuple | None:
        with self._lock:
            return self._db.execute(
                f"SELECT {columns} FROM {table} JOIN photos ON photo_id = id"
                " WHERE path = ? AND size = ? AND mtime_ns = ?",
                make_file_key(file),
            ).fetchone()

    def _save(self, table: str, file: FoundFile, *values: object) -> None:
        marks = ", ?" * len(values)
        with self._db:
            self._db.execute(
                f"INSERT OR REPLACE INTO {table} VALUES (?{marks})",
                (self._photo_id(file), *values),
            )

    def _photo_id(self, file: FoundFile) -> int:
        """照片在快取中的編號；照片變動過時，先清除舊的分析結果。"""
        key = make_file_key(file)
        self._db.execute("DELETE FROM photos WHERE path = ? AND (size, mtime_ns) != (?, ?)", key)
        self._db.execute(
            "INSERT OR IGNORE INTO photos (path, size, mtime_ns) VALUES (?, ?, ?)", key
        )
        return self._db.execute("SELECT id FROM photos WHERE path = ?", key[:1]).fetchone()[0]
