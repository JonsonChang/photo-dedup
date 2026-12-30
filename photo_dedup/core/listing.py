"""列出來源資料夾中的照片，只讀取目錄內容，不開啟檔案。"""

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .models import Photo, ReadFailure, describe_os_error

PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")

REMOVED_FOLDER_NAME = "_待移除"

_SKIPPED_FOLDERS = {
    name.lower()
    for name in (
        REMOVED_FOLDER_NAME,
        # Synology
        "@eaDir",
        "#recycle",
        "#snapshot",
        "@tmp",
        # QNAP
        "@Recycle",
        "@Recently-Snapshot",
        ".@__thumb",
        # Windows
        "$RECYCLE.BIN",
        "System Volume Information",
    )
}


@dataclass(frozen=True)
class FoundFile:
    path: Path
    source: Path
    size: int
    mtime_ns: int


type FileKey = tuple[bytes, int, int]


def make_file_key(file: FoundFile | Photo) -> FileKey:
    """在資料庫中代表一個檔案，檔案位置、大小與修改時間都沒變時才相同。"""
    # 檔名可能含有無法存成文字的字元，因此以位元組存放。
    return os.fsencode(file.path), file.size, file.mtime_ns


def find_photos(sources: Sequence[Path], failures: list[ReadFailure]) -> Iterator[list[FoundFile]]:
    """依來源資料夾的順序逐一產出每個資料夾中的照片，沒有照片的資料夾產出空清單。

    重複涵蓋的資料夾只算在最前面的來源資料夾，無法存取的資料夾會加入 failures。
    """
    visited: set[str] = set()
    for source in sources:
        # 解析成實際位置，網路磁碟機代號與對應的網路路徑才會視為同一個資料夾。
        pending = [(source, os.path.realpath(source))]
        while pending:
            folder, real_folder = pending.pop()
            key = os.path.normcase(real_folder)
            if key in visited:
                continue
            visited.add(key)
            try:
                with os.scandir(folder) as scanned:
                    entries = list(scanned)
            except OSError as error:
                failures.append(ReadFailure(folder, describe_os_error(error)))
                continue

            photos = []
            for entry in entries:
                # 連結指向的內容可能已在別處掃過，或形成無窮迴圈。
                if entry.is_symlink() or entry.is_junction():
                    continue
                if entry.is_dir():
                    if entry.name.lower() not in _SKIPPED_FOLDERS:
                        pending.append((Path(entry.path), os.path.join(real_folder, entry.name)))
                elif entry.name.lower().endswith(PHOTO_SUFFIXES):
                    stat = entry.stat()
                    photos.append(
                        FoundFile(Path(entry.path), source, stat.st_size, stat.st_mtime_ns)
                    )
            yield photos
