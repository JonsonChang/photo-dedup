"""去重核心對外使用的資料型別。"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Photo:
    path: Path
    source: Path
    """所屬的來源資料夾。"""
    size: int
    mtime_ns: int
    taken_at: datetime | None
    width: int
    """轉正後的寬度。"""
    height: int


@dataclass(frozen=True)
class GroupMember:
    photo: Photo
    is_keeper: bool
    preselected: bool
    """是否預設勾選。"""


@dataclass(frozen=True)
class PhotoGroup:
    members: tuple[GroupMember, ...]
    """保留照片固定排在第一張。"""

    @property
    def keeper(self) -> Photo:
        return self.members[0].photo


@dataclass(frozen=True)
class ReadFailure:
    path: Path
    reason: str


def describe_os_error(error: OSError) -> str:
    """給使用者看的失敗原因，使用 Windows 提供的說明文字。"""
    return error.strerror or str(error)


@dataclass(frozen=True)
class ScanResult:
    groups: list[PhotoGroup]
    """依保留照片的拍攝時間排序，沒有拍攝時間的排在最後。"""
    failures: list[ReadFailure]
    total_photos: int
    fully_read: int
    """這次掃描完整讀取內容的張數，包含讀完才發現無效的檔案。"""
    from_cache: int
    """沿用快取、不必重新讀取內容的張數。"""
