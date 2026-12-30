"""去重核心對外使用的資料型別。"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path


class Similarity(StrEnum):
    """使用者選擇的相似程度。"""

    STRICT = "嚴格"
    STANDARD = "標準"
    LOOSE = "寬鬆"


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
    is_similar: bool
    """與保留照片相似但檔案內容不同；重複照片與保留照片本身為 False。"""
    is_regraded: bool = False
    """是否為調色版，也就是色彩或明暗與保留照片明顯不同。保留照片本身為 False。"""
    is_blurred: bool = False
    """與同組最清楚的照片相比，是否明顯失焦或晃動。有主要人物時比較臉部。"""
    closed_eyes: int = 0
    """主要人物閉眼的人數，側臉、墨鏡、臉太小等無法判斷的不計入。"""
    maybe_closed_eyes: int = 0
    """主要人物看起來可能閉眼，但也可能只是瞇眼或低頭的人數，不含 closed_eyes。"""


@dataclass(frozen=True)
class PhotoGroup:
    members: tuple[GroupMember, ...]
    """保留照片固定排在第一張。"""

    @property
    def keeper(self) -> Photo:
        return self.members[0].photo

    @property
    def has_similar(self) -> bool:
        """是否歸入相似清單，全部都是重複照片時歸入重複清單。"""
        return any(member.is_similar for member in self.members)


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
    """完全沿用快取、不必重新讀取的張數。"""
