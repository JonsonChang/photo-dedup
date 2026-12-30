"""產生測試用的真實圖片檔。"""

import os
import struct
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from photo_dedup.core import ScanResult

EXIF_ORIENTATION = 0x0112
EXIF_IFD = 0x8769
EXIF_TAKEN_AT = 0x9003
EXIF_THUMBNAIL_OFFSET = 0x0201
EXIF_THUMBNAIL_SIZE = 0x0202


def make_photo(
    path: Path,
    *,
    seed: int = 0,
    size: tuple[int, int] = (320, 240),
    taken_at: datetime | None = None,
    orientation: int | None = None,
) -> Path:
    """寫入一張畫面由 seed 決定的照片，格式依副檔名。JPG 和相機拍的一樣含有內嵌縮圖。"""
    pixels = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC)
    return save_photo(path, np.asarray(image)[..., ::-1], taken_at=taken_at, orientation=orientation)


def save_photo(
    path: Path,
    pixels: np.ndarray,
    *,
    taken_at: datetime | None = None,
    orientation: int | None = None,
    quality: int = 92,
    thumbnail: np.ndarray | bool = True,
) -> Path:
    """寫入指定畫面（BGR）的照片。

    pixels 是檔案內儲存的畫面，orientation 只寫入標記，不旋轉畫面。
    thumbnail 可指定與畫面不同的內嵌縮圖，或以 False 省略。只有 JPG 會寫入縮圖。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    embedded = b""
    if thumbnail is not False and path.suffix.lower() in (".jpg", ".jpeg"):
        source = pixels if thumbnail is True else thumbnail
        height, width = source.shape[:2]
        scale = 160 / max(width, height)
        small = cv2.resize(
            source, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
        embedded = cv2.imencode(".jpg", small)[1].tobytes()
    exif = b"Exif\0\0" + _exif(taken_at, orientation or 1, embedded)
    Image.fromarray(pixels[..., ::-1]).save(path, exif=exif, quality=quality)
    return path


def _exif(taken_at: datetime | None, orientation: int, thumbnail: bytes) -> bytes:
    """Pillow 不能寫入內嵌縮圖，因此自行組出 EXIF。"""

    def ifd(entries: list[tuple[int, int, int, int]], following: int = 0) -> bytes:
        body = b"".join(struct.pack("<HHII", *entry) for entry in entries)
        return struct.pack("<H", len(entries)) + body + struct.pack("<I", following)

    taken = taken_at.strftime("%Y:%m:%d %H:%M:%S").encode() + b"\0\0" if taken_at else b""
    details_at = 8 + 2 + 2 * 12 + 4
    taken_at_offset = details_at + 2 + bool(taken) * 12 + 4
    thumbnail_ifd_at = taken_at_offset + len(taken)
    thumbnail_at = thumbnail_ifd_at + 2 + 2 * 12 + 4
    main = ifd(
        [(EXIF_ORIENTATION, 3, 1, orientation), (EXIF_IFD, 4, 1, details_at)],
        thumbnail_ifd_at if thumbnail else 0,
    )
    details = ifd([(EXIF_TAKEN_AT, 2, 20, taken_at_offset)] if taken else [])
    exif = b"II*\0" + struct.pack("<I", 8) + main + details + taken
    if thumbnail:
        exif += ifd(
            [
                (EXIF_THUMBNAIL_OFFSET, 4, 1, thumbnail_at),
                (EXIF_THUMBNAIL_SIZE, 4, 1, len(thumbnail)),
            ]
        )
        exif += thumbnail
    return exif


def resized(pixels: np.ndarray, width: int) -> np.ndarray:
    height = round(pixels.shape[0] * width / pixels.shape[1])
    return cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)


def members(result: ScanResult) -> list[list[Path]]:
    """每個照片組的照片路徑，保留照片在最前面。"""
    return [[member.photo.path for member in group.members] for group in result.groups]


def member_sets(result: ScanResult) -> list[set[Path]]:
    """每個照片組的照片路徑，不論順序。"""
    return [set(group) for group in members(result)]


def network_path(path: Path) -> Path:
    """以本機的系統管理共用表示同一個位置，Windows 會視為不同的磁碟。"""
    network = Path(rf"\\localhost\{path.drive[0]}$") / path.relative_to(path.anchor)
    if not network.exists():
        pytest.skip("無法使用本機的系統管理共用")
    return network


def copy_photo(source: Path, target: Path, *, mtime: float | None = None) -> Path:
    """複製出內容完全相同的檔案，可指定修改時間。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    if mtime is not None:
        os.utime(target, (mtime, mtime))
    return target


def pad_to_same_size(*paths: Path) -> None:
    """在檔案結尾補上不影響畫面的資料，讓檔案大小相同。"""
    size = max(path.stat().st_size for path in paths)
    for path in paths:
        path.write_bytes(path.read_bytes().ljust(size, b"\0"))
