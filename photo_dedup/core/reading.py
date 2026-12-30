"""完整讀取照片。"""

import hashlib
import io
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

# 高像素手機與全景照片會超過 Pillow 預設的上限。
Image.MAX_IMAGE_PIXELS = None

_ORIENTATION = 0x0112
_EXIF_IFD = 0x8769
_DATE_TIME_ORIGINAL = 0x9003


class InvalidPhotoError(Exception):
    """檔案讀得到，但內容不是有效的照片。"""


type FileId = tuple[int, int] | Path
"""檔案在磁碟上的識別，用來認出以不同路徑看到的同一個檔案。"""


@dataclass(frozen=True)
class PhotoContent:
    digest: bytes
    taken_at: datetime | None
    width: int
    height: int


def identify_file(path: Path) -> FileId:
    """取得檔案識別，不讀取內容。"""
    stat = os.stat(path)
    # 有些網路磁碟不提供檔案識別（一律為 0），此時只能以路徑區分。
    return (stat.st_dev, stat.st_ino) if stat.st_ino else path


def read_photo(path: Path) -> PhotoContent:
    data = path.read_bytes()
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            exif = image.getexif()
    except (OSError, SyntaxError, ValueError) as error:
        raise InvalidPhotoError("不是有效的照片，或檔案已損壞") from error
    if exif.get(_ORIENTATION) in (5, 6, 7, 8):
        width, height = height, width
    return PhotoContent(
        digest=hashlib.sha256(data).digest(),
        taken_at=_parse_taken_at(exif.get_ifd(_EXIF_IFD).get(_DATE_TIME_ORIGINAL)),
        width=width,
        height=height,
    )


def _parse_taken_at(value: object) -> datetime | None:
    try:
        return datetime.strptime(str(value)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
