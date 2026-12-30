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


@dataclass(frozen=True)
class PhotoContent:
    digest: bytes
    file_id: tuple[int, int] | Path
    """檔案在磁碟上的識別，用來認出以不同路徑看到的同一個檔案。"""
    taken_at: datetime | None
    width: int
    height: int


def read_photo(path: Path) -> PhotoContent:
    with open(path, "rb") as file:
        stat = os.fstat(file.fileno())
        data = file.read()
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
        # 有些網路磁碟不提供檔案識別（一律為 0），此時只能以路徑區分。
        file_id=(stat.st_dev, stat.st_ino) if stat.st_ino else path,
        taken_at=_parse_taken_at(exif.get_ifd(_EXIF_IFD).get(_DATE_TIME_ORIGINAL)),
        width=width,
        height=height,
    )


def _parse_taken_at(value: object) -> datetime | None:
    try:
        return datetime.strptime(str(value)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
