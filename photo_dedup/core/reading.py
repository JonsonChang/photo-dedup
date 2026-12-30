"""讀取照片：第一階段只讀檔頭，第二階段完整讀取。"""

import hashlib
import io
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from .header import Header, parse_header
from .people import People, analyze_people
from .similarity import StoredPicture, make_outline, make_picture

# 高像素手機與全景照片會超過 Pillow 預設的上限。
Image.MAX_IMAGE_PIXELS = None

HEADER_SIZE = 64 * 1024
# 有些手機在拍攝資訊之後還放了很長的附加資料，尺寸要多讀一點才找得到。
_LONG_HEADER_SIZE = 256 * 1024

# 像素更多的照片以一半的寬高尋找主要人物，同時處理多張才不會用掉太多記憶體。
_MAX_PEOPLE_PIXELS = 50_000_000

_THUMBNAIL_BAR_BRIGHTNESS = 24
# 有些手機的縮圖固定為 11:9，把 4:3 的照片裁掉 8%。裁得更多時，可能是照片修改後沒有更新縮圖。
_MAX_THUMBNAIL_CROP = 0.1


class InvalidPhotoError(Exception):
    """檔案讀得到，但內容不是有效的照片。"""


class FileId(NamedTuple):
    """檔案在磁碟上的識別，用來認出以不同路徑看到的同一個檔案。"""

    device: int
    number: int
    """有些網路磁碟不提供，此時為 0，只能以路徑區分。"""


@dataclass(frozen=True)
class PhotoInfo:
    """第一階段的結果，只用來找出可能成組的照片。"""

    taken_at: datetime | None
    width: int
    """轉正後的寬度。"""
    height: int
    outline: bytes
    """來自內嵌縮圖，沒有縮圖時來自整張照片。"""


@dataclass(frozen=True)
class PhotoContent:
    """第二階段的結果，來自完整的檔案內容。"""

    digest: bytes
    picture: StoredPicture
    people: People | None
    """沒有要求分析時為 None。"""


def identify_file(path: Path) -> FileId:
    """取得檔案識別，不讀取內容。"""
    stat = os.stat(path)
    return FileId(stat.st_dev, stat.st_ino)


def read_info(path: Path) -> PhotoInfo | None:
    """只讀檔頭；檔頭不足以代表照片（例如沒有內嵌縮圖）時傳回 None，要改為完整讀取。"""
    with open(path, "rb", buffering=0) as file:
        data = file.read(HEADER_SIZE)
        header = parse_header(data)
        if not header.width and data[:2] == b"\xff\xd8" and len(data) == HEADER_SIZE:
            data += file.read(_LONG_HEADER_SIZE - HEADER_SIZE)
            header = parse_header(data)
    thumbnail = _decode_thumbnail(header)
    if thumbnail is None:
        return None
    return _to_info(header, header.width, header.height, _upright(thumbnail, header.orientation))


def read_photo(path: Path, *, with_people: bool = False) -> tuple[PhotoInfo, PhotoContent]:
    """with_people 表示一併分析主要人物，比其他分析慢得多，只用在可能成組的照片。"""
    data = path.read_bytes()
    try:
        width, height, pixels = _decode_small(data)
    # Pillow 遇到損壞的檔案會引發各種例外，例如 PNG 的 SyntaxError 與 struct.error。
    except Exception as error:
        raise InvalidPhotoError("不是有效的照片，或檔案已損壞") from error
    header = parse_header(data)
    pixels = _upright(pixels, header.orientation)
    people = None
    if with_people:
        full = _decode_full(complete_jpeg(data), width * height)
        # 極少數格式只有 Pillow 能解碼，此時以較小的畫面分析。
        people = analyze_people(pixels if full is None else _upright(full, header.orientation))
    content = PhotoContent(hashlib.sha256(data).digest(), make_picture(pixels), people)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return _to_info(header, width, height, gray), content


def complete_jpeg(data: bytes) -> bytes:
    """補上 JPG 的結束標記，讓只缺少檔尾的照片也能解碼，不影響完整的照片。"""
    return data + b"\xff\xd9" if data[:2] == b"\xff\xd8" else data


def _to_info(header: Header, width: int, height: int, gray: np.ndarray) -> PhotoInfo:
    if header.orientation >= 5:
        width, height = height, width
    return PhotoInfo(header.taken_at, width, height, make_outline(gray))


def _decode_small(data: bytes) -> tuple[int, int, np.ndarray]:
    """傳回照片的寬高，以及解碼成 BGR 的較小畫面。"""
    try:
        return _decode_with_pillow(data)
    except OSError:
        width, height, pixels = _decode_with_pillow(complete_jpeg(data))
        # 缺少的畫面會填滿同一個顏色。最後一列全是填補的，表示缺少的不只是檔尾。
        if (pixels[-1] == pixels[-1, 0]).all():
            raise
        return width, height, pixels


def _decode_with_pillow(data: bytes) -> tuple[int, int, np.ndarray]:
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        # JPG 直接解碼成較小的畫面，比解碼後再縮小快得多。
        image.draft("RGB", (1024, 1024))
        if image.mode.startswith("I"):  # 16 位元的灰階，直接轉換會變成全白
            gray = (np.asarray(image) >> 8).astype(np.uint8)
            return width, height, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return width, height, cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _decode_full(data: bytes, pixel_count: int) -> np.ndarray | None:
    """解碼成 BGR。使用 OpenCV，因為它解碼時不會讓其他執行緒（例如介面）停下來等待。"""
    size = cv2.IMREAD_COLOR if pixel_count <= _MAX_PEOPLE_PIXELS else cv2.IMREAD_REDUCED_COLOR_2
    return cv2.imdecode(np.frombuffer(data, np.uint8), size | cv2.IMREAD_IGNORE_ORIENTATION)


def _decode_thumbnail(header: Header) -> np.ndarray | None:
    """解碼內嵌縮圖並去除黑邊；縮圖與照片的構圖明顯不同時傳回 None。"""
    if not header.thumbnail or not header.width or not header.height:
        return None
    image = cv2.imdecode(
        np.frombuffer(header.thumbnail, np.uint8),
        cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None:
        return None
    # 依照片的長寬比算出黑邊，不找黑色的像素，否則會裁到夜景。
    height, width = image.shape
    scale = min(width / header.width, height / header.height)
    inner_width, inner_height = round(header.width * scale), round(header.height * scale)
    left, top = (width - inner_width) // 2, (height - inner_height) // 2
    if left > 1 or top > 1:
        margin_x, margin_y = max(left - 1, 0), max(top - 1, 0)
        bars = np.concatenate(
            [
                image[:margin_y].ravel(),
                image[height - margin_y :].ravel(),
                image[:, :margin_x].ravel(),
                image[:, width - margin_x :].ravel(),
            ]
        )
        if np.percentile(bars, 90) > _THUMBNAIL_BAR_BRIGHTNESS:
            cropped = 1 - inner_width * inner_height / (width * height)
            return image if cropped <= _MAX_THUMBNAIL_CROP else None
    return image[top : top + inner_height, left : left + inner_width]


def _upright(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation >= 5:
        image = cv2.transpose(image)
    flip = {2: 1, 3: -1, 4: 0, 6: 1, 7: -1, 8: 0}.get(orientation)
    return image if flip is None else cv2.flip(image, flip)
