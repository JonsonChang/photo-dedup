"""從檔案開頭的位元組取得尺寸、方向、拍攝時間與內嵌縮圖，不需要讀完整個檔案。"""

import struct
from dataclasses import dataclass
from datetime import datetime

_EXIF = b"Exif\0\0"
_ORIENTATION = 0x0112
_EXIF_IFD = 0x8769
_TAKEN_AT = 0x9003
_TAKEN_AT_SUBSECOND = 0x9291
_THUMBNAIL_OFFSET = 0x0201
_THUMBNAIL_SIZE = 0x0202


@dataclass
class Header:
    width: int = 0
    """檔案內儲存的寬度，尚未依方向轉正。"""
    height: int = 0
    orientation: int = 1
    taken_at: datetime | None = None
    thumbnail: bytes | None = None
    """內嵌的 JPEG 縮圖，尚未依方向轉正。"""


def parse_header(data: bytes) -> Header:
    """data 是檔案開頭或整個檔案，讀不到的欄位維持預設值。"""
    header = Header()
    try:
        if data[:2] == b"\xff\xd8":
            _parse_jpeg(data, header)
        elif data[:8] == b"\x89PNG\r\n\x1a\n":
            _parse_png(data, header)
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            _parse_webp(data, header)
    except (struct.error, IndexError):
        pass  # 資料在這裡被截斷，保留已取得的欄位
    return header


def _parse_jpeg(data: bytes, header: Header) -> None:
    position = 2
    while data[position] == 0xFF:
        marker = data[position + 1]
        if marker == 0xFF:  # 填充位元組
            position += 1
            continue
        if marker in (0xD9, 0xDA):
            return
        (size,) = struct.unpack_from(">H", data, position + 2)
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            header.height, header.width = struct.unpack_from(">HH", data, position + 5)
            return
        if marker == 0xE1 and data[position + 4 : position + 10] == _EXIF:
            _parse_exif(data, position + 10, header)
        position += 2 + size


def _parse_png(data: bytes, header: Header) -> None:
    header.width, header.height = struct.unpack_from(">II", data, 16)
    position = 8
    while True:
        size, kind = struct.unpack_from(">I4s", data, position)
        if kind == b"eXIf":
            _parse_exif(data, position + 8, header)
        position += 12 + size


def _parse_webp(data: bytes, header: Header) -> None:
    # 尺寸有三種存放方式，而 WebP 一律整張讀取，由解碼結果取得尺寸即可。
    position = 12
    while True:
        kind, size = struct.unpack_from("<4sI", data, position)
        start = position + 8
        if kind == b"EXIF":
            prefix = len(_EXIF) if data[start : start + len(_EXIF)] == _EXIF else 0
            _parse_exif(data, start + prefix, header)
        position = start + size + size % 2


def _parse_exif(data: bytes, base: int, header: Header) -> None:
    order = {b"II": "<", b"MM": ">"}.get(data[base : base + 2])
    if order is None:
        return

    def read_ifd(offset: int) -> tuple[dict[int, int | str], int]:
        """傳回這一段的標籤與下一段的位置，只解出需要的型別。"""
        start = base + offset
        (count,) = struct.unpack_from(order + "H", data, start)
        values: dict[int, int | str] = {}
        for entry in range(start + 2, start + 2 + 12 * count, 12):
            tag, kind, length = struct.unpack_from(order + "HHI", data, entry)
            if kind == 3:
                (values[tag],) = struct.unpack_from(order + "H", data, entry + 8)
            elif kind == 4:
                (values[tag],) = struct.unpack_from(order + "I", data, entry + 8)
            elif kind == 2:
                text = entry + 8
                if length > 4:
                    text = base + struct.unpack_from(order + "I", data, text)[0]
                values[tag] = data[text : text + length].split(b"\0")[0].decode("ascii", "replace")
        return values, struct.unpack_from(order + "I", data, start + 2 + 12 * count)[0]

    (first,) = struct.unpack_from(order + "I", data, base + 4)
    main, following = read_ifd(first)
    if main.get(_ORIENTATION) in range(1, 9):
        header.orientation = main[_ORIENTATION]
    if isinstance(main.get(_EXIF_IFD), int):
        try:
            details, _ = read_ifd(main[_EXIF_IFD])
        except struct.error:
            details = {}
        header.taken_at = _parse_time(details.get(_TAKEN_AT), details.get(_TAKEN_AT_SUBSECOND))
    if not following:
        return
    thumbnail, _ = read_ifd(following)
    offset, size = thumbnail.get(_THUMBNAIL_OFFSET), thumbnail.get(_THUMBNAIL_SIZE)
    if isinstance(offset, int) and isinstance(size, int) and size:
        embedded = data[base + offset : base + offset + size]
        if len(embedded) == size:
            header.thumbnail = embedded


def _parse_time(text: object, subsecond: object) -> datetime | None:
    try:
        taken_at = datetime.strptime(str(text)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:  # 沒有拍攝時間，或相機填入空白與 0000:00:00
        return None
    digits = str(subsecond).strip()
    if digits.isascii() and digits.isdigit():
        taken_at = taken_at.replace(microsecond=int(digits[:6].ljust(6, "0")))
    return taken_at
