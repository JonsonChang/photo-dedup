"""產生測試用的真實圖片檔。"""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

EXIF_ORIENTATION = 0x0112
EXIF_IFD = 0x8769
EXIF_TAKEN_AT = 0x9003


def make_photo(
    path: Path,
    *,
    seed: int = 0,
    size: tuple[int, int] = (64, 48),
    taken_at: datetime | None = None,
    orientation: int | None = None,
) -> Path:
    """寫入一張畫面由 seed 決定的照片，格式依副檔名。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC)
    exif = Image.Exif()
    if orientation:
        exif[EXIF_ORIENTATION] = orientation
    if taken_at:
        exif.get_ifd(EXIF_IFD)[EXIF_TAKEN_AT] = taken_at.strftime("%Y:%m:%d %H:%M:%S")
    image.save(path, exif=exif)
    return path


def copy_photo(source: Path, target: Path, *, mtime: float | None = None) -> Path:
    """複製出內容完全相同的檔案，可指定修改時間。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    if mtime is not None:
        os.utime(target, (mtime, mtime))
    return target
