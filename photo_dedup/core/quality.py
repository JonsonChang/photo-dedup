"""評估照片的品質，用來挑選保留照片。"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .similarity import PICTURE_SIDE, StoredPicture

# 清晰度低於同組最清楚的照片的這個比例時，視為明顯失焦或晃動。
# 以公開照片與合成照片測得：連拍、重新壓縮、調色與縮小版都在 0.80 以上；
# 畫面寬 1600 像素時，模糊 4 像素的在 0.60 以下，晃動 15 像素的多半在 0.62 以下。
_BLURRED_SHARE = 0.65
# 清晰度相差不到一成左右時看不出差別，視為相同，由檔案大小決定。
_SHARPNESS_STEP = 1.1

_WINDOW = 13
_FLAT_CONTRAST = 12
_SHARPEST_PERCENTILE = 98

# 臉的邊緣會混入背景，只看中間這個比例的寬高。
_INNER_FACE = 0.8
# 縮小後小於這個像素數的臉看不出是否清楚。
_MIN_INNER_FACE = 5


@dataclass(frozen=True)
class Sharpness:
    whole: float
    """畫面中最清楚的區域有多清楚。"""
    faces: float | None
    """主要人物的臉部有多清楚，沒有主要人物或臉太小時為 None。"""


def measure_sharpness(picture: StoredPicture) -> float:
    """畫面中最清楚的區域有多清楚，背景模糊不影響結果。

    所有照片都在相同的尺度下評估，縮小版才不會因為尺寸小而顯得銳利。
    數值是相鄰像素的變化佔附近明暗範圍的比例，不受亮度與對比影響。
    只在一個方向上晃動時，另一個方向的線條仍然清楚，因此分別評估四個方向並取最差的。
    """
    return _measure(cv2.imdecode(np.frombuffer(picture.image, np.uint8), cv2.IMREAD_GRAYSCALE))


def measure_face_sharpness(image: np.ndarray, faces: np.ndarray) -> float | None:
    """臉部有多清楚，取所有臉的中位數，背景是否清楚不影響結果。

    faces 每列是一張臉在 image 中的左、上、寬、高。尺度與 measure_sharpness 相同，臉小的團體照才不會特別嚴格。
    """
    scale = PICTURE_SIDE / max(image.shape[:2])
    measured = []
    for left, top, width, height in faces.tolist():
        margin_x, margin_y = width * (1 - _INNER_FACE) / 2, height * (1 - _INNER_FACE) / 2
        columns = slice(max(0, round(left + margin_x)), max(0, round(left + width - margin_x)))
        rows = slice(max(0, round(top + margin_y)), max(0, round(top + height - margin_y)))
        inner = image[rows, columns]
        size = round(inner.shape[1] * scale), round(inner.shape[0] * scale)
        if min(size) >= _MIN_INNER_FACE:
            small = cv2.resize(inner, size, interpolation=cv2.INTER_AREA)
            measured.append(_measure(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
    return float(np.median(measured)) if measured else None


def _measure(gray: np.ndarray) -> float:
    if min(gray.shape) < 2:  # 極端狹長的畫面縮小後沒有內容可以評估
        return 0.0
    gray = gray.astype(np.float32)
    window = np.ones((_WINDOW, _WINDOW), np.uint8)
    contrast = cv2.dilate(gray, window) - cv2.erode(gray, window) + _FLAT_CONTRAST
    steps = (
        gray[:-1, :-1] - gray[:-1, 1:],
        gray[:-1, :-1] - gray[1:, :-1],
        (gray[:-1, :-1] - gray[1:, 1:]) / math.sqrt(2),
        (gray[1:, :-1] - gray[:-1, 1:]) / math.sqrt(2),
    )
    sharpest = [
        np.percentile(
            cv2.dilate(np.abs(step), window) / contrast[:-1, :-1], _SHARPEST_PERCENTILE
        )
        for step in steps
    ]
    # 完全沒有線條的平緩漸層也有這麼大的變化，扣除後才能分辨兩張都模糊的照片。
    return max(float(min(sharpest)) - 1 / (_WINDOW - 1), 0.0)


def is_blurred(photo: Sharpness, other: Sharpness) -> bool:
    """與另一張相似照片相比，是否明顯失焦或晃動。兩張都有主要人物時只比較臉部。"""
    if photo.faces is not None and other.faces is not None:
        return photo.faces < _BLURRED_SHARE * other.faces
    return photo.whole < _BLURRED_SHARE * other.whole


def round_sharpness(sharpness: float) -> int:
    """用來排序的清晰度，差距不明顯的照片會得到相同的數值。"""
    return round(math.log(max(sharpness, 1e-3), _SHARPNESS_STEP))
