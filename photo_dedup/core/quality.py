"""評估照片的品質，用來挑選保留照片。"""

import math

import cv2
import numpy as np

from .similarity import StoredPicture

# 清晰度低於同組最清楚的照片的這個比例時，視為明顯失焦或晃動。
# 以公開照片與合成照片測得：連拍、重新壓縮、調色與縮小版都在 0.80 以上；
# 畫面寬 1600 像素時，模糊 4 像素的在 0.60 以下，晃動 15 像素的多半在 0.62 以下。
_BLURRED_SHARE = 0.65
# 清晰度相差不到一成左右時看不出差別，視為相同，由檔案大小決定。
_SHARPNESS_STEP = 1.1

_WINDOW = 13
_FLAT_CONTRAST = 12
_SHARPEST_PERCENTILE = 98


def measure_sharpness(picture: StoredPicture) -> float:
    """畫面中最清楚的區域有多清楚，背景模糊不影響結果。

    所有照片都在相同的尺度下評估，縮小版才不會因為尺寸小而顯得銳利。
    數值是相鄰像素的變化佔附近明暗範圍的比例，不受亮度與對比影響。
    只在一個方向上晃動時，另一個方向的線條仍然清楚，因此分別評估四個方向並取最差的。
    """
    gray = cv2.imdecode(np.frombuffer(picture.image, np.uint8), cv2.IMREAD_GRAYSCALE)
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


def is_blurred(sharpness: float, sharpest: float) -> bool:
    """與同組最清楚的照片相比，是否明顯失焦或晃動。"""
    return sharpness < _BLURRED_SHARE * sharpest


def round_sharpness(sharpness: float) -> int:
    """用來排序的清晰度，差距不明顯的照片會得到相同的數值。"""
    return round(math.log(max(sharpness, 1e-3), _SHARPNESS_STEP))
