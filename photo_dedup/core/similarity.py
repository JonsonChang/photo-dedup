"""判斷兩張照片是不是同一時刻的同一畫面。

只比較畫面的結構，不看亮度與色彩，因此調色版與原始照片也算相似，是否為調色版另外判斷。
"""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from .faces import find_faces
from .models import Similarity

# 門檻以寧可漏抓、不可誤判為原則，在合成照片與公開照片上測得。
# 改了內容的文件最高 0.86，換了姿勢的人物只佔畫面不到 1% 時最高 0.91；重新壓縮與縮小都在 0.97 以上。
_MIN_MATCH = {Similarity.STRICT: 0.93, Similarity.STANDARD: 0.90, Similarity.LOOSE: 0.85}

MIN_OUTLINE_MATCH = 0.7
"""兩張照片的輪廓內積低於這個值就不可能相似。"""

# 照片已經平行處理，OpenCV 再各自分出執行緒只會互相爭搶。
cv2.setNumThreads(1)

_OUTLINE_SIDE = 12
_PICTURE_SIDE = 384
MAX_ASPECT_DIFFERENCE = 0.03

# 對齊只修正手持連拍的晃動，超過這個範圍就是不同的構圖。
_MAX_SHIFT = 0.05
_MAX_DISTORTION = 0.04

_WINDOW = 9
_TOLERATED_OFFSET = 2
_MAX_MISMATCHED_SHARE = 0.002
_SAME_FACE_OVERLAP = 0.5
_MIN_COMPARED_SHARE = 0.3
# 局部對比低於這個值的區域（例如天空）視為沒有結構，雜訊不影響結果。
_FLAT_CONTRAST = 6
# 調色會改變對比，因此只有對比相差到一邊幾乎沒有內容時才算不同。
_NOISE_CONTRAST = 3
_MIN_CONTRAST_RATIO = 0.3

# 以格子的平均色彩比較色調，數值為 Lab 色差。重新壓縮、縮小與連拍都在 2 以下，明顯的調色在 4 以上，淡的暗角約 3。
_TONE_CELLS = (8, 8)
_MIN_TONE_DIFFERENCE = 2.5
# 連拍時自動曝光的差異不算調色，超過這個比例才算。
_MAX_EXPOSURE_RATIO = 1.15
# 接近灰階的照片轉成黑白時色差很小，改看是否只有其中一張完全沒有彩度。
_NO_CHROMA = 0.2
_VISIBLE_CHROMA = 2


def make_outline(gray: np.ndarray) -> bytes:
    """極小而且去除明暗差異的畫面，只用來快速找出可能相似的照片。"""
    small = cv2.resize(gray, (_OUTLINE_SIDE, _OUTLINE_SIDE), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    detail = small - cv2.GaussianBlur(small, (0, 0), 2.5)
    detail /= np.sqrt(cv2.GaussianBlur(detail**2, (0, 0), 2.5) + 25)
    detail -= detail.mean()
    return (detail / (np.linalg.norm(detail) + 1e-6)).astype(np.float16).tobytes()


def load_outline(outline: bytes) -> np.ndarray:
    """還原成單位向量，兩個輪廓的內積越接近 1 越相似。"""
    return np.frombuffer(outline, np.float16).astype(np.float32)


@dataclass(frozen=True)
class StoredPicture:
    """縮小到足以確認是否相似的彩色畫面，存放在快取中。"""

    image: bytes
    faces: bytes


def make_picture(image: np.ndarray) -> StoredPicture:
    """image 為 BGR。"""
    height, width = image.shape[:2]
    scale = _PICTURE_SIDE / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    return StoredPicture(encoded.tobytes(), find_faces(small).tobytes())


@dataclass(frozen=True)
class Picture:
    """比對用的畫面。"""

    gray: np.ndarray
    faces: np.ndarray
    """每列是一張臉的左、上、右、下，以畫面的寬高為 1。"""
    encoded: bytes
    """壓縮過的彩色畫面，需要比較色調時才解開。"""


def load_picture(stored: StoredPicture) -> Picture:
    gray = cv2.imdecode(np.frombuffer(stored.image, np.uint8), cv2.IMREAD_GRAYSCALE)
    # 稍微模糊以減少雜訊與壓縮痕跡的影響。
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    faces = np.frombuffer(stored.faces, np.float32).reshape(-1, 4)
    return Picture(gray, faces, stored.image)


def are_similar(a: Picture, b: Picture, similarity: Similarity) -> bool:
    """畫面中幾乎每個位置的結構都吻合才算相似。

    不看整體的平均，因為換姿勢或文件換了幾行字都只影響一小塊畫面。
    """
    first, second = a.gray, b.gray
    height, width = first.shape
    if abs(width / height / (second.shape[1] / second.shape[0]) - 1) > MAX_ASPECT_DIFFERENCE:
        return False
    second = cv2.resize(second, (width, height), interpolation=cv2.INTER_AREA)
    compared = _find_compared_area(a, b)
    allowed = compared.sum() * _MAX_MISMATCHED_SHARE
    minimum = _MIN_MATCH[similarity]

    # 縮小版與重新壓縮版不必對齊就會吻合。
    mismatched = compared & (_compare_structure(first, second) < minimum)
    if mismatched.sum() <= allowed:
        return bool(compared.any())  # 極端狹長的畫面縮小後沒有內容可以比對

    if (motion := _find_motion(first, second)) is not None:
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(
            second, motion, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE
        )
        mismatched_after = compared & (_compare_structure(first, aligned) < minimum)
        # 對齊偶爾會失準，此時維持原樣。
        if mismatched_after.sum() < mismatched.sum():
            second, mismatched = aligned, mismatched_after
        if mismatched.sum() <= allowed:
            return True

    # 對齊後仍可能有些微的位移，允許每個位置在附近找到吻合的內容。只需處理還不吻合的範圍。
    rows, columns = (np.flatnonzero(mismatched.any(axis)) for axis in (1, 0))
    margin = _WINDOW + _TOLERATED_OFFSET
    area = np.s_[
        max(0, rows[0] - margin) : rows[-1] + margin + 1,
        max(0, columns[0] - margin) : columns[-1] + margin + 1,
    ]
    first, second, mismatched = first[area], second[area], mismatched[area]
    offsets = (0, -_TOLERATED_OFFSET, _TOLERATED_OFFSET)
    for offset in list(itertools.product(offsets, offsets))[1:]:  # 第一個是沒有位移，已經比過
        mismatched &= _compare_structure(first, np.roll(second, offset, (0, 1))) < minimum
        if mismatched.sum() <= allowed:
            return True
    return False


def _find_compared_area(a: Picture, b: Picture) -> np.ndarray:
    height, width = a.gray.shape
    # 鏡頭晃動時，畫面邊緣的內容本來就不同。
    edge = round(0.03 * _PICTURE_SIDE)
    compared = np.zeros((height, width), bool)
    compared[edge:-edge, edge:-edge] = True
    outside_faces = compared & ~_find_shared_faces(a.faces, b.faces, (height, width))
    # 臉幾乎佔滿畫面時，其他部分不足以判斷，改為比對整個畫面。
    enough = outside_faces.sum() >= _MIN_COMPARED_SHARE * compared.sum()
    return outside_faces if enough else compared


def _find_shared_faces(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """兩張照片在同一位置都有臉的範圍。

    這個範圍不比對，連拍時眨眼或表情改變才仍算相似。
    """
    height, width = shape
    shared = np.zeros(shape, bool)
    for first in a:
        for second in b:
            overlap = np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2])
            if overlap.min() <= 0:
                continue
            areas = np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2])
            if overlap.prod() >= _SAME_FACE_OVERLAP * (areas - overlap.prod()):
                left, top = np.minimum(first[:2], second[:2]).clip(0) * (width, height)
                right, bottom = np.maximum(first[2:], second[2:]) * (width, height)
                shared[int(top) : int(bottom) + 1, int(left) : int(right) + 1] = True
    return shared


def _find_motion(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """找出把 b 對齊到 a 的仿射轉換；無法對齊或移動過多時傳回 None。"""
    height, width = a.shape
    window = max(height, width) // 16 | 1

    def prepare(image: np.ndarray) -> np.ndarray:
        half = cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        mean, deviation = _local_statistics(half, window)
        normalized = (half - mean) / np.sqrt(deviation**2 + _FLAT_CONTRAST**2)
        return cv2.GaussianBlur(normalized, (0, 0), 1.2)

    try:
        _, motion = cv2.findTransformECC(
            prepare(a),
            prepare(b),
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3),
            None,
            5,
        )
    except cv2.error:  # 畫面差異太大或沒有內容，無法收斂
        return None
    motion[:, 2] *= 2
    distortion = np.abs(motion[:, :2] - np.eye(2)).max()
    shift = np.abs(motion[:, 2]).max() / max(height, width)
    return motion if distortion <= _MAX_DISTORTION and shift <= _MAX_SHIFT else None


def _compare_structure(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """每個位置附近的結構相關程度，-1 到 1。"""
    mean_a, deviation_a = _local_statistics(a, _WINDOW)
    mean_b, deviation_b = _local_statistics(b, _WINDOW)
    covariance = cv2.blur(a * b, (_WINDOW, _WINDOW)) - mean_a * mean_b
    flat = _FLAT_CONTRAST**2
    matched = (covariance + flat) / (deviation_a * deviation_b + flat)
    # 平坦的背景上多了或少了東西時沒有結構可以比較，要看對比是否懸殊。
    contrast = (np.minimum(deviation_a, deviation_b) + _NOISE_CONTRAST) / (
        np.maximum(deviation_a, deviation_b) + _NOISE_CONTRAST
    )
    return matched * np.minimum(contrast / _MIN_CONTRAST_RATIO, 1)


def _local_statistics(image: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """每個位置附近的平均與標準差。"""
    mean = cv2.blur(image, (window, window))
    variance = cv2.blur(image * image, (window, window)) - mean * mean
    return mean, np.sqrt(np.maximum(variance, 0))


def is_regraded(a: Picture, b: Picture) -> bool:
    """兩張相似的照片色彩或明暗是否明顯不同，也就是其中一張是另一張的調色版。"""
    first, second = (_decode_color(x, cv2.IMREAD_REDUCED_COLOR_4) for x in (a, b))
    height, width = first.shape[:2]
    second = cv2.resize(second, (width, height), interpolation=cv2.INTER_AREA)
    if not _differ_in_tone(first, second):
        return False
    # 晃動也會讓同一格的內容不同，對齊後仍不同才算。
    size = a.gray.shape[::-1]
    motion = _find_motion(a.gray, cv2.resize(b.gray, size, interpolation=cv2.INTER_AREA))
    if motion is None:
        return True
    motion[:, 2] *= width / size[0]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(
        second, motion, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )
    return _differ_in_tone(first, aligned)


def are_similar_after_regrading(a: Picture, b: Picture, similarity: Similarity) -> bool:
    """調色抹掉部分細節或改變色彩的明暗關係時，先把一張調成另一張的色調再比對。

    只套用整張畫面共用的調整，姿勢或內容不同的地方仍然不會吻合。
    """
    # 抹掉的細節無法還原，只能從原始照片調成調色版，但不知道哪一張才是原始照片。
    return are_similar(_match_tone(a, b), b, similarity) or are_similar(
        a, _match_tone(b, a), similarity
    )


def _decode_color(picture: Picture, flags: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(picture.encoded, np.uint8), flags).astype(np.float32)


def _differ_in_tone(a: np.ndarray, b: np.ndarray) -> bool:
    def average(image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, _TONE_CELLS, interpolation=cv2.INTER_AREA)

    ratio = np.median(average(a).mean(axis=2) / np.maximum(average(b).mean(axis=2), 1))
    exposure = float(np.clip(ratio, 1 / _MAX_EXPOSURE_RATIO, _MAX_EXPOSURE_RATIO))
    # 只調亮較暗的那張，兩張過曝的部分才會同樣是白色。
    a, b = np.minimum(a * max(1 / exposure, 1), 255), np.minimum(b * max(exposure, 1), 255)
    lab_a, lab_b = (cv2.cvtColor(average(x) / 255, cv2.COLOR_BGR2Lab) for x in (a, b))
    if np.linalg.norm(lab_a - lab_b, axis=2).mean() >= _MIN_TONE_DIFFERENCE:
        return True
    chroma = [np.linalg.norm(lab[..., 1:], axis=2).max() for lab in (lab_a, lab_b)]
    return bool(min(chroma) < _NO_CHROMA and max(chroma) > _VISIBLE_CHROMA)


def _match_tone(source: Picture, target: Picture) -> Picture:
    """把 source 調成 target 的色調：先混合各色版，再讓每個色版的明暗分布與 target 相同。"""
    color, goal = (_decode_color(x, cv2.IMREAD_COLOR) for x in (source, target))
    small, small_goal = (
        cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA).reshape(-1, 3) for x in (color, goal)
    )
    small = np.column_stack([small, np.ones(len(small), np.float32)])
    mix = np.linalg.lstsq(small, small_goal, rcond=1e-3)[0].T
    mixed = np.clip(np.rint(cv2.transform(color, mix)), 0, 255).astype(np.uint8)

    def cumulative(channel: np.ndarray) -> np.ndarray:
        return np.bincount(channel.ravel().astype(np.uint8), minlength=256).cumsum() / channel.size

    channels = [
        cv2.LUT(x, np.interp(cumulative(x), cumulative(y), np.arange(256)).astype(np.float32))
        for x, y in zip(cv2.split(mixed), cv2.split(goal))
    ]
    gray = cv2.cvtColor(cv2.merge(channels), cv2.COLOR_BGR2GRAY)
    return Picture(cv2.GaussianBlur(gray, (0, 0), 0.8), source.faces, source.encoded)
