"""判斷兩張照片是不是同一時刻的同一畫面。

只比較畫面的結構，不看亮度與色彩，因此調色版與原始照片也算相似，是否為調色版另外判斷。
"""

import itertools
from dataclasses import dataclass, replace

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
PICTURE_SIDE = 384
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
# 細節量相差超過這個倍數時，視為其中一張失焦或晃動。
_BLUR_DIFFERENCE = 1.25
_BLUR_LEVELS = (0.5, 0.8, 1.1, 1.5, 2.0, 2.6, 3.4)
# 模糊也會抹掉真正的差異，因此模糊後才比對時要求更高的吻合度。
_BLURRED_EXTRA_MATCH = 0.04

MAX_BURST_SECONDS = 10
"""拍攝時間相差在這個秒數以內，才可能是同一次連拍。"""

# 連拍的門檻：順著動作對齊後，最不吻合的一小塊仍不吻合的比例。以真實連拍與換姿勢的畫面訂出，
# 真實的換姿勢大多在 0.8 以上，只轉頭而身體沒動的一組為 0.49；合成場景中很小的人物換手勢最低 0.45。
_MAX_CHANGE = {Similarity.STRICT: 0.30, Similarity.STANDARD: 0.42, Similarity.LOOSE: 0.44}
_CHANGE_WINDOW = 17
# 色差（Lab）在前者以下視為相同，到後者視為完全不同。
_SAME_COLOR, _DIFFERENT_COLOR = 8, 25
# 同一種底色佔畫面的比例。佔滿畫面的淺色文件在 0.55 以上，拍得較小或深色的多在 0.18 到 0.36，真實連拍的中位數約 0.15。
# 超過前者視為文件或螢幕截圖，超過後者則分不出來。
_DOCUMENT_SHARE = 0.36
_MAYBE_DOCUMENT_SHARE = 0.20

# 整體色調的差異達到這個值就是調色版。重新壓縮與縮小在 1.3 以下，真實連拍在 0.9 以下，淡的暗角約 1.5 到 3，其他調色大多在 3 以上。
_MIN_TONE_DIFFERENCE = 1.5
# 連拍時自動曝光的差異不算調色，超過這個比例才算。
_MAX_EXPOSURE_RATIO = 1.15
# 接近灰階的照片轉成黑白時差異很小，改看是否只有其中一張完全沒有彩度。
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
    scale = PICTURE_SIDE / max(height, width)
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
    """壓縮過的彩色畫面，需要比較色彩時才解開。"""


def load_picture(stored: StoredPicture) -> Picture:
    gray = cv2.imdecode(np.frombuffer(stored.image, np.uint8), cv2.IMREAD_GRAYSCALE)
    # 稍微模糊以減少雜訊與壓縮痕跡的影響。
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    faces = np.frombuffer(stored.faces, np.float32).reshape(-1, 4)
    return Picture(gray, faces, stored.image)


def are_similar(a: Picture, b: Picture, similarity: Similarity) -> bool:
    """畫面中幾乎每個位置的結構都吻合才算相似。

    不看整體的平均，因為換姿勢或文件換了幾行字都只影響一小塊畫面。
    其中一張失焦時，把清楚的那張模糊到相同程度再比對，失焦的照片才能與清楚的照片成組。
    """
    first, second = a.gray, b.gray
    height, width = first.shape
    if abs(width / height / (second.shape[1] / second.shape[0]) - 1) > MAX_ASPECT_DIFFERENCE:
        return False
    second = cv2.resize(second, (width, height), interpolation=cv2.INTER_AREA)
    compared = _find_compared_area(a, b)
    minimum = _MIN_MATCH[similarity]
    if _is_matched(first, second, compared, minimum):
        return True
    equally_blurred = _match_blur(first, second)
    return equally_blurred is not None and _is_matched(
        *equally_blurred, compared, minimum + _BLURRED_EXTRA_MATCH
    )


def are_burst_shots(a: Picture, b: Picture, similarity: Similarity) -> bool:
    """兩張幾乎同時拍攝的照片，是否只差在鏡頭晃動與人物自然的微動。

    允許畫面各處各自移動一點，再找出最不吻合的一小塊。換了姿勢或有人進出時，總有一塊畫面無論怎麼移動都不會吻合。
    只能用在拍攝時間相近的照片。
    """
    # 文件換了幾行字時只有零星的筆畫不同，會被當成微動，因此只接受拍到人的照片，而且排除含有大頭貼的截圖。
    if any(not len(x.faces) or _measure_background(x.gray) > _DOCUMENT_SHARE for x in (a, b)):
        return False
    height, width = a.gray.shape
    size = width, height
    first = a.gray, _even_out_light(a.gray), _decode_lab(a, size)
    gray = cv2.resize(b.gray, size, interpolation=cv2.INTER_AREA)
    second = gray, _even_out_light(gray), _decode_lab(b, size)
    compared = _find_compared_area(a, b)
    # 只出現在其中一張的東西，反過來比對才看得出來。
    return all(
        _measure_change(*pair, compared) <= _MAX_CHANGE[similarity]
        for pair in ((first, second), (second, first))
    )


def may_show_document(a: Picture, b: Picture) -> bool:
    """兩張之中是否有一張可能是螢幕截圖或拍下來的文件。"""
    return any(_measure_background(x.gray) > _MAYBE_DOCUMENT_SHARE for x in (a, b))


def _measure_background(gray: np.ndarray) -> float:
    """同一種底色最多佔畫面多少比例，文件與螢幕截圖的比例很高。"""
    height, width = gray.shape
    # 拍下來的文件光線不均，以附近的中位數當作底色受到的光線並除去，深色與淺色的底都適用。
    size = max(1, width // 4), max(1, height // 4)
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
    light = cv2.GaussianBlur(cv2.medianBlur(small, 9).astype(np.float32), (0, 0), 3)
    evened = gray / np.maximum(cv2.resize(light, (width, height)), 8) * 160
    # 文件四周可能還有桌面，因此也分別看畫面的各個部分。
    part_height, part_width = height * 2 // 3, width * 2 // 3
    parts = [
        evened[top : top + part_height, left : left + part_width]
        for top in (0, height // 6, height // 3)
        for left in (0, width // 6, width // 3)
    ]
    return max(_measure_one_tone(gray, 2), *(_measure_one_tone(part, 4) for part in parts))


def _measure_one_tone(gray: np.ndarray, tolerance: int) -> float:
    """最常見的灰階（前後各 tolerance 階）佔的比例。"""
    counts = np.bincount(gray.clip(0, 255).astype(np.uint8).ravel(), minlength=256)
    return float(np.convolve(counts, np.ones(2 * tolerance + 1), "same").max() / gray.size)


def _measure_change(
    a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...], compared: np.ndarray
) -> float:
    """把 b 的每個位置移到 a 中對應的位置後，最不吻合的一小塊有多少比例不同，0 到 1。

    a 與 b 各是灰階、去除明暗差異的灰階與 Lab 色彩，大小相同。
    """
    (gray, texture, color), (other_gray, other_texture, other_color) = a, b
    height, width = gray.shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow.setFinestScale(1)  # 預設只算到四分之一大小，跟不上手與手臂的微動
    flow.setVariationalRefinementIterations(0)  # 對結果幾乎沒有影響，省去一半時間
    motion = flow.calc(texture, other_texture, None)
    rows, columns = np.indices((height, width), np.float32)
    source_x, source_y = columns + motion[..., 0], rows + motion[..., 1]

    def follow(image: np.ndarray) -> np.ndarray:
        return cv2.remap(
            image, source_x, source_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    margin = _WINDOW // 2
    compared = compared & (source_x >= margin) & (source_x < width - margin)
    compared &= (source_y >= margin) & (source_y < height - margin)
    difference = follow(other_color) - color
    sample = difference[::4, ::4][compared[::4, ::4]]
    if not len(sample):
        return 1
    # 自動曝光與白平衡會讓整張畫面的色彩一起改變。
    difference -= np.median(sample, axis=0)
    difference[..., 0] /= 2
    distance = np.sqrt((difference**2).sum(axis=2))
    change = np.clip(1 - _compare_structure(gray, follow(other_gray)), 0, 1)
    change += np.clip((distance - _SAME_COLOR) / (_DIFFERENT_COLOR - _SAME_COLOR), 0, 1)
    change = np.where(compared, np.minimum(change, 1), 0).astype(np.float32)
    window = (_CHANGE_WINDOW, _CHANGE_WINDOW)
    return float(cv2.blur(change, window, borderType=cv2.BORDER_CONSTANT).max())


def _even_out_light(gray: np.ndarray) -> np.ndarray:
    """去除明暗差異，只留下可以用來追蹤移動的紋理。"""
    mean, deviation = _local_statistics(gray, 25)
    texture = (gray - mean) / np.sqrt(deviation**2 + _FLAT_CONTRAST**2)
    return np.clip(128 + 48 * texture, 0, 255).astype(np.uint8)


def _decode_lab(picture: Picture, size: tuple[int, int]) -> np.ndarray:
    color = cv2.imdecode(np.frombuffer(picture.encoded, np.uint8), cv2.IMREAD_COLOR)
    color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
    color = cv2.GaussianBlur(color, (0, 0), 1.5).astype(np.float32) / 255
    return cv2.cvtColor(color, cv2.COLOR_BGR2Lab)


def _match_blur(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """把較清楚的畫面模糊到與另一張相同；兩張原本就差不多時傳回 None。"""
    detail_a, detail_b = _measure_detail(a), _measure_detail(b)
    less = min(detail_a, detail_b)
    if max(detail_a, detail_b) < _BLUR_DIFFERENCE * less:
        return None
    sharper = a if detail_a > detail_b else b
    blurred = min(
        (cv2.GaussianBlur(sharper, (0, 0), level) for level in _BLUR_LEVELS),
        key=lambda image: abs(np.log(_measure_detail(image) / less)),
    )
    return (blurred, b) if sharper is a else (a, blurred)


def _measure_detail(image: np.ndarray) -> float:
    """細節相對於較粗結構的比例，不受亮度與對比影響。"""
    fine = cv2.GaussianBlur(image, (0, 0), 1)
    coarse = cv2.GaussianBlur(image, (0, 0), 4)
    return float(cv2.absdiff(image, fine).mean() / (cv2.absdiff(fine, coarse).mean() + 0.5)) + 1e-3


def _is_matched(
    first: np.ndarray, second: np.ndarray, compared: np.ndarray, minimum: float
) -> bool:
    height, width = first.shape
    allowed = compared.sum() * _MAX_MISMATCHED_SHARE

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
    edge = round(0.03 * PICTURE_SIDE)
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
    """兩張相似的照片色彩或明暗是否明顯不同，也就是其中一張是另一張的調色版。

    只比較整張畫面的平均，因此不受晃動與人物移動影響。
    """
    first, second = (
        cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
        for image in (_decode_color(x, cv2.IMREAD_REDUCED_COLOR_4) for x in (a, b))
    )
    ratio = first.mean() / max(second.mean(), 1)
    exposure = float(np.clip(ratio, 1 / _MAX_EXPOSURE_RATIO, _MAX_EXPOSURE_RATIO))
    # 只調亮較暗的那張，兩張過曝的部分才會同樣是白色。
    first, second = first * max(1 / exposure, 1), second * max(exposure, 1)
    tones, chromas = [], []
    for image in (first, second):
        lab = cv2.cvtColor(np.minimum(image, 255) / 255, cv2.COLOR_BGR2Lab)
        chroma = np.linalg.norm(lab[..., 1:], axis=2)
        tones.append(np.array([*lab.mean(axis=(0, 1)), chroma.mean(), lab[..., 0].std()]))
        chromas.append(chroma.max())
    return bool(
        np.linalg.norm(tones[0] - tones[1]) >= _MIN_TONE_DIFFERENCE
        or (min(chromas) < _NO_CHROMA and max(chromas) > _VISIBLE_CHROMA)
    )


def are_similar_after_regrading(a: Picture, b: Picture, similarity: Similarity) -> bool:
    """調色抹掉部分細節或改變色彩的明暗關係時，先把一張調成另一張的色調再比對。

    只套用整張畫面共用的調整，姿勢或內容不同的地方仍然不會吻合。
    """
    # 抹掉的細節無法還原，只能從原始照片調成調色版，但不知道哪一張才是原始照片。
    return any(
        are_similar(*_equalize_contrast(_match_tone(source, target), target, source), similarity)
        for source, target in ((a, b), (b, a))
    )


def _equalize_contrast(a: Picture, b: Picture, original: Picture) -> tuple[Picture, Picture]:
    """調色版對比很低時，把兩張的對比一起拉回原始照片的程度，否則真正的差異也會淡到看不出來。"""
    gain = max(1, original.gray.std() / max(b.gray.std(), 1))
    return replace(a, gray=a.gray * gain), replace(b, gray=b.gray * gain)


def _decode_color(picture: Picture, flags: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(picture.encoded, np.uint8), flags).astype(np.float32)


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
