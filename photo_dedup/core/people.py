"""找出主要人物，判斷是否閉眼與臉部是否清楚。

以 OpenCV 執行隨專案附上的 MediaPipe 模型，不使用會連網的 mediapipe 套件（見 ADR-0002）。
"""

import threading
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np

from .faces import detect_faces
from .quality import measure_face_sharpness

# 每張照片的多個模型各會印出一行無害的警告。
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

_MODELS = Path(__file__).parent / "face_models"
_DETECTION_SIDE = 1280
_MAIN_PERSON_SHARE = 0.5

# 以下門檻以公開照片與真實手機照片測得，寧可無法判斷，也不要把睜眼誤判成閉眼。
# 更小的臉（像素）在瞇眼笑時會被誤判為閉眼。
_MIN_FACE_WIDTH = 60
# 0 是正面，1 是鼻尖已到臉的邊緣。
_MAX_YAW = 0.9
# 眼窩比臉頰暗到這個比例以下時，視為戴著深色墨鏡。
_MIN_EYE_BRIGHTNESS = 0.35
# 較小的一眼的閉眼程度：自然眨眼大多在 0.54 以上，瞇眼笑或低頭但仍睜眼的大多在 0.52 以下。
_CLOSED = 0.53
# 介於兩者之間的分不出來，較小的一眼與兩眼平均都達到以下數值時視為可能閉眼。
_MAYBE_CLOSED = 0.40
_MAYBE_CLOSED_MEAN = 0.45

_LANDMARK_SIDE = 256
_LANDMARKS = 478
# 臉部關鍵點的編號由模型定義。
_NOSE_TIP, _FACE_RIGHT, _FACE_LEFT, _RIGHT_EYE_CORNER, _LEFT_EYE_CORNER = 1, 234, 454, 33, 263
_EYE_SOCKETS = (
    [226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25],
    [446, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255],
)
_SKIN = ([50, 205, 187, 123], [280, 425, 411, 352], [151, 108, 337, 9])
_BLINKS = [9, 10]
# 表情模型使用的關鍵點，順序與 MediaPipe 的 face_blendshapes_graph.cc 相同。
# fmt: off
_EXPRESSION_LANDMARKS = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249,
    251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
    317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
    474, 475, 476, 477,
]
# fmt: on

# 模型不能由多個執行緒共用。
_local = threading.local()


@dataclass(frozen=True)
class People:
    """主要人物的狀態。"""

    closed_eyes: int
    """閉眼的人數，無法判斷的不計入。"""
    maybe_closed_eyes: int
    """看起來可能閉眼，但也可能只是瞇眼或低頭的人數。"""
    too_small: int
    """臉太小而無法判斷是否閉眼的人數。"""
    face_sharpness: float | None
    """臉部有多清楚，沒有主要人物或臉太小時為 None。"""


class _Eyes(Enum):
    OPEN = auto()
    CLOSED = auto()
    MAYBE_CLOSED = auto()
    UNKNOWN = auto()


def analyze_people(image: np.ndarray) -> People:
    """image 為轉正後的 BGR，必須是原始解析度，縮小後看不出小臉是否閉眼。"""
    faces = _find_main_faces(image)
    eyes = [_judge_eyes(image, face) for face in faces]
    return People(
        eyes.count(_Eyes.CLOSED),
        eyes.count(_Eyes.MAYBE_CLOSED),
        int((faces[:, 2] < _MIN_FACE_WIDTH).sum()),
        measure_face_sharpness(image, faces[:, :4]),
    )


def _find_main_faces(image: np.ndarray) -> np.ndarray:
    """每列是一張臉的左、上、寬、高，以及右眼與左眼的位置。"""
    scale = min(1.0, _DETECTION_SIDE / max(image.shape[:2]))
    size = [max(1, round(side * scale)) for side in image.shape[1::-1]]
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    faces: list[np.ndarray] = []
    for face in detect_faces(small)[:, :8] / scale:
        center = face[:2] + face[2:4] / 2
        # 特寫時同一張臉可能重複偵測。
        if not any((f[:2] < center).all() and (center < f[:2] + f[2:4]).all() for f in faces):
            faces.append(face)
    found = np.array(faces, np.float32).reshape(-1, 8)
    return found[found[:, 2] >= _MAIN_PERSON_SHARE * found[:, 2].max(initial=0)]


def _judge_eyes(image: np.ndarray, face: np.ndarray) -> _Eyes:
    if face[2] < _MIN_FACE_WIDTH:
        return _Eyes.UNKNOWN
    landmark_model, expression_model = _get_models()
    x, y = face[6:8] - face[4:6]
    center = face[:2] + face[2:4] / 2
    points, _ = _find_landmarks(
        landmark_model, image, center, 1.5 * max(face[2:4]), np.arctan2(y, x)
    )
    # 依關鍵點重新裁切一次，角度與範圍更準。
    x, y = points[_LEFT_EYE_CORNER] - points[_RIGHT_EYE_CORNER]
    angle = np.arctan2(y, x)
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    turned = points @ turn.T
    low, high = turned.min(0), turned.max(0)
    points, presence = _find_landmarks(
        landmark_model, image, turn.T @ ((low + high) / 2), 1.5 * max(high - low), angle
    )
    across = points[_FACE_LEFT] - points[_FACE_RIGHT]
    yaw = 2 * np.dot(points[_NOSE_TIP] - points[_FACE_RIGHT], across) / np.dot(across, across) - 1
    if presence < 0 or abs(yaw) > _MAX_YAW:
        return _Eyes.UNKNOWN
    if _measure_eye_brightness(image, points) < _MIN_EYE_BRIGHTNESS:
        return _Eyes.UNKNOWN
    expression_model.setInput(points[_EXPRESSION_LANDMARKS][None].astype(np.float32))
    blinks = expression_model.forward().ravel()[_BLINKS]
    if blinks.min() >= _CLOSED:
        return _Eyes.CLOSED
    if blinks.min() >= _MAYBE_CLOSED and blinks.mean() >= _MAYBE_CLOSED_MEAN:
        return _Eyes.MAYBE_CLOSED
    return _Eyes.OPEN if blinks.max() < _MAYBE_CLOSED_MEAN else _Eyes.UNKNOWN


def _get_models() -> tuple[cv2.dnn.Net, cv2.dnn.Net]:
    if not hasattr(_local, "models"):
        # OpenCV 無法開啟路徑含有中文的檔案，因此先讀進記憶體。
        _local.models = tuple(
            cv2.dnn.readNetFromTFLite(np.frombuffer((_MODELS / name).read_bytes(), np.uint8))
            for name in ("face_landmarks_detector.tflite", "face_blendshapes.tflite")
        )
    return _local.models


def _find_landmarks(
    model: cv2.dnn.Net, image: np.ndarray, center: np.ndarray, size: float, angle: float
) -> tuple[np.ndarray, float]:
    """傳回每個關鍵點在 image 中的位置，以及確實有臉的程度（大於 0 才算有）。"""
    right = np.array([np.cos(angle), np.sin(angle)]) * size / 2
    down = np.array([-right[1], right[0]])
    side = _LANDMARK_SIDE
    crop = cv2.getAffineTransform(
        np.float32([center - right - down, center + right - down, center - right + down]),
        np.float32([[0, 0], [side, 0], [0, side]]),
    )
    flags = cv2.INTER_AREA if size > 2 * side else cv2.INTER_LINEAR
    face = cv2.warpAffine(
        image, crop, (side, side), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )
    model.setInput(cv2.dnn.blobFromImage(face, 1 / 255, swapRB=True))
    outputs = model.forward(model.getUnconnectedOutLayersNames())
    points = next(o for o in outputs if o.size == _LANDMARKS * 3).reshape(_LANDMARKS, 3)[:, :2]
    located = cv2.transform(points[None].astype(np.float32), cv2.invertAffineTransform(crop))[0]
    return located, float(outputs[1].item())


def _measure_eye_brightness(image: np.ndarray, points: np.ndarray) -> float:
    """眼窩相對於臉頰與額頭的亮度，取較亮的一眼。"""
    left, top = np.maximum(points.min(0).astype(int), 0)
    right, bottom = points.max(0).astype(int) + 1
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)

    def level(landmarks: list[int]) -> float:
        mask = np.zeros(gray.shape, np.uint8)
        outline = cv2.convexHull((points[landmarks] - (left, top)).astype(np.int32))
        cv2.fillConvexPoly(mask, outline, 1)
        return float(np.median(gray[mask > 0])) if mask.any() else 0.0

    return max(map(level, _EYE_SOCKETS)) / max(1.0, float(np.median([*map(level, _SKIN)])))
