"""找出畫面中的臉。模型隨專案附上，不連網。"""

import threading
from pathlib import Path

import cv2
import numpy as np

_MODEL = Path(__file__).parent / "face_models" / "face_detection_yunet_2023mar.onnx"
_MIN_CONFIDENCE = 0.6
_MAX_OVERLAP = 0.3
_MAX_FACES = 5000

# 偵測器不能由多個執行緒共用。
_local = threading.local()


def find_faces(image: np.ndarray) -> np.ndarray:
    """傳回畫面（BGR）中每張臉的左、上、右、下，以畫面的寬高為 1。"""
    height, width = image.shape[:2]
    detector = _get_detector()
    detector.setInputSize((width, height))
    _, found = detector.detect(image)
    if found is None:
        return np.empty((0, 4), np.float32)
    left, top, face_width, face_height = found[:, :4].T
    return np.stack(
        [left / width, top / height, (left + face_width) / width, (top + face_height) / height],
        axis=1,
        dtype=np.float32,
    )


def _get_detector() -> cv2.FaceDetectorYN:
    if not hasattr(_local, "detector"):
        # OpenCV 無法開啟路徑含有中文的檔案，因此先讀進記憶體。
        model = np.frombuffer(_MODEL.read_bytes(), np.uint8)
        _local.detector = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), _MIN_CONFIDENCE, _MAX_OVERLAP, _MAX_FACES
        )
    return _local.detector
