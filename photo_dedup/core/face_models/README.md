# 臉部模型

模型都是原始檔案，沒有修改。

| 檔案 | 用途 | 來源 | 授權 |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 找出臉的位置 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT，見 `LICENSE-yunet.txt` |
| `face_landmarks_detector.tflite` | 找出臉部關鍵點 | MediaPipe [`face_landmarker.task`](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) 解壓縮 | Apache-2.0，見 `LICENSE-mediapipe.txt` |
| `face_blendshapes.tflite` | 由關鍵點判斷表情，包含閉眼 | 同上 | Apache-2.0，見 `LICENSE-mediapipe.txt` |
