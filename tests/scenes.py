"""以程式繪製有細節的風景、人物與文件，用來測試相似照片的判斷。"""

from functools import cache

import cv2
import numpy as np

WIDTH, HEIGHT = 1200, 900


@cache
def _background(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    sky, ground = rng.integers(60, 230, (2, 3))
    horizon = int(HEIGHT * rng.uniform(0.45, 0.6))
    image[:] = sky + (ground - sky) * np.linspace(0, 1, HEIGHT)[:, None, None]
    image[horizon:] *= 0.6
    for _ in range(9):
        left, width, height = rng.integers((0, 80, 120), (WIDTH - 80, 280, 420)).tolist()
        color = rng.integers(40, 220, 3).tolist()
        cv2.rectangle(image, (left, horizon - height), (left + width, horizon + 30), color, -1)
        for x in range(left + 10, left + width - 20, 32):
            for y in range(horizon - height + 12, horizon, 36):
                cv2.rectangle(image, (x, y), (x + 14, y + 18), [c / 2 for c in color], -1)
    texture = np.zeros((HEIGHT, WIDTH), np.float32)
    for cells in (8, 24, 72, 216):
        coarse = rng.random((cells * 3 // 4, cells), dtype=np.float32)
        texture += cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC) / 4
    return np.clip(image * (0.6 + 0.8 * texture[..., None]), 0, 255).astype(np.uint8)


def scene(
    seed: int = 0,
    *,
    arms: tuple[float, float] | None = None,
    shift: tuple[float, float] = (0, 0),
    noise: int = 0,
) -> np.ndarray:
    """畫面由 seed 決定的風景照。

    arms 是人物雙臂相對於垂下位置的角度，不指定就沒有人物。
    shift 是鏡頭移動的像素數，noise 是感光雜訊的亂數種子。
    """
    image = _background(seed).copy()
    if arms:
        _draw_person(image, arms)
    if shift != (0, 0):
        move = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        image = cv2.warpAffine(image, move, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT)
    grain = np.random.default_rng(noise).normal(0, 3, image.shape)
    return np.clip(image + grain, 0, 255).astype(np.uint8)


def _draw_person(image: np.ndarray, arms: tuple[float, float]) -> None:
    x, feet, unit = WIDTH // 2, HEIGHT - 40, 65
    hip, neck = feet - 4 * unit, feet - 7 * unit
    for side in (-1, 1):
        cv2.line(image, (x, hip), (x + side * unit // 2, feet), (90, 50, 40), 45)
    cv2.line(image, (x, hip), (x, neck), (60, 60, 200), 100)
    for side, angle in zip((-1, 1), np.deg2rad(arms)):
        hand = (int(x + side * np.sin(angle) * 3 * unit), int(neck + np.cos(angle) * 3 * unit))
        cv2.line(image, (x + side * 40, neck), hand, (60, 60, 200), 36)
    cv2.ellipse(image, (x, neck - 55), (38, 50), 0, 0, 360, (150, 180, 225), -1)


def draw_face(image: np.ndarray, center: tuple[int, int], *, eyes_open: bool, smile: bool) -> None:
    """畫出偵測得到的臉，不是真人。"""
    x, y = center
    hair, skin, line = (30, 40, 60), (150, 180, 225), (40, 50, 70)
    cv2.ellipse(image, (x, y - 25), (129, 168), 0, 0, 360, hair, -1, cv2.LINE_AA)
    cv2.rectangle(image, (x - 50, y + 75), (x + 50, y + 225), (135, 165, 210), -1)
    cv2.ellipse(image, (x, y), (108, 150), 0, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.ellipse(image, (x, y - 112), (108, 60), 0, 180, 360, hair, -1, cv2.LINE_AA)
    for eye in (x - 45, x + 45):
        cv2.ellipse(image, (eye, y - 48), (25, 9), 0, 180, 360, line, 6, cv2.LINE_AA)
        if eyes_open:
            cv2.ellipse(image, (eye, y - 18), (22, 12), 0, 0, 360, (245, 245, 245), -1, cv2.LINE_AA)
            cv2.circle(image, (eye, y - 18), 10, line, -1, cv2.LINE_AA)
        else:
            cv2.ellipse(image, (eye, y - 18), (21, 8), 0, 0, 180, line, 6, cv2.LINE_AA)
    cv2.ellipse(image, (x, y + 30), (15, 9), 0, 0, 180, (100, 130, 180), 6, cv2.LINE_AA)
    mouth = (42, 24) if smile else (42, 10)
    cv2.ellipse(image, (x, y + 75), mouth, 0, 0, 180, (80, 80, 190), -1, cv2.LINE_AA)


def document(seed: int, *, title: str = "Quarterly report", lines: int = 22) -> np.ndarray:
    """標題與版面固定、內文由 seed 決定的文件。"""
    rng = np.random.default_rng(seed)
    page = np.full((HEIGHT, WIDTH, 3), 250, np.uint8)
    cv2.rectangle(page, (0, 0), (WIDTH, 90), (140, 70, 20), -1)
    cv2.putText(page, title, (50, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
    for line in range(lines):
        words = ("".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), rng.integers(2, 10))) for _ in range(9))
        cv2.putText(
            page, " ".join(words), (50, 150 + line * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA
        )
    return page
