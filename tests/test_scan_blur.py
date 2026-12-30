from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from helpers import copy_photo, save_photo
from scenes import document, scene

NOON = datetime(2024, 5, 1, 12, 0, 0)


def members(result):
    """每個照片組的照片路徑與是否標示失焦，保留照片在最前面。"""
    return [[(m.photo.path, m.is_blurred) for m in group.members] for group in result.groups]


def resized(pixels, width):
    height = round(pixels.shape[0] * width / pixels.shape[1])
    return cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)


def defocused(pixels, radius=4):
    return cv2.GaussianBlur(pixels, (0, 0), radius)


def shaken(pixels, length=11, angle=0):
    """鏡頭往 angle 度的方向晃動 length 像素。"""
    trail = np.zeros((length, length), np.float32)
    trail[length // 2] = 1
    turn = cv2.getRotationMatrix2D((length // 2, length // 2), angle, 1)
    trail = cv2.warpAffine(trail, turn, (length, length))
    return cv2.filter2D(pixels, -1, trail / trail.sum())


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize(
    "spoil", [defocused, shaken, lambda pixels: shaken(pixels, angle=90)], ids=["失焦", "橫晃", "直晃"]
)
def test_明顯失焦或晃動的照片即使解析度與檔案較大也被淘汰(scan, tmp_path, seed, spoil):
    sharp = scene(seed, arms=(20, 20))
    blurred = save_photo(tmp_path / "a.png", spoil(sharp), taken_at=NOON)
    clear = save_photo(
        tmp_path / "b.jpg", resized(sharp, 1000), taken_at=NOON + timedelta(seconds=1)
    )
    assert blurred.stat().st_size > clear.stat().st_size

    result = scan([tmp_path])

    assert members(result) == [[(clear, False), (blurred, True)]]
    assert [m.preselected for m in result.groups[0].members] == [False, True]


def test_整組都柔和時不標示失焦並依解析度保留(scan, tmp_path):
    # 濃霧：畫面柔和而且對比很低。
    foggy = (defocused(scene(1).astype(np.float32), 4) * 0.3 + 150).astype(np.uint8)
    large = save_photo(tmp_path / "a.jpg", foggy, taken_at=NOON)
    small = save_photo(tmp_path / "b.jpg", resized(foggy, 800), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(large, False), (small, False)]]


def test_失焦照片的縮小版不會因為尺寸小而顯得清楚(scan, tmp_path):
    blurred = save_photo(tmp_path / "a.jpg", defocused(scene(1)), taken_at=NOON)
    small = save_photo(tmp_path / "b.png", resized(defocused(scene(1)), 600), taken_at=NOON)
    clear = save_photo(tmp_path / "c.jpg", resized(scene(1), 600), taken_at=NOON, quality=70)
    assert small.stat().st_size > clear.stat().st_size

    assert members(scan([tmp_path])) == [[(clear, False), (blurred, True), (small, True)]]


def test_縮小版不算失焦也不會勝過原始照片(scan, tmp_path):
    original = save_photo(tmp_path / "a.jpg", scene(1), quality=60)
    small = save_photo(tmp_path / "b.png", resized(scene(1), 400))
    assert small.stat().st_size > original.stat().st_size

    assert members(scan([tmp_path])) == [[(original, False), (small, False)]]


def test_背景模糊但主體清楚的照片不算失焦(scan, tmp_path):
    sharp = scene(1)
    rows, columns = np.mgrid[-1 : 1 : sharp.shape[0] * 1j, -1 : 1 : sharp.shape[1] * 1j]
    background = np.clip((rows**2 + columns**2 - 0.25) * 6, 0, 1)[..., None]
    shallow = (sharp * (1 - background) + defocused(sharp, 3) * background).astype(np.uint8)
    large = save_photo(tmp_path / "a.jpg", shallow, taken_at=NOON)
    everything_sharp = save_photo(tmp_path / "b.jpg", resized(sharp, 1000), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(large, False), (everything_sharp, False)]]


def test_沒有明顯失焦時解析度優先於清晰度(scan, tmp_path):
    softer = save_photo(tmp_path / "a.jpg", defocused(scene(1), 1), taken_at=NOON)
    sharper = save_photo(tmp_path / "b.jpg", resized(scene(1), 1100), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(softer, False), (sharper, False)]]


def test_解析度相同時清晰度優先於檔案大小(scan, tmp_path):
    softer = save_photo(tmp_path / "a.png", defocused(scene(1), 1.2), taken_at=NOON)
    sharper = save_photo(tmp_path / "b.jpg", scene(1), taken_at=NOON, quality=70)
    assert softer.stat().st_size > sharper.stat().st_size

    assert members(scan([tmp_path])) == [[(sharper, False), (softer, False)]]


def test_清晰度沒有明顯差別時由檔案大小決定(scan, tmp_path):
    smaller = save_photo(tmp_path / "a.jpg", scene(1), taken_at=NOON, quality=70)
    larger = save_photo(tmp_path / "b.png", defocused(scene(1), 0.5), taken_at=NOON)
    assert larger.stat().st_size > smaller.stat().st_size

    assert members(scan([tmp_path])) == [[(larger, False), (smaller, False)]]


def test_整組都失焦時保留相對最清楚的一張(scan, tmp_path):
    worse = save_photo(tmp_path / "a.png", defocused(scene(1), 7), taken_at=NOON)
    better = save_photo(tmp_path / "b.jpg", resized(defocused(scene(1), 3), 1000), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(better, False), (worse, True)]]


def test_沒有相似對象的失焦照片不列出(scan, tmp_path):
    save_photo(tmp_path / "a.jpg", defocused(scene(1)), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", scene(2), taken_at=NOON)
    save_photo(tmp_path / "c.jpg", scene(1), taken_at=NOON + timedelta(days=1))

    assert scan([tmp_path]).groups == []


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_失焦的照片換了姿勢時不成組(scan, tmp_path, seed):
    save_photo(tmp_path / "a.jpg", scene(seed, arms=(20, 20)), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", defocused(scene(seed, arms=(20, 150))), taken_at=NOON)
    save_photo(tmp_path / "c.jpg", defocused(scene(seed, arms=(95, 95)), 3), taken_at=NOON)

    assert scan([tmp_path]).groups == []


def test_失焦的文件內容不同時不成組(scan, tmp_path):
    for seed, radius in enumerate([0.5, 2, 4]):
        save_photo(tmp_path / f"{seed}.jpg", defocused(document(seed), radius))

    assert scan([tmp_path]).groups == []


def test_失焦的照片在清楚的照片歸入其他組後自成一組(scan, tmp_path):
    # 拍攝時間相差 1 小時以上的彼此不相似，因此每張只和前後一張相似。
    def shot(name, pixels, minutes):
        return save_photo(tmp_path / name, pixels, taken_at=NOON + timedelta(minutes=minutes))

    clear = shot("a.jpg", resized(scene(1), 1100), 0)
    clear_small = shot("b.jpg", resized(scene(1), 1000), 50)
    blurred = shot("c.jpg", defocused(scene(1)), 100)
    blurred_small = shot("d.jpg", resized(defocused(scene(1)), 900), 150)

    assert members(scan([tmp_path])) == [
        [(clear, False), (clear_small, False)],
        [(blurred, False), (blurred_small, False)],
    ]


def test_再次掃描沿用快取且失焦判斷相同(scan, tmp_path):
    save_photo(tmp_path / "a.jpg", defocused(scene(1)), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", resized(scene(1), 1000), taken_at=NOON)

    first, second = scan([tmp_path]), scan([tmp_path])

    assert second.fully_read == 0
    assert [m.is_blurred for m in second.groups[0].members] == [False, True]
    assert second.groups == first.groups


def test_已確認要留的失焦照片不再列出且新照片加入時重新列出(scan, keep_all, tmp_path):
    blurred = save_photo(tmp_path / "a.jpg", defocused(scene(1)), taken_at=NOON)
    clear = save_photo(tmp_path / "b.jpg", resized(scene(1), 1000), taken_at=NOON)
    keep_all(scan([tmp_path]).groups[0])
    assert scan([tmp_path]).groups == []

    added = save_photo(tmp_path / "c.jpg", resized(scene(1), 800), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(clear, False), (blurred, True), (added, False)]]


def test_極端狹長的圖片仍可掃描(scan, tmp_path):
    line = save_photo(tmp_path / "a.png", resized(scene(1), 1200)[:2])
    copy = copy_photo(line, tmp_path / "b.png", mtime=2_000_000_000)

    assert members(scan([tmp_path])) == [[(line, False), (copy, False)]]
