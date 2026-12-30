from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from photo_dedup.core import GroupSelection, Similarity

from helpers import copy_photo, save_photo
from scenes import document, scene

NOON = datetime(2024, 5, 1, 12, 0, 0)


def black_and_white(pixels, weights=(0.2, 0.4, 0.4)):
    return np.repeat((pixels @ np.array(weights))[..., None], 3, axis=2)


def vignette(pixels):
    height, width = pixels.shape[:2]
    y, x = np.mgrid[-1 : 1 : height * 1j, -1 : 1 : width * 1j]
    return pixels * (1 - 0.3 * (x * x + y * y))[..., None]


GRADES = {
    "黑白": black_and_white,
    "偏紅的黑白濾鏡": lambda p: black_and_white(p, (0.1, 0.3, 0.6)),
    "懷舊": lambda p: black_and_white(p) * (0.7, 0.9, 1.1),
    "暖色": lambda p: p * (0.8, 1, 1.15),
    "加強對比": lambda p: 255 / (1 + np.exp(-(p - 128.0) / 28)),
    "高飽和": lambda p: p + 0.7 * (p - p.mean(axis=2, keepdims=True)),
    "褪色": lambda p: p * 0.55 + 80,
    "變暗": lambda p: p * 0.6,
    "變亮": lambda p: 255 * (p / 255) ** 0.5,
    "暗角": vignette,
}


def regrade(pixels, grade):
    return np.clip(GRADES[grade](pixels.astype(np.float64)), 0, 255).astype(np.uint8)


def flags(result):
    """每張照片是否標示為調色版、是否預設勾選。"""
    (group,) = result.groups
    return {m.photo.path: (m.is_regraded, m.preselected) for m in group.members}


@pytest.mark.parametrize("seed", [1, 3])
@pytest.mark.parametrize("grade", GRADES)
def test_調色版與原始照片成組但不預設勾選(scan, tmp_path, grade, seed):
    original = save_photo(tmp_path / "a.jpg", scene(seed), taken_at=NOON, quality=95)
    # 解析度略低，才能確定保留的是原始照片。
    smaller = cv2.resize(regrade(scene(seed), grade), (1000, 750), interpolation=cv2.INTER_AREA)
    regraded = save_photo(tmp_path / "b.jpg", smaller, taken_at=NOON, quality=80)

    assert flags(scan([tmp_path])) == {original: (False, False), regraded: (True, False)}


def test_接近灰階的照片與它的黑白版也能分辨(scan, tmp_path):
    muted = cv2.addWeighted(scene(1), 0.2, black_and_white(scene(1)).astype(np.uint8), 0.8, 0)
    original = save_photo(tmp_path / "a.jpg", muted, quality=95)
    regraded = save_photo(tmp_path / "b.jpg", regrade(muted, "黑白"), quality=80)

    assert flags(scan([tmp_path])) == {original: (False, False), regraded: (True, False)}


def test_保留照片本身是調色版時不自動勾選原始照片(scan, tmp_path):
    original = save_photo(tmp_path / "a.jpg", cv2.resize(scene(1), (600, 450)))
    regraded = save_photo(tmp_path / "b.jpg", regrade(scene(1), "黑白"))

    assert flags(scan([tmp_path])) == {regraded: (False, False), original: (True, False)}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_重新壓縮與縮小造成的色差不算調色版(scan, tmp_path, seed):
    save_photo(tmp_path / "a.jpg", scene(seed), quality=95)
    small = cv2.resize(scene(seed), (600, 450), interpolation=cv2.INTER_AREA)
    versions = [
        save_photo(tmp_path / "b.jpg", scene(seed), quality=40),
        save_photo(tmp_path / "c.jpg", small, quality=60),
    ]

    found = flags(scan([tmp_path]))

    assert [found[path] for path in versions] == [(False, True)] * 2


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_連拍時曝光略有不同不算調色版(scan, tmp_path, seed):
    save_photo(tmp_path / "a.jpg", scene(seed), taken_at=NOON, quality=95)
    burst = []
    for i, (exposure, shift) in enumerate([(0.92, (7, -4)), (1.08, (-5, 6))], start=1):
        pixels = np.clip(scene(seed, shift=shift, noise=i) * exposure, 0, 255).astype(np.uint8)
        taken_at = NOON + timedelta(seconds=i)
        burst.append(save_photo(tmp_path / f"{i}.jpg", pixels, taken_at=taken_at, quality=85))

    found = flags(scan([tmp_path]))

    assert [found[path] for path in burst] == [(False, True)] * 2


def test_同組的其他照片照常勾選而調色版的每一份都不勾選(scan, tmp_path):
    original = save_photo(tmp_path / "a.jpg", scene(1), quality=95)
    original_copy = copy_photo(original, tmp_path / "副本" / "a.jpg", mtime=2_000_000_000)
    small = save_photo(tmp_path / "b.jpg", cv2.resize(scene(1), (600, 450)), quality=80)
    regraded = save_photo(tmp_path / "c.jpg", regrade(scene(1), "懷舊"), quality=80)
    regraded_copy = copy_photo(regraded, tmp_path / "副本" / "c.jpg", mtime=2_000_000_000)

    assert flags(scan([tmp_path])) == {
        original: (False, False),
        original_copy: (False, True),
        small: (False, True),
        regraded: (True, False),
        regraded_copy: (True, False),
    }


@pytest.mark.parametrize("grade", GRADES)
def test_換了姿勢或內容不同的調色版不成組(scan, tmp_path, grade):
    people, papers = tmp_path / "人物", tmp_path / "文件"
    save_photo(people / "a.jpg", scene(1, arms=(20, 20)), taken_at=NOON)
    save_photo(people / "b.jpg", regrade(scene(1, arms=(20, 150)), grade), taken_at=NOON)
    save_photo(papers / "a.png", document(1))
    save_photo(papers / "b.png", regrade(document(2), grade))

    assert scan([tmp_path], similarity=Similarity.LOOSE).groups == []


def test_手動勾選的調色版可以移走(scan, move, tmp_path):
    save_photo(tmp_path / "a.jpg", scene(1), quality=95)
    regraded = save_photo(tmp_path / "b.jpg", regrade(scene(1), "黑白"), quality=80)
    (group,) = scan([tmp_path]).groups

    result = move([GroupSelection(group, frozenset([regraded]))])

    assert [moved.photo.path for moved in result.moved] == [regraded]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_對比很低的調色版換了姿勢仍不成組(scan, tmp_path, seed):
    faded = scene(seed, arms=(20, 150)) * 0.3 + 120
    save_photo(tmp_path / "a.png", scene(seed, arms=(20, 20)))
    save_photo(tmp_path / "b.png", faded.astype(np.uint8))

    assert scan([tmp_path], similarity=Similarity.LOOSE).groups == []
