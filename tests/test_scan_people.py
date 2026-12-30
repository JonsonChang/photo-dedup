"""有人物的照片：避開主要人物閉眼的照片，並以臉部判斷是否失焦。"""

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from photo_dedup.core import Similarity

from helpers import save_photo

NOON = datetime(2024, 5, 1, 12, 0, 0)

# blink2_open 中人物的範圍，以畫面的寬高為 1。
_OUTLINE = [
    (0.28, 0.08), (0.50, 0.08), (0.52, 0.47), (0.62, 0.64),
    (0.75, 0.92), (0.15, 0.94), (0.14, 0.64), (0.28, 0.47),
]
PERSON = cv2.fillConvexPoly(
    np.zeros((810, 1440, 1), np.uint8), np.int32(np.multiply(_OUTLINE, (1440, 810))), 1
).astype(bool)


def real(name):
    """公開授權的真實照片，來源見 photos/README.md。"""
    data = (Path(__file__).parent / "photos" / f"{name}.jpg").read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def members(result):
    """每個照片組的照片路徑與主要人物閉眼人數，保留照片在最前面。"""
    return [[(m.photo.path, m.closed_eyes) for m in group.members] for group in result.groups]


def blurred(result):
    return [m.photo.path for group in result.groups for m in group.members if m.is_blurred]


def defocused(pixels, radius):
    return cv2.GaussianBlur(pixels, (0, 0), radius)


def resized(pixels, scale):
    return cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("person", ["blink1", "blink2"])
def test_睜眼的照片優先於解析度與檔案較大的閉眼照片(scan, tmp_path, person):
    closed = save_photo(tmp_path / "a.jpg", real(f"{person}_closed"), taken_at=NOON)
    opened = save_photo(
        tmp_path / "b.jpg",
        resized(real(f"{person}_open"), 0.8),
        taken_at=NOON + timedelta(seconds=1),
    )
    assert closed.stat().st_size > opened.stat().st_size

    result = scan([tmp_path])

    assert members(result) == [[(opened, 0), (closed, 1)]]
    assert [m.preselected for m in result.groups[0].members] == [False, True]


@pytest.mark.parametrize(
    ("opened", "closed", "count"),
    [("group4_a_open", "group4_a_one_closed", 1), ("group4_b_open", "group4_b_two_closed", 2)],
)
def test_團體照中較小的臉也計入閉眼人數(scan, tmp_path, opened, closed, count):
    worse = save_photo(tmp_path / "a.jpg", real(closed), taken_at=NOON, quality=98)
    better = save_photo(tmp_path / "b.jpg", real(opened), taken_at=NOON, quality=80)

    assert members(scan([tmp_path])) == [[(better, 0), (worse, count)]]


def test_保留了可能閉眼的照片時不預設勾選睜眼的照片(scan, tmp_path):
    # 臉縮小後看不出是否確實閉眼，只能由檔案較大的優先。
    closed = save_photo(
        tmp_path / "a.jpg", resized(real("blink1_closed"), 0.75), taken_at=NOON, quality=92
    )
    opened = save_photo(
        tmp_path / "b.jpg", resized(real("blink1_open"), 0.75), taken_at=NOON, quality=88
    )

    result = scan([tmp_path])

    assert members(result) == [[(closed, 0), (opened, 0)]]
    assert [m.maybe_closed_eyes for m in result.groups[0].members] == [1, 0]
    assert [m.preselected for m in result.groups[0].members] == [False, False]


def test_其他人臉太小時仍不預設勾選可能閉眼人數較少的照片(scan, tmp_path):
    closed = save_photo(
        tmp_path / "a.jpg", resized(real("group4_b_two_closed"), 0.7), taken_at=NOON, quality=95
    )
    opened = save_photo(
        tmp_path / "b.jpg", resized(real("group4_b_open"), 0.7), taken_at=NOON, quality=88
    )

    result = scan([tmp_path])

    assert members(result) == [[(closed, 0), (opened, 0)]]
    assert [m.preselected for m in result.groups[0].members] == [False, False]


def test_整組都有人閉眼時依解析度保留(scan, tmp_path):
    large = save_photo(tmp_path / "a.jpg", real("blink2_closed"), taken_at=NOON)
    small = save_photo(tmp_path / "b.jpg", resized(real("blink2_closed"), 0.8), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(large, 1), (small, 1)]]


def test_稍微柔和但睜眼的照片優先於清楚但閉眼的照片(scan, tmp_path):
    closed = save_photo(tmp_path / "a.jpg", real("blink1_closed"), taken_at=NOON)
    softer = save_photo(tmp_path / "b.jpg", defocused(real("blink1_open"), 1.5), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[(softer, 0), (closed, 1)]]
    assert blurred(result) == []


def test_明顯失焦的照片即使睜眼也被淘汰(scan, tmp_path):
    closed = save_photo(tmp_path / "a.jpg", real("blink1_closed"), taken_at=NOON)
    opened = save_photo(tmp_path / "b.png", defocused(real("blink1_open"), 4), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[(closed, 1), (opened, 0)]]
    assert blurred(result) == [opened]


def test_背景的人閉眼不影響挑選(scan, tmp_path):
    closed = save_photo(tmp_path / "a.jpg", real("panels_small_closed"), taken_at=NOON, quality=98)
    opened = save_photo(tmp_path / "b.jpg", real("panels_open"), taken_at=NOON, quality=80)

    assert members(scan([tmp_path])) == [[(closed, 0), (opened, 0)]]


@pytest.mark.parametrize(
    "name",
    ["profile", "sunglasses", "small_faces", "portrait_open", "group4_a_open", "squint_smile"],
)
def test_側臉與墨鏡等無法判斷以及睜眼的照片不算閉眼(scan, tmp_path, name):
    large = save_photo(tmp_path / "a.jpg", real(name), taken_at=NOON)
    small = save_photo(tmp_path / "b.jpg", resized(real(name), 0.7), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(large, 0), (small, 0)]]


def test_臉太小而無法判斷時不算閉眼(scan, tmp_path):
    tiny = resized(real("blink1_closed"), 0.25)
    larger = save_photo(tmp_path / "a.jpg", tiny, taken_at=NOON)
    smaller = save_photo(tmp_path / "b.jpg", resized(tiny, 0.9), taken_at=NOON)

    assert members(scan([tmp_path])) == [[(larger, 0), (smaller, 0)]]


@pytest.mark.parametrize(
    ("name", "scale", "count"),
    [
        ("blink1_closed", 0.25, 1),
        ("group4_a_one_closed", 0.6, 1),
        ("group4_b_two_closed", 0.5, 2),
        ("group4_b_two_closed", 0.2, 2),
    ],
)
def test_閉眼照片的縮小版因臉太小而無法判斷時仍保留原始照片(scan, tmp_path, name, scale, count):
    small = save_photo(tmp_path / "a.jpg", resized(real(name), scale), taken_at=NOON)
    original = save_photo(tmp_path / "b.jpg", real(name), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[(original, count), (small, 0)]]
    # 無法確定縮小版是不是另一張睜眼的照片，由使用者決定。
    assert [m.preselected for m in result.groups[0].members] == [False, False]


@pytest.mark.parametrize("small_scale", [0.6, 0.9])
def test_同組有睜眼的照片時優先於閉眼的原始照片與它的縮小版(scan, tmp_path, small_scale):
    # 0.6 的縮小版臉太小而無法判斷，0.9 的可以判斷。
    closed = save_photo(tmp_path / "a.jpg", real("group4_b_two_closed"), taken_at=NOON)
    copy = save_photo(
        tmp_path / "b.jpg", resized(real("group4_b_two_closed"), small_scale), taken_at=NOON
    )
    opened = save_photo(tmp_path / "c.jpg", resized(real("group4_b_open"), 0.95), taken_at=NOON)

    group = members(scan([tmp_path]))

    assert len(group) == 1
    assert group[0][0] == (opened, 0)
    assert {path for path, _ in group[0]} == {closed, copy, opened}


def test_主要人物清楚但背景模糊的照片不算失焦(scan, tmp_path):
    photo = real("blink2_open")
    shallow = save_photo(
        tmp_path / "a.jpg", np.where(PERSON, photo, defocused(photo, 5)), taken_at=NOON
    )
    everything_sharp = save_photo(tmp_path / "b.jpg", resized(photo, 0.8), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[(shallow, 0), (everything_sharp, 0)]]
    assert blurred(result) == []


def test_背景清楚但主要人物模糊的照片算失焦(scan, tmp_path):
    photo = real("blink2_open")
    misfocused = save_photo(
        tmp_path / "a.jpg", np.where(PERSON, defocused(photo, 3.5), photo), taken_at=NOON
    )
    clear = save_photo(tmp_path / "b.jpg", resized(photo, 0.8), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[(clear, 0), (misfocused, 0)]]
    assert blurred(result) == [misfocused]


def test_直拍的照片依正確方向判斷閉眼(scan, tmp_path):
    def save_rotated(name, pixels):
        turned = cv2.rotate(pixels, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return save_photo(tmp_path / name, turned, taken_at=NOON, orientation=6)

    closed = save_rotated("a.jpg", real("blink1_closed"))
    opened = save_rotated("b.jpg", resized(real("blink1_open"), 0.8))

    assert members(scan([tmp_path])) == [[(opened, 0), (closed, 1)]]


def test_再次掃描沿用快取且閉眼判斷相同(scan, tmp_path):
    save_photo(tmp_path / "a.jpg", real("blink1_closed"), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", real("blink1_open"), taken_at=NOON)

    first, second = scan([tmp_path]), scan([tmp_path])

    assert (second.fully_read, second.from_cache) == (0, 2)
    assert sum(m.closed_eyes for m in second.groups[0].members) == 1
    assert second.groups == first.groups


def test_已在快取中但沒有分析過人物的照片在可能成組時補上分析(scan, tmp_path):
    # 沒有內嵌縮圖的照片第一次就整張讀取，但當時沒有相似的照片，不分析人物。
    closed = save_photo(tmp_path / "a.png", real("blink1_closed"), taken_at=NOON)
    assert scan([tmp_path]).groups == []
    opened = save_photo(tmp_path / "b.jpg", resized(real("blink1_open"), 0.8), taken_at=NOON)

    result = scan([tmp_path])

    assert result.fully_read == 2
    assert members(result) == [[(opened, 0), (closed, 1)]]


def test_連拍時人物微動的照片照常預設勾選(scan, tmp_path):
    for i, name in enumerate(["group4_a_open", "group4_b_open"]):
        save_photo(tmp_path / f"{i}.jpg", real(name), taken_at=NOON + timedelta(seconds=6 * i))

    (group,) = scan([tmp_path]).groups

    assert [member.preselected for member in group.members] == [False, True]


def test_連拍時只有轉頭也不成組(scan, tmp_path):
    for i, name in enumerate(["turn1", "turn2"]):
        save_photo(tmp_path / f"{i}.jpg", real(name), taken_at=NOON + timedelta(seconds=3 * i))

    assert scan([tmp_path], similarity=Similarity.LOOSE).groups == []
