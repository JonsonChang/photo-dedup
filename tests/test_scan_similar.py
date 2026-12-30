import itertools
import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from photo_dedup.core import Similarity

from helpers import copy_photo, members, pad_to_same_size, resized, save_photo
from scenes import document, draw_face, scene

NOON = datetime(2024, 5, 1, 12, 0, 0)


def test_縮小並重新壓縮的照片與原始照片成組並保留原始照片(scan, tmp_path):
    original = save_photo(tmp_path / "原始.jpg", scene(1), taken_at=NOON)
    small = save_photo(
        tmp_path / "通訊軟體.jpg", resized(scene(1), 480), quality=60, thumbnail=False
    )
    save_photo(tmp_path / "其他.jpg", scene(2), taken_at=NOON)

    result = scan([tmp_path])

    assert members(result) == [[original, small]]
    group = result.groups[0]
    assert group.has_similar
    assert [m.is_keeper for m in group.members] == [True, False]
    assert [m.preselected for m in group.members] == [False, True]
    assert [m.is_similar for m in group.members] == [False, True]


@pytest.mark.parametrize("level", list(Similarity))
@pytest.mark.parametrize("quality", [40, 75])
def test_相同尺寸重新壓縮的照片在各種相似程度下都成組(scan, tmp_path, level, quality):
    original = save_photo(tmp_path / "a.jpg", scene(3, arms=(20, 20)), quality=95)
    again = save_photo(tmp_path / "b.jpg", scene(3, arms=(20, 20)), quality=quality)

    assert members(scan([tmp_path], similarity=level)) == [[original, again]]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_輕微位移的連拍成組(scan, tmp_path, seed):
    burst = [
        save_photo(
            tmp_path / f"{i}.jpg",
            scene(seed, arms=(20 + i, 21), shift=shift, noise=i),
            taken_at=NOON + timedelta(seconds=i),
        )
        for i, shift in enumerate([(0, 0), (7, -4), (-5, 6)])
    ]

    assert [set(group) for group in members(scan([tmp_path]))] == [set(burst)]


def portrait(seed, arms, *, shift=(0, 0), noise=0):
    """兩個人的合照，左邊的人看得到臉，右邊的人雙臂角度為 arms，不指定就沒有右邊的人。"""
    photo = scene(seed, arms=arms, shift=shift, noise=noise)
    draw_face(photo, (250 + shift[0], 380 + shift[1]), eyes_open=True, smile=False)
    return photo


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize(
    ("seconds_apart", "grouped"), [(1, True), (60, False), (None, False)]
)
def test_人物自然微動只有在連拍時才成組(scan, tmp_path, seed, seconds_apart, grouped):
    for i, (arms, shift) in enumerate([((20, 20), (0, 0)), ((25, 17), (25, -15))]):
        taken_at = seconds_apart and NOON + timedelta(seconds=i * seconds_apart)
        photo = portrait(seed, arms, shift=shift, noise=i)
        save_photo(tmp_path / f"{i}.jpg", photo, taken_at=taken_at)

    assert len(scan([tmp_path]).groups) == grouped


@pytest.mark.parametrize("level", list(Similarity))
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("arms", [(20, 150), (95, 95), None], ids=["舉手", "張開雙臂", "離開"])
@pytest.mark.parametrize("keeper", [0, 1])
def test_連拍時換姿勢或有人進出不成組(scan, tmp_path, level, seed, arms, keeper):
    for i, pose in enumerate([(20, 20), arms]):
        save_photo(
            tmp_path / f"{i}.jpg",
            portrait(seed, pose, noise=i),
            taken_at=NOON + timedelta(seconds=i),
            quality=95 if i == keeper else 60,
        )

    assert scan([tmp_path], similarity=level).groups == []


def photographed_form(answers, *, turn, darkest):
    """手持拍攝、貼有大頭照（畫出來的臉）的表單，光線由右往左變暗到 darkest。"""
    page = document(0, title="Employee record", lines=0)
    draw_face(page, (950, 370), eyes_open=True, smile=False)
    for row, (label, answer) in enumerate(zip(("Name", "ID", "Dept", "Phone"), answers)):
        for left, text in ((50, label), (230, answer)):
            cv2.putText(page, text, (left, 220 + row * 130), 0, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
    page = (page * np.linspace(darkest, 1, page.shape[1])[:, None]).astype(np.uint8)
    turned = cv2.getRotationMatrix2D((600, 450), turn, 1)
    return cv2.warpAffine(page, turned, (1200, 900), borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("level", list(Similarity))
@pytest.mark.parametrize("darkest", [0.5, 0.8])
@pytest.mark.parametrize(
    "answers", [("w7dk2m", "81wmnb", "xyn7kc", "u9vk7t"), ("cntk0f", "93pzpn", "ab58tr", "m2kd4h")]
)
def test_連續拍攝的表單版面相同但內容不同時不成組(scan, tmp_path, level, darkest, answers):
    first = photographed_form(("w7dk2m", "93pzpn", "xyn7kc", "u9vk7t"), turn=0, darkest=darkest)
    second = photographed_form(answers, turn=0.4, darkest=darkest)
    save_photo(tmp_path / "a.jpg", first, taken_at=NOON)
    save_photo(tmp_path / "b.jpg", second, taken_at=NOON + timedelta(seconds=3))

    assert scan([tmp_path], similarity=level).groups == []


@pytest.mark.parametrize("background", [0, 3, 5])
def test_分不出是連拍還是較小的螢幕畫面時成組但不預設勾選(scan, tmp_path, background):
    for i in range(2):
        letters = np.random.default_rng(i).choice(list("abcdefghkmnprstuvwxyz"), (10, 14))
        screen = np.full((900, 1200, 3), 45, np.uint8)
        draw_face(screen, (950, 370), eyes_open=True, smile=False)
        for row, text in enumerate(map("".join, letters)):
            cv2.putText(screen, text, (40, 120 + row * 74), 0, 1.3, (210, 210, 210), 2, cv2.LINE_AA)
        photo = scene(background, noise=i)
        photo[225:675, 300:900] = resized(screen, 600)
        save_photo(tmp_path / f"{i}.jpg", photo, taken_at=NOON + timedelta(seconds=3 * i))

    (group,) = scan([tmp_path]).groups

    assert not any(member.preselected for member in group.members)


@pytest.mark.parametrize("level", list(Similarity))
def test_連續擷取的畫面換了幾行字時不成組(scan, tmp_path, level):
    page = document(1)
    changed = page.copy()
    changed[400:470] = document(2)[400:470]
    save_photo(tmp_path / "a.jpg", page, taken_at=NOON)
    save_photo(tmp_path / "b.jpg", changed, taken_at=NOON + timedelta(seconds=2))

    assert scan([tmp_path], similarity=level).groups == []


@pytest.mark.parametrize("level", list(Similarity))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_同背景但換了姿勢的照片不成組(scan, tmp_path, seed, level):
    for i, arms in enumerate([(20, 20), (20, 150), (95, 95)]):
        taken_at = NOON + timedelta(seconds=5 * i)
        save_photo(tmp_path / f"{i}.jpg", scene(seed, arms=arms, noise=i), taken_at=taken_at)

    assert scan([tmp_path], similarity=level).groups == []


def test_連拍時眨眼或改變表情仍成組(scan, tmp_path):
    neutral, smiling = scene(1), scene(1, shift=(4, 3), noise=1)
    draw_face(neutral, (600, 380), eyes_open=True, smile=False)
    draw_face(smiling, (604, 383), eyes_open=False, smile=True)
    save_photo(tmp_path / "a.jpg", neutral, taken_at=NOON)
    save_photo(tmp_path / "b.jpg", smiling, taken_at=NOON)

    assert len(scan([tmp_path]).groups) == 1


@pytest.mark.parametrize("level", list(Similarity))
def test_平坦背景上的東西不同時不成組(scan, tmp_path, level):
    for name, position in [("a", (500, 300)), ("b", (800, 200)), ("c", None)]:
        photo = scene(1)
        photo[:600] = (210, 170, 120)
        if position:
            cv2.ellipse(photo, position, (60, 20), 20, 0, 360, (20, 20, 20), -1)
        save_photo(tmp_path / f"{name}.jpg", photo, taken_at=NOON)

    assert scan([tmp_path], similarity=level).groups == []


@pytest.mark.parametrize("level", list(Similarity))
@pytest.mark.parametrize("suffix", ["jpg", "png"])
def test_版面相同但內容不同的文件不成組(scan, tmp_path, suffix, level):
    for seed in range(4):
        save_photo(tmp_path / f"{seed}.{suffix}", document(seed))

    assert scan([tmp_path], similarity=level).groups == []


def test_多了一行字的文件不成組(scan, tmp_path):
    save_photo(tmp_path / "a.png", document(1, lines=10))
    save_photo(tmp_path / "b.png", document(1, lines=11))

    assert scan([tmp_path], similarity=Similarity.LOOSE).groups == []


def test_文件的縮小版與原始檔成組(scan, tmp_path):
    original = save_photo(tmp_path / "a.png", document(1))
    small = save_photo(tmp_path / "b.jpg", resized(document(1), 600), quality=70)
    save_photo(tmp_path / "c.png", document(2))

    assert members(scan([tmp_path])) == [[original, small]]


@pytest.mark.parametrize(
    ("apart", "grouped"),
    [(timedelta(hours=1), True), (timedelta(hours=1, seconds=1), False), (timedelta(days=1), False)],
)
def test_拍攝時間相差超過一小時的不算相似(scan, tmp_path, apart, grouped):
    save_photo(tmp_path / "a.jpg", scene(1), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", scene(1, noise=1), taken_at=NOON + apart)

    assert len(scan([tmp_path]).groups) == grouped


def test_沒有拍攝時間的照片只依畫面判斷(scan, tmp_path):
    timed = save_photo(tmp_path / "a.jpg", scene(1), taken_at=NOON, quality=95)
    untimed = save_photo(tmp_path / "b.jpg", scene(1, noise=1), quality=85)
    also_untimed = save_photo(tmp_path / "c.jpg", scene(1, noise=2), quality=75)
    save_photo(tmp_path / "d.jpg", scene(2))

    assert members(scan([tmp_path])) == [[timed, untimed, also_untimed]]


def test_組內每張照片都直接與保留照片相似而不間接串連(scan, tmp_path):
    # 第二張沒有拍攝時間，與另外兩張都相似；另外兩張相隔兩小時，彼此不相似。
    first = save_photo(tmp_path / "a.jpg", scene(1), taken_at=NOON, quality=95)
    between = save_photo(tmp_path / "b.jpg", scene(1, noise=1), quality=85)
    save_photo(
        tmp_path / "c.jpg", scene(1, noise=2), taken_at=NOON + timedelta(hours=2), quality=75
    )

    assert members(scan([tmp_path])) == [[first, between]]


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
@pytest.mark.parametrize(
    ("orientation", "stored"),
    [
        (3, cv2.ROTATE_180),
        (6, cv2.ROTATE_90_COUNTERCLOCKWISE),
        (8, cv2.ROTATE_90_CLOCKWISE),
    ],
)
def test_依正確方向比對(scan, tmp_path, suffix, orientation, stored):
    upright = save_photo(tmp_path / "a.jpg", scene(1), quality=95)
    rotated = save_photo(
        tmp_path / f"b.{suffix}",
        resized(cv2.rotate(scene(1), stored), 600),
        orientation=orientation,
    )
    # 檔案內儲存的畫面相同，但轉正後方向不同。
    save_photo(tmp_path / f"c.{suffix}", resized(scene(1), 600), orientation=orientation)

    assert members(scan([tmp_path])) == [[upright, rotated]]


def test_內嵌縮圖過期時以完整畫面判斷(scan, tmp_path):
    save_photo(tmp_path / "a.jpg", scene(1), taken_at=NOON)
    save_photo(tmp_path / "b.jpg", scene(2), taken_at=NOON, thumbnail=scene(1))

    result = scan([tmp_path])

    assert result.groups == []
    assert result.fully_read == 2


def test_沒有相似對象且有內嵌縮圖的照片不完整讀取(scan, tmp_path):
    save_photo(tmp_path / "連拍1.jpg", scene(1), taken_at=NOON)
    save_photo(tmp_path / "連拍2.jpg", scene(1, noise=1), taken_at=NOON)
    for seed in (2, 3, 4):
        save_photo(tmp_path / f"單張{seed}.jpg", scene(seed), taken_at=NOON)
    save_photo(tmp_path / "沒有縮圖.jpg", scene(5), taken_at=NOON, thumbnail=False)

    result = scan([tmp_path])

    assert len(result.groups) == 1
    assert (result.total_photos, result.fully_read, result.from_cache) == (6, 3, 0)


def test_內嵌縮圖裁掉少許邊緣時仍不必完整讀取(scan, tmp_path):
    # 有些手機的縮圖固定為 11:9，把 4:3 的照片左右各裁掉一點。
    for i, seed in enumerate([1, 1, 2]):
        photo = scene(seed, noise=i)
        save_photo(tmp_path / f"{i}.jpg", photo, taken_at=NOON, thumbnail=photo[:, 50:-50])

    result = scan([tmp_path])

    assert [set(group) for group in members(result)] == [{tmp_path / "0.jpg", tmp_path / "1.jpg"}]
    assert result.fully_read == 2


def test_改變相似程度時沿用快取且越寬鬆成組的照片越多(scan, tmp_path):
    # 每天拍一組手臂位置略有不同的照片，差異由小到大。
    for day, (seed, moved) in enumerate(itertools.product((1, 2, 3), (2, 3, 4, 5))):
        taken_at = NOON + timedelta(days=day)
        save_photo(tmp_path / f"{day}a.jpg", scene(seed, arms=(20, 20)), taken_at=taken_at)
        save_photo(tmp_path / f"{day}b.jpg", scene(seed, arms=(20, 20 + moved)), taken_at=taken_at)
    scan([tmp_path])

    results = [scan([tmp_path], similarity=level) for level in Similarity]

    assert [(result.fully_read, result.from_cache) for result in results] == [(0, 24)] * 3
    strict, standard, loose = (len(result.groups) for result in results)
    assert strict < standard < loose
    assert members(scan([tmp_path])) == members(results[1])


def test_保留照片依序比較解析度與檔案大小(scan, tmp_path):
    # 解析度較高的檔案較小，確認解析度優先。
    larger = save_photo(tmp_path / "a.jpg", scene(1), quality=40)
    heavier = save_photo(tmp_path / "b.png", resized(scene(1), 900))
    lighter = save_photo(tmp_path / "c.jpg", resized(scene(1), 900), quality=60)
    assert heavier.stat().st_size > larger.stat().st_size

    assert members(scan([tmp_path])) == [[larger, heavier, lighter]]


def test_解析度與大小都相同時依來源資料夾順序與修改時間決定(scan, tmp_path):
    first, second = tmp_path / "1", tmp_path / "2"
    photo = save_photo(first / "a.jpg", scene(1))
    similar = save_photo(second / "b.jpg", scene(1, noise=1))
    pad_to_same_size(photo, similar)
    os.utime(photo, (2000, 2000))
    os.utime(similar, (1000, 1000))

    assert members(scan([first, second])) == [[photo, similar]]
    assert members(scan([second, first])) == [[similar, photo]]
    assert members(scan([tmp_path])) == [[similar, photo]]


def test_同時含有重複與相似照片的組歸入相似清單(scan, tmp_path):
    original = save_photo(tmp_path / "a.jpg", scene(1))
    small = save_photo(tmp_path / "b.jpg", resized(scene(1), 600))
    original_copy = copy_photo(original, tmp_path / "副本" / "a.jpg", mtime=2_000_000_000)
    small_copy = copy_photo(small, tmp_path / "副本" / "b.jpg", mtime=2_000_000_000)
    other = save_photo(tmp_path / "c.jpg", scene(2), taken_at=NOON)
    other_copy = copy_photo(other, tmp_path / "副本" / "c.jpg", mtime=2_000_000_000)

    duplicates, mixed = scan([tmp_path]).groups

    assert [m.photo.path for m in duplicates.members] == [other, other_copy]
    assert not duplicates.has_similar
    assert [m.photo.path for m in mixed.members] == [original, original_copy, small, small_copy]
    assert [m.is_similar for m in mixed.members] == [False, False, True, True]
    assert mixed.has_similar
