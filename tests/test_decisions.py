"""記住使用者確認要留的照片。"""

import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from photo_dedup.core import GroupSelection, Similarity

from helpers import copy_photo, make_photo, save_photo
from scenes import scene


def members(result):
    return [{member.photo.path for member in group.members} for group in result.groups]


def make_duplicates(folder, count):
    first = make_photo(folder / "0.jpg")
    return [first, *(copy_photo(first, folder / f"{i}.jpg") for i in range(1, count))]


def make_similars(folder, count):
    """畫質由高到低的相似照片。"""
    return [
        save_photo(folder / f"{i}.jpg", scene(1, noise=i), quality=95 - 10 * i)
        for i in range(count)
    ]


@pytest.fixture(params=[make_duplicates, make_similars], ids=["重複照片", "相似照片"])
def make_group(request):
    return request.param


def test_整組都留後不再列出且不移動照片(scan, keep_all, tmp_path, make_group):
    photos = make_group(tmp_path, 3)
    before = {photo: photo.read_bytes() for photo in photos}
    [group] = scan([tmp_path]).groups

    keep_all(group)

    assert scan([tmp_path]).groups == []
    assert {path: path.read_bytes() for path in tmp_path.rglob("*.*")} == before


def test_移走後同組留下的照片不再列出(scan, move, tmp_path, make_group):
    kept, also_kept, unwanted = make_group(tmp_path, 3)
    [group] = scan([tmp_path]).groups

    move([GroupSelection(group, frozenset([unwanted]))])

    assert kept.exists() and also_kept.exists() and not unwanted.exists()
    assert scan([tmp_path]).groups == []


def test_移動失敗的照片不視為已確認(scan, move, tmp_path, make_group):
    kept, also_kept, unwanted = make_group(tmp_path, 3)
    [group] = scan([tmp_path]).groups

    with open(unwanted, "rb"):
        result = move([GroupSelection(group, frozenset([unwanted]))])

    assert [failure.photo.path for failure in result.failures] == [unwanted]
    [again] = scan([tmp_path]).groups
    assert {m.photo.path for m in again.members} == {kept, also_kept, unwanted}
    assert [m.photo.path for m in again.members if m.preselected] == [unwanted]


def test_停止移走時還沒處理的照片組不視為已確認(scan, move, tmp_path):
    for seed in range(3):
        photo = make_photo(tmp_path / f"{seed}a.jpg", seed=seed)
        for name in "bc":
            copy_photo(photo, tmp_path / f"{seed}{name}.jpg")
    groups = scan([tmp_path]).groups
    stop = threading.Event()

    move(
        [GroupSelection(group, frozenset([group.members[-1].photo.path])) for group in groups],
        on_progress=lambda done, total: done == 1 and stop.set(),
        stop=stop,
    )

    assert scan([tmp_path]).groups == groups[1:]


def test_有新照片加入時重新列出且不勾選已確認要留的照片(scan, keep_all, tmp_path, make_group):
    *photos, added = make_group(tmp_path, 3)
    outside = added.rename(tmp_path.with_name(f"{tmp_path.name}新增.jpg"))
    keep_all(scan([tmp_path]).groups[0])
    assert scan([tmp_path]).groups == []
    outside.rename(added)

    [group] = scan([tmp_path]).groups

    assert {m.photo.path for m in group.members} == {*photos, added}
    assert [m.photo.path for m in group.members if m.preselected] == [added]


def test_新照片成為保留照片時也不勾選已確認要留的照片(scan, keep_all, tmp_path, make_group):
    photos = make_group(tmp_path / "舊", 3)
    better = photos[0].rename(tmp_path / "較好.jpg")
    keep_all(scan([tmp_path / "舊"]).groups[0])
    # 重複照片以排在前面的來源資料夾為保留照片，相似照片以畫質最好的為保留照片。
    new = tmp_path / "新"
    new.mkdir()
    better = better.rename(new / "較好.jpg")

    [group] = scan([new, tmp_path / "舊"]).groups

    assert group.keeper.path == better
    assert len(group.members) == 3
    assert not any(m.preselected for m in group.members)


def test_只與其中一張已確認照片相似的新照片也會列出(scan, keep_all, tmp_path):
    noon = datetime(2024, 5, 1, 12)
    save_photo(tmp_path / "a.jpg", scene(1), taken_at=noon, quality=95)
    # 沒有拍攝時間，與前後兩張都相似；前後兩張相隔兩小時，彼此不相似。
    between = save_photo(tmp_path / "b.jpg", scene(1, noise=1), quality=85)
    keep_all(scan([tmp_path]).groups[0])
    added = save_photo(
        tmp_path / "c.jpg", scene(1, noise=2), taken_at=noon + timedelta(hours=2), quality=75
    )

    assert members(scan([tmp_path])) == [{between, added}]


def test_一起確認的照片不在同組時也不勾選已確認要留的照片(scan, keep_all, tmp_path):
    noon = datetime(2024, 5, 1, 12)
    save_photo(tmp_path / "a.jpg", scene(1), taken_at=noon, quality=85)
    # 沒有拍攝時間，與前後兩張都相似；前後兩張相隔兩小時，彼此不相似。
    between = save_photo(tmp_path / "b.jpg", scene(1, noise=1), quality=75)
    keep_all(scan([tmp_path]).groups[0])
    better = save_photo(
        tmp_path / "c.jpg", scene(1, noise=2), taken_at=noon + timedelta(hours=2), quality=95
    )

    [group] = scan([tmp_path]).groups

    assert group.keeper.path == better
    assert [m.photo.path for m in group.members] == [better, between]
    assert not any(m.preselected for m in group.members)


def test_只有部分照片彼此確認過時仍列出(scan, keep_all, tmp_path):
    folders = [tmp_path / name for name in "abc"]
    first, second, third = [
        copy_photo(make_photo(tmp_path / "原始.jpg"), folder / "1.jpg") for folder in folders
    ]
    # 第二張與第三張從未一起確認過。
    keep_all(scan([folders[0], folders[1]]).groups[0])
    keep_all(scan([folders[0], folders[2]]).groups[0])

    result = scan(folders)

    assert members(result) == [{first, second, third}]
    keep_all(result.groups[0])
    assert scan(folders).groups == []
    assert scan(folders[1:]).groups == []


@pytest.mark.parametrize("confirmed_at", list(Similarity))
def test_改變相似程度後已確認的照片仍不列出(scan, keep_all, tmp_path, confirmed_at):
    make_similars(tmp_path, 3)
    keep_all(scan([tmp_path], similarity=confirmed_at).groups[0])

    for level in Similarity:
        assert scan([tmp_path], similarity=level).groups == []


def test_改變相似程度後有未確認過的照片加入時重新列出(scan, keep_all, tmp_path):
    close = [
        save_photo(tmp_path / f"{i}.jpg", scene(2, arms=(20, 20), noise=i), quality=95 - i)
        for i in range(2)
    ]
    further = save_photo(tmp_path / "2.jpg", scene(2, arms=(20, 23)), quality=80)
    [group] = scan([tmp_path], similarity=Similarity.STRICT).groups
    assert {m.photo.path for m in group.members} == set(close)
    keep_all(group)

    assert scan([tmp_path], similarity=Similarity.STRICT).groups == []
    assert members(scan([tmp_path], similarity=Similarity.LOOSE)) == [{*close, further}]


def modify(photo):
    os.utime(photo, (1_000_000_000, 1_000_000_000))
    return photo


def relocate(photo):
    (photo.parent / "子資料夾").mkdir()
    return photo.rename(photo.parent / "子資料夾" / photo.name)


@pytest.mark.parametrize("change", [modify, relocate], ids=["修改", "搬移"])
def test_照片被修改或搬移後重新列出(scan, keep_all, tmp_path, make_group, change):
    first, second = make_group(tmp_path, 2)
    keep_all(scan([tmp_path]).groups[0])
    assert scan([tmp_path]).groups == []

    second = change(second)

    assert members(scan([tmp_path])) == [{first, second}]


_KEEP_ALL = """
import sys
from pathlib import Path
from photo_dedup.core import keep_all, scan

source, cache_path, decisions_path = map(Path, sys.argv[1:])
[group] = scan([source], cache_path=cache_path, decisions_path=decisions_path).groups
keep_all(group, decisions_path=decisions_path)
"""


def test_關閉程式或刪除快取後確認紀錄仍有效(scan, decisions_path, tmp_path):
    make_duplicates(tmp_path, 2)
    cache_path = scan.keywords["cache_path"]
    subprocess.run(
        [sys.executable, "-c", _KEEP_ALL, tmp_path, cache_path, decisions_path],
        cwd=Path(__file__).parents[1],
        check=True,
    )
    cache_path.unlink()

    result = scan([tmp_path])

    assert result.from_cache == 0
    assert result.groups == []
