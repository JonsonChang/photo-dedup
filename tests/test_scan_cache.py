import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from photo_dedup.core import ScanStopped, Stage

from helpers import copy_photo, make_photo, pad_to_same_size


def members(result):
    return [{member.photo.path for member in group.members} for group in result.groups]


def test_沒有變動時再次掃描不讀取內容且照片組相同(scan, tmp_path):
    for seed, taken_at in enumerate([datetime(2024, 5, 1, 6, 30), None]):
        photo = make_photo(tmp_path / f"{seed}.jpg", seed=seed, taken_at=taken_at, orientation=6)
        copy_photo(photo, tmp_path / "副本" / f"{seed}.jpg")

    first = scan([tmp_path])
    second = scan([tmp_path])

    assert (first.fully_read, first.from_cache) == (4, 0)
    assert (second.fully_read, second.from_cache) == (0, 4)
    assert len(first.groups) == 2
    assert second.groups == first.groups


def test_修改時間改變的照片重新分析(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg", seed=1)
    other = make_photo(tmp_path.with_name("其他.jpg"), seed=2)
    pad_to_same_size(photo, other)
    changed = copy_photo(photo, tmp_path / "b.jpg", mtime=1000)
    assert len(scan([tmp_path]).groups) == 1
    copy_photo(other, changed, mtime=2000)

    for fully_read, from_cache in [(1, 1), (0, 2)]:
        result = scan([tmp_path])
        assert (result.fully_read, result.from_cache) == (fully_read, from_cache)
        assert result.groups == []


def test_大小改變的照片即使修改時間相同也重新分析(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg", seed=1)
    changed = copy_photo(photo, tmp_path / "b.jpg", mtime=1000)
    scan([tmp_path])
    added = make_photo(tmp_path / "c.jpg", seed=2, size=(640, 480))
    copy_photo(added, changed, mtime=1000)

    result = scan([tmp_path])

    assert result.fully_read == 2
    assert members(result) == [{changed, added}]


def test_搬到其他位置的照片重新分析(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    moved = copy_photo(photo, tmp_path / "b.jpg").rename(tmp_path / "先.jpg")
    scan([tmp_path])
    moved = moved.rename(tmp_path / "後.jpg")

    result = scan([tmp_path])

    assert (result.fully_read, result.from_cache) == (1, 1)
    assert members(result) == [{photo, moved}]


def test_停止後再次掃描沿用已完成的部分(scan, tmp_path):
    photo = make_photo(tmp_path / "0.jpg")
    for i in range(1, 12):
        copy_photo(photo, tmp_path / f"{i}.jpg")
    stop = threading.Event()

    def stop_midway(progress):
        # 進度限制了回報頻率，放慢處理才會逐張回報。
        time.sleep(0.11)
        if progress.stage is Stage.READING_PHOTOS and progress.done == 5:
            stop.set()

    with pytest.raises(ScanStopped):
        scan([tmp_path], on_progress=stop_midway, stop=stop)
    result = scan([tmp_path])

    assert result.from_cache >= 5
    assert result.fully_read == 12 - result.from_cache > 0
    assert len(result.groups[0].members) == 12


_SCAN_UNTIL_KILLED = """
import os, sys, time
from pathlib import Path
from photo_dedup.core import Stage, scan

def die_midway(progress):
    time.sleep(0.11)
    if progress.stage is Stage.READING_PHOTOS and progress.done == 5:
        os._exit(9)

source, cache_path, decisions_path = map(Path, sys.argv[1:])
scan([source], cache_path=cache_path, decisions_path=decisions_path, on_progress=die_midway)
"""


def test_程式意外關閉後再次掃描沿用已完成的部分(scan, decisions_path, tmp_path):
    photo = make_photo(tmp_path / "0.jpg")
    for i in range(1, 12):
        copy_photo(photo, tmp_path / f"{i}.jpg")
    killed = subprocess.run(
        [
            sys.executable,
            "-c",
            _SCAN_UNTIL_KILLED,
            tmp_path,
            scan.keywords["cache_path"],
            decisions_path,
        ],
        cwd=Path(__file__).parents[1],
    )
    assert killed.returncode == 9

    result = scan([tmp_path])

    assert result.from_cache >= 5
    assert result.fully_read == 12 - result.from_cache > 0
    assert len(result.groups[0].members) == 12


def test_讀取失敗的照片下次掃描會重試(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    locked = copy_photo(photo, tmp_path / "c.jpg")
    account = os.environ["USERNAME"]
    subprocess.run(["icacls", locked, "/deny", f"{account}:(RD)"], check=True, capture_output=True)
    first = scan([tmp_path])
    assert [failure.path for failure in first.failures] == [locked]
    assert first.fully_read == 2
    subprocess.run(["icacls", locked, "/remove:d", account], check=True, capture_output=True)

    result = scan([tmp_path])

    assert result.failures == []
    assert (result.fully_read, result.from_cache) == (1, 2)
    assert members(result) == [{photo, tmp_path / "b.jpg", locked}]


def test_損壞的照片每次掃描都重新讀取並列入失敗清單(scan, tmp_path):
    broken = {tmp_path / "壞1.jpg", tmp_path / "壞2.jpg"}
    for path in broken:
        path.write_bytes(b"not a photo")

    for _ in range(2):
        result = scan([tmp_path])
        assert {failure.path for failure in result.failures} == broken
        assert (result.fully_read, result.from_cache) == (2, 0)


def test_沿用快取時仍認得同一個檔案的兩個名稱(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    other = copy_photo(photo, tmp_path / "b.jpg", mtime=photo.stat().st_mtime)
    os.utime(photo, (1000, 1000))
    os.utime(other, (1000, 1000))
    assert len(scan([tmp_path]).groups) == 1
    other.unlink()
    os.link(photo, other)

    result = scan([tmp_path])

    assert result.fully_read == 0
    assert result.groups == []
