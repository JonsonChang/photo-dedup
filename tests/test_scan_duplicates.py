import os
import subprocess
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest
from photo_dedup.core import ScanStopped, Stage

from helpers import copy_photo, make_photo, member_sets, members, network_path, pad_to_same_size


def test_內容相同的照片成組並保留排在前面的來源資料夾(scan, tmp_path):
    first, second = tmp_path / "整理好的相簿", tmp_path / "手機備份"
    in_second = make_photo(second / "旅行" / "日出.jpg", seed=1)
    in_first = copy_photo(in_second, first / "日出（副本）.jpg")
    make_photo(second / "其他.jpg", seed=2)

    result = scan([first, second])

    assert members(result) == [[in_first, in_second]]
    group = result.groups[0]
    assert [m.is_keeper for m in group.members] == [True, False]
    assert [m.preselected for m in group.members] == [False, True]
    assert members(scan([second, first])) == [[in_second, in_first]]


def test_掃描子資料夾中的_JPG_PNG_WebP_不分大小寫(scan, tmp_path):
    for name in ["a.jpg", "子/b.JPEG", "子/孫/c.png", "子/孫/d.WebP"]:
        make_photo(tmp_path / name)
    (tmp_path / "說明.txt").write_text("不是照片", encoding="utf-8")
    (tmp_path / "e.gif").write_bytes(b"GIF89a")

    assert scan([tmp_path]).total_photos == 4


@pytest.mark.parametrize("folder", ["_待移除", "@eaDir", "#recycle", "@Recycle", "$RECYCLE.BIN"])
def test_略過待移除資料夾與_NAS_系統資料夾(scan, tmp_path, folder):
    photo = make_photo(tmp_path / "相簿" / "a.jpg")
    copy_photo(photo, tmp_path / "相簿" / folder / "子" / "a.jpg")

    result = scan([tmp_path])

    assert result.total_photos == 1
    assert result.groups == []


def test_來源資料夾互相包含時每張照片只算一次(scan, tmp_path):
    inner = tmp_path / "2024"
    inner_photo = make_photo(inner / "a.jpg")
    outer_photo = copy_photo(inner_photo, tmp_path / "a.jpg")

    for sources in ([tmp_path, inner], [inner, tmp_path], [tmp_path, tmp_path]):
        result = scan(sources)
        assert result.total_photos == 2
        assert [sorted(group) for group in members(result)] == [sorted([inner_photo, outer_photo])]

    assert members(scan([inner, tmp_path])) == [[inner_photo, outer_photo]]


@pytest.mark.parametrize("same_device", [True, False], ids=["磁碟識別相同", "磁碟識別不同"])
def test_經由網路共用看到的同一個檔案不列為重複照片(scan, tmp_path, monkeypatch, same_device):
    photo = make_photo(tmp_path / "a.jpg")
    network = network_path(tmp_path)
    if not same_device:
        # NAS 的兩個共用可能是同一個位置，卻各有不同的磁碟識別。
        read_stat = os.stat

        def stat_with_other_device(path, **kwargs):
            found = read_stat(path, **kwargs)
            if not str(path).startswith(r"\\localhost"):
                return found
            named = {name: getattr(found, name) for name in dir(found) if name.startswith("st_")}
            return SimpleNamespace(**named | {"st_dev": found.st_dev + 1})

        monkeypatch.setattr(os, "stat", stat_with_other_device)

    assert scan([tmp_path, network]).groups == []

    # 真正的重複照片仍會列出，而且每個檔案只算一次。
    copied = copy_photo(photo, tmp_path / "b.jpg")
    assert member_sets(scan([tmp_path, network])) == [{photo, copied}]


def test_以不同路徑加入同一個資料夾時每張照片只算一次(scan, tmp_path):
    folder = tmp_path / "相簿"
    make_photo(folder / "a.jpg")
    alias = tmp_path / "捷徑"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(alias), str(folder)], check=True, capture_output=True)

    result = scan([folder, alias])

    assert result.total_photos == 1
    assert result.groups == []
    assert scan([tmp_path]).total_photos == 1


def test_同一個檔案的兩個名稱不算重複照片(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    os.link(photo, tmp_path / "b.jpg")

    assert scan([tmp_path]).groups == []


def test_大小相同但內容不同的照片不成組(scan, tmp_path):
    pad_to_same_size(
        make_photo(tmp_path / "a.jpg", seed=1), make_photo(tmp_path / "b.jpg", seed=2)
    )

    result = scan([tmp_path])

    assert result.groups == []
    assert result.fully_read == 2


def test_沒有相似對象時只完整讀取大小相同的照片(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    make_photo(tmp_path / "c.jpg", seed=1, size=(640, 480))
    make_photo(tmp_path / "d.jpg", seed=2, size=(400, 300))

    result = scan([tmp_path])

    assert result.total_photos == 4
    assert result.fully_read == 2


def test_同一來源資料夾內保留修改時間最早的照片(scan, tmp_path):
    first, second = tmp_path / "1", tmp_path / "2"
    newest = make_photo(first / "a.jpg")
    os.utime(newest, (3000, 3000))
    middle = copy_photo(newest, first / "b.jpg", mtime=2000)
    oldest = copy_photo(newest, second / "c.jpg", mtime=1000)

    assert members(scan([first, second])) == [[middle, newest, oldest]]


def test_損壞的檔案列入讀取失敗清單而其餘照常處理(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    empty = [tmp_path / "空1.jpg", tmp_path / "空2.jpg"]
    broken = [tmp_path / "壞1.png", tmp_path / "壞2.png"]
    for path in empty:
        path.write_bytes(b"")
    for path in broken:
        path.write_bytes(b"not a photo")

    result = scan([tmp_path])

    assert len(result.groups) == 1
    assert sorted(failure.path for failure in result.failures) == sorted(empty + broken)
    assert all(failure.reason for failure in result.failures)


def test_大小獨一無二的損壞檔案也列入讀取失敗清單(scan, tmp_path):
    make_photo(tmp_path / "a.jpg")
    broken = tmp_path / "壞.jpg"
    broken.write_bytes(b"not a photo at all")

    result = scan([tmp_path])

    assert [failure.path for failure in result.failures] == [broken]


def test_只缺少檔尾的照片照常處理(scan, tmp_path):
    """有些照片傳輸後少了檔尾，看圖軟體仍能正常顯示。"""
    photo = make_photo(tmp_path / "a.jpg", taken_at=datetime(2024, 5, 1))
    cut = tmp_path / "b.jpg"
    cut.write_bytes(photo.read_bytes()[:-12])

    result = scan([tmp_path])

    assert result.failures == []
    assert members(result) == [[photo, cut]]


def test_缺少一大段畫面的照片列入讀取失敗清單(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg", taken_at=datetime(2024, 5, 1))
    cut = tmp_path / "b.jpg"
    data = photo.read_bytes()
    cut.write_bytes(data[: len(data) * 3 // 4])

    result = scan([tmp_path])

    assert [failure.path for failure in result.failures] == [cut]
    assert result.groups == []


def test_無法開啟的檔案列入讀取失敗清單(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    locked = copy_photo(photo, tmp_path / "c.jpg")
    account = os.environ["USERNAME"]
    subprocess.run(["icacls", str(locked), "/deny", f"{account}:(RD)"], check=True, capture_output=True)

    result = scan([tmp_path])

    assert [failure.path for failure in result.failures] == [locked]
    assert len(result.groups[0].members) == 2


def test_無法存取的來源資料夾列入讀取失敗清單而其餘照常掃描(scan, tmp_path):
    photo = make_photo(tmp_path / "相簿" / "a.jpg")
    copy_photo(photo, tmp_path / "相簿" / "b.jpg")
    offline = tmp_path / "離線的 NAS"

    result = scan([offline, tmp_path / "相簿"])

    assert [failure.path for failure in result.failures] == [offline]
    assert len(result.groups) == 1


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
def test_照片附上拍攝時間與轉正後的解析度(scan, tmp_path, suffix):
    taken_at = datetime(2024, 5, 1, 6, 30, 15)
    photo = make_photo(tmp_path / f"a.{suffix}", size=(80, 60), taken_at=taken_at, orientation=6)
    copy_photo(photo, tmp_path / f"b.{suffix}")

    keeper = scan([tmp_path]).groups[0].keeper

    assert keeper.taken_at == taken_at
    assert (keeper.width, keeper.height) == (60, 80)


def test_照片組依拍攝時間排序且沒有拍攝時間的排在最後(scan, tmp_path):
    for seed, (name, taken_at) in enumerate(
        [("1 無", None), ("2 晚", datetime(2024, 5, 2)), ("3 早", datetime(2023, 1, 1))]
    ):
        photo = make_photo(tmp_path / f"{name}.jpg", seed=seed, taken_at=taken_at)
        copy_photo(photo, tmp_path / "副本" / f"{name}.jpg", mtime=photo.stat().st_mtime + 60)

    assert [group.keeper.path.stem for group in scan([tmp_path]).groups] == ["3 早", "2 晚", "1 無"]


def test_掃描時回報階段與進度(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    make_photo(tmp_path / "c.jpg", seed=1, size=(640, 480))
    reports = []

    scan([tmp_path], on_progress=reports.append)

    listing = [r for r in reports if r.stage is Stage.LISTING][-1]
    assert (listing.done, listing.total) == (3, None)
    reading = [r for r in reports if r.stage is Stage.READING_PHOTOS]
    assert (reading[0].done, reading[0].total, reading[0].remaining_seconds) == (0, 2, None)
    assert (reading[-1].done, reading[-1].total, reading[-1].remaining_seconds) == (2, 2, 0)


@pytest.mark.parametrize("stage", list(Stage))
def test_各階段都可停止掃描(scan, tmp_path, stage):
    photo = make_photo(tmp_path / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg")
    stop = threading.Event()

    def stop_at_stage(progress):
        if progress.stage is stage:
            stop.set()

    with pytest.raises(ScanStopped):
        scan([tmp_path], on_progress=stop_at_stage, stop=stop)


def test_掃描不改動來源資料夾(scan, tmp_path):
    photo = make_photo(tmp_path / "相簿" / "a.jpg")
    copy_photo(photo, tmp_path / "b.jpg", mtime=1000)
    (tmp_path / "壞.jpg").write_bytes(photo.read_bytes()[:20])

    def snapshot():
        return {
            path: (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in tmp_path.rglob("*")
        }

    before = snapshot()
    scan([tmp_path])

    assert snapshot() == before


def test_拍攝資訊損壞的照片視為沒有拍攝時間(scan, tmp_path):
    photo = make_photo(tmp_path / "a.jpg", taken_at=datetime(2024, 5, 1))
    data = photo.read_bytes()
    start = data.index(b"Exif\0\0") + 6
    photo.write_bytes(data[:start] + b"\xff" * 30 + data[start + 30 :])
    copy_photo(photo, tmp_path / "b.jpg")

    result = scan([tmp_path])

    assert result.failures == []
    assert result.groups[0].keeper.taken_at is None
