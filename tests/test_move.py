import builtins
import os
import shutil
import stat
import subprocess
import sys
import threading
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from photo_dedup.core import GroupMember, GroupSelection, Photo, PhotoGroup

from helpers import copy_photo, make_photo, network_path, save_photo
from scenes import scene


def select(result):
    """依預設勾選產生每個照片組要移走的照片。"""
    return [
        GroupSelection(
            group, frozenset(m.photo.path for m in group.members if m.preselected)
        )
        for group in result.groups
    ]


def destinations(result):
    return {moved.photo.path: moved.destination for moved in result.moved}


def test_移到所屬來源資料夾內的待移除資料夾並保留子資料夾結構(scan, move, tmp_path):
    first, second = tmp_path / "相簿", tmp_path / "手機"
    kept = make_photo(first / "日出.jpg")
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    content = kept.read_bytes()
    nested = copy_photo(kept, second / "2024" / "旅行" / "日出.jpg", mtime=1_600_000_000)
    top = copy_photo(kept, first / "副本" / "日出.jpg", mtime=1_700_000_000)

    result = move(select(scan([first, second])))

    assert destinations(result) == {
        nested: second / "_待移除" / "2024" / "旅行" / "日出.jpg",
        top: first / "_待移除" / "副本" / "日出.jpg",
    }
    assert result.failures == []
    for original, destination in destinations(result).items():
        assert not original.exists()
        assert destination.read_bytes() == content
    assert os.stat(second / "_待移除" / "2024" / "旅行" / "日出.jpg").st_mtime == 1_600_000_000
    assert kept.read_bytes() == content


def make_pair(folder, name="a", **kwargs):
    """在 folder 建立一組重複照片，回傳預設會移走的那張。"""
    kept = make_photo(folder / f"{name}.jpg", **kwargs)
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    return copy_photo(kept, folder / "副本" / f"{name}.jpg", mtime=1_600_000_000)


def test_自訂位置時依來源資料夾名稱分開存放(scan, move, tmp_path):
    source, location = tmp_path / "旅行相簿", tmp_path / "集中"
    photo = make_pair(source)

    result = move(select(scan([source])), location=location)

    destination = destinations(result)[photo]
    assert not photo.exists() and destination.is_file()
    assert destination.is_relative_to(location / "_待移除")
    source_folder = destination.parents[1]
    assert source_folder.parent == location / "_待移除"
    assert source_folder.name.startswith("旅行相簿")
    assert destination.relative_to(source_folder).parts == ("副本", "a.jpg")


def test_自訂位置時同名的不同來源不會混在一起(scan, move, tmp_path):
    location = tmp_path / "集中"
    # 分兩次移走，第二次不知道第一次移過哪些來源資料夾。
    folders = []
    for seed, parent in enumerate(["甲", "乙"]):
        source = tmp_path / parent / "照片"
        photo = make_pair(source, seed=seed)
        result = move(select(scan([source])), location=location)
        folders.append(destinations(result)[photo].parents[1])

    assert folders[0] != folders[1]
    assert all((folder / "副本" / "a.jpg").is_file() for folder in folders)


def test_自訂位置就是待移除資料夾時不再多一層(scan, move, tmp_path):
    source, location = tmp_path / "相簿", tmp_path / "_待移除"
    photo = make_pair(source)

    result = move(select(scan([source])), location=location)

    assert destinations(result)[photo].parents[2] == location


def test_自訂位置在來源資料夾內時之後掃描會略過(scan, move, tmp_path):
    location = tmp_path / "整理" / "集中"
    make_pair(tmp_path / "相簿")
    unrelated = make_photo(location / "原本就在這裡.jpg", seed=9)
    move(select(scan([tmp_path])), location=location)

    result = scan([tmp_path])

    assert result.groups == []
    assert result.total_photos == 2
    assert unrelated.exists()


def test_來源是網路共用的根目錄時也能移到自訂位置(move, tmp_path):
    # 直接組出照片組，避免掃描整個磁碟。
    photo_path = network_path(make_photo(tmp_path / "a.jpg"))
    found = photo_path.stat()
    photo = Photo(
        photo_path, Path(photo_path.anchor), found.st_size, found.st_mtime_ns, None, 64, 48
    )
    group = PhotoGroup((GroupMember(photo, is_keeper=True, preselected=False, is_similar=False),))
    location = tmp_path / "集中"

    result = move([GroupSelection(group, frozenset([photo_path]))], location=location)

    assert result.failures == []
    destination = destinations(result)[photo_path]
    assert destination.is_file() and not photo_path.exists()
    folder = destination.relative_to(location / "_待移除").parts[0]
    assert "localhost" in folder and f"{tmp_path.drive[0]}$" in folder


@pytest.fixture(params=["同一磁碟", "不同磁碟"])
def location(request, tmp_path):
    """待移除資料夾的位置，分別走直接移動與先複製再移除兩種流程。"""
    folder = tmp_path / "集中"
    folder.mkdir()
    return folder if request.param == "同一磁碟" else network_path(folder)


@pytest.fixture
def other_disk(tmp_path):
    folder = tmp_path / "集中"
    folder.mkdir()
    return network_path(folder)


def files_in(folder):
    return [path for path in folder.rglob("*") if path.is_file()]


def test_目的地有同名檔案時自動改名而不覆蓋(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    contents = []
    for seed in range(3):
        photo = make_pair(source, seed=seed)
        contents.append(photo.read_bytes())
        result = move(select(scan([source])), location=location)
        assert result.failures == []

    folder = destinations(result)[photo].parent
    assert [
        (folder / name).read_bytes() for name in ["a.jpg", "a (2).jpg", "a (3).jpg"]
    ] == contents
    assert len(files_in(location)) == 3


def test_移到不同磁碟後內容與修改時間不變(scan, move, tmp_path, other_disk):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    content = photo.read_bytes()

    result = move(select(scan([source])), location=other_disk)

    destination = destinations(result)[photo]
    assert not photo.exists()
    assert destination.read_bytes() == content
    assert destination.stat().st_mtime == 1_600_000_000
    assert files_in(other_disk) == [destination]


def test_掃描後大小或修改時間改變的照片略過並列入失敗清單(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    resized = make_pair(source, "大小", seed=1)
    touched = make_pair(source, "時間", seed=2)
    missing = make_pair(source, "不見了", seed=3)
    normal = make_pair(source, "正常", seed=4)
    selections = select(scan([source]))
    before = resized.stat()
    resized.write_bytes(resized.read_bytes() + b"edited")
    os.utime(resized, ns=(before.st_atime_ns, before.st_mtime_ns))
    edited = resized.read_bytes()
    os.utime(touched, (1_650_000_000, 1_650_000_000))
    missing.unlink()

    result = move(selections, location=location)

    assert {f.photo.path for f in result.failures} == {resized, touched, missing}
    assert all(failure.reason for failure in result.failures)
    assert resized.read_bytes() == edited
    assert touched.exists()
    assert list(destinations(result)) == [normal]
    assert len(files_in(location)) == 1


def test_使用中的照片留在原處並列入失敗清單而其餘照常移動(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    locked, normal = make_pair(source, "使用中", seed=1), make_pair(source, "正常", seed=2)
    content = locked.read_bytes()
    selections = select(scan([source]))

    with open(locked, "rb"):
        result = move(selections, location=location)

    assert [failure.photo.path for failure in result.failures] == [locked]
    assert result.failures[0].reason
    assert locked.read_bytes() == content
    assert list(destinations(result)) == [normal]
    assert files_in(location) == [destinations(result)[normal]]


def test_唯讀的照片也能移走(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    photo.chmod(stat.S_IREAD)

    result = move(select(scan([source])), location=location)

    destination = destinations(result)[photo]
    assert destination.is_file() and not photo.exists()
    destination.chmod(stat.S_IWRITE)  # 讓暫存資料夾能被清除


def test_唯讀又使用中的照片移動失敗時維持唯讀(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    photo.chmod(stat.S_IREAD)
    selections = select(scan([source]))

    with open(photo, "rb"):
        result = move(selections, location=location)

    assert [failure.photo.path for failure in result.failures] == [photo]
    assert not photo.stat().st_mode & stat.S_IWRITE
    assert files_in(location) == []
    photo.chmod(stat.S_IWRITE)


def test_待移除資料夾無法建立時照片留在原處(scan, move, tmp_path):
    source = tmp_path / "相簿"
    photos = [make_pair(source, name, seed=seed) for seed, name in enumerate("ab")]
    selections = select(scan([source]))
    (source / "_待移除").write_text("同名的檔案擋住了資料夾", encoding="utf-8")

    result = move(selections)

    assert {failure.photo.path for failure in result.failures} == set(photos)
    assert all(photo.exists() for photo in photos)


def fail_after_half(copied):
    copied.write(b"\xff\xd8 half")
    raise OSError(28, "磁碟空間不足")


def write_half(copied):
    copied.write(b"\xff\xd8 half")


@pytest.mark.parametrize("fault", [fail_after_half, write_half])
def test_複製中斷或不完整時保留原檔且不留下半個檔案(scan, move, tmp_path, other_disk, monkeypatch, fault):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    content = photo.read_bytes()
    selections = select(scan([source]))
    monkeypatch.setattr(shutil, "copyfileobj", lambda original, copied: fault(copied))

    result = move(selections, location=other_disk)

    assert [failure.photo.path for failure in result.failures] == [photo]
    assert photo.read_bytes() == content
    assert files_in(other_disk) == []


def test_複製到一半程式被強制結束時留下的檔案不會被當成照片(scan, move, tmp_path, other_disk):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    content = photo.read_bytes()
    script = """
import os, shutil, sys
from pathlib import Path
from photo_dedup.core import GroupSelection, move, scan

def killed(original, copied):
    copied.write(original.read(100))
    copied.flush()
    os._exit(7)

shutil.copyfileobj = killed
source, location, cache, decisions = map(Path, sys.argv[1:])
group = scan([source], cache_path=cache, decisions_path=decisions).groups[0]
paths = frozenset(m.photo.path for m in group.members if m.preselected)
move([GroupSelection(group, paths)], location=location, decisions_path=decisions)
"""
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            source,
            other_disk,
            tmp_path / "cache.sqlite",
            tmp_path / "decisions.sqlite",
        ],
        cwd=Path(__file__).parents[1],
    )

    assert process.returncode == 7
    assert photo.read_bytes() == content
    leftovers = files_in(other_disk)
    assert len(leftovers) == 1
    assert scan([leftovers[0].parent]).total_photos == 0

    result = move(select(scan([source])), location=other_disk)
    assert destinations(result)[photo].read_bytes() == content


def test_移動時發生非預期的錯誤仍回報結果且其餘照常移動(scan, move, tmp_path, other_disk, monkeypatch):
    source = tmp_path / "相簿"
    photos = [make_pair(source, name, seed=seed) for seed, name in enumerate("abc")]
    selections = select(scan([source]))
    copy = shutil.copyfileobj
    originals = []

    def fail_second(original, copied):
        originals.append(Path(original.name))
        if len(originals) == 2:
            raise MemoryError
        copy(original, copied)

    monkeypatch.setattr(shutil, "copyfileobj", fail_second)

    result = move(selections, location=other_disk)

    assert [failure.photo.path for failure in result.failures] == [originals[1]]
    assert "MemoryError" in result.failures[0].reason
    assert originals[1].exists()
    assert set(destinations(result)) == {*photos} - {originals[1]}
    assert len(files_in(other_disk)) == 2


def during_copy(monkeypatch, action):
    """在複製完成的那一刻執行 action，模擬其他程式同時動了檔案。"""
    copy = shutil.copyfileobj

    def copy_then_act(original, copied):
        copy(original, copied)
        action()

    monkeypatch.setattr(shutil, "copyfileobj", copy_then_act)


def test_複製期間目的地出現同名檔案時不覆蓋(scan, move, tmp_path, other_disk, monkeypatch):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    content = photo.read_bytes()
    selections = select(scan([source]))
    taken = []

    def take_name():
        folder = next(path for path in other_disk.rglob("副本"))
        taken.append(folder / "a.jpg")
        taken[0].write_bytes(b"another file")

    during_copy(monkeypatch, take_name)

    result = move(selections, location=other_disk)

    assert taken[0].read_bytes() == b"another file"
    assert destinations(result)[photo] != taken[0]
    assert destinations(result)[photo].read_bytes() == content


def test_複製期間被修改的照片留在原處(scan, move, tmp_path, other_disk, monkeypatch):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    selections = select(scan([source]))
    # 內容相同但修改時間變了，代表其他程式剛寫過這個檔案。
    during_copy(monkeypatch, lambda: os.utime(photo, (1_650_000_000, 1_650_000_000)))

    result = move(selections, location=other_disk)

    assert [failure.photo.path for failure in result.failures] == [photo]
    assert photo.exists()
    assert files_in(other_disk) == []


def test_無法確認原檔是否還在時保留複製好的照片(scan, move, tmp_path, other_disk, monkeypatch):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    content = photo.read_bytes()
    selections = select(scan([source]))
    unlink = Path.unlink

    def disconnect_after_delete(path, missing_ok=False):
        unlink(path, missing_ok)
        if path == photo:
            raise OSError(22, "指定的網路名稱無法使用。")

    monkeypatch.setattr(Path, "unlink", disconnect_after_delete)

    result = move(selections, location=other_disk)

    [survivor] = files_in(other_disk)
    assert survivor.read_bytes() == content
    assert [failure.photo.path for failure in result.failures] == [photo]
    assert str(survivor) in result.failures[0].reason


def test_只移動照片本身(scan, move, tmp_path, location):
    source = tmp_path / "相簿"
    photo = make_pair(source, "IMG_1")
    names = ["IMG_1.CR3", "IMG_1.MOV", "IMG_1.xmp", "IMG_1.jpg.xmp"]
    others = [photo.with_name(name) for name in names]
    for other in others:
        other.write_bytes(b"sidecar")

    result = move(select(scan([source])), location=location)

    assert files_in(location) == [destinations(result)[photo]]
    assert all(other.read_bytes() == b"sidecar" for other in others)


def test_只移走選定的照片(scan, move, tmp_path):
    kept = make_photo(tmp_path / "a.jpg")
    copies = [copy_photo(kept, tmp_path / f"{name}.jpg") for name in "bcd"]
    group = scan([tmp_path]).groups[0]

    result = move([GroupSelection(group, frozenset(copies[:2]))])

    assert set(destinations(result)) == set(copies[:2])
    assert kept.exists() and copies[2].exists()


def test_整組都選定時全部移走(scan, move, tmp_path):
    kept = make_photo(tmp_path / "a.jpg")
    copied = copy_photo(kept, tmp_path / "b.jpg")
    group = scan([tmp_path]).groups[0]

    result = move([GroupSelection(group, frozenset([kept, copied]))])

    assert set(destinations(result)) == {kept, copied}
    assert len(files_in(tmp_path / "_待移除")) == 2


def test_結果依照片組列出成功與失敗並指出仍待處理的照片組(scan, move, tmp_path):
    kept = make_photo(tmp_path / "a" / "1.jpg", seed=1)
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    moved, locked = (
        copy_photo(kept, tmp_path / "a" / f"{name}.jpg", mtime=1_600_000_000) for name in "23"
    )
    make_pair(tmp_path / "b", seed=2)
    selections = select(scan([tmp_path]))

    with open(locked, "rb"):
        result = move(selections)

    partly, done = sorted(result.groups, key=lambda outcome: outcome.group.keeper.path)
    assert [m.photo.path for m in partly.moved] == [moved]
    assert [f.photo.path for f in partly.failures] == [locked]
    assert [m.photo.path for m in partly.unresolved.members] == [kept, locked]
    assert partly.unresolved.keeper.path == kept
    assert len(done.moved) == 1
    assert done.unresolved is None
    assert result.decision_error is None


@pytest.mark.parametrize("locked_name", ["1", "2"])
def test_保留照片已移走或只剩一張時不再是待處理的照片組(scan, move, tmp_path, locked_name):
    kept = make_photo(tmp_path / "1.jpg")
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    copy_photo(kept, tmp_path / "2.jpg", mtime=1_600_000_000)
    copy_photo(kept, tmp_path / "3.jpg", mtime=1_600_000_000)
    group = scan([tmp_path]).groups[0]

    with open(tmp_path / f"{locked_name}.jpg", "rb"):
        result = move([GroupSelection(group, frozenset(m.photo.path for m in group.members))])

    assert len(result.failures) == 1
    assert result.groups[0].unresolved is None


def test_決定無法記下時仍回報移走結果並停止處理其餘照片組(scan, move, decisions_path, tmp_path):
    for seed in range(2):
        for name in "abc":
            make_photo(tmp_path / f"{seed}{name}.jpg", seed=seed)
    groups = scan([tmp_path]).groups
    removed = [group.members[-1].photo.path for group in groups]
    decisions_path.chmod(stat.S_IREAD)

    result = move([GroupSelection(g, frozenset([p])) for g, p in zip(groups, removed)])

    decisions_path.chmod(stat.S_IWRITE)
    assert list(destinations(result)) == removed[:1]
    assert result.failures == []
    assert result.decision_error
    assert [photo.exists() for photo in removed] == [False, True]
    # 沒有記下的組會再次列出。
    assert len(scan([tmp_path]).groups) == 2


def test_移走時回報進度(scan, move, tmp_path):
    for seed, name in enumerate("abc"):
        make_pair(tmp_path, name, seed=seed)
    reports = []

    move(select(scan([tmp_path])), on_progress=lambda *report: reports.append(report))

    assert reports == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_停止移走時處理完目前的照片組才結束(scan, move, tmp_path):
    photos = []
    for seed, name in enumerate("abc"):
        photos += [make_pair(tmp_path, name, seed=seed)]
        photos += [copy_photo(photos[-1], tmp_path / "副本二" / f"{name}.jpg")]
    selections = select(scan([tmp_path]))
    stop = threading.Event()

    def stop_after_first(done, total):
        if done == 1:
            stop.set()

    result = move(selections, on_progress=stop_after_first, stop=stop)

    assert [len(outcome.moved) for outcome in result.groups] == [2]
    assert sum(photo.exists() for photo in photos) == 4


def limit_calls(monkeypatch, owner, name, limit):
    """呼叫超過 limit 次就讓測試失敗，不會因為無止盡的重試而卡住。"""
    call = getattr(owner, name)
    calls = count(1)

    def limited(*args, **kwargs):
        if next(calls) > limit:
            pytest.fail(f"{name} 重試超過 {limit} 次")
        return call(*args, **kwargs)

    monkeypatch.setattr(owner, name, limited)


def test_不能寫入待移除資料夾時照片留在原處而且不會一直重試(
    scan, move, tmp_path, location, monkeypatch
):
    source = tmp_path / "相簿"
    photo = make_pair(source)
    selections = select(scan([source]))
    folder = destinations(move(selections, location=location))[photo].parent
    copy_photo(source / "a.jpg", photo)
    selections = select(scan([source]))
    account = os.environ["USERNAME"]
    local = tmp_path / "集中" / folder.relative_to(location)
    subprocess.run(["icacls", local, "/deny", f"{account}:(WD)"], check=True, capture_output=True)

    limit_calls(monkeypatch, os, "rename", 10)
    limit_calls(monkeypatch, builtins, "open", 10)
    result = move(selections, location=location)

    assert [failure.photo.path for failure in result.failures] == [photo]
    assert photo.exists()
    assert len(files_in(location)) == 1


@pytest.mark.parametrize("change", ["刪除", "修改"])
def test_留下的照片都已不在或被修改時整組不移走(scan, move, tmp_path, change):
    kept = make_photo(tmp_path / "a" / "1.jpg", seed=1)
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    copies = [
        copy_photo(kept, tmp_path / "a" / f"{name}.jpg", mtime=1_600_000_000) for name in "23"
    ]
    normal = make_pair(tmp_path / "b", seed=2)
    selections = select(scan([tmp_path]))
    if change == "刪除":
        kept.unlink()
    else:
        kept.write_bytes(b"edited")

    result = move(selections)

    assert [failure.photo.path for failure in result.failures] == copies
    assert all("重新掃描" in failure.reason for failure in result.failures)
    assert all(photo.exists() for photo in copies)
    assert list(destinations(result)) == [normal]


@pytest.mark.parametrize("change", ["刪除", "修改"])
def test_留下的照片只要有一張已不在或被修改就整組不移走(scan, move, tmp_path, change):
    pixels = scene(1)
    kept = save_photo(tmp_path / "1.jpg", pixels)
    os.utime(kept, (1_500_000_000, 1_500_000_000))
    copied = copy_photo(kept, tmp_path / "2.jpg", mtime=1_600_000_000)
    gray = np.repeat(pixels.mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    black_and_white = save_photo(tmp_path / "3.jpg", gray, quality=80)
    selections = select(scan([tmp_path]))
    assert [selection.paths for selection in selections] == [{copied}]
    # 黑白版還在，但移走重複照片後就沒有彩色的照片了。
    if change == "刪除":
        kept.unlink()
    else:
        kept.write_bytes(b"edited")

    result = move(selections)

    assert [failure.photo.path for failure in result.failures] == [copied]
    assert "重新掃描" in result.failures[0].reason
    assert copied.exists() and black_and_white.exists()
