"""移走：把使用者選定的照片移到待移除資料夾，不刪除也不覆蓋任何照片。"""

import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from threading import Event
from uuid import uuid4

from .decisions import DecisionStore
from .listing import REMOVED_FOLDER_NAME
from .models import Photo, PhotoGroup, describe_os_error

_ERROR_NOT_SAME_DEVICE = 17
_CHUNK = 1024 * 1024


class _MoveError(Exception):
    """照片不能移走，訊息是給使用者看的原因。"""


@dataclass(frozen=True)
class GroupSelection:
    """一組照片中要移走的照片。"""

    group: PhotoGroup
    paths: frozenset[Path]


@dataclass(frozen=True)
class MovedPhoto:
    photo: Photo
    destination: Path


@dataclass(frozen=True)
class MoveFailure:
    photo: Photo
    reason: str


@dataclass(frozen=True)
class GroupMove:
    """一組照片的移走結果。"""

    group: PhotoGroup
    moved: list[MovedPhoto]
    failures: list[MoveFailure]

    @property
    def unresolved(self) -> PhotoGroup | None:
        """有照片移動失敗時，還留在原處、可以再處理一次的照片組。

        保留照片已移走或只剩一張時不成組，要重新掃描才能判斷。
        """
        moved = {moved.photo for moved in self.moved}
        members = tuple(m for m in self.group.members if m.photo not in moved)
        if self.failures and self.group.keeper not in moved and len(members) > 1:
            return PhotoGroup(members)
        return None


@dataclass(frozen=True)
class MoveResult:
    groups: list[GroupMove]
    """已處理的照片組；中途停止時不含還沒處理的。"""
    decision_error: str | None = None
    """最後一組要留下的照片無法記為已確認的原因。此時不再處理其餘的照片組，才不會有更多決定遺失。"""

    @property
    def moved(self) -> list[MovedPhoto]:
        return [moved for group in self.groups for moved in group.moved]

    @property
    def failures(self) -> list[MoveFailure]:
        return [failure for group in self.groups for failure in group.failures]


def move(
    selections: Sequence[GroupSelection],
    *,
    decisions_path: Path,
    location: Path | None = None,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
    stop: Event | None = None,
) -> MoveResult:
    """移走選定的照片，並把同組中沒有選定的照片記為已確認都要留下。

    待移除資料夾預設在各來源資料夾內，指定 location 時改為集中放在 location 內。
    on_progress 的參數為已處理與全部的張數。stop 設定後會處理完目前的照片組就結束。
    """
    sources = {member.photo.source for s in selections for member in s.group.members}
    folders = {source: _removed_folder(source, location) for source in sources}
    total = sum(len(selection.paths) for selection in selections)
    done = 0
    on_progress(done, total)
    groups = []
    decision_error = None
    # 先開啟確認紀錄再移動，無法開啟時才不會有照片已移走卻沒有記錄。
    with closing(DecisionStore(decisions_path)) as decisions:
        for selection in selections:
            if stop and stop.is_set():
                break
            outcome = GroupMove(selection.group, [], [])
            keeps_the_rest = _keeps_the_rest(selection)
            for member in selection.group.members:
                photo = member.photo
                if photo.path in selection.paths:
                    destination = folders[photo.source] / photo.path.relative_to(photo.source)
                    try:
                        if not keeps_the_rest:
                            raise _MoveError("同組要留下的照片已不在原處或被修改過，請重新掃描")
                        moved_to = _move_photo(photo, destination)
                    except OSError as error:
                        outcome.failures.append(MoveFailure(photo, describe_os_error(error)))
                    except _MoveError as error:
                        outcome.failures.append(MoveFailure(photo, str(error)))
                    except Exception as error:  # 不可中斷，否則已移走的照片不會列入結果
                        reason = f"發生未預期的錯誤：{error!r}"
                        outcome.failures.append(MoveFailure(photo, reason))
                    else:
                        outcome.moved.append(MovedPhoto(photo, moved_to))
                    done += 1
                    on_progress(done, total)
            groups.append(outcome)
            try:
                # 移動失敗的照片也還在原處，但使用者並沒有選擇留下它們，因此不記錄。
                decisions.record(
                    [m.photo for m in selection.group.members if m.photo.path not in selection.paths]
                )
            except sqlite3.Error as error:  # 例如磁碟已滿；照片已經移走，仍要回報結果
                decision_error = str(error)
                break
    return MoveResult(groups, decision_error)


def _keeps_the_rest(selection: GroupSelection) -> bool:
    """要留下的照片是否全部仍與掃描時相同；使用者選擇整組移走時沒有要檢查的照片。

    只要有一張不同就不移走，因為不見的可能正是使用者想留的版本，剩下的例如只有黑白版。
    """
    try:
        for member in selection.group.members:
            if member.photo.path not in selection.paths:
                _check_unchanged(member.photo)
    except (OSError, _MoveError):
        return False
    return True


def _removed_folder(source: Path, location: Path | None) -> Path:
    """這個來源資料夾的照片要移往的資料夾。

    自訂位置時也一律放在名為「_待移除」的資料夾內，掃描才能只憑名稱略過，
    不必記得用過哪些位置，也不會連帶略過該位置原有的照片。
    """
    if location is None:
        return source / REMOVED_FOLDER_NAME
    if location.name != REMOVED_FOLDER_NAME:
        location /= REMOVED_FOLDER_NAME
    # 名稱附上完整位置，同名的來源資料夾才不會混在一起，也看得出該還原到哪裡。
    real = Path(os.path.realpath(source))
    if not real.name:  # 磁碟或網路共用的根目錄
        return location / _as_folder_name(real)
    return location / f"{real.name}（{_as_folder_name(real.parent)}）"


def _as_folder_name(path: Path) -> str:
    return str(path).rstrip("\\").replace("\\", "＼").replace(":", "：")


def _move_photo(photo: Photo, destination: Path) -> Path:
    """移動一張照片並回傳實際位置，失敗時引發例外，照片仍在原處。"""
    _check_unchanged(photo)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        return _rename_without_overwriting(photo.path, destination)
    except OSError as error:
        if error.winerror != _ERROR_NOT_SAME_DEVICE:
            raise
    return _move_across_disks(photo, destination)


def _check_unchanged(photo: Photo) -> None:
    found = photo.path.lstat()
    if (found.st_size, found.st_mtime_ns) != (photo.size, photo.mtime_ns):
        raise _MoveError("照片在掃描後被修改過，請重新掃描")


def _rename_without_overwriting(path: Path, destination: Path) -> Path:
    candidate = destination
    for number in count(2):
        try:
            # Windows 的 rename 遇到同名檔案會失敗，不會覆蓋，因此不必先檢查是否存在。
            os.rename(path, candidate)
            return candidate
        except FileExistsError:
            candidate = destination.with_stem(f"{destination.stem} ({number})")


def _move_across_disks(photo: Photo, destination: Path) -> Path:
    # 複製完整前不使用照片的副檔名，中途中斷時才不會留下看似照片的半個檔案。
    partial = destination.with_name(f"{uuid4().hex}.未完成")
    try:
        with open(partial, "xb") as copied, open(photo.path, "rb") as original:
            shutil.copyfileobj(original, copied)
            copied.flush()
            os.fsync(copied.fileno())  # 確實寫入磁碟，之後斷電也不會遺失
        shutil.copystat(photo.path, partial)
        if not _same_content(photo.path, partial):
            raise _MoveError("複製到另一個磁碟後內容不完整")
        _check_unchanged(photo)
        copy = _rename_without_overwriting(partial, destination)
    except BaseException:
        with suppress(OSError):
            _delete(partial)
        raise

    try:
        _delete(photo.path)
    except OSError:
        try:
            _check_unchanged(photo)
        except (OSError, _MoveError) as error:
            # 例如網路中斷時原檔可能其實已經移除，此時複製好的可能是唯一的一份。
            raise _MoveError(f"無法確認原檔是否還在，複製好的照片保留在 {copy}") from error
        with suppress(OSError):
            _delete(copy)
        raise
    return copy


def _same_content(first: Path, second: Path) -> bool:
    with open(first, "rb") as a, open(second, "rb") as b:
        while True:
            chunk = a.read(_CHUNK)
            if chunk != b.read(_CHUNK):
                return False
            if not chunk:
                return True


def _delete(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IWRITE)  # Windows 不能移除唯讀的檔案
    try:
        path.unlink()
    except OSError:
        path.chmod(mode)
        raise
