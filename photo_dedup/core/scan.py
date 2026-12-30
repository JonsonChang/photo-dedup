"""掃描：找出來源資料夾中的照片組。"""

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Event

from .duplicates import group_duplicates
from .listing import FoundFile, find_photos
from .models import Photo, ReadFailure, ScanResult, describe_os_error
from .progress import ProgressReporter, ScanProgress, Stage
from .reading import InvalidPhotoError, PhotoContent, read_photo

_READ_THREADS = 8


class ScanStopped(Exception):
    """使用者停止了掃描。"""


def scan(
    sources: Sequence[Path],
    *,
    on_progress: Callable[[ScanProgress], None] = lambda progress: None,
    stop: Event | None = None,
) -> ScanResult:
    """掃描來源資料夾，排在前面的優先提供保留照片。

    stop 設定後會盡快結束並引發 ScanStopped。
    """
    stop = stop or Event()
    failures: list[ReadFailure] = []

    files = _list_files(sources, failures, on_progress, stop)
    size_counts = Counter(file.size for file in files)
    same_size = [file for file in files if size_counts[file.size] > 1]
    contents = _read_files(same_size, failures, on_progress, stop)

    groups = group_duplicates(contents, sources)
    groups.sort(key=lambda group: (group.keeper.taken_at or datetime.max, group.keeper.path))
    return ScanResult(groups, failures, total_photos=len(files), fully_read=len(contents))


def _list_files(
    sources: Sequence[Path],
    failures: list[ReadFailure],
    on_progress: Callable[[ScanProgress], None],
    stop: Event,
) -> list[FoundFile]:
    progress = ProgressReporter(Stage.LISTING, on_progress)
    files: list[FoundFile] = []
    for found in find_photos(sources, failures):
        _check(stop)
        files += found
        progress.advance(len(found))
    progress.finish()
    return files


def _read_files(
    files: Sequence[FoundFile],
    failures: list[ReadFailure],
    on_progress: Callable[[ScanProgress], None],
    stop: Event,
) -> list[tuple[Photo, PhotoContent]]:
    progress = ProgressReporter(
        Stage.CONFIRMING, on_progress, len(files), sum(file.size for file in files)
    )
    contents = []
    executor = ThreadPoolExecutor(_READ_THREADS)
    try:
        reads = {executor.submit(read_photo, file.path): file for file in files}
        for read in as_completed(reads):
            _check(stop)
            file = reads[read]
            try:
                content = read.result()
            except OSError as error:
                failures.append(ReadFailure(file.path, describe_os_error(error)))
            except InvalidPhotoError as error:
                failures.append(ReadFailure(file.path, str(error)))
            else:
                contents.append((_to_photo(file, content), content))
            progress.advance(size=file.size)
    finally:
        executor.shutdown(cancel_futures=True)
    progress.finish()
    return contents


def _to_photo(file: FoundFile, content: PhotoContent) -> Photo:
    return Photo(
        path=file.path,
        source=file.source,
        size=file.size,
        mtime_ns=file.mtime_ns,
        taken_at=content.taken_at,
        width=content.width,
        height=content.height,
    )


def _check(stop: Event) -> None:
    if stop.is_set():
        raise ScanStopped
