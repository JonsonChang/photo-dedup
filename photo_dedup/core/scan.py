"""掃描：找出來源資料夾中的照片組。"""

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
from pathlib import Path
from threading import Event

from .cache import AnalysisCache
from .duplicates import group_duplicates
from .listing import FoundFile, find_photos
from .models import Photo, ReadFailure, ScanResult, describe_os_error
from .progress import ProgressReporter, ScanProgress, Stage
from .reading import FileId, InvalidPhotoError, PhotoContent, identify_file, read_photo

_READ_THREADS = 8


class ScanStopped(Exception):
    """使用者停止了掃描。"""


def scan(
    sources: Sequence[Path],
    *,
    cache_path: Path,
    on_progress: Callable[[ScanProgress], None] = lambda progress: None,
    stop: Event | None = None,
) -> ScanResult:
    """掃描來源資料夾，排在前面的優先提供保留照片。

    分析結果隨掃描進度寫入 cache_path，再次掃描時沿用沒有變動的部分。
    stop 設定後會盡快結束並引發 ScanStopped，已寫入快取的部分會保留。
    """
    stop = stop or Event()
    failures: list[ReadFailure] = []

    files = _list_files(sources, failures, on_progress, stop)
    size_counts = Counter(file.size for file in files)
    same_size = [file for file in files if size_counts[file.size] > 1]
    with closing(AnalysisCache(cache_path)) as cache:
        contents, fully_read, from_cache = _load_contents(
            same_size, cache, failures, on_progress, stop
        )

    groups = group_duplicates(contents, sources)
    groups.sort(key=lambda group: (group.keeper.taken_at or datetime.max, group.keeper.path))
    return ScanResult(groups, failures, len(files), fully_read, from_cache)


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


def _load_contents(
    files: Sequence[FoundFile],
    cache: AnalysisCache,
    failures: list[ReadFailure],
    on_progress: Callable[[ScanProgress], None],
    stop: Event,
) -> tuple[list[tuple[Photo, PhotoContent, FileId]], int, int]:
    """取得照片的內容分析，並傳回完整讀取張數與沿用快取張數。"""
    cached: dict[FoundFile, PhotoContent] = {}
    for file in files:
        _check(stop)
        if content := cache.load_content(file):
            cached[file] = content
    # 沿用快取的照片幾乎不花時間，不列入剩餘時間的估計。
    unread_bytes = sum(file.size for file in files if file not in cached)
    progress = ProgressReporter(Stage.CONFIRMING, on_progress, len(files), unread_bytes)
    contents = []
    fully_read = from_cache = 0

    def load(file: FoundFile) -> tuple[FileId, PhotoContent]:
        # 檔案識別不放進快取，因為過時的識別會把同一個檔案誤認成重複照片。
        return identify_file(file.path), cached.get(file) or read_photo(file.path)

    executor = ThreadPoolExecutor(_READ_THREADS)
    try:
        loads = {executor.submit(load, file): file for file in files}
        for loaded in as_completed(loads):
            file = loads[loaded]
            try:
                file_id, content = loaded.result()
            except OSError as error:
                failures.append(ReadFailure(file.path, describe_os_error(error)))
            except InvalidPhotoError as error:
                fully_read += 1
                failures.append(ReadFailure(file.path, str(error)))
            else:
                if file in cached:
                    from_cache += 1
                else:
                    fully_read += 1
                    cache.save_content(file, content)
                contents.append((_to_photo(file, content), content, file_id))
            progress.advance(size=0 if file in cached else file.size)
            _check(stop)
    finally:
        executor.shutdown(cancel_futures=True)
    progress.finish()
    return contents, fully_read, from_cache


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
