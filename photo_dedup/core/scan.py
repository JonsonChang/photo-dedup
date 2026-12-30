"""掃描：找出來源資料夾中的照片組。"""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event

from .cache import AnalysisCache
from .candidates import find_candidates
from .decisions import DecisionStore
from .grouping import Confirmed, group_photos
from .listing import FoundFile, find_photos
from .models import Photo, ReadFailure, ScanResult, Similarity, describe_os_error
from .people import People
from .progress import ProgressReporter, ScanProgress, ScanStopped, Stage
from .quality import Sharpness, measure_sharpness
from .reading import (
    HEADER_SIZE,
    FileId,
    InvalidPhotoError,
    PhotoContent,
    PhotoInfo,
    identify_file,
    read_info,
    read_photo,
)

_READ_THREADS = 8

type _StartStage = Callable[..., ProgressReporter]


def scan(
    sources: Sequence[Path],
    *,
    cache_path: Path,
    decisions_path: Path,
    similarity: Similarity = Similarity.STANDARD,
    on_progress: Callable[[ScanProgress], None] = lambda progress: None,
    stop: Event | None = None,
) -> ScanResult:
    """掃描來源資料夾，其他條件相同時由排在前面的來源資料夾提供保留照片。

    分析結果隨掃描進度寫入 cache_path，再次掃描時沿用沒有變動的部分。
    分析結果與 similarity 無關，改變相似程度後再次掃描只會重新分組。
    decisions_path 是使用者的確認紀錄，彼此都已確認要留的照片不會單獨成組。
    stop 設定後會盡快結束並引發 ScanStopped，已寫入快取的部分會保留。
    """
    stop = stop or Event()
    start_stage = partial(ProgressReporter, on_progress=on_progress, stop=stop)
    failures: list[ReadFailure] = []
    files = _list_files(sources, failures, start_stage)
    with closing(AnalysisCache(cache_path)) as cache:
        reader = _Reader(cache, failures, start_stage, stop)
        infos = reader.read_infos(files)
        readable = list(infos)
        photos = [_to_photo(file, info) for file, info in infos.items()]

        pairs = find_candidates(list(infos.values()), start_stage)
        size_counts = Counter(photo.size for photo in photos)
        needed = {i for i, photo in enumerate(photos) if size_counts[photo.size] > 1}
        needed.update(pairs.ravel().tolist())
        candidates = {readable[i] for i in pairs.ravel().tolist()}
        contents = reader.read_contents([readable[i] for i in sorted(needed)], candidates)

        with closing(DecisionStore(decisions_path)) as decisions:
            kept_together = decisions.load()
        groups = group_photos(
            photos,
            {i: contents[readable[i]] for i in sorted(needed) if readable[i] in contents},
            pairs,
            read_picture=lambda i: cache.load_picture(readable[i]),
            similarity=similarity,
            kept_together=kept_together,
            sources=sources,
            start_stage=start_stage,
        )
    groups.sort(key=lambda group: (group.keeper.taken_at or datetime.max, group.keeper.path))
    return ScanResult(
        groups,
        failures,
        total_photos=len(files),
        fully_read=len(reader.fully_read),
        from_cache=len(files) - len(reader.opened),
    )


def _list_files(
    sources: Sequence[Path], failures: list[ReadFailure], start_stage: _StartStage
) -> list[FoundFile]:
    progress = start_stage(Stage.LISTING)
    files: list[FoundFile] = []
    for found in find_photos(sources, failures):
        files += found
        progress.advance(len(found))
    progress.finish()
    return files


class _Reader:
    """平行讀取照片並寫入快取，記錄實際讀取了哪些照片。"""

    def __init__(
        self,
        cache: AnalysisCache,
        failures: list[ReadFailure],
        start_stage: _StartStage,
        stop: Event,
    ):
        self._cache = cache
        self._failures = failures
        self._start_stage = start_stage
        self._stop = stop
        self.opened: set[FoundFile] = set()
        """這次讀取過的照片，包含只讀檔頭與讀取失敗的。"""
        self.fully_read: set[FoundFile] = set()
        """完整讀取內容的照片，包含讀完才發現無效的。"""

    def read_infos(self, files: Sequence[FoundFile]) -> dict[FoundFile, PhotoInfo]:
        """第一階段：只讀檔頭，檔頭不足以代表照片時才完整讀取。結果不含讀取失敗的照片。"""
        infos = self._load_cached(files, self._cache.load_info)
        unread = {file: min(file.size, HEADER_SIZE) for file in files if file not in infos}

        def read(file: FoundFile) -> tuple[PhotoInfo, PhotoContent | None]:
            if info := read_info(file.path):
                return info, None
            return read_photo(file.path)

        progress = self._start_stage(
            Stage.READING_HEADERS, total=len(files), total_work=sum(unread.values())
        )
        progress.advance(len(infos))
        for file, (info, content) in self._read_all(unread, read, progress):
            self._cache.save_info(file, info)
            self.opened.add(file)
            if content:
                self.fully_read.add(file)
                self._cache.save_content(file, content)
            infos[file] = info
        progress.finish()
        # 讀完的先後不固定，依原本的順序排列結果才會固定。
        return {file: infos[file] for file in files if file in infos}

    def read_contents(
        self, files: Sequence[FoundFile], candidates: Set[FoundFile]
    ) -> dict[FoundFile, Confirmed]:
        """第二階段：完整讀取照片，並分析 candidates（可能相似的照片）的主要人物。結果不含讀取失敗的照片。"""
        digests = self._load_cached(files, self._cache.load_digest)
        sharpness = self._load_cached(files, self._cache.load_sharpness)
        people = self._load_cached(files, self._cache.load_people)
        unread = {file for file in files if file not in digests} | (candidates - people.keys())
        works = {file: file.size if file in unread else 0 for file in files}

        def read(file: FoundFile) -> tuple[FileId, PhotoContent | None, float | None]:
            # 檔案識別不放進快取，因為過時的識別會把同一個檔案誤認成重複照片。
            file_id = identify_file(file.path)
            content = None
            if file in unread:
                content = read_photo(file.path, with_people=file in candidates)[1]
            if file in sharpness:
                return file_id, content, None
            picture = content.picture if content else self._cache.load_picture(file)
            return file_id, content, measure_sharpness(picture)

        progress = self._start_stage(
            Stage.READING_PHOTOS, total=len(files), total_work=sum(works.values())
        )
        confirmed: dict[FoundFile, Confirmed] = {}
        for file, (file_id, content, measured) in self._read_all(works, read, progress):
            if content:
                self.opened.add(file)
                self.fully_read.add(file)
                self._cache.save_content(file, content)
                digests[file] = content.digest
                if content.people:
                    self._cache.save_people(file, content.people)
                    people[file] = content.people
            if measured is not None:
                self._cache.save_sharpness(file, measured)
                sharpness[file] = measured
            # 只因大小相同而讀取的照片沒有分析主要人物，它們只可能是重複照片，不影響挑選。
            found = people.get(file, People(0, 0, None))
            confirmed[file] = Confirmed(
                digests[file],
                file_id,
                Sharpness(sharpness[file], found.face_sharpness),
                found.closed_eyes,
                found.too_small,
            )
        progress.finish()
        return confirmed

    def _load_cached[T](
        self, files: Sequence[FoundFile], load: Callable[[FoundFile], T | None]
    ) -> dict[FoundFile, T]:
        cached = {}
        for file in files:
            if self._stop.is_set():
                raise ScanStopped
            if (result := load(file)) is not None:
                cached[file] = result
        return cached

    def _read_all[T](
        self,
        works: Mapping[FoundFile, int],
        read: Callable[[FoundFile], T],
        progress: ProgressReporter,
    ) -> Iterator[tuple[FoundFile, T]]:
        """平行讀取並逐一產出成功的結果，works 是每張照片的工作量。"""
        executor = ThreadPoolExecutor(_READ_THREADS)
        try:
            loads = {executor.submit(read, file): file for file in works}
            for loaded in as_completed(loads):
                file = loads.pop(loaded)
                try:
                    result = loaded.result()
                except OSError as error:
                    self.opened.add(file)
                    self._failures.append(ReadFailure(file.path, describe_os_error(error)))
                except InvalidPhotoError as error:
                    self.opened.add(file)
                    self.fully_read.add(file)
                    self._failures.append(ReadFailure(file.path, str(error)))
                else:
                    yield file, result
                progress.advance(work=works[file])
        finally:
            executor.shutdown(cancel_futures=True)


def _to_photo(file: FoundFile, info: PhotoInfo) -> Photo:
    return Photo(
        path=file.path,
        source=file.source,
        size=file.size,
        mtime_ns=file.mtime_ns,
        taken_at=info.taken_at,
        width=info.width,
        height=info.height,
    )
