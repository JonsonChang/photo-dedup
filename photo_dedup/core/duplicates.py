"""把內容相同的照片整理成照片組，並挑出保留照片。"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from .models import GroupMember, Photo, PhotoGroup
from .reading import FileId, PhotoContent


def group_duplicates(
    photos: Sequence[tuple[Photo, PhotoContent, FileId]], sources: Sequence[Path]
) -> list[PhotoGroup]:
    same_content = defaultdict(list)
    for photo, content, file_id in photos:
        same_content[content.digest].append((photo, file_id))

    groups = []
    for candidates in same_content.values():
        candidates.sort(
            key=lambda candidate: (
                sources.index(candidate[0].source),
                candidate[0].mtime_ns,
                candidate[0].path,
            )
        )
        # 同一個檔案若有多個路徑，移走任何一個都會讓檔案消失，因此只留一個。
        distinct = {}
        for photo, file_id in candidates:
            distinct.setdefault(file_id, photo)
        if len(distinct) > 1:
            groups.append(
                PhotoGroup(
                    tuple(
                        GroupMember(photo, is_keeper=i == 0, preselected=i > 0)
                        for i, photo in enumerate(distinct.values())
                    )
                )
            )
    return groups
