"""去重核心：沒有介面，所有分組與挑選規則都在這裡。"""

from .decisions import keep_all
from .models import GroupMember, Photo, PhotoGroup, ReadFailure, ScanResult, Similarity
from .move import GroupMove, GroupSelection, MovedPhoto, MoveFailure, MoveResult, move
from .progress import ScanProgress, ScanStopped, Stage
from .scan import scan

__all__ = [
    "GroupMember",
    "GroupMove",
    "GroupSelection",
    "MoveFailure",
    "MoveResult",
    "MovedPhoto",
    "Photo",
    "PhotoGroup",
    "ReadFailure",
    "ScanProgress",
    "ScanResult",
    "ScanStopped",
    "Similarity",
    "Stage",
    "keep_all",
    "move",
    "scan",
]
