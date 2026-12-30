"""去重核心：沒有介面，所有分組與挑選規則都在這裡。"""

from .models import GroupMember, Photo, PhotoGroup, ReadFailure, ScanResult
from .move import GroupMove, GroupSelection, MovedPhoto, MoveFailure, MoveResult, move
from .progress import ScanProgress, Stage
from .scan import ScanStopped, scan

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
    "Stage",
    "move",
    "scan",
]
