"""照片的標示，並排檢視與放大檢視共用。"""

from PySide6.QtGui import QColor

from ..core import GroupMember

_KEEPER_COLOR = QColor("#2e7d32")
_REGRADED_COLOR = QColor("#6a1b9a")
_FLAW_COLOR = QColor("#bf5600")


def list_badges(member: GroupMember) -> list[tuple[str, QColor]]:
    """適用於這張照片的標示文字與底色。"""
    badges = [
        (member.is_keeper, "保留照片", _KEEPER_COLOR),
        (member.is_regraded, "調色版", _REGRADED_COLOR),
        (member.is_blurred, "失焦", _FLAW_COLOR),
        (member.closed_eyes > 0, "閉眼", _FLAW_COLOR),
        (member.maybe_closed_eyes > 0, "可能閉眼", _FLAW_COLOR),
    ]
    return [(text, color) for applies, text, color in badges if applies]
