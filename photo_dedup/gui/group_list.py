"""左側的照片組清單。"""

from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QListView, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from ..core import MoveResult, PhotoGroup
from .formatting import format_size, format_taken_at
from .image_loader import ImageLoader

_THUMBNAIL = 72
_MARGIN = 6
_SEEN_COLOR = QColor("#2e7d32")


@dataclass
class GroupItem:
    """照片組與使用者目前的勾選。"""

    group: PhotoGroup
    checked: set[Path] = field(init=False)
    seen: bool = False
    """是否看過，也就是每張照片都曾在右側顯示出來。"""

    def __post_init__(self):
        self.checked = {m.photo.path for m in self.group.members if m.preselected}

    @property
    def checked_size(self) -> int:
        return sum(m.photo.size for m in self.group.members if m.photo.path in self.checked)


class GroupListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[GroupItem] = []

    def set_groups(self, groups: list[PhotoGroup]) -> None:
        self.beginResetModel()
        self.items = [GroupItem(group) for group in groups]
        self.endResetModel()

    def remove_processed(self, result: MoveResult) -> None:
        """移除已處理的照片組，有照片移動失敗的組留下還在原處的照片。"""
        outcomes = {outcome.group: outcome for outcome in result.groups}
        remaining = []
        for item in self.items:
            if outcome := outcomes.get(item.group):
                if outcome.unresolved is None:
                    continue
                item.group = outcome.unresolved
                item.checked -= {moved.photo.path for moved in outcome.moved}
            remaining.append(item)
        self.beginResetModel()
        self.items = remaining
        self.endResetModel()

    def remove(self, row: int) -> None:
        self.beginRemoveRows(QModelIndex(), row, row)
        del self.items[row]
        self.endRemoveRows()

    def refresh(self, row: int) -> None:
        index = self.index(row)
        self.dataChanged.emit(index, index)

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return "\n".join(_describe(self.items[index.row()]))
        return None


def _describe(item: GroupItem) -> tuple[str, str, str]:
    keeper = item.group.keeper
    return (
        format_taken_at(keeper.taken_at),
        f"{len(item.group.members)} 張 · 可省下 {format_size(item.checked_size)}",
        keeper.path.name,
    )


class _GroupDelegate(QStyledItemDelegate):
    def __init__(self, loader: ImageLoader, parent=None):
        super().__init__(parent)
        self._loader = loader

    def sizeHint(self, option, index) -> QSize:
        return QSize(260, _THUMBNAIL + 2 * _MARGIN)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        item = index.model().items[index.row()]
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        if selected:
            painter.fillRect(option.rect, option.palette.highlight())
        content = option.rect.adjusted(_MARGIN, _MARGIN, -_MARGIN, -_MARGIN)

        frame = QRect(content.left(), content.top(), _THUMBNAIL, _THUMBNAIL)
        pixmap = self._loader.get(item.group.keeper.path)
        if pixmap is None or pixmap.isNull():
            painter.fillRect(frame, option.palette.mid())
        else:
            size = pixmap.size().scaled(frame.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(frame.topLeft(), size)
            target.moveCenter(frame.center())
            painter.drawPixmap(target, pixmap)

        role = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text
        painter.setPen(option.palette.color(role))
        text = content.adjusted(_THUMBNAIL + 2 * _MARGIN, 0, 0, 0)
        line_height = text.height() // 3
        for i, line in enumerate(_describe(item)):
            rect = QRect(text.left(), text.top() + i * line_height, text.width(), line_height)
            elided = option.fontMetrics.elidedText(line, Qt.TextElideMode.ElideMiddle, rect.width())
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter, elided)
        if item.seen:
            if not selected:
                painter.setPen(_SEEN_COLOR)
            rect = QRect(text.left(), text.top(), text.width(), line_height)
            painter.drawText(
                rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, "✓ 看過"
            )
        painter.restore()


class GroupListView(QListView):
    current_changed = Signal(int)
    """參數為目前照片組的列號，沒有時為 -1。"""

    def __init__(self, model: GroupListModel):
        super().__init__()
        self._loader = ImageLoader(max_size=_THUMBNAIL * 2, capacity=500, parent=self)
        self._loader.loaded.connect(self.viewport().update)
        self.setModel(model)
        self.setItemDelegate(_GroupDelegate(self._loader, self))
        self.setUniformItemSizes(True)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        model.modelReset.connect(self._loader.clear)

    def currentChanged(self, current, previous) -> None:
        super().currentChanged(current, previous)
        self.current_changed.emit(current.row())
