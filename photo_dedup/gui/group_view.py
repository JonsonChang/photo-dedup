"""右側並排顯示的目前照片組。"""

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QGridLayout,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QWidget,
)

from ..core import GroupMember
from .formatting import format_size, format_taken_at
from .group_list import GroupItem
from .image_loader import ImageLoader
from .photo_viewer import PhotoViewer

_CARD_MIN_SIZE = QSize(300, 340)
_MARGIN = 8
_KEEPER_COLOR = QColor("#2e7d32")
_REGRADED_COLOR = QColor("#6a1b9a")
_CHECKED_COLOR = QColor("#c62828")
_FLAW_COLOR = QColor("#bf5600")


class _PhotoCard(QWidget):
    clicked = Signal()
    double_clicked = Signal()
    displayed = Signal()
    """照片第一次顯示出來，載入中或無法顯示時不算。"""

    def __init__(self, member: GroupMember, checked: bool, loader: ImageLoader):
        super().__init__()
        self._member = member
        self._loader = loader
        self.checked = checked
        self.is_displayed = False
        self.setMinimumSize(_CARD_MIN_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(str(member.photo.path))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()  # 還原第一下改變的勾選
            self.double_clicked.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        line_height = self.fontMetrics().height() + 4
        content = self.rect().adjusted(_MARGIN, _MARGIN, -_MARGIN, -_MARGIN)
        lines = self._lines()
        image_area = content.adjusted(0, 0, 0, -line_height * (len(lines) + 1) - _MARGIN)
        self._paint_image(painter, image_area)
        self._paint_badges(painter, image_area)

        top = image_area.bottom() + _MARGIN
        self._paint_checkbox(painter, QRect(content.left(), top, content.width(), line_height))
        painter.setPen(self.palette().windowText().color())
        for line in lines:
            top += line_height
            rect = QRect(content.left(), top, content.width(), line_height)
            elided = self.fontMetrics().elidedText(
                line, Qt.TextElideMode.ElideMiddle, rect.width()
            )
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter, elided)

        border = QPen(_CHECKED_COLOR, 3) if self.checked else QPen(self.palette().mid().color())
        painter.setPen(border)
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _lines(self) -> list[str]:
        photo = self._member.photo
        return [
            photo.path.name,
            f"位置：{photo.path.parent}",
            f"拍攝時間：{format_taken_at(photo.taken_at)}",
            f"{photo.width} × {photo.height} · {format_size(photo.size)}",
        ]

    def _paint_image(self, painter: QPainter, area: QRect) -> None:
        pixmap = self._loader.get(self._member.photo.path)
        if pixmap is None or pixmap.isNull():
            painter.fillRect(area, self.palette().midlight())
            message = "載入中…" if pixmap is None else "無法顯示"
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, message)
            return
        target = QRect(
            area.topLeft(), pixmap.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        )
        target.moveCenter(area.center())
        painter.drawPixmap(target, pixmap)
        if not self.is_displayed:
            self.is_displayed = True
            self.displayed.emit()

    def _paint_badges(self, painter: QPainter, area: QRect) -> None:
        """從左上角開始並排顯示所有適用的標示。"""
        badges = [
            (self._member.is_keeper, "保留照片", _KEEPER_COLOR),
            (self._member.is_regraded, "調色版", _REGRADED_COLOR),
            (self._member.is_blurred, "失焦", _FLAW_COLOR),
            (self._member.closed_eyes > 0, "閉眼", _FLAW_COLOR),
        ]
        left = area.left()
        for applies, text, color in badges:
            if applies:
                width = self.fontMetrics().horizontalAdvance(text) + 16
                badge = QRect(left, area.top(), width, self.fontMetrics().height() + 8)
                painter.fillRect(badge, color)
                painter.setPen(Qt.GlobalColor.white)
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)
                left += width + 4

    def _paint_checkbox(self, painter: QPainter, rect: QRect) -> None:
        option = QStyleOptionButton()
        option.initFrom(self)
        option.rect = rect
        option.text = "移走"
        option.state |= QStyle.StateFlag.State_On if self.checked else QStyle.StateFlag.State_Off
        self.style().drawControl(QStyle.ControlElement.CE_CheckBox, option, painter, self)


class GroupView(QScrollArea):
    selection_changed = Signal()
    group_seen = Signal()

    def __init__(self):
        super().__init__()
        self._loader = ImageLoader(max_size=1280, capacity=48, parent=self)
        # 原尺寸的照片很占記憶體，一次只載入一張，快速切換時只載入最後停留的那張。
        self._full_images = ImageLoader(
            max_size=16384, capacity=3, parent=self, threads=1, max_pending=1
        )
        self._cards: list[_PhotoCard] = []
        self._columns = 0
        self.locked = False
        """為 True 時只能檢視，不能改變勾選。"""
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 點照片後方向鍵仍用來切換照片組
        self.show_group(None)

    def show_group(self, item: GroupItem | None) -> None:
        content = QWidget()
        self._grid = QGridLayout(content)
        self._cards = []
        for i, member in enumerate(item.group.members if item else ()):
            path = member.photo.path
            card = _PhotoCard(member, path in item.checked, self._loader)
            card.clicked.connect(lambda card=card, path=path: self._toggle(item, card, path))
            card.double_clicked.connect(lambda i=i: self._open_viewer(item, i))
            card.displayed.connect(lambda: self._mark_seen(item))
            self._loader.loaded.connect(card.update)
            self._cards.append(card)
        self._columns = 0
        self._arrange()
        self.setWidget(content)

    def clear_images(self) -> None:
        self._loader.clear()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self) -> None:
        fitting = max(1, self.viewport().width() // (_CARD_MIN_SIZE.width() + _MARGIN))
        columns = min(fitting, len(self._cards))
        if columns != self._columns:
            self._columns = columns
            for i, card in enumerate(self._cards):
                self._grid.addWidget(card, i // columns, i % columns)

    def _mark_seen(self, item: GroupItem) -> None:
        """畫面內的照片都顯示出來才算看過，快速略過、還在載入的組不算。"""
        visible = (card for card in self._cards if not card.visibleRegion().isEmpty())
        if not item.seen and all(card.is_displayed for card in visible):
            item.seen = True
            self.group_seen.emit()

    def _open_viewer(self, item: GroupItem, index: int) -> None:
        viewer = PhotoViewer(item, index, self._loader, self._full_images, self.window())
        viewer.finished.connect(self._full_images.clear)
        viewer.open()

    def _toggle(self, item: GroupItem, card: _PhotoCard, path) -> None:
        if self.locked:
            return
        item.checked ^= {path}
        card.checked = path in item.checked
        card.update()
        self.selection_changed.emit()
