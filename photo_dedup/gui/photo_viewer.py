"""放大檢視同一組的照片。"""

from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .formatting import format_size
from .group_list import GroupItem
from .image_loader import ImageLoader


class _Canvas(QWidget):
    """顯示一張照片，點一下在符合視窗與放大之間切換，放大時移動滑鼠看不同位置。

    切換照片時維持同樣的大小與位置，才能比較同一處的細節。
    """

    def __init__(self, full_size: QSize, previews: ImageLoader, full_images: ImageLoader):
        super().__init__()
        self._full_size = full_size
        self._previews = previews
        self._full_images = full_images
        self._path: Path | None = None
        self._zoomed = False
        self._cursor = QPoint()
        self._fitted = QPixmap()
        self._fitted_key = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        previews.loaded.connect(self.update)
        full_images.loaded.connect(self.update)

    def show_photo(self, path: Path) -> None:
        self._path = path
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._zoomed = not self._zoomed
            self._cursor = event.position().toPoint()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._zoomed:
            self._cursor = event.position().toPoint()
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        pixmap = self._full_images.get(self._path)
        if pixmap is None or pixmap.isNull():
            pixmap = self._previews.get(self._path)  # 原尺寸載入前先顯示較小的版本
        if pixmap is None or pixmap.isNull():
            painter.setPen(Qt.GlobalColor.white)
            message = "載入中…" if pixmap is None else "無法顯示"
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)
            return
        bounds = self._full_size if self._zoomed else self.size()
        size = pixmap.size().scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio)
        if self._zoomed:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        else:
            pixmap = self._fit(pixmap, size)
        left = _offset(self.width(), size.width(), self._cursor.x())
        top = _offset(self.height(), size.height(), self._cursor.y())
        painter.drawPixmap(QRect(left, top, size.width(), size.height()), pixmap)

    def _fit(self, pixmap: QPixmap, size: QSize) -> QPixmap:
        """縮小時取平均，直接繪製會產生鋸齒而看不出清晰度的差別。"""
        size = size * self.devicePixelRatioF()
        key = (pixmap.cacheKey(), size)
        if key != self._fitted_key:
            self._fitted = pixmap.scaled(size, mode=Qt.TransformationMode.SmoothTransformation)
            self._fitted_key = key
        return self._fitted


def _offset(view: int, image: int, cursor: int) -> int:
    """照片比畫面小時置中，否則依滑鼠在畫面中的相對位置決定看到哪一段。"""
    if image <= view:
        return (view - image) // 2
    return round((view - image) * min(max(cursor / view, 0), 1))


class PhotoViewer(QDialog):
    def __init__(
        self,
        item: GroupItem,
        index: int,
        previews: ImageLoader,
        full_images: ImageLoader,
        parent: QWidget,
    ):
        super().__init__(parent)
        self._item = item
        self._index = index
        self.setWindowTitle("放大檢視")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1200, 800)
        self.setWindowState(Qt.WindowState.WindowMaximized)

        photos = [member.photo for member in item.group.members]
        # 以組內最大的照片為準，縮小版放大到同樣大小才能比較同一處。
        full_size = QSize(max(p.width for p in photos), max(p.height for p in photos))
        self._canvas = _Canvas(full_size, previews, full_images)
        self._description = QLabel()
        self._description.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout()
        for text, step in (("← 上一張", -1), ("下一張 →", 1)):
            button = QPushButton(text)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 方向鍵由視窗處理
            button.setAutoDefault(False)
            button.clicked.connect(lambda _, step=step: self._step(step))
            row.addWidget(button)
        row.addWidget(self._description, 1)
        row.addWidget(QLabel("點照片放大或縮小，放大時移動滑鼠看不同位置"))
        layout = QVBoxLayout(self)
        layout.addWidget(self._canvas, 1)
        layout.addLayout(row)
        self._step(0)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Left:
            self._step(-1)
        elif event.key() == Qt.Key.Key_Right:
            self._step(1)
        else:
            super().keyPressEvent(event)

    def _step(self, step: int) -> None:
        members = self._item.group.members
        self._index = (self._index + step) % len(members)
        member = members[self._index]
        photo = member.photo
        details = [f"{self._index + 1} / {len(members)}"]
        if member.is_keeper:
            details.append("保留照片")
        if member.is_regraded:
            details.append("調色版")
        if member.is_blurred:
            details.append("失焦")
        if member.closed_eyes:
            details.append("閉眼")
        if photo.path in self._item.checked:
            details.append("已勾選移走")
        details += [
            f"{photo.width} × {photo.height}",
            format_size(photo.size),
            photo.path.name,
        ]
        self._description.setText(" · ".join(details))
        self._description.setToolTip(str(photo.path))
        self._canvas.show_photo(photo.path)
