"""在背景載入要顯示的照片。"""

import _winapi
import io
import msvcrt
import os
from collections import OrderedDict
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap

from ..core.reading import complete_jpeg

_FILE_SHARE_ALL = 0x7


def _open_movable(path: Path) -> BinaryIO:
    """開啟照片並允許它同時被移走；Python 內建的 open 會讓載入中的照片移動失敗。"""
    handle = _winapi.CreateFile(
        str(path), _winapi.GENERIC_READ, _FILE_SHARE_ALL, 0, _winapi.OPEN_EXISTING, 0, 0
    )
    return open(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb")


class ImageLoader(QObject):
    """由繪製時呼叫 get 觸發載入，因此只會載入看得到的照片。

    最近要求的優先載入，捲動時已經離開畫面的要求會被捨棄。
    """

    loaded = Signal()
    _decoded = Signal(object, QImage)

    def __init__(
        self, max_size: int, capacity: int, parent=None, *, threads: int = 4, max_pending: int = 64
    ):
        super().__init__(parent)
        self._max_size = max_size
        self._capacity = capacity
        self._threads = threads
        self._max_pending = max_pending
        self._images: OrderedDict[Path, QPixmap] = OrderedDict()
        self._pending: OrderedDict[Path, None] = OrderedDict()
        self._loading: set[Path] = set()
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(threads)
        self._decoded.connect(self._store)

    def get(self, path: Path) -> QPixmap | None:
        """尚未載入時傳回 None 並排入載入；無法載入的照片傳回空的 QPixmap。"""
        if path in self._images:
            self._images.move_to_end(path)
            return self._images[path]
        if path not in self._loading:
            self._pending[path] = None
            self._pending.move_to_end(path)
            if len(self._pending) > self._max_pending:
                self._pending.popitem(last=False)
            self._start_pending()
        return None

    def clear(self) -> None:
        self._images.clear()
        self._pending.clear()

    def stop(self) -> None:
        """放棄還沒開始的載入並等待載入中的完成，之後才能安全結束程式。"""
        self._pending.clear()
        self._pool.waitForDone()

    def _start_pending(self) -> None:
        while self._pending and len(self._loading) < self._threads:
            path, _ = self._pending.popitem()
            self._loading.add(path)
            self._pool.start(lambda path=path: self._decoded.emit(path, self._decode(path)))

    def _decode(self, path: Path) -> QImage:
        try:
            with _open_movable(path) as file:
                data = complete_jpeg(file.read())
            with Image.open(io.BytesIO(data)) as image:
                image.thumbnail((self._max_size, self._max_size))
                rgba = ImageOps.exif_transpose(image).convert("RGBA")
        except Exception:  # 損壞的檔案可能引發各種例外，一律顯示為無法載入
            return QImage()
        image = QImage(
            rgba.tobytes(), rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888
        )
        # 先轉成繪製用的格式，大照片留到介面執行緒才轉換會造成停頓。
        return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)

    def _store(self, path: Path, image: QImage) -> None:
        self._loading.discard(path)
        self._images[path] = QPixmap.fromImage(image)
        if len(self._images) > self._capacity:
            self._images.popitem(last=False)
        self._start_pending()
        self.loaded.emit()
