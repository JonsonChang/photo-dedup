"""主視窗。"""

import json
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core import ReadFailure, ScanProgress, ScanResult
from .formatting import format_duration, format_size
from .group_list import GroupListModel, GroupListView
from .group_view import GroupView
from .scan_thread import ScanThread
from .source_panel import SourcePanel

_SOURCES_KEY = "sources"


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings, cache_path: Path):
        super().__init__()
        self._settings = settings
        self._cache_path = cache_path
        self._scan_thread: ScanThread | None = None
        self._failures: list[ReadFailure] = []
        self.setWindowTitle("照片去重")
        self.resize(1280, 860)

        saved_sources = json.loads(settings.value(_SOURCES_KEY, "[]"))
        self._source_panel = SourcePanel([Path(source) for source in saved_sources])
        self._source_panel.setMaximumHeight(170)
        self._source_panel.changed.connect(self._save_sources)
        self._source_panel.changed.connect(self._update_scan_button)

        self._scan_button = QPushButton("掃描")
        self._scan_button.clicked.connect(self._toggle_scan)
        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(False)
        self._progress_bar.hide()
        self._status = QLabel("加入來源資料夾後按下掃描。")
        self._failures_button = QPushButton()
        self._failures_button.clicked.connect(self._show_failures)
        self._failures_button.hide()
        scan_row = QHBoxLayout()
        scan_row.addWidget(self._scan_button)
        scan_row.addWidget(self._status, 1)
        scan_row.addWidget(self._progress_bar, 1)
        scan_row.addWidget(self._failures_button)

        self._groups = GroupListModel(self)
        self._group_list = GroupListView(self._groups)
        self._group_view = GroupView()
        self._group_list.current_changed.connect(self._show_group)
        self._group_view.selection_changed.connect(self._selection_changed)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._group_list)
        splitter.addWidget(self._group_view)
        splitter.setSizes([340, 940])
        splitter.setStretchFactor(1, 1)

        self._summary = QLabel()

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(self._source_panel)
        layout.addLayout(scan_row)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._summary)
        self.setCentralWidget(content)
        self._update_scan_button()
        self._update_summary()

    def closeEvent(self, event) -> None:
        if self._scan_thread:
            self.hide()
            self._scan_thread.stop()
            self._scan_thread.wait()
        super().closeEvent(event)

    def _save_sources(self) -> None:
        sources = [str(source) for source in self._source_panel.sources()]
        self._settings.setValue(_SOURCES_KEY, json.dumps(sources, ensure_ascii=False))

    def _update_scan_button(self) -> None:
        self._scan_button.setEnabled(bool(self._source_panel.sources()))

    def _toggle_scan(self) -> None:
        if self._scan_thread:
            self._scan_thread.stop()
            self._scan_button.setEnabled(False)
            self._scan_button.setText("正在停止…")
            return
        self._scan_thread = ScanThread(self._source_panel.sources(), self._cache_path, self)
        self._scan_thread.progressed.connect(self._show_progress)
        self._scan_thread.finished.connect(self._scan_finished)
        self._source_panel.setEnabled(False)
        self._scan_button.setText("停止")
        self._progress_bar.show()
        self._scan_thread.start()

    def _show_progress(self, progress: ScanProgress) -> None:
        text = f"{progress.stage}：{progress.done:,}"
        if progress.total is None:
            text += " 張"
            self._progress_bar.setRange(0, 0)
        else:
            text += f" / {progress.total:,} 張"
            if progress.remaining_seconds is None:
                text += " · 正在估計剩餘時間"
            else:
                text += f" · 約剩 {format_duration(progress.remaining_seconds)}"
            self._progress_bar.setRange(0, max(1, progress.total))
            self._progress_bar.setValue(progress.done)
        self._status.setText(text)

    def _scan_finished(self) -> None:
        thread, self._scan_thread = self._scan_thread, None
        self._progress_bar.hide()
        self._source_panel.setEnabled(True)
        self._scan_button.setText("掃描")
        self._scan_button.setEnabled(True)
        if thread.result:
            self._show_result(thread.result)
        else:
            self._status.setText("已停止掃描。" if thread.stopped else "掃描時發生未預期的錯誤。")
        thread.deleteLater()

    def _show_result(self, result: ScanResult) -> None:
        self._status.setText(
            f"已掃描 {result.total_photos:,} 張照片"
            f"（完整讀取 {result.fully_read:,} 張，沿用快取 {result.from_cache:,} 張），"
            f"找到 {len(result.groups):,} 組重複照片。"
        )
        self._failures = result.failures
        self._failures_button.setText(f"讀不到的檔案（{len(result.failures):,}）")
        self._failures_button.setVisible(bool(result.failures))
        self._group_view.clear_images()
        self._groups.set_groups(result.groups)
        self._group_view.show_group(None)
        if result.groups:
            self._group_list.setCurrentIndex(self._groups.index(0))
        self._update_summary()

    def _show_group(self, row: int) -> None:
        self._group_view.show_group(self._groups.items[row] if row >= 0 else None)

    def _selection_changed(self) -> None:
        self._groups.refresh(self._group_list.currentIndex().row())
        self._update_summary()

    def _update_summary(self) -> None:
        count = sum(len(item.checked) for item in self._groups.items)
        size = sum(item.checked_size for item in self._groups.items)
        self._summary.setText(f"已勾選 {count:,} 張 · 可省下 {format_size(size)}")

    def _show_failures(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("讀不到的檔案")
        dialog.resize(800, 400)
        text = QPlainTextEdit(
            "\n".join(f"{failure.path}\t{failure.reason}" for failure in self._failures)
        )
        text.setReadOnly(True)
        text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(text)
        layout.addWidget(buttons)
        dialog.exec()
