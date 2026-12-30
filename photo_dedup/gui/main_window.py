"""主視窗。"""

import json
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    GroupSelection,
    MoveResult,
    ReadFailure,
    ScanProgress,
    ScanResult,
    Similarity,
    keep_all,
)
from .formatting import format_duration, format_size
from .group_list import GroupItem, GroupListModel, GroupListView
from .group_view import GroupView
from .image_loader import ImageLoader
from .move_thread import MoveThread
from .scan_thread import ScanThread
from .source_panel import SourcePanel

_SOURCES_KEY = "sources"
_REMOVED_LOCATION_KEY = "removed_location"
_SIMILARITY_KEY = "similarity"


def _sum_checked(items: list[GroupItem]) -> tuple[int, int]:
    """勾選的張數與可省下的空間。"""
    return sum(len(item.checked) for item in items), sum(item.checked_size for item in items)


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings, cache_path: Path, decisions_path: Path):
        super().__init__()
        self._settings = settings
        self._cache_path = cache_path
        self._decisions_path = decisions_path
        self._scan_thread: ScanThread | None = None
        self._move_thread: MoveThread | None = None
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
        self._similarity = QComboBox()
        self._similarity.addItems(list(Similarity))
        self._similarity.setCurrentText(settings.value(_SIMILARITY_KEY, Similarity.STANDARD))
        self._similarity.setToolTip("改變後按下掃描重新分組，已分析過的照片不必重新讀取。")
        self._similarity.currentTextChanged.connect(
            lambda text: settings.setValue(_SIMILARITY_KEY, text)
        )
        scan_row = QHBoxLayout()
        scan_row.addWidget(QLabel("相似程度"))
        scan_row.addWidget(self._similarity)
        scan_row.addWidget(self._scan_button)
        scan_row.addWidget(self._status, 1)
        scan_row.addWidget(self._progress_bar, 1)
        scan_row.addWidget(self._failures_button)

        self._duplicates = GroupListView(GroupListModel(self))
        self._similars = GroupListView(GroupListModel(self))
        self._lists = QTabWidget()
        for group_list in (self._duplicates, self._similars):
            self._lists.addTab(group_list, "")
            group_list.current_changed.connect(self._show_current_group)
        self._lists.currentChanged.connect(self._list_switched)
        self._group_view = GroupView()
        self._group_view.selection_changed.connect(self._selection_changed)
        # 在繪製照片時發出，因此等繪製結束後才更新其他元件。
        self._group_view.group_seen.connect(
            self._group_seen, Qt.ConnectionType.QueuedConnection
        )
        self._keep_button = QPushButton("整組都留")
        self._keep_button.setToolTip(
            "記住這組照片都要留下，之後掃描不再列出，除非有新的重複或相似照片。不會移動任何檔案。"
        )
        self._keep_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # 按下後方向鍵仍可切換照片組
        self._keep_button.clicked.connect(self._keep_current_group)
        current_group = QWidget()
        group_layout = QVBoxLayout(current_group)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(self._group_view, 1)
        group_layout.addWidget(self._keep_button, 0, Qt.AlignmentFlag.AlignRight)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._lists)
        splitter.addWidget(current_group)
        splitter.setSizes([340, 940])
        splitter.setStretchFactor(1, 1)

        self._summary = QLabel()
        self._location_label = QLabel()
        # 位置很長時截斷，不撐寬視窗，完整位置顯示在工具提示。
        self._location_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._choose_location_button = QPushButton("變更…")
        self._choose_location_button.clicked.connect(self._choose_location)
        self._default_location_button = QPushButton("使用預設位置")
        self._default_location_button.clicked.connect(lambda: self._set_location(None))
        self._move_button = QPushButton("移走…")
        self._move_button.clicked.connect(self._confirm_move)
        self._move_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # 取消後方向鍵仍可切換照片組
        move_row = QHBoxLayout()
        move_row.addWidget(self._summary)
        move_row.addSpacing(24)
        move_row.addWidget(self._location_label, 1)
        move_row.addWidget(self._choose_location_button)
        move_row.addWidget(self._default_location_button)
        move_row.addWidget(self._move_button)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(self._source_panel)
        layout.addLayout(scan_row)
        layout.addWidget(splitter, 1)
        layout.addLayout(move_row)
        self.setCentralWidget(content)
        self._update_scan_button()
        self._update_list_titles()
        self._update_summary()
        self._show_location()

    @property
    def _group_list(self) -> GroupListView:
        """目前顯示的清單，勾選的統計與操作都只針對這個清單。"""
        return self._lists.currentWidget()

    @property
    def _groups(self) -> GroupListModel:
        return self._group_list.model()

    def closeEvent(self, event) -> None:
        self.hide()
        if self._scan_thread:
            self._scan_thread.stop()
            self._scan_thread.wait()
        if self._move_thread:
            self._move_thread.finished.disconnect()  # 視窗已關閉，不再顯示結果
            self._move_thread.stop()
            self._move_thread.wait()
        for loader in self.findChildren(ImageLoader):
            loader.stop()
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
        self._scan_thread = ScanThread(
            self._source_panel.sources(),
            self._cache_path,
            self._decisions_path,
            Similarity(self._similarity.currentText()),
            self,
        )
        self._scan_thread.progressed.connect(self._show_progress)
        self._scan_thread.finished.connect(self._scan_finished)
        self._source_panel.setEnabled(False)
        self._similarity.setEnabled(False)
        self._scan_button.setText("停止")
        self._progress_bar.show()
        self._scan_thread.start()
        self._update_move_button()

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
        self._similarity.setEnabled(True)
        self._scan_button.setText("掃描")
        self._scan_button.setEnabled(True)
        if thread.result:
            self._show_result(thread.result)
        else:
            self._status.setText("已停止掃描。" if thread.stopped else "掃描時發生未預期的錯誤。")
        self._update_move_button()
        thread.deleteLater()

    def _show_result(self, result: ScanResult) -> None:
        duplicates = [group for group in result.groups if not group.has_similar]
        similars = [group for group in result.groups if group.has_similar]
        self._status.setText(
            f"已掃描 {result.total_photos:,} 張照片"
            f"（完整讀取 {result.fully_read:,} 張，沿用快取 {result.from_cache:,} 張），"
            f"找到 {len(duplicates):,} 組重複照片、{len(similars):,} 組相似照片。"
        )
        self._failures = result.failures
        self._failures_button.setText(f"讀不到的檔案（{len(result.failures):,}）")
        self._failures_button.setVisible(bool(result.failures))
        self._group_view.clear_images()
        self._duplicates.model().set_groups(duplicates)
        self._similars.model().set_groups(similars)
        self._show_first_group(self._duplicates)
        self._show_first_group(self._similars)

    def _show_first_group(self, group_list: GroupListView) -> None:
        if group_list.model().items:
            group_list.setCurrentIndex(group_list.model().index(0))
        self._update_list_titles()
        self._list_switched()

    def _update_list_titles(self) -> None:
        for group_list, title in ((self._duplicates, "重複"), (self._similars, "相似")):
            count = len(group_list.model().items)
            self._lists.setTabText(self._lists.indexOf(group_list), f"{title}（{count:,}）")

    def _list_switched(self) -> None:
        self._show_current_group()
        self._update_summary()
        self._group_list.setFocus()

    def _show_current_group(self) -> None:
        row = self._group_list.currentIndex().row()
        self._group_view.show_group(self._groups.items[row] if row >= 0 else None)

    def _selection_changed(self) -> None:
        self._groups.refresh(self._group_list.currentIndex().row())
        self._update_summary()

    def _group_seen(self) -> None:
        self._group_list.viewport().update()
        self._update_summary()

    def _update_summary(self) -> None:
        count, size = _sum_checked(self._groups.items)
        seen = sum(item.seen for item in self._groups.items)
        self._summary.setText(
            f"看過 {seen:,} / {len(self._groups.items):,} 組 · "
            f"已勾選 {count:,} 張 · 可省下 {format_size(size)}"
        )
        self._update_move_button()

    def _update_move_button(self) -> None:
        idle = not self._scan_thread and not self._move_thread
        self._move_button.setEnabled(idle and any(item.checked for item in self._groups.items))
        self._keep_button.setEnabled(idle and bool(self._groups.items))

    def _keep_current_group(self) -> None:
        row = self._group_list.currentIndex().row()
        keep_all(self._groups.items[row].group, decisions_path=self._decisions_path)
        self._groups.remove(row)
        self._update_list_titles()
        self._list_switched()
        self._status.setText("已記住這組照片都要留下，之後掃描不再列出。")

    def _location(self) -> Path | None:
        """自訂的待移除資料夾位置，使用預設位置時為 None。"""
        saved = self._settings.value(_REMOVED_LOCATION_KEY, "")
        return Path(saved) if saved else None

    def _choose_location(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "選擇待移除資料夾的位置")
        if folder:
            self._set_location(Path(folder))

    def _set_location(self, location: Path | None) -> None:
        self._settings.setValue(_REMOVED_LOCATION_KEY, str(location) if location else "")
        self._show_location()

    def _show_location(self) -> None:
        location = self._location()
        text = f"待移除資料夾的位置：{location or '各來源資料夾內'}"
        self._location_label.setText(text)
        self._location_label.setToolTip(text)
        self._default_location_button.setVisible(location is not None)

    def _confirm_move(self) -> None:
        # 視窗開著時照片仍可能載入完成而變成看過，因此先固定兩種範圍各有哪些組。
        checked = [item for item in self._groups.items if item.checked]
        seen = [item for item in checked if item.seen]
        unseen_count = len(checked) - len(seen)
        dialog = QMessageBox(self)
        dialog.setWindowTitle("移走照片")
        move_button = dialog.addButton("移走", QMessageBox.ButtonRole.AcceptRole)
        cancel_button = dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel_button)
        include_unseen = QCheckBox(f"一併移走沒看過的 {unseen_count:,} 組")
        include_unseen.setChecked(self._group_list is self._duplicates)

        def chosen() -> list[GroupItem]:
            return checked if include_unseen.isChecked() else seen

        def describe() -> None:
            self._describe_move(dialog, chosen())
            move_button.setEnabled(bool(chosen()))

        include_unseen.toggled.connect(describe)
        if unseen_count:
            dialog.setCheckBox(include_unseen)
        describe()
        dialog.exec()
        if dialog.clickedButton() is move_button:
            self._start_move(chosen())

    def _describe_move(self, dialog: QMessageBox, items: list[GroupItem]) -> None:
        count, size = _sum_checked(items)
        emptied = sum(len(item.checked) == len(item.group.members) for item in items)
        location = self._location()
        details = f"照片會移到{f'「{location}」' if location else '各來源資料夾'}內的待移除資料夾，不會刪除。"
        if emptied:
            details += f"\n\n注意：其中 {emptied:,} 組的照片全部勾選，移走後一張都不會留下。"
        dialog.setIcon(QMessageBox.Icon.Warning if emptied else QMessageBox.Icon.Question)
        dialog.setText(f"將移走 {len(items):,} 組中的 {count:,} 張照片，共 {format_size(size)}。")
        dialog.setInformativeText(details)

    def _start_move(self, items: list[GroupItem]) -> None:
        self._moving_list = self._group_list  # 移走期間仍可切換到另一個清單
        selections = [GroupSelection(item.group, frozenset(item.checked)) for item in items]
        self._move_thread = MoveThread(selections, self._decisions_path, self._location(), self)
        self._move_thread.progressed.connect(self._show_move_progress)
        self._move_thread.finished.connect(self._move_finished)
        self._set_moving(True)
        self._move_thread.start()

    def _set_moving(self, moving: bool) -> None:
        self._source_panel.setEnabled(not moving)
        self._scan_button.setEnabled(not moving and bool(self._source_panel.sources()))
        self._choose_location_button.setEnabled(not moving)
        self._default_location_button.setEnabled(not moving)
        self._group_view.locked = moving
        self._progress_bar.setVisible(moving)
        self._update_move_button()

    def _show_move_progress(self, done: int, total: int) -> None:
        self._status.setText(f"正在移走照片：{done:,} / {total:,} 張")
        self._progress_bar.setRange(0, total)
        self._progress_bar.setValue(done)

    def _move_finished(self) -> None:
        thread, self._move_thread = self._move_thread, None
        self._set_moving(False)
        if thread.result:
            self._moving_list.model().remove_processed(thread.result)
            self._show_first_group(self._moving_list)
            self._show_move_result(thread.result)
        else:
            self._status.setText("移走時發生未預期的錯誤，請重新掃描。")
        thread.deleteLater()

    def _show_move_result(self, result: MoveResult) -> None:
        moved, failures = result.moved, result.failures
        size = sum(photo.photo.size for photo in moved)
        text = f"已移走 {len(moved):,} 張照片，共 {format_size(size)}。"
        if failures:
            text += f"{len(failures):,} 張移動失敗。"
        if result.decision_error:
            text += "要留下的決定沒有記下，已停止移走。"
        self._status.setText(text)
        lines = [text]
        if result.decision_error:
            lines += [
                "",
                f"最後處理的一組，要留下的照片無法記下（{result.decision_error}），下次掃描會再次列出。",
                "還沒處理的照片組仍在清單中，排除問題後可以再次移走。",
            ]
        if failures:
            lines += ["", f"移動失敗（{len(failures):,}）"]
            lines += [f"{failure.photo.path}\t{failure.reason}" for failure in failures]
        if moved:
            lines += ["", f"已移走（{len(moved):,}）"]
            lines += [f"{photo.photo.path}\t→ {photo.destination}" for photo in moved]
        self._show_lines("移走結果", lines)

    def _show_failures(self) -> None:
        self._show_lines(
            "讀不到的檔案", [f"{failure.path}\t{failure.reason}" for failure in self._failures]
        )

    def _show_lines(self, title: str, lines: list[str]) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(800, 400)
        text = QPlainTextEdit("\n".join(lines))
        text.setReadOnly(True)
        text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(text)
        layout.addWidget(buttons)
        dialog.exec()
