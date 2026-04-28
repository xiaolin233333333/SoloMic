from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.audio.device_manager import AudioDevice, AudioDeviceManager
from app.recorder.audio.raw_recorder import RawAudioRecorder, RawRecorderConfig


class RawRecorderWindow(QMainWindow):
    status_signal = Signal(str)
    level_signal = Signal(float)

    def __init__(self, *, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root
        self.device_manager = AudioDeviceManager()
        self.recorder = RawAudioRecorder(output_dir=project_root / "raw_recordings")

        self.input_devices: list[AudioDevice] = []
        self.input_combo = QComboBox()
        self.sample_rate_combo = QComboBox()
        self.status_label = QLabel("空闲")
        self.level_label = QLabel("0.0000")
        self.path_label = QLabel(str((project_root / "raw_recordings").resolve()))
        self.log_output = QTextEdit()
        self.refresh_button = QPushButton("刷新设备")
        self.start_button = QPushButton("开始录制")
        self.stop_button = QPushButton("停止录制")

        self._build_ui()
        self._bind_events()
        self.refresh_devices()
        self.status_signal.connect(self._append_log)
        self.level_signal.connect(self._update_level)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.recorder.stop()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        self.setWindowTitle("SoloMic 原始录音器")
        self.resize(760, 520)

        for rate in ("16000", "32000", "44100", "48000"):
            self.sample_rate_combo.addItem(rate)
        self.sample_rate_combo.setCurrentText("48000")

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.addWidget(self._build_record_group())
        root_layout.addWidget(self._build_status_group())
        root_layout.addLayout(self._build_action_row())
        root_layout.addWidget(self._build_log_group(), stretch=1)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪")

    def _build_record_group(self) -> QGroupBox:
        group = QGroupBox("录音设置")
        layout = QFormLayout(group)
        layout.addRow("输入设备", self.input_combo)
        layout.addRow("采样率", self.sample_rate_combo)
        layout.addRow("保存目录", self.path_label)
        return group

    def _build_status_group(self) -> QGroupBox:
        group = QGroupBox("录音状态")
        layout = QFormLayout(group)
        layout.addRow("当前状态", self.status_label)
        layout.addRow("输入电平", self.level_label)
        return group

    def _build_action_row(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(self.refresh_button)
        layout.addStretch(1)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        self.stop_button.setEnabled(False)
        return layout

    def _build_log_group(self) -> QGroupBox:
        group = QGroupBox("录音日志")
        layout = QVBoxLayout(group)
        self.log_output.setReadOnly(True)
        layout.addWidget(self.log_output)
        return group

    def _bind_events(self) -> None:
        self.refresh_button.clicked.connect(self.refresh_devices)
        self.start_button.clicked.connect(self.start_recording)
        self.stop_button.clicked.connect(self.stop_recording)

    def refresh_devices(self) -> None:
        try:
            self.input_devices = self.device_manager.list_input_devices()
            default_input, _ = self.device_manager.get_default_devices()
        except Exception as exc:
            self._show_error(f"枚举输入设备失败：{exc}")
            return

        self.input_combo.clear()
        selected_row = 0
        for row, device in enumerate(self.input_devices):
            self.input_combo.addItem(device.label, userData=device.index)
            if default_input is not None and device.index == default_input:
                selected_row = row

        if self.input_devices:
            self.input_combo.setCurrentIndex(selected_row)

        self._append_log("输入设备列表已刷新。")

    def start_recording(self) -> None:
        device = self._current_device()
        if device is None:
            self._show_error("请选择一个输入设备。")
            return

        config = RawRecorderConfig(
            input_device_index=device.index,
            sample_rate=int(self.sample_rate_combo.currentText()),
        )

        try:
            output_path = self.recorder.start(
                config,
                on_status=self._emit_status_signal,
                on_level=self._emit_level_signal,
            )
        except Exception as exc:
            self._show_error(f"启动录音失败：{exc}")
            return

        self.status_label.setText("录制中")
        self.statusBar().showMessage("正在录制原始音频")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._append_log(f"录音文件保存到：{output_path}")

    def stop_recording(self) -> None:
        self.recorder.stop()
        self.status_label.setText("已停止")
        self.statusBar().showMessage("录音已停止")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _current_device(self) -> AudioDevice | None:
        chosen_index = self.input_combo.currentData()
        for device in self.input_devices:
            if device.index == chosen_index:
                return device
        return None

    def _update_level(self, level: float) -> None:
        self.level_label.setText(f"{level:.4f}")

    def _emit_status_signal(self, message: str) -> None:
        self.status_signal.emit(message)

    def _emit_level_signal(self, level: float) -> None:
        self.level_signal.emit(level)

    def _append_log(self, message: str) -> None:
        self.log_output.append(message)

    def _show_error(self, message: str) -> None:
        self._append_log(message)
        QMessageBox.critical(self, "SoloMic 原始录音器错误", message)
