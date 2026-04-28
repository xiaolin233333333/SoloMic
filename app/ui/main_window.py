from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.audio.device_manager import AudioDevice, AudioDeviceManager
from app.audio.processing_engine import AudioProcessingEngine, ProcessingConfig
from app.config.models import AppConfig
from app.models.factory import create_model
from app.ui.realtime_spectrogram import RealtimeSpectrogramView
from app.ui.realtime_waveform import RealtimeWaveformView
from app.voiceprint.embedder import SpeakerEmbedder
from app.voiceprint.isolation import VoiceIsolationProcessor, VoiceIsolationSettings
from app.voiceprint.profile import VoiceProfileManager
from app.voiceprint.recorder import VoiceEnrollmentRecorder


SOURCE_MICROPHONE = "microphone"
SOURCE_AUDIO_FILE = "audio_file"


class MainWindow(QMainWindow):
    status_signal = Signal(str)
    levels_signal = Signal(float, float)
    latency_signal = Signal(float)
    voice_match_signal = Signal(float, float)
    enrollment_progress_signal = Signal(int)
    enrollment_finished_signal = Signal(bool, str)

    def __init__(self, *, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root
        self.config_path = project_root / "config.json"
        self.device_manager = AudioDeviceManager()
        self.engine = AudioProcessingEngine()
        self.app_config = AppConfig.load(self.config_path)
        self.voice_profile_manager = VoiceProfileManager(project_root=project_root)

        self.input_devices: list[AudioDevice] = []
        self.output_devices: list[AudioDevice] = []
        self._loading_config = False

        self.source_combo = QComboBox()
        self.input_combo = QComboBox()
        self.output_combo = QComboBox()
        self.sample_rate_combo = QComboBox()
        self.block_size_combo = QComboBox()
        self.file_path_edit = QLineEdit()
        self.file_browse_button = QPushButton("选择文件")
        self.file_loop_checkbox = QCheckBox("循环播放")
        self.model_combo = QComboBox()
        self.model_detail_label = QLabel("")
        self.model_strength_value_label = QLabel("75%")
        self.input_level_label = QLabel("0.0000")
        self.output_level_label = QLabel("0.0000")
        self.latency_label = QLabel("0 ms")
        self.status_label = QLabel("空闲")
        self.log_output = QTextEdit()
        self.start_button = QPushButton("开始处理")
        self.stop_button = QPushButton("停止")
        self.refresh_button = QPushButton("刷新设备")
        self.spectrogram_button = QPushButton("生成声纹对比图")
        self.voice_enable_checkbox = QCheckBox("启用声纹隔离")
        self.enroll_voice_button = QPushButton("录入我的声纹（30秒）")
        self.load_voice_button = QPushButton("加载声纹")
        self.voice_status_label = QLabel("未加载")
        self.voice_match_label = QLabel("0%")
        self.voice_gain_label = QLabel("100%")
        self.voice_match_stats_label = QLabel("暂无")
        self.voice_progress_bar = QProgressBar()
        self.voice_high_slider = QSlider(Qt.Horizontal)
        self.voice_low_slider = QSlider(Qt.Horizontal)
        self.voice_attenuation_slider = QSlider(Qt.Horizontal)
        self.voice_smoothing_slider = QSlider(Qt.Horizontal)
        self.strength_slider = QSlider(Qt.Horizontal)
        self.state_timer = QTimer(self)
        self.waveform_timer = QTimer(self)
        self.waveform_view = RealtimeWaveformView()
        self.spectrogram_view = RealtimeSpectrogramView()
        self._voice_match_history: deque[tuple[float, float]] = deque()

        self._build_ui()
        self._bind_events()
        self._load_config_into_ui()
        self.refresh_devices()
        self._update_source_mode()
        self._update_model_description()
        self._update_voice_profile_state()

        self.state_timer.setInterval(400)
        self.state_timer.timeout.connect(self._sync_engine_state)
        self.waveform_timer.setInterval(100)
        self.waveform_timer.timeout.connect(self._update_realtime_waveform)
        self.status_signal.connect(self._append_log)
        self.levels_signal.connect(self._update_levels)
        self.latency_signal.connect(self._update_latency)
        self.voice_match_signal.connect(self._update_voice_match)
        self.enrollment_progress_signal.connect(self.voice_progress_bar.setValue)
        self.enrollment_finished_signal.connect(self._finish_voice_enrollment)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.engine.stop()
        self._save_config()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        self.setWindowTitle("SoloMic 开发版")
        self.resize(1080, 980)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.addWidget(self._build_source_group())
        root_layout.addWidget(self._build_model_group())
        root_layout.addWidget(self._build_voice_isolation_group())
        root_layout.addWidget(self._build_monitor_group())
        root_layout.addWidget(self._build_waveform_group())
        root_layout.addWidget(self._build_realtime_spectrogram_group())
        root_layout.addLayout(self._build_action_row())
        root_layout.addWidget(self._build_log_group(), stretch=1)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪")

    def _build_source_group(self) -> QGroupBox:
        group = QGroupBox("输入与输出")
        layout = QFormLayout(group)

        self.source_combo.addItem("麦克风输入", userData=SOURCE_MICROPHONE)
        self.source_combo.addItem("音频文件输入", userData=SOURCE_AUDIO_FILE)

        for rate in ("16000", "32000", "44100", "48000"):
            self.sample_rate_combo.addItem(rate)
        for block_size in ("160", "320", "480", "960"):
            self.block_size_combo.addItem(block_size)

        file_row = QHBoxLayout()
        file_row.addWidget(self.file_path_edit, stretch=1)
        file_row.addWidget(self.file_browse_button)

        layout.addRow("输入来源", self.source_combo)
        layout.addRow("麦克风设备", self.input_combo)
        layout.addRow("音频文件", file_row)
        layout.addRow("", self.file_loop_checkbox)
        layout.addRow("监听输出", self.output_combo)
        layout.addRow("采样率", self.sample_rate_combo)
        layout.addRow("块大小", self.block_size_combo)
        return group

    def _build_model_group(self) -> QGroupBox:
        group = QGroupBox("模型设置")
        layout = QFormLayout(group)

        self.model_combo.addItem("无模型（直通）", userData="none")
        self.model_combo.addItem("实时基础降噪", userData="realtime_basic")
        self.model_combo.addItem("DeepFilterNet（实时实验）", userData="deepfilternet_realtime")
        self.model_combo.addItem("DeepFilterNet（质量优先）", userData="deepfilternet_quality")
        self.model_combo.addItem("DeepFilterNet（二进制文件模式）", userData="deepfilternet_cli")

        self.strength_slider.setMinimum(0)
        self.strength_slider.setMaximum(100)
        self.strength_slider.setSingleStep(5)
        self.model_detail_label.setWordWrap(True)

        strength_row = QHBoxLayout()
        strength_row.addWidget(self.strength_slider, stretch=1)
        strength_row.addWidget(self.model_strength_value_label)

        layout.addRow("处理模型", self.model_combo)
        layout.addRow("模型说明", self.model_detail_label)
        layout.addRow("降噪强度", strength_row)
        return group

    def _build_voice_isolation_group(self) -> QGroupBox:
        group = QGroupBox("声纹隔离")
        layout = QFormLayout(group)

        self.voice_progress_bar.setRange(0, 100)
        self.voice_progress_bar.setValue(0)
        for slider in (
            self.voice_high_slider,
            self.voice_low_slider,
            self.voice_attenuation_slider,
            self.voice_smoothing_slider,
        ):
            slider.setRange(0, 100)
            slider.setSingleStep(5)

        button_row = QHBoxLayout()
        button_row.addWidget(self.enroll_voice_button)
        button_row.addWidget(self.load_voice_button)

        high_row = QHBoxLayout()
        high_row.addWidget(self.voice_high_slider, stretch=1)
        high_row.addWidget(QLabel("目标阈值"))

        low_row = QHBoxLayout()
        low_row.addWidget(self.voice_low_slider, stretch=1)
        low_row.addWidget(QLabel("非目标阈值"))

        attenuation_row = QHBoxLayout()
        attenuation_row.addWidget(self.voice_attenuation_slider, stretch=1)
        attenuation_row.addWidget(QLabel("非目标保留"))

        smoothing_row = QHBoxLayout()
        smoothing_row.addWidget(self.voice_smoothing_slider, stretch=1)
        smoothing_row.addWidget(QLabel("平滑速度"))

        layout.addRow("", self.voice_enable_checkbox)
        layout.addRow("声纹操作", button_row)
        layout.addRow("录入进度", self.voice_progress_bar)
        layout.addRow("Profile 状态", self.voice_status_label)
        layout.addRow("目标匹配度", self.voice_match_label)
        layout.addRow("10秒匹配统计", self.voice_match_stats_label)
        layout.addRow("输出增益", self.voice_gain_label)
        layout.addRow("高阈值", high_row)
        layout.addRow("低阈值", low_row)
        layout.addRow("压低后音量", attenuation_row)
        layout.addRow("增益平滑", smoothing_row)
        return group

    def _build_monitor_group(self) -> QGroupBox:
        group = QGroupBox("运行监控")
        layout = QFormLayout(group)
        layout.addRow("输入电平", self.input_level_label)
        layout.addRow("输出电平", self.output_level_label)
        layout.addRow("估算延迟", self.latency_label)
        layout.addRow("引擎状态", self.status_label)
        return group

    def _build_waveform_group(self) -> QGroupBox:
        group = QGroupBox("实时输入 / 输出波形")
        layout = QVBoxLayout(group)
        layout.addWidget(self.waveform_view)
        return group

    def _build_realtime_spectrogram_group(self) -> QGroupBox:
        group = QGroupBox("实时频谱瀑布图")
        layout = QVBoxLayout(group)
        layout.addWidget(self.spectrogram_view)
        return group

    def _build_action_row(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(self.refresh_button)
        layout.addWidget(self.spectrogram_button)
        layout.addStretch(1)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        self.stop_button.setEnabled(False)
        return layout

    def _build_log_group(self) -> QGroupBox:
        group = QGroupBox("运行日志")
        layout = QVBoxLayout(group)
        self.log_output.setReadOnly(True)
        layout.addWidget(self.log_output)
        return group

    def _bind_events(self) -> None:
        self.refresh_button.clicked.connect(self.refresh_devices)
        self.file_browse_button.clicked.connect(self.browse_audio_file)
        self.start_button.clicked.connect(self.start_processing)
        self.stop_button.clicked.connect(self.stop_processing)
        self.spectrogram_button.clicked.connect(self.export_spectrogram)
        self.enroll_voice_button.clicked.connect(self.enroll_voice_profile)
        self.load_voice_button.clicked.connect(self.load_voice_profile)
        self.source_combo.currentIndexChanged.connect(self._update_source_mode)
        self.model_combo.currentIndexChanged.connect(self._update_model_description)
        self.strength_slider.valueChanged.connect(self._update_strength_label)
        self.voice_enable_checkbox.stateChanged.connect(self._save_config)
        self.voice_high_slider.valueChanged.connect(self._save_config)
        self.voice_low_slider.valueChanged.connect(self._save_config)
        self.voice_attenuation_slider.valueChanged.connect(self._save_config)
        self.voice_smoothing_slider.valueChanged.connect(self._save_config)

    def _load_config_into_ui(self) -> None:
        self._loading_config = True
        try:
            self._select_combo_by_data(self.source_combo, self.app_config.input.source_type)
            self.file_path_edit.setText(self.app_config.input.audio_file)
            self.file_loop_checkbox.setChecked(self.app_config.input.loop_audio_file)
            self.sample_rate_combo.setCurrentText(str(self.app_config.input.sample_rate))
            self.block_size_combo.setCurrentText(str(self.app_config.input.block_size))
            self._select_combo_by_data(self.model_combo, self.app_config.model.model_name)
            self.strength_slider.setValue(self.app_config.model.strength)
            self.voice_enable_checkbox.setChecked(self.app_config.voice_isolation.enabled)
            self.voice_high_slider.setValue(self.app_config.voice_isolation.high_threshold)
            self.voice_low_slider.setValue(self.app_config.voice_isolation.low_threshold)
            self.voice_attenuation_slider.setValue(
                self.app_config.voice_isolation.non_target_gain
            )
            self.voice_smoothing_slider.setValue(self.app_config.voice_isolation.smoothing)
        finally:
            self._loading_config = False
        self._update_strength_label()

    def refresh_devices(self) -> None:
        try:
            self.input_devices = self.device_manager.list_input_devices()
            self.output_devices = self.device_manager.list_output_devices()
            default_input, default_output = self.device_manager.get_default_devices()
        except Exception as exc:
            self._show_error(f"枚举音频设备失败：{exc}")
            return

        self._fill_device_combo(
            self.input_combo,
            self.input_devices,
            preferred_index=self.app_config.input.input_device_index or default_input,
        )
        self._fill_device_combo(
            self.output_combo,
            self.output_devices,
            preferred_index=self.app_config.output.output_device_index or default_output,
        )
        self._append_log("音频设备列表已刷新。")

    def browse_audio_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择音频文件",
            str(self.project_root),
            "音频文件 (*.wav *.flac *.ogg *.mp3);;所有文件 (*.*)",
        )
        if file_path:
            self.file_path_edit.setText(file_path)
            self._append_log(f"已选择音频文件：{file_path}")

    def start_processing(self) -> None:
        output_device = self._current_device(self.output_combo, self.output_devices)
        if output_device is None:
            self._show_error("请选择监听输出设备。")
            return

        source_type = str(self.source_combo.currentData())
        input_device = self._current_device(self.input_combo, self.input_devices)
        file_path = self.file_path_edit.text().strip()
        model_name = str(self.model_combo.currentData())
        strength = self.strength_slider.value()
        sample_rate = int(self.sample_rate_combo.currentText())

        if source_type == SOURCE_MICROPHONE and input_device is None:
            self._show_error("当前是麦克风输入模式，请先选择输入设备。")
            return

        if source_type == SOURCE_AUDIO_FILE and not file_path:
            self._show_error("当前是音频文件输入模式，请先选择一个音频文件。")
            return

        model = create_model(
            model_name=model_name,
            project_root=self.project_root,
            strength=strength,
            sample_rate=sample_rate,
        )
        try:
            voice_isolation = self._create_voice_isolation(sample_rate)
        except Exception as exc:
            self._show_error(f"声纹隔离启动失败：{exc}")
            return

        config = ProcessingConfig(
            source_type=source_type,
            input_device_index=input_device.index if input_device is not None else None,
            output_device_index=output_device.index,
            audio_file_path=file_path or None,
            sample_rate=sample_rate,
            block_size=int(self.block_size_combo.currentText()),
            channels=self.app_config.input.channels,
            loop_audio_file=self.file_loop_checkbox.isChecked(),
            model=model,
            voice_isolation=voice_isolation,
        )

        try:
            self.engine.start(
                config,
                on_status=self._emit_status_signal,
                on_levels=self._emit_levels_signal,
                on_latency=self._emit_latency_signal,
                on_voice_match=self._emit_voice_match_signal,
            )
        except Exception as exc:
            self._show_error(f"启动处理失败：{exc}")
            return

        self.app_config.input.source_type = source_type
        self.app_config.input.input_device_index = (
            input_device.index if input_device is not None else None
        )
        self.app_config.input.audio_file = file_path
        self.app_config.input.loop_audio_file = self.file_loop_checkbox.isChecked()
        self.app_config.input.sample_rate = config.sample_rate
        self.app_config.input.block_size = config.block_size
        self.app_config.output.output_device_index = output_device.index
        self.app_config.model.model_name = model_name
        self.app_config.model.strength = strength
        self._save_config()

        self.status_label.setText("运行中")
        self.statusBar().showMessage("处理链路运行中")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.state_timer.start()
        self.waveform_timer.start()
        self._append_log(
            f"已启动处理 | 来源={self.source_combo.currentText()} | 模型={self.model_combo.currentText()} | 强度={strength}%"
        )

    def stop_processing(self) -> None:
        self.engine.stop()
        self._finalize_stopped_state(status="已停止", message="处理链路已停止")
        self._append_log("已停止处理。")

    def export_spectrogram(self) -> None:
        try:
            output_path = self.engine.export_spectrogram_comparison(
                self.project_root / "logs" / "spectrograms"
            )
        except Exception as exc:
            self._show_error(f"生成声纹对比图失败：{exc}")
            return

        self._append_log(f"声纹对比图已生成：{output_path}")
        QMessageBox.information(self, "SoloMic", f"声纹对比图已生成：\n{output_path}")

    def enroll_voice_profile(self) -> None:
        if self.engine.is_running:
            self._show_error("请先停止实时处理，再录入声纹。")
            return

        input_device = self._current_device(self.input_combo, self.input_devices)
        if input_device is None:
            self._show_error("请先选择用于录入声纹的麦克风设备。")
            return

        sample_rate = int(self.sample_rate_combo.currentText())
        self.enroll_voice_button.setEnabled(False)
        self.voice_progress_bar.setValue(0)
        self.voice_status_label.setText("正在录入 30 秒声纹...")
        self._append_log("开始录入声纹，请用正常语速连续说话 30 秒。")

        thread = threading.Thread(
            target=self._enroll_voice_worker,
            args=(input_device.index, sample_rate),
            daemon=True,
            name="solomic-voice-enrollment",
        )
        thread.start()

    def _enroll_voice_worker(self, input_device_index: int, sample_rate: int) -> None:
        try:
            recorder = VoiceEnrollmentRecorder(
                input_device_index=input_device_index,
                sample_rate=sample_rate,
                channels=1,
                duration_seconds=30,
            )
            audio = recorder.record(
                on_progress=lambda value: self.enrollment_progress_signal.emit(
                    int(value * 100)
                ),
                on_status=self._emit_status_signal,
            )
            self._emit_status_signal("声纹音频录制完成，正在生成 embedding...")
            embedder = SpeakerEmbedder(project_root=self.project_root)
            profile = self.voice_profile_manager.save_default_profile(
                audio=audio,
                sample_rate=sample_rate,
                embedder=embedder,
            )
            self.enrollment_finished_signal.emit(
                True,
                f"声纹录入完成：{profile.duration_seconds:.1f}s，已保存 default profile。",
            )
        except Exception as exc:
            self.enrollment_finished_signal.emit(False, f"声纹录入失败：{exc}")

    def _finish_voice_enrollment(self, success: bool, message: str) -> None:
        self.enroll_voice_button.setEnabled(True)
        self._append_log(message)
        if success:
            self.voice_progress_bar.setValue(100)
            self.voice_enable_checkbox.setEnabled(True)
            self.voice_enable_checkbox.setChecked(True)
            self._update_voice_profile_state()
            QMessageBox.information(self, "SoloMic", message)
            return
        self.voice_status_label.setText("录入失败")
        QMessageBox.critical(self, "SoloMic 错误", message)

    def load_voice_profile(self) -> None:
        try:
            self.voice_profile_manager.load_default_embedding()
            profile = self.voice_profile_manager.load_default_profile()
        except Exception as exc:
            self._show_error(str(exc))
            return

        self.voice_status_label.setText(
            f"已加载 default | {profile.duration_seconds:.1f}s | {profile.backend}"
        )
        self.voice_enable_checkbox.setEnabled(True)
        self._append_log("已加载 default 声纹 profile。")

    def _create_voice_isolation(self, sample_rate: int) -> VoiceIsolationProcessor | None:
        if not self.voice_enable_checkbox.isChecked():
            return None

        target_embedding = self.voice_profile_manager.load_default_embedding()
        settings = VoiceIsolationSettings(
            enabled=True,
            high_threshold=self.voice_high_slider.value() / 100.0,
            low_threshold=self.voice_low_slider.value() / 100.0,
            non_target_gain=self.voice_attenuation_slider.value() / 100.0,
            smoothing=max(1, self.voice_smoothing_slider.value()) / 100.0,
        )
        embedder = SpeakerEmbedder(project_root=self.project_root)
        return VoiceIsolationProcessor(
            target_embedding=target_embedding,
            embedder=embedder,
            settings=settings,
            sample_rate=sample_rate,
            on_match=self._emit_voice_match_signal,
            on_status=self._emit_status_signal,
        )

    def _update_source_mode(self) -> None:
        source_type = str(self.source_combo.currentData())
        microphone_mode = source_type == SOURCE_MICROPHONE
        self.input_combo.setEnabled(microphone_mode)
        self.file_path_edit.setEnabled(not microphone_mode)
        self.file_browse_button.setEnabled(not microphone_mode)
        self.file_loop_checkbox.setEnabled(not microphone_mode)

    def _update_model_description(self) -> None:
        model_name = str(self.model_combo.currentData())
        if model_name == "realtime_basic":
            text = (
                "低延迟实时降噪后端。"
                " 适合麦克风实时处理，也可以用于音频文件流式测试。"
                " 效果会弱于 DeepFilterNet 文件版，但能实时运行。"
            )
            self.strength_slider.setEnabled(True)
        elif model_name == "deepfilternet_realtime":
            text = (
                "DeepFilterNet 官方模型的实时实验后端。"
                " 首次启动会加载模型，可能需要等待几秒。"
                " 建议块大小先用 480，采样率用 48000。"
            )
            self.strength_slider.setEnabled(True)
        elif model_name == "deepfilternet_quality":
            text = (
                "质量优先的 DeepFilterNet 实时后端。"
                " 会增加约 200ms 延迟，用前后文缓冲调用官方 enhance 管线，"
                " 并限制最大衰减、补偿响度，优先改善人声发闷和电音问题。"
                " 请使用 48000 采样率。"
            )
            self.strength_slider.setEnabled(True)
        elif model_name == "deepfilternet_cli":
            text = (
                "使用官方 deep-filter.exe 处理文件输入。"
                " 当前环境下优先支持音频文件测试，不直接对实时麦克风流做逐帧推理。"
            )
            self.strength_slider.setEnabled(False)
        else:
            text = "不做降噪处理，直接将输入音频送往输出设备。"
            self.strength_slider.setEnabled(False)
        self.model_detail_label.setText(text)

    def _update_strength_label(self) -> None:
        self.model_strength_value_label.setText(f"{self.strength_slider.value()}%")

    def _update_levels(self, input_level: float, output_level: float) -> None:
        if input_level >= 0:
            self.input_level_label.setText(f"{input_level:.4f}")
        if output_level >= 0:
            self.output_level_label.setText(f"{output_level:.4f}")

    def _emit_status_signal(self, message: str) -> None:
        self.status_signal.emit(message)

    def _emit_levels_signal(self, input_level: float, output_level: float) -> None:
        self.levels_signal.emit(input_level, output_level)

    def _emit_latency_signal(self, latency_ms: float) -> None:
        self.latency_signal.emit(latency_ms)

    def _emit_voice_match_signal(self, similarity: float, gain: float) -> None:
        self.voice_match_signal.emit(similarity, gain)

    def _update_latency(self, latency_ms: float) -> None:
        self.latency_label.setText(f"{latency_ms:.0f} ms")

    def _update_voice_match(self, similarity: float, gain: float) -> None:
        self.voice_match_label.setText(f"{similarity * 100:.1f}%")
        self.voice_gain_label.setText(f"{gain * 100:.0f}%")
        now = time.monotonic()
        self._voice_match_history.append((now, similarity))
        while self._voice_match_history and now - self._voice_match_history[0][0] > 10.0:
            self._voice_match_history.popleft()
        values = [item[1] for item in self._voice_match_history]
        if values:
            average = sum(values) / len(values)
            self.voice_match_stats_label.setText(
                f"平均 {average * 100:.1f}% | 最高 {max(values) * 100:.1f}% | 最低 {min(values) * 100:.1f}%"
            )

    def _update_realtime_waveform(self) -> None:
        input_audio, output_audio, sample_rate = self.engine.recent_audio(seconds=6.0)
        self.waveform_view.set_audio(
            input_audio=input_audio,
            output_audio=output_audio,
            sample_rate=sample_rate,
        )
        self.spectrogram_view.set_audio(
            input_audio=input_audio,
            output_audio=output_audio,
            sample_rate=sample_rate,
        )

    def _sync_engine_state(self) -> None:
        if self.start_button.isEnabled():
            return
        if self.engine.is_running:
            return

        self._finalize_stopped_state(status="空闲", message="处理链路已结束")
        self._append_log("处理链路已自然结束。")

    def _finalize_stopped_state(self, *, status: str, message: str) -> None:
        self.state_timer.stop()
        self.waveform_timer.stop()
        self._update_realtime_waveform()
        self.status_label.setText(status)
        self.statusBar().showMessage(message)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _save_config(self, *_args) -> None:  # noqa: ANN002
        if self._loading_config:
            return
        self.app_config.voice_isolation.enabled = self.voice_enable_checkbox.isChecked()
        self.app_config.voice_isolation.high_threshold = self.voice_high_slider.value()
        self.app_config.voice_isolation.low_threshold = self.voice_low_slider.value()
        self.app_config.voice_isolation.non_target_gain = (
            self.voice_attenuation_slider.value()
        )
        self.app_config.voice_isolation.smoothing = self.voice_smoothing_slider.value()
        self.app_config.save(self.config_path)

    def _update_voice_profile_state(self) -> None:
        if not self.voice_profile_manager.has_default_profile():
            self.voice_status_label.setText("未录入")
            self.voice_enable_checkbox.setChecked(False)
            self.voice_enable_checkbox.setEnabled(False)
            return
        try:
            profile = self.voice_profile_manager.load_default_profile()
        except Exception as exc:
            self.voice_status_label.setText(f"Profile 异常：{exc}")
            self.voice_enable_checkbox.setChecked(False)
            self.voice_enable_checkbox.setEnabled(False)
            return
        self.voice_enable_checkbox.setEnabled(True)
        self.voice_status_label.setText(
            f"已录入 default | {profile.duration_seconds:.1f}s | {profile.created_at}"
        )

    def _append_log(self, message: str) -> None:
        self.log_output.append(message)

    def _show_error(self, message: str) -> None:
        self._append_log(message)
        QMessageBox.critical(self, "SoloMic 错误", message)

    @staticmethod
    def _fill_device_combo(
        combo: QComboBox,
        devices: list[AudioDevice],
        *,
        preferred_index: int | None,
    ) -> None:
        combo.clear()
        selected_row = 0
        for row, device in enumerate(devices):
            combo.addItem(device.label, userData=device.index)
            if preferred_index is not None and device.index == preferred_index:
                selected_row = row
        if devices:
            combo.setCurrentIndex(selected_row)

    @staticmethod
    def _current_device(combo: QComboBox, devices: list[AudioDevice]) -> AudioDevice | None:
        chosen_index = combo.currentData()
        for device in devices:
            if device.index == chosen_index:
                return device
        return None

    @staticmethod
    def _select_combo_by_data(combo: QComboBox, value: str) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return
