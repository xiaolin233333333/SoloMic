from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


class RealtimeWaveformView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._input_audio = np.zeros(0, dtype=np.float32)
        self._output_audio = np.zeros(0, dtype=np.float32)
        self._sample_rate = 48000
        self.setMinimumHeight(220)

    def set_audio(
        self,
        *,
        input_audio: np.ndarray,
        output_audio: np.ndarray,
        sample_rate: int,
    ) -> None:
        self._input_audio = self._prepare(input_audio)
        self._output_audio = self._prepare(output_audio)
        self._sample_rate = sample_rate
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802, ANN001
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.fillRect(self.rect(), QColor(10, 14, 24))

        margin = 16
        label_width = 84
        gap = 12
        width = max(1, self.width() - margin * 2 - label_width)
        lane_height = max(1, (self.height() - margin * 2 - gap) // 2)
        x = margin + label_width
        input_rect = QRectF(x, margin, width, lane_height)
        output_rect = QRectF(x, margin + lane_height + gap, width, lane_height)

        self._draw_lane(
            painter,
            input_rect,
            label="INPUT",
            audio=self._input_audio,
            color=QColor(84, 220, 255),
        )
        self._draw_lane(
            painter,
            output_rect,
            label="OUTPUT",
            audio=self._output_audio,
            color=QColor(255, 194, 87),
        )
        self._draw_time_axis(painter, input_rect, output_rect)
        self._draw_legend(painter)

    def _draw_lane(
        self,
        painter: QPainter,
        rect: QRectF,
        *,
        label: str,
        audio: np.ndarray,
        color: QColor,
    ) -> None:
        painter.setPen(QPen(QColor(38, 46, 66), 1))
        painter.drawRect(rect)
        painter.setPen(QPen(QColor(31, 40, 58), 1))
        for index in range(1, 4):
            y = rect.top() + rect.height() * index / 4
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))

        painter.setPen(QPen(QColor(178, 190, 210), 1))
        painter.setFont(QFont("Consolas", 9))
        painter.drawText(
            QRectF(8, rect.top(), rect.left() - 14, rect.height()),
            Qt.AlignVCenter | Qt.AlignRight,
            label,
        )

        if audio.size < 16:
            painter.setPen(QPen(QColor(92, 105, 128), 1))
            painter.drawText(rect, Qt.AlignCenter, "等待音频输入...")
            return

        envelope = self._peak_envelope(audio, max(1, int(rect.width())))
        peak = max(0.04, float(np.percentile(np.abs(audio), 99.4)) * 1.35)
        mid_y = rect.center().y()
        half_height = rect.height() * 0.46

        painter.setPen(QPen(color, 1))
        for index, (min_value, max_value) in enumerate(envelope):
            x = int(rect.left()) + index
            y1 = mid_y - np.clip(max_value / peak, -1.0, 1.0) * half_height
            y2 = mid_y - np.clip(min_value / peak, -1.0, 1.0) * half_height
            painter.drawLine(x, int(y1), x, int(y2))

        painter.setPen(QPen(QColor(82, 94, 118), 1))
        painter.drawLine(int(rect.left()), int(mid_y), int(rect.right()), int(mid_y))

    def _draw_time_axis(
        self,
        painter: QPainter,
        input_rect: QRectF,
        output_rect: QRectF,
    ) -> None:
        if self._sample_rate <= 0:
            return
        seconds = max(self._input_audio.size, self._output_audio.size) / self._sample_rate
        if seconds <= 0:
            return

        painter.setPen(QPen(QColor(60, 72, 96), 1, Qt.DashLine))
        left = input_rect.left()
        right = input_rect.right()
        top = input_rect.top()
        bottom = output_rect.bottom()
        for index in range(1, 6):
            x = left + input_rect.width() * index / 6
            painter.drawLine(int(x), int(top), int(x), int(bottom))

        painter.setPen(QPen(QColor(136, 150, 176), 1))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(
            QRectF(left, bottom - 18, right - left, 16),
            Qt.AlignRight | Qt.AlignVCenter,
            f"last {seconds:.1f}s | newest audio on the right",
        )

    def _draw_legend(self, painter: QPainter) -> None:
        painter.setFont(QFont("Microsoft YaHei", 8))
        painter.setPen(QPen(QColor(144, 157, 180), 1))
        painter.drawText(
            QRectF(12, self.height() - 20, self.width() - 24, 16),
            Qt.AlignLeft | Qt.AlignVCenter,
            "Blue = input | Yellow = output | lower spikes mean transient noise is reduced",
        )

    @staticmethod
    def _prepare(audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return np.nan_to_num(audio, copy=False)

    @staticmethod
    def _peak_envelope(audio: np.ndarray, width: int) -> np.ndarray:
        if audio.size <= width:
            padded = np.pad(audio, (0, width - audio.size))
            return np.column_stack([padded, padded])

        samples_per_pixel = int(np.ceil(audio.size / width))
        padded_size = samples_per_pixel * width
        padded = np.pad(audio, (0, padded_size - audio.size), mode="constant")
        frames = padded.reshape(width, samples_per_pixel)
        return np.column_stack([np.min(frames, axis=1), np.max(frames, axis=1)])
