from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


class RealtimeSpectrogramView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._input_audio = np.zeros(0, dtype=np.float32)
        self._output_audio = np.zeros(0, dtype=np.float32)
        self._sample_rate = 48000
        self.setMinimumHeight(340)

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
        painter.fillRect(self.rect(), QColor(8, 11, 20))

        margin = 14
        label_width = 92
        gap = 18
        lane_height = max(1, (self.height() - margin * 2 - gap * 2) // 3)
        width = max(1, self.width() - margin * 2 - label_width)
        x = margin + label_width

        if self._input_audio.size < 1024 or self._output_audio.size < 1024:
            painter.setPen(QPen(QColor(130, 145, 170), 1))
            painter.setFont(QFont("Consolas", 10))
            painter.drawText(self.rect(), Qt.AlignCenter, "waiting for audio...")
            return

        input_db = self._spectrogram_db(self._input_audio)
        output_db = self._spectrogram_db(self._output_audio)
        frame_count = min(input_db.shape[1], output_db.shape[1])
        input_db = input_db[:, -frame_count:]
        output_db = output_db[:, -frame_count:]
        removed_db = np.maximum(input_db - output_db, 0.0)

        shared_top = max(float(np.max(input_db)), float(np.max(output_db)))
        shared_bottom = shared_top - 82.0

        lanes = [
            ("INPUT", self._colorize(input_db, vmin=shared_bottom, vmax=shared_top)),
            ("OUTPUT", self._colorize(output_db, vmin=shared_bottom, vmax=shared_top)),
            ("REMOVED", self._colorize(removed_db, vmin=0.0, vmax=28.0)),
        ]

        for index, (label, image) in enumerate(lanes):
            top = margin + index * (lane_height + gap)
            rect = QRectF(x, top, width, lane_height)
            self._draw_lane(painter, rect, label, image)

        painter.setPen(QPen(QColor(138, 152, 176), 1))
        painter.setFont(QFont("Consolas", 8))
        seconds = max(self._input_audio.size, self._output_audio.size) / max(self._sample_rate, 1)
        painter.drawText(
            QRectF(x, self.height() - 18, width, 14),
            Qt.AlignRight | Qt.AlignVCenter,
            f"last {seconds:.1f}s | newest on right | high freq at top",
        )

    def _draw_lane(
        self,
        painter: QPainter,
        rect: QRectF,
        label: str,
        rgb: np.ndarray,
    ) -> None:
        painter.setPen(QPen(QColor(180, 192, 215), 1))
        painter.setFont(QFont("Consolas", 9))
        painter.drawText(
            QRectF(8, rect.top(), rect.left() - 14, rect.height()),
            Qt.AlignVCenter | Qt.AlignRight,
            label,
        )

        image = self._to_qimage(rgb)
        pixmap = QPixmap.fromImage(image).scaled(
            int(rect.width()),
            int(rect.height()),
            Qt.IgnoreAspectRatio,
            Qt.FastTransformation,
        )
        painter.drawPixmap(int(rect.left()), int(rect.top()), pixmap)
        painter.setPen(QPen(QColor(42, 50, 70), 1))
        painter.drawRect(rect)
        painter.setPen(QPen(QColor(40, 48, 68), 1, Qt.DashLine))
        for index in range(1, 5):
            x = rect.left() + rect.width() * index / 5
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))

    def _spectrogram_db(
        self,
        audio: np.ndarray,
        *,
        n_fft: int = 1024,
        hop: int = 384,
        max_frequency: float = 12000.0,
    ) -> np.ndarray:
        if audio.size < n_fft:
            audio = np.pad(audio, (0, n_fft - audio.size))

        frame_count = 1 + max(0, (audio.size - n_fft) // hop)
        frames = np.lib.stride_tricks.sliding_window_view(audio, n_fft)[::hop][:frame_count]
        window = np.hanning(n_fft).astype(np.float32)
        spectrum = np.fft.rfft(frames * window, axis=1)
        magnitude = np.abs(spectrum).T
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(self._sample_rate, 1))
        max_bin = int(np.searchsorted(freqs, max_frequency, side="right"))
        db = 20.0 * np.log10(magnitude[:max_bin] + 1e-8)
        return np.flipud(db.astype(np.float32, copy=False))

    @staticmethod
    def _colorize(values: np.ndarray, *, vmin: float, vmax: float) -> np.ndarray:
        normalized = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        stops = np.array(
            [
                [8, 10, 24],
                [30, 35, 82],
                [28, 93, 160],
                [35, 164, 148],
                [245, 199, 76],
                [255, 242, 190],
            ],
            dtype=np.float32,
        )
        scaled = normalized * (len(stops) - 1)
        left = np.floor(scaled).astype(np.int32)
        right = np.clip(left + 1, 0, len(stops) - 1)
        mix = (scaled - left)[..., None]
        return (stops[left] * (1.0 - mix) + stops[right] * mix).astype(np.uint8)

    @staticmethod
    def _to_qimage(rgb: np.ndarray) -> QImage:
        rgb = np.ascontiguousarray(rgb)
        height, width, _channels = rgb.shape
        image = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888)
        return image.copy()

    @staticmethod
    def _prepare(audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return np.nan_to_num(audio, copy=False)
