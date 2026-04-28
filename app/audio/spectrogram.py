from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def write_spectrogram_comparison(
    *,
    input_audio: np.ndarray,
    output_audio: np.ndarray,
    sample_rate: int,
    output_path: Path,
    max_frequency: float = 12000.0,
) -> None:
    input_audio = _prepare_audio(input_audio)
    output_audio = _prepare_audio(output_audio)
    sample_count = min(input_audio.size, output_audio.size)
    if sample_count < 1024:
        raise RuntimeError("可用于绘图的音频太短，请先运行几秒钟再生成声纹图。")

    input_audio = input_audio[-sample_count:]
    output_audio = output_audio[-sample_count:]

    input_db = _spectrogram_db(input_audio, sample_rate, max_frequency=max_frequency)
    output_db = _spectrogram_db(output_audio, sample_rate, max_frequency=max_frequency)
    shared_top = max(float(np.max(input_db)), float(np.max(output_db)))
    shared_bottom = shared_top - 80.0

    input_panel = _colorize(input_db, vmin=shared_bottom, vmax=shared_top)
    output_panel = _colorize(output_db, vmin=shared_bottom, vmax=shared_top)

    removed_db = np.maximum(input_db - output_db, 0.0)
    removed_panel = _colorize(removed_db, vmin=0.0, vmax=28.0)

    image = _stack_panels(
        [
            ("INPUT", input_panel),
            ("OUTPUT", output_panel),
            ("REMOVED ENERGY", removed_panel),
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_png(output_path, image)


def _prepare_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size == 0:
        return audio
    return np.nan_to_num(audio, copy=False)


def _spectrogram_db(
    audio: np.ndarray,
    sample_rate: int,
    *,
    max_frequency: float,
    n_fft: int = 1024,
    hop: int = 256,
) -> np.ndarray:
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))

    frame_count = 1 + max(0, (audio.size - n_fft) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(audio, n_fft)[::hop][:frame_count]
    window = np.hanning(n_fft).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=1)
    magnitude = np.abs(spectrum).T
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    max_bin = int(np.searchsorted(freqs, max_frequency, side="right"))
    magnitude = magnitude[:max_bin]
    db = 20.0 * np.log10(magnitude + 1e-8)
    return np.flipud(db.astype(np.float32, copy=False))


def _colorize(values: np.ndarray, *, vmin: float, vmax: float) -> np.ndarray:
    normalized = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    stops = np.array(
        [
            [10, 12, 32],
            [42, 35, 92],
            [34, 94, 168],
            [42, 161, 152],
            [240, 210, 82],
            [255, 246, 196],
        ],
        dtype=np.float32,
    )
    scaled = normalized * (len(stops) - 1)
    left = np.floor(scaled).astype(np.int32)
    right = np.clip(left + 1, 0, len(stops) - 1)
    mix = (scaled - left)[..., None]
    rgb = stops[left] * (1.0 - mix) + stops[right] * mix
    return rgb.astype(np.uint8)


def _stack_panels(panels: list[tuple[str, np.ndarray]]) -> np.ndarray:
    target_width = 1100
    panel_height = 230
    gap = 28
    label_height = 24
    width = target_width
    height = len(panels) * (panel_height + label_height) + (len(panels) - 1) * gap
    canvas = np.full((height, width, 3), 14, dtype=np.uint8)

    y = 0
    for label, panel in panels:
        _draw_text(canvas, 14, y + 5, label)
        y += label_height
        resized = _resize_nearest(panel, width, panel_height)
        canvas[y : y + panel_height, :, :] = resized
        y += panel_height + gap
    return canvas


def _resize_nearest(image: np.ndarray, width: int, height: int) -> np.ndarray:
    y_index = np.linspace(0, image.shape[0] - 1, height).astype(np.int32)
    x_index = np.linspace(0, image.shape[1] - 1, width).astype(np.int32)
    return image[y_index][:, x_index]


_FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "G": ("01111", "10000", "10000", "10011", "10001", "10001", "01110"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    " ": ("000", "000", "000", "000", "000", "000", "000"),
}


def _draw_text(image: np.ndarray, x: int, y: int, text: str) -> None:
    scale = 2
    cursor = x
    for char in text.upper():
        glyph = _FONT.get(char)
        if glyph is None:
            cursor += 6 * scale
            continue
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                y0 = y + row * scale
                x0 = cursor + col * scale
                image[y0 : y0 + scale, x0 : x0 + scale] = (230, 238, 245)
        cursor += (len(glyph[0]) + 1) * scale


def _write_png(path: Path, rgb: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("PNG writer expects an RGB uint8 image.")

    height, width, _channels = rgb.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
