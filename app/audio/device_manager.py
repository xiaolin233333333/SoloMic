from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import sounddevice as sd


@dataclass(slots=True)
class AudioDevice:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    hostapi_name: str

    @property
    def label(self) -> str:
        return (
            f"{self.name} | {self.hostapi_name} | "
            f"in:{self.max_input_channels} out:{self.max_output_channels}"
        )


class AudioDeviceManager:
    def list_devices(self) -> list[AudioDevice]:
        raw_devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        devices: list[AudioDevice] = []
        for index, raw in enumerate(raw_devices):
            hostapi_index = int(raw["hostapi"])
            hostapi_name = str(hostapis[hostapi_index]["name"])
            devices.append(
                AudioDevice(
                    index=index,
                    name=str(raw["name"]),
                    max_input_channels=int(raw["max_input_channels"]),
                    max_output_channels=int(raw["max_output_channels"]),
                    default_samplerate=float(raw["default_samplerate"]),
                    hostapi_name=hostapi_name,
                )
            )

        return devices

    def list_input_devices(self) -> list[AudioDevice]:
        return self._filter_by_direction(self.list_devices(), want_input=True)

    def list_output_devices(self) -> list[AudioDevice]:
        return self._filter_by_direction(self.list_devices(), want_input=False)

    def get_default_devices(self) -> tuple[int | None, int | None]:
        default_input, default_output = sd.default.device
        input_index = int(default_input) if default_input is not None and default_input >= 0 else None
        output_index = int(default_output) if default_output is not None and default_output >= 0 else None
        return input_index, output_index

    @staticmethod
    def _filter_by_direction(
        devices: Iterable[AudioDevice], *, want_input: bool
    ) -> list[AudioDevice]:
        if want_input:
            return [device for device in devices if device.max_input_channels > 0]
        return [device for device in devices if device.max_output_channels > 0]
