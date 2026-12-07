from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from boiling_data.flashx.batch import (
    ConfigKeys,
    FlashXBatch,
    FlashXSample,
    collate_samples,
)
from boiling_data.quantization import QuantizedField, block_rows


@dataclass
class FlashXForecastBatch:
    """A batch of input windows and the target windows that follow them."""

    input: FlashXBatch
    target: FlashXBatch

    @property
    def batch_size(self) -> int:
        return self.input.batch_size

    def to(
        self, device: torch.device, non_blocking: bool = False
    ) -> "FlashXForecastBatch":
        return FlashXForecastBatch(
            self.input.to(device, non_blocking),
            self.target.to(device, non_blocking),
        )

    def pin_memory(self) -> "FlashXForecastBatch":
        return FlashXForecastBatch(self.input.pin_memory(), self.target.pin_memory())


@dataclass(frozen=True)
class QuantizedFrames:
    """Frames of a field kept as 16-bit levels, (..., frames, height, width), with the
    low and step of each block, (..., frames, block rows, block columns), in the dtype
    the frames decode to. They take half the bytes of float32 to copy, so they are
    best decoded where they are used, such as on a GPU."""

    levels: torch.Tensor
    low: torch.Tensor
    step: torch.Tensor
    block_size: int

    @classmethod
    def of(
        cls, quantized: QuantizedField, block_size: int, dtype: torch.dtype
    ) -> "QuantizedFrames":
        low, step = (
            torch.from_numpy(values).to(dtype)
            for values in (quantized.low, quantized.step)
        )
        return cls(torch.from_numpy(quantized.levels), low, step, block_size)

    @property
    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.levels, self.low, self.step

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)

    @property
    def shape(self) -> torch.Size:
        return self.levels.shape

    @property
    def dtype(self) -> torch.dtype:
        """The dtype the levels decode to."""
        return self.low.dtype

    def __getitem__(self, index: int | slice) -> "QuantizedFrames":
        """The frames at index along the first axis, still quantized."""
        return self.map_tensors(lambda tensor: tensor[index])

    def map_tensors(
        self, function: Callable[[torch.Tensor], torch.Tensor]
    ) -> "QuantizedFrames":
        return QuantizedFrames(
            function(self.levels),
            function(self.low),
            function(self.step),
            self.block_size,
        )

    def to(self, device: torch.device, non_blocking: bool = False) -> "QuantizedFrames":
        return self.map_tensors(
            lambda tensor: tensor.to(device, non_blocking=non_blocking)
        )

    def pin_memory(self) -> "QuantizedFrames":
        return self.map_tensors(lambda tensor: tensor.pin_memory())

    def copy_(self, source: "QuantizedFrames") -> None:
        for tensor, source_tensor in zip(self.tensors, source.tensors, strict=True):
            tensor.copy_(source_tensor)

    def decode(self) -> torch.Tensor:
        """The values the levels encode, on the levels' device."""
        decoded = torch.empty(self.shape, dtype=self.dtype, device=self.levels.device)
        self.decode_into(decoded)
        return decoded

    @torch.no_grad()
    def decode_into(self, out: torch.Tensor) -> None:
        """Writes the values the levels encode to out, a contiguous tensor of the
        levels' shape on their device."""
        out.copy_(self.levels)
        *leading, height, width = out.shape
        # as in quantization.dequantize, each block row broadcasts its lows and steps
        # over its rows, rather than repeating them to every cell
        low, step = (
            values.repeat_interleave(self.block_size, dim=-1)[..., :width]
            for values in (self.low, self.step)
        )
        for run in block_rows(height, self.block_size):
            cells = out[..., run.cells, :].view(*leading, run.count, run.height, width)
            torch.addcmul(
                low[..., run.blocks, None, :],
                cells,
                step[..., run.blocks, None, :],
                out=cells,
            )


type Frames = torch.Tensor | QuantizedFrames


def decoded(frames: Frames) -> torch.Tensor:
    return frames.decode() if isinstance(frames, QuantizedFrames) else frames


@dataclass(frozen=True)
class QuantizedForecastBatch:
    """A FlashXForecastBatch whose quantized fields still hold their levels, half the
    bytes of float32 to pin and to copy to a GPU. decode gives the FlashXForecastBatch,
    decoded on device; fields that hold values pass through it unchanged."""

    input: dict[str, Frames]
    target: dict[str, Frames]
    configs: Sequence[Mapping[str, Any]]
    config_keys: ConfigKeys = field(default_factory=dict)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def batch_size(self) -> int:
        return len(self.configs)

    def to(
        self, device: torch.device, non_blocking: bool = False
    ) -> "QuantizedForecastBatch":
        return self._map(
            lambda frames: frames.to(device, non_blocking=non_blocking), device
        )

    def pin_memory(self) -> "QuantizedForecastBatch":
        return self._map(lambda frames: frames.pin_memory(), self.device)

    @torch.no_grad()
    def decode(self) -> FlashXForecastBatch:
        return FlashXForecastBatch(
            self._decoded_windows(self.input), self._decoded_windows(self.target)
        )

    def _decoded_windows(self, fields: Mapping[str, Frames]) -> FlashXBatch:
        return FlashXBatch(
            {name: decoded(frames) for name, frames in fields.items()},
            list(self.configs),
            self.config_keys,
            self.device,
        )

    def _map(
        self, function: Callable[[Frames], Frames], device: torch.device
    ) -> "QuantizedForecastBatch":
        return QuantizedForecastBatch(
            {name: function(frames) for name, frames in self.input.items()},
            {name: function(frames) for name, frames in self.target.items()},
            self.configs,
            self.config_keys,
            device,
        )


type FlashXForecastSample = tuple[FlashXSample, FlashXSample]


def flashx_collater(
    samples: Sequence[FlashXForecastSample],
    config_keys: ConfigKeys | None = None,
    device: torch.device | None = None,
) -> FlashXForecastBatch:
    """Collate (input, target) sample pairs into one batch of inputs and one of
    targets, both with config_keys, on device (the CPU by default). Usable as a
    DataLoader ``collate_fn``; bind ``config_keys`` and ``device`` with
    ``functools.partial``."""
    if not samples:
        raise ValueError("cannot collate an empty list of samples")
    config_keys = config_keys or {}
    device = torch.device("cpu") if device is None else device
    return FlashXForecastBatch(
        collate_samples(
            [input_sample for input_sample, _ in samples], config_keys, device
        ),
        collate_samples(
            [target_sample for _, target_sample in samples], config_keys, device
        ),
    )
