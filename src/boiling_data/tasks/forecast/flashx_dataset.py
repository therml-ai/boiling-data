import bisect
import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from boiling_data.bubbleml import (
    read_bubbleml,
    read_bubbleml_num_timesteps,
    read_bubbleml_parameters,
    read_bubbleml_quantize_config,
    read_bubbleml_quantized,
)
from boiling_data.flashx.batch import FlashXSample, require_non_empty_sequence
from boiling_data.frozen import freeze
from boiling_data.quantization import QuantizedField, block_rows
from boiling_data.tasks.forecast.flashx_batch import FlashXForecastSample

type Window = tuple[dict[str, torch.Tensor], dict[str, Any]]


class _FlashXForecastWindows(Dataset[FlashXForecastSample]):
    def __init__(
        self,
        paths: Sequence[str | os.PathLike[str]],
        field_names: Sequence[str],
        input_timesteps: int,
        target_timesteps: int,
        start_frame: int = 0,
        stride: int = 1,
        unroll_steps: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """start_frame: windows begin at or after this frame of every file, e.g. to
        skip the start-up transient of each run.
        stride: frames between the starts of consecutive windows. `stride > 1`
        can be used to train on less correlated time windows.
        unroll_steps: target windows a model is unrolled through to reach the
        target, for push-forward training. The target holds every frame of them,
        so its last window is ``target.tail_time_window(target_timesteps)``."""
        if not paths:
            raise ValueError("paths must name at least one BubbleML file")
        require_non_empty_sequence("field_names", field_names)
        for argument, timesteps in (
            ("input_timesteps", input_timesteps),
            ("target_timesteps", target_timesteps),
            ("unroll_steps", unroll_steps),
        ):
            if timesteps < 1:
                raise ValueError(f"{argument} must be positive, not {timesteps}")
        if start_frame < 0:
            raise ValueError(f"start_frame must be non-negative, not {start_frame}")
        if stride < 1:
            raise ValueError(f"stride must be positive, not {stride}")
        self.paths = [Path(path) for path in paths]
        self.field_names = list(field_names)
        self.input_timesteps = input_timesteps
        self.target_timesteps = target_timesteps
        self.start_frame = start_frame
        self.stride = stride
        self.unroll_steps = unroll_steps
        self.dtype = dtype
        self._windows_per_file = [
            self._num_windows(read_bubbleml_num_timesteps(path)) for path in self.paths
        ]
        self._file_offsets = list(
            itertools.accumulate(self._windows_per_file, initial=0)
        )

    def __len__(self) -> int:
        return self._file_offsets[-1]

    @property
    def _window(self) -> int:
        """Frames from the first input frame to the last target frame."""
        return self.input_timesteps + self.unroll_steps * self.target_timesteps

    def _num_windows(self, num_timesteps: int) -> int:
        spare_frames = num_timesteps - self.start_frame - self._window
        return spare_frames // self.stride + 1 if spare_frames >= 0 else 0

    def __getitem__(self, index: int) -> FlashXForecastSample:
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} is out of range for {len(self)} samples")
        file_index = bisect.bisect_right(self._file_offsets, index) - 1
        start = (
            self.start_frame + (index - self._file_offsets[file_index]) * self.stride
        )
        fields, config = self._read_window(file_index, start)
        return (
            FlashXSample(
                {name: data[: self.input_timesteps] for name, data in fields.items()},
                config,
            ),
            FlashXSample(
                {name: data[self.input_timesteps :] for name, data in fields.items()},
                config,
            ),
        )

    def _read_window(self, file_index: int, start: int) -> Window:
        """The window's frames from start of every field, and the file's config."""
        raise NotImplementedError


class FlashXForecastDataset(_FlashXForecastWindows):
    """Forecast windows read from disk as they are indexed: each item reads only its
    window, so files are never held in memory and the dataset is safe to use from
    DataLoader worker processes."""

    def _read_window(self, file_index: int, start: int) -> Window:
        # one read covers the input and target frames, which are contiguous
        simulation = read_bubbleml(
            self.paths[file_index],
            field_names=self.field_names,
            frames=slice(start, start + self._window),
        )
        fields = {
            name: torch.from_numpy(field.data).to(self.dtype)
            for name, field in simulation.fields.items()
        }
        return fields, simulation.parameters.to_dict()


@dataclass(frozen=True)
class _QuantizedFrames:
    """A field's 16-bit levels, and the lows and steps of its blocks in the dtype it
    decodes to. Indexing frames decodes them, as indexing a tensor of values would
    give them."""

    levels: torch.Tensor
    low: torch.Tensor
    step: torch.Tensor
    block_size: int

    @classmethod
    def of(
        cls, field: QuantizedField, block_size: int, dtype: torch.dtype
    ) -> "_QuantizedFrames":
        low, step = (
            torch.from_numpy(values).to(dtype) for values in (field.low, field.step)
        )
        return cls(torch.from_numpy(field.levels), low, step, block_size)

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in (self.levels, self.low, self.step))

    def __getitem__(self, frames: slice) -> torch.Tensor:
        decoded = self.levels[frames].to(self.low.dtype)
        frames_count, height, width = decoded.shape
        # as in quantization.dequantize, each block row broadcasts its lows and steps
        # over its rows, rather than repeating them to every cell
        low, step = (
            values[frames].repeat_interleave(self.block_size, dim=2)[:, :, :width]
            for values in (self.low, self.step)
        )
        for run in block_rows(height, self.block_size):
            cells = decoded[:, run.cells].view(
                frames_count, run.count, run.height, width
            )
            torch.addcmul(
                low[:, run.blocks, None], cells, step[:, run.blocks, None], out=cells
            )
        return decoded


type LoadedFile = tuple[dict[str, torch.Tensor | _QuantizedFrames], dict[str, Any]]


class FlashXInMemoryForecastDataset(_FlashXForecastWindows):
    """The same windows as FlashXForecastDataset, but every file is loaded into CPU
    memory once, when the dataset is built. keep_quantized: a quantized file keeps
    its 16-bit levels in memory, about half the bytes of float32, and each window is
    decoded as it is read; files that hold values load as values either way."""

    def __init__(
        self,
        paths: Sequence[str | os.PathLike[str]],
        field_names: Sequence[str],
        input_timesteps: int,
        target_timesteps: int,
        start_frame: int = 0,
        stride: int = 1,
        unroll_steps: int = 1,
        dtype: torch.dtype = torch.float32,
        keep_quantized: bool = False,
    ) -> None:
        super().__init__(
            paths,
            field_names,
            input_timesteps,
            target_timesteps,
            start_frame,
            stride,
            unroll_steps,
            dtype,
        )
        self.keep_quantized = keep_quantized
        self._loaded: dict[int, LoadedFile] = {
            file_index: self._load(path)
            for file_index, path in enumerate(self.paths)
            if self._windows_per_file[file_index] > 0
        }

    @property
    def loaded_bytes(self) -> int:
        """The memory the loaded fields take."""
        return sum(
            data.nbytes
            for fields, _ in self._loaded.values()
            for data in fields.values()
        )

    def _load(self, path: Path) -> LoadedFile:
        if self.keep_quantized and read_bubbleml_quantize_config(path) is not None:
            return self._load_levels(path)
        return self._load_values(path)

    def _load_levels(self, path: Path) -> LoadedFile:
        quantize, stored = read_bubbleml_quantized(
            path, self.field_names, frames=slice(self.start_frame, None)
        )
        fields: dict[str, torch.Tensor | _QuantizedFrames] = {
            name: _QuantizedFrames.of(field, quantize.block_size, self.dtype)
            for name, field in stored.items()
        }
        return fields, freeze(read_bubbleml_parameters(path).to_dict())

    def _load_values(self, path: Path) -> LoadedFile:
        simulation = read_bubbleml(
            path, field_names=self.field_names, frames=slice(self.start_frame, None)
        )
        fields: dict[str, torch.Tensor | _QuantizedFrames] = {
            name: torch.from_numpy(field.data).to(self.dtype)
            for name, field in simulation.fields.items()
        }
        config: dict[str, Any] = freeze(simulation.parameters.to_dict())
        return fields, config

    def _read_window(self, file_index: int, start: int) -> Window:
        fields, config = self._loaded[file_index]
        offset = start - self.start_frame
        window = slice(offset, offset + self._window)
        return {name: data[window] for name, data in fields.items()}, config
