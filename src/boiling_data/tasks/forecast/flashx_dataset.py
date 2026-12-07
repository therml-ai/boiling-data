import bisect
import itertools
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, get_worker_info

from boiling_data.bubbleml import (
    read_bubbleml,
    read_bubbleml_num_timesteps,
    read_bubbleml_parameters,
    read_bubbleml_quantize_config,
    read_bubbleml_quantized,
)
from boiling_data.flashx.batch import (
    ConfigKeys,
    FlashXSample,
    require_non_empty_sequence,
)
from boiling_data.frozen import freeze
from boiling_data.tasks.forecast.flashx_batch import (
    FlashXForecastBatch,
    FlashXForecastSample,
    Frames,
    QuantizedForecastBatch,
    QuantizedFrames,
    decoded,
)

type Window = tuple[dict[str, Frames], dict[str, Any]]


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
        fields, config = self._read_window(*self._locate(index))
        inputs, targets = self._split(fields)
        return (
            FlashXSample(
                {name: decoded(frames) for name, frames in inputs.items()}, config
            ),
            FlashXSample(
                {name: decoded(frames) for name, frames in targets.items()}, config
            ),
        )

    def batch(
        self,
        indices: Sequence[int],
        config_keys: ConfigKeys | None = None,
        pin_memory: bool = False,
    ) -> FlashXForecastBatch:
        """The windows at indices, as flashx_collater collates the items, but with
        each window written straight into the batch rather than stacked into it. In
        a DataLoader worker the batch is in shared memory, which passes it to the
        main process without copying it; elsewhere, pin_memory puts it in pinned
        memory, which a DataLoader with pin_memory=True then does not copy."""
        # every field is decoded into the batch, so decode only wraps its tensors
        return self._written(indices, config_keys, pin_memory, decode=True).decode()

    def quantized_batch(
        self,
        indices: Sequence[int],
        config_keys: ConfigKeys | None = None,
        pin_memory: bool = False,
    ) -> QuantizedForecastBatch:
        """The windows at indices, written into a batch as the batch method writes
        them, but with each quantized field kept as its levels, to be decoded on the
        device that uses the batch. A field is decoded into the batch when only some
        of its windows are quantized, or in blocks of different sizes."""
        return self._written(indices, config_keys, pin_memory, decode=False)

    def _written(
        self,
        indices: Sequence[int],
        config_keys: ConfigKeys | None,
        pin_memory: bool,
        decode: bool,
    ) -> QuantizedForecastBatch:
        if not indices:
            raise ValueError("a batch needs at least one index")
        windows = [self._read_window(*self._locate(index)) for index in indices]
        kept_quantized = {
            name: not decode
            and _quantized_alike([fields[name] for fields, _ in windows])
            for name in windows[0][0]
        }
        inputs, targets = (
            {
                name: _empty_batch(
                    frames, len(windows), pin_memory, kept_quantized[name]
                )
                for name, frames in part.items()
            }
            for part in self._split(windows[0][0])
        )
        for slot, (fields, _) in enumerate(windows):
            window_inputs, window_targets = self._split(fields)
            for name in fields:
                _write(window_inputs[name], inputs[name][slot])
                _write(window_targets[name], targets[name][slot])
        configs = [config for _, config in windows]
        return QuantizedForecastBatch(inputs, targets, configs, config_keys or {})

    def _split(
        self, fields: Mapping[str, Frames]
    ) -> tuple[dict[str, Frames], dict[str, Frames]]:
        """A window's input frames and its target frames."""
        return (
            {name: frames[: self.input_timesteps] for name, frames in fields.items()},
            {name: frames[self.input_timesteps :] for name, frames in fields.items()},
        )

    def _locate(self, index: int) -> tuple[int, int]:
        """The file that holds window index, and the frame the window starts at."""
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} is out of range for {len(self)} samples")
        file_index = bisect.bisect_right(self._file_offsets, index) - 1
        start = (
            self.start_frame + (index - self._file_offsets[file_index]) * self.stride
        )
        return file_index, start

    def _read_window(self, file_index: int, start: int) -> Window:
        """The window's frames from start of every field, and the file's config."""
        raise NotImplementedError


class FlashXForecastBatches(Dataset[FlashXForecastBatch | QuantizedForecastBatch]):
    """Whole batches of a forecast dataset's windows, read with its batch method, or
    without decode, with its quantized_batch method. A DataLoader over them takes
    lists of indices from a BatchSampler, given as its sampler, and has
    batch_size=None, so that it does not collate them again."""

    def __init__(
        self,
        windows: "_FlashXForecastWindows",
        config_keys: ConfigKeys | None = None,
        pin_memory: bool = False,
        decode: bool = True,
    ) -> None:
        self.windows = windows
        self.config_keys = config_keys
        self.pin_memory = pin_memory
        self.decode = decode

    def __getitem__(
        self, indices: Sequence[int]
    ) -> FlashXForecastBatch | QuantizedForecastBatch:
        if self.decode:
            return self.windows.batch(indices, self.config_keys, self.pin_memory)
        return self.windows.quantized_batch(indices, self.config_keys, self.pin_memory)


def _quantized_alike(frames: Sequence[Frames]) -> bool:
    """Whether the frames are all quantized in blocks of one size, so that one
    QuantizedFrames can hold them."""
    block_sizes = {
        window.block_size if isinstance(window, QuantizedFrames) else None
        for window in frames
    }
    return len(block_sizes) == 1 and None not in block_sizes


def _empty_batch(
    frames: Frames, batch_size: int, pin_memory: bool, kept_quantized: bool
) -> Frames:
    """Room for batch_size windows like frames: for their levels, lows and steps if
    kept_quantized, and otherwise for their values."""
    if isinstance(frames, QuantizedFrames) and kept_quantized:
        return frames.map_tensors(
            lambda tensor: _batch_tensor(
                (batch_size, *tensor.shape), tensor.dtype, pin_memory
            )
        )
    return _batch_tensor((batch_size, *frames.shape), frames.dtype, pin_memory)


def _write(frames: Frames, out: Frames) -> None:
    """Writes frames to out, decoding them if out holds values."""
    if isinstance(out, QuantizedFrames):
        # a batch keeps a field quantized only when all of its windows are
        assert isinstance(frames, QuantizedFrames)
        out.copy_(frames)
    elif isinstance(frames, QuantizedFrames):
        frames.decode_into(out)
    else:
        out.copy_(frames)


def _batch_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, pin_memory: bool
) -> torch.Tensor:
    if get_worker_info() is not None:
        # as default_collate does: share_memory_ would copy a batch into shared memory
        nbytes = math.prod(shape) * dtype.itemsize
        storage = torch.UntypedStorage._new_shared(nbytes)  # type: ignore[no-untyped-call]
        return torch.empty(0, dtype=dtype).set_(storage).view(shape)
    return torch.empty(shape, dtype=dtype, pin_memory=pin_memory)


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
        fields: dict[str, Frames] = {
            name: torch.from_numpy(field.data).to(self.dtype)
            for name, field in simulation.fields.items()
        }
        return fields, simulation.parameters.to_dict()


type LoadedFile = tuple[dict[str, Frames], dict[str, Any]]


class FlashXInMemoryForecastDataset(_FlashXForecastWindows):
    """The same windows as FlashXForecastDataset, but every file is loaded into CPU
    memory once, when the dataset is built. keep_quantized: a quantized file keeps
    its 16-bit levels in memory, about half the bytes of float32, and each window is
    decoded as it is read, or, by quantized_batch, where the batch is used; files
    that hold values load as values either way."""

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
        fields: dict[str, Frames] = {
            name: QuantizedFrames.of(field, quantize.block_size, self.dtype)
            for name, field in stored.items()
        }
        return fields, freeze(read_bubbleml_parameters(path).to_dict())

    def _load_values(self, path: Path) -> LoadedFile:
        simulation = read_bubbleml(
            path, field_names=self.field_names, frames=slice(self.start_frame, None)
        )
        fields: dict[str, Frames] = {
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
