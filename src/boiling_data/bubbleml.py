import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np

from boiling_data import quantization
from boiling_data.boiling_data import (
    BoilingSimulation,
    Field,
    FloatArray,
    SimulationParameters,
    parameter_units,
)
from boiling_data.quantization import QuantizeConfig

PARAMETERS_ATTRIBUTE = "parameters"
UNITS_ATTRIBUTE = "units"
QUANTIZE_ATTRIBUTE = "quantization"
COMPRESS_ATTRIBUTE = "compression"
# the lows and steps of each quantized field's blocks, too many for attributes
QUANTIZATION_RANGES = "quantization_ranges"
# frames quantized at a time, which bounds the memory writing a long case takes
FRAMES_PER_WRITE = 64
COMPRESSIONS = ("gzip", "lzf")


@dataclass(frozen=True)
class HDF5CompressConfig:
    """HDF5's built-in filters, which every h5py reads without plugins. Fields are
    stored in chunks of chunk_frames frames, so reading a window of frames
    decompresses only the chunks it overlaps. level: gzip's, 0 to 9, or None for
    h5py's default; lzf has none. shuffle groups the bytes of the values by their
    significance, which helps them compress."""

    compression: Literal["gzip", "lzf"] = "gzip"
    level: int | None = None
    shuffle: bool = True
    chunk_frames: int = 1

    def __post_init__(self) -> None:
        if self.compression not in COMPRESSIONS:
            raise ValueError(
                f"unknown compression {self.compression!r}; the built-in ones "
                f"are {COMPRESSIONS}"
            )
        if self.compression == "lzf" and self.level is not None:
            raise ValueError("lzf has no compression level")
        if self.level is not None and not 0 <= self.level <= 9:
            raise ValueError(f"gzip's level is 0 to 9, not {self.level}")
        if self.chunk_frames < 1:
            raise ValueError(f"chunk_frames must be positive, not {self.chunk_frames}")

    def dataset_options(self, shape: tuple[int, ...]) -> dict[str, Any]:
        """The create_dataset arguments for a field of shape (frames, ...)."""
        return {
            "chunks": (min(self.chunk_frames, shape[0]), *shape[1:]),
            "compression": self.compression,
            "compression_opts": self.level,
            "shuffle": self.shuffle,
        }


def _faces(discretization: dict[str, Any], axis: str) -> FloatArray:
    num_cells = discretization[f"num_blocks_{axis}"] * discretization[f"n{axis}_block"]
    return np.linspace(
        discretization[f"{axis}_min"], discretization[f"{axis}_max"], num_cells + 1
    )


def _centers(faces: FloatArray) -> FloatArray:
    return 0.5 * (faces[1:] + faces[:-1])


def _grid(discretization: dict[str, Any]) -> dict[str, FloatArray]:
    x_faces, y_faces = _faces(discretization, "x"), _faces(discretization, "y")
    return {
        "x_faces": x_faces,
        "y_faces": y_faces,
        "x_centers": _centers(x_faces),
        "y_centers": _centers(y_faces),
    }


def _check_field_on_grid(name: str, field: Field, grid: dict[str, FloatArray]) -> None:
    for axis, coordinates in (("x", field.grid_x), ("y", field.grid_y)):
        on_grid = any(
            len(coordinates) == len(grid[key]) and np.allclose(coordinates, grid[key])
            for key in (f"{axis}_centers", f"{axis}_faces")
        )
        if not on_grid:
            raise ValueError(
                f"field {name!r} is not sampled at the cell centers or faces of "
                f"the grid described by the discretization parameters along {axis}"
            )


def write_bubbleml(
    simulation: BoilingSimulation,
    path: str | os.PathLike[str],
    quantize: QuantizeConfig | None = None,
    compress: HDF5CompressConfig | None = None,
) -> Path:
    """One HDF5 file: every field as a dataset, ``time``, the grid coordinates,
    and the grouped parameters and the units of the dimensional ones as JSON in
    root attributes. With quantize, each field is stored as 16-bit levels, with the
    lows and steps of its blocks in quantization_ranges/<field>; with compress, the
    fields are compressed. Each config is kept as JSON in a root attribute, from
    which read_bubbleml decodes the file."""
    path = Path(path)
    grid = _grid(simulation.parameters.discretization)
    for name, field in simulation.fields.items():
        _check_field_on_grid(name, field, grid)

    with h5py.File(path, "w") as handle:
        _write_attributes(handle, simulation.parameters, quantize, compress)
        for name, field in simulation.fields.items():
            _write_field(handle, name, field.data, quantize, compress)
        handle.create_dataset("time", data=simulation.time)
        for name, coordinates in grid.items():
            handle.create_dataset(name, data=coordinates)
    return path


def _write_attributes(
    handle: h5py.File,
    parameters: SimulationParameters,
    quantize: QuantizeConfig | None,
    compress: HDF5CompressConfig | None,
) -> None:
    handle.attrs[PARAMETERS_ATTRIBUTE] = json.dumps(parameters.to_dict(), indent=4)
    handle.attrs[UNITS_ATTRIBUTE] = json.dumps(parameter_units(parameters), indent=4)
    for attribute, config in (
        (QUANTIZE_ATTRIBUTE, quantize),
        (COMPRESS_ATTRIBUTE, compress),
    ):
        if config is not None:
            handle.attrs[attribute] = json.dumps(asdict(config))


def _write_field(
    handle: h5py.File,
    name: str,
    data: FloatArray,
    quantize: QuantizeConfig | None,
    compress: HDF5CompressConfig | None,
) -> None:
    options = {} if compress is None else compress.dataset_options(data.shape)
    if quantize is None:
        handle.create_dataset(name, data=data, **options)
        return
    levels = handle.create_dataset(name, shape=data.shape, dtype=np.uint16, **options)
    lows, steps = [], []
    for frames in _frame_chunks(data.shape[0]):
        quantized = quantization.quantize(data[frames], quantize)
        levels[frames] = quantized.levels
        lows.append(quantized.low)
        steps.append(quantized.step)
    ranges = handle.require_group(QUANTIZATION_RANGES).create_group(name)
    ranges.create_dataset("low", data=np.concatenate(lows))
    ranges.create_dataset("step", data=np.concatenate(steps))


def _frame_chunks(num_frames: int) -> Iterator[slice]:
    for start in range(0, num_frames, FRAMES_PER_WRITE):
        yield slice(start, min(start + FRAMES_PER_WRITE, num_frames))


def field_on_grid(name: str, data: FloatArray, discretization: dict[str, Any]) -> Field:
    """data, [T, Y, X], as a Field sampled at the cell centers or faces of the
    grid the discretization parameters describe, whichever its shape matches."""
    return _field_on_grid(name, data, _grid(discretization))


def _field_on_grid(name: str, data: FloatArray, grid: dict[str, FloatArray]) -> Field:
    return Field(
        data,
        grid_x=_axis_coordinates(name, data.shape[-1], grid, "x"),
        grid_y=_axis_coordinates(name, data.shape[-2], grid, "y"),
    )


def _axis_coordinates(
    name: str, num_samples: int, grid: dict[str, FloatArray], axis: str
) -> FloatArray:
    for key in (f"{axis}_centers", f"{axis}_faces"):
        if len(grid[key]) == num_samples:
            return grid[key]
    raise ValueError(
        f"field {name!r} has {num_samples} samples along {axis}, which is neither "
        f"the {len(grid[f'{axis}_centers'])} cells nor the "
        f"{len(grid[f'{axis}_faces'])} faces of the grid"
    )


def _read_parameters(handle: h5py.File, path: Path) -> SimulationParameters:
    """Files written before the parameters were embedded keep them in a JSON
    file next to the HDF5 with the same stem."""
    if PARAMETERS_ATTRIBUTE in handle.attrs:
        return SimulationParameters.from_dict(
            json.loads(handle.attrs[PARAMETERS_ATTRIBUTE])
        )
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        raise ValueError(
            f"{path} has no {PARAMETERS_ATTRIBUTE!r} attribute and no {sidecar.name}"
        )
    with open(sidecar, encoding="utf-8") as sidecar_handle:
        return SimulationParameters.from_dict(json.load(sidecar_handle))


def read_bubbleml(
    path: str | os.PathLike[str],
    field_names: Iterable[str] | None = None,
    frames: slice = slice(None),
) -> BoilingSimulation:
    """field_names and frames select what is read from disk, so a window of a
    large case can be loaded without reading all of it. Fields keep the dtype they
    are stored in, and quantized fields decode to float32; analysis that needs
    float64 casts them, as with BoilingSimulation.astype."""
    path = Path(path)
    fields = {}
    with h5py.File(path, "r") as handle:
        parameters = _read_parameters(handle, path)
        quantize = _read_quantize_config(handle)
        grid = _grid(parameters.discretization)
        stored = _stored_field_names(handle, grid)
        for name in _selected_fields(path, stored, field_names):
            data = _read_field(handle, name, frames, quantize)
            fields[name] = _field_on_grid(name, data, grid)
        time = _read_time(handle, parameters.discretization, stored[0])[frames]
    return BoilingSimulation(fields=fields, parameters=parameters, time=time)


def read_bubbleml_quantize_config(
    path: str | os.PathLike[str],
) -> QuantizeConfig | None:
    """The config a file's fields were quantized with, or None if they hold values."""
    with h5py.File(path, "r") as handle:
        return _read_quantize_config(handle)


def read_bubbleml_quantized(
    path: str | os.PathLike[str],
    field_names: Iterable[str] | None = None,
    frames: slice = slice(None),
) -> tuple[QuantizeConfig, dict[str, quantization.QuantizedField]]:
    """The 16-bit levels and block ranges of a quantized file's fields, as they are
    stored, to decode later with quantization.dequantize. field_names and frames
    select them as for read_bubbleml."""
    path = Path(path)
    with h5py.File(path, "r") as handle:
        quantize = _read_quantize_config(handle)
        if quantize is None:
            raise ValueError(f"{path} holds values: its fields are not quantized")
        grid = _grid(_read_parameters(handle, path).discretization)
        selected = _selected_fields(
            path, _stored_field_names(handle, grid), field_names
        )
        return quantize, {
            name: _read_quantized_field(handle, name, frames) for name in selected
        }


def read_bubbleml_num_timesteps(path: str | os.PathLike[str]) -> int:
    path = Path(path)
    with h5py.File(path, "r") as handle:
        grid = _grid(_read_parameters(handle, path).discretization)
        return int(handle[_stored_field_names(handle, grid)[0]].shape[0])


def read_bubbleml_field_names(path: str | os.PathLike[str]) -> list[str]:
    """The names of the fields a file stores, without reading their data."""
    path = Path(path)
    with h5py.File(path, "r") as handle:
        grid = _grid(_read_parameters(handle, path).discretization)
        return _stored_field_names(handle, grid)


def read_bubbleml_parameters(path: str | os.PathLike[str]) -> SimulationParameters:
    path = Path(path)
    with h5py.File(path, "r") as handle:
        return _read_parameters(handle, path)


def read_bubbleml_units(path: str | os.PathLike[str]) -> dict[str, dict[str, str]]:
    """Files written before units were recorded have none."""
    with h5py.File(path, "r") as handle:
        if UNITS_ATTRIBUTE not in handle.attrs:
            return {}
        units: dict[str, dict[str, str]] = json.loads(handle.attrs[UNITS_ATTRIBUTE])
        return units


def _stored_field_names(handle: h5py.File, grid: dict[str, FloatArray]) -> list[str]:
    return [
        name
        for name, item in handle.items()
        if isinstance(item, h5py.Dataset) and name != "time" and name not in grid
    ]


def _read_quantize_config(handle: h5py.File) -> QuantizeConfig | None:
    if QUANTIZE_ATTRIBUTE not in handle.attrs:
        return None
    return QuantizeConfig(**json.loads(handle.attrs[QUANTIZE_ATTRIBUTE]))


def _selected_fields(
    path: Path, stored: list[str], field_names: Iterable[str] | None
) -> list[str]:
    selected = stored if field_names is None else list(field_names)
    missing = sorted(set(selected) - set(stored))
    if missing:
        raise KeyError(f"{path} has no fields {missing}; it has {sorted(stored)}")
    return selected


def _read_field(
    handle: h5py.File, name: str, frames: slice, quantize: QuantizeConfig | None
) -> FloatArray:
    if quantize is None:
        data: FloatArray = handle[name][frames]
        return data
    return quantization.dequantize(
        _read_quantized_field(handle, name, frames), quantize
    )


def _read_quantized_field(
    handle: h5py.File, name: str, frames: slice
) -> quantization.QuantizedField:
    ranges = handle[QUANTIZATION_RANGES][name]
    return quantization.QuantizedField(
        handle[name][frames], ranges["low"][frames], ranges["step"][frames]
    )


def _read_time(
    handle: h5py.File, discretization: dict[str, Any], any_field: str
) -> FloatArray:
    if "time" in handle:
        time: FloatArray = handle["time"][()].astype(np.float64)
        return time
    return _uniform_time(discretization, int(handle[any_field].shape[0]))


def _uniform_time(discretization: dict[str, Any], num_timesteps: int) -> FloatArray:
    """Files written before ``time`` was stored hold frames at every plot
    interval from the start of the run."""
    t_initial, dt = float(discretization["t_initial"]), float(discretization["dt"])
    return t_initial + dt * np.arange(num_timesteps, dtype=np.float64)
