"""16-bit storage of fields. Each frame of a field is split into square blocks of cells,
and the values of a block are stored as uint16 levels spread evenly from the block's
minimum to its maximum, so every cell decodes to within half of its block's step. A
block where the field varies little gets a fine step, rather than the coarse one a
single range for the whole field would give it."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from boiling_data.boiling_data import FloatArray

LEVELS = int(np.iinfo(np.uint16).max)

type Levels = npt.NDArray[np.uint16]


@dataclass(frozen=True)
class QuantizeConfig:
    """block_size: the cells along each side of a block. Smaller blocks give finer
    steps, but store a low and a step for every block; at 16, these add 3% to the
    levels. A block_size at least the size of the grid gives one range per frame."""

    block_size: int = 16

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be positive, not {self.block_size}")


@dataclass(frozen=True)
class QuantizedField:
    """levels: (frames, height, width). low and step: (frames, block rows, block
    columns), the value of each block's level 0 and the spacing of its levels."""

    levels: Levels
    low: FloatArray
    step: FloatArray


def quantize(data: npt.NDArray[Any], config: QuantizeConfig) -> QuantizedField:
    """data: (frames, height, width), all finite."""
    if not np.isfinite(data).all():
        raise ValueError("cannot quantize non-finite values")
    low, high = block_extremes(data, config.block_size)
    span = high - low
    # a constant block gets a step of one, so all of its cells decode to its low
    step = np.where(span > 0, span / LEVELS, 1.0)
    low_cells, step_cells = (
        cell_values(values, config.block_size, data.shape[1:]) for values in (low, step)
    )
    levels = np.clip(np.rint((data - low_cells) / step_cells), 0, LEVELS)
    return QuantizedField(levels.astype(np.uint16), low, step)


@dataclass(frozen=True)
class BlockRows:
    """count block rows, each height cells tall, from block row first_block, whose
    cells start at row first_row of the field."""

    first_block: int
    first_row: int
    count: int
    height: int

    @property
    def blocks(self) -> slice:
        return slice(self.first_block, self.first_block + self.count)

    @property
    def cells(self) -> slice:
        return slice(self.first_row, self.first_row + self.count * self.height)


def block_rows(height: int, block_size: int) -> list[BlockRows]:
    """The block rows of a field height cells tall: its whole block rows and, where
    block_size does not divide height, the cut-short block row at its high edge."""
    whole = height // block_size
    runs = []
    if whole > 0:
        runs.append(BlockRows(0, 0, whole, block_size))
    if height % block_size > 0:
        runs.append(BlockRows(whole, whole * block_size, 1, height % block_size))
    return runs


def dequantize(
    quantized: QuantizedField,
    config: QuantizeConfig,
    dtype: npt.DTypeLike = np.float32,
) -> FloatArray:
    """The values the levels encode, computed in dtype. 16-bit levels are coarser
    than float32's 24-bit significand, so float32 holds them; float64 decodes the
    levels without rounding, as when checking the quantizer."""
    decoded: FloatArray = quantized.levels.astype(dtype)
    frames, height, width = decoded.shape
    # lows and steps are repeated along the width only, and each block row's rows
    # broadcast over them: repeating them to every cell writes two more field-sized
    # arrays, and broadcasting over whole blocks leaves inner loops a block wide
    low, step = (
        np.repeat(values.astype(dtype), config.block_size, axis=2)[:, :, :width]
        for values in (quantized.low, quantized.step)
    )
    for run in block_rows(height, config.block_size):
        cells = decoded[:, run.cells].reshape(frames, run.count, run.height, width)
        cells *= step[:, run.blocks, None]
        cells += low[:, run.blocks, None]
    return decoded


def block_extremes(
    data: npt.NDArray[Any], block_size: int
) -> tuple[FloatArray, FloatArray]:
    """The (frames, block rows, block columns) minimum and maximum of each block.
    Where blocks do not divide the grid, as for face fields, the blocks at its high
    edges are cut short."""
    frames, height, width = data.shape
    rows, columns = -(-height // block_size), -(-width // block_size)
    padding = (
        (0, 0),
        (0, rows * block_size - height),
        (0, columns * block_size - width),
    )
    # repeating the edge cells leaves the extremes of a cut-short block unchanged
    padded = np.pad(data, padding, mode="edge")
    blocks = padded.reshape(frames, rows, block_size, columns, block_size)
    low, high = blocks.min(axis=(2, 4)), blocks.max(axis=(2, 4))
    return low.astype(np.float64), high.astype(np.float64)


def cell_values(
    per_block: FloatArray, block_size: int, field_shape: tuple[int, ...]
) -> FloatArray:
    """per_block, (frames, block rows, block columns), at every cell of a field of
    field_shape (height, width) cells."""
    rows = np.repeat(per_block, block_size, axis=1)
    cells: FloatArray = np.repeat(rows, block_size, axis=2)
    return cells[:, : field_shape[0], : field_shape[1]]
