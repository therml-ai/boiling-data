import numpy as np
import pytest

from boiling_data.quantization import (
    LEVELS,
    BlockRows,
    QuantizeConfig,
    block_extremes,
    block_rows,
    cell_values,
    dequantize,
    quantize,
)

BLOCKS_OF_FOUR = QuantizeConfig(block_size=4)


def _random_field(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def test_cells_decode_within_half_of_their_blocks_step() -> None:
    # 6 columns leave the last column of blocks cut short
    data = _random_field((5, 8, 6)) * np.arange(1, 6)[:, None, None]
    quantized = quantize(data, BLOCKS_OF_FOUR)
    step = cell_values(quantized.step, 4, (8, 6))
    # float64 decodes without rounding, so the error is the quantizer's alone
    error = np.abs(dequantize(quantized, BLOCKS_OF_FOUR, np.float64) - data)
    assert np.all(error <= step / 2 * (1 + 1e-9))


def test_levels_decode_to_float32_by_default() -> None:
    data = _random_field((5, 8, 6)) * np.arange(1, 6)[:, None, None]
    quantized = quantize(data, BLOCKS_OF_FOUR)
    decoded = dequantize(quantized, BLOCKS_OF_FOUR)
    assert decoded.dtype == np.float32
    # low + level * step rounds the low, the step, their product and their sum
    # to float32, each by at most half of float32's spacing at the field's scale
    rounding = 2 * np.finfo(np.float32).eps * np.abs(data).max()
    np.testing.assert_allclose(
        decoded,
        dequantize(quantized, BLOCKS_OF_FOUR, np.float64),
        rtol=0,
        atol=rounding,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_every_cell_decodes_to_its_blocks_low_plus_its_level_times_step(
    dtype: type[np.floating],
) -> None:
    # 10 rows and 6 columns leave both the top block row and the right block column
    # cut short
    quantized = quantize(_random_field((3, 10, 6)), BLOCKS_OF_FOUR)
    low, step = (
        cell_values(values.astype(dtype), 4, (10, 6))
        for values in (quantized.low, quantized.step)
    )
    expected = quantized.levels.astype(dtype) * step + low
    decoded = dequantize(quantized, BLOCKS_OF_FOUR, dtype)
    assert decoded.dtype == dtype
    np.testing.assert_array_equal(decoded, expected)


def test_no_frames_decode_to_no_frames() -> None:
    quantized = quantize(_random_field((2, 10, 6)), BLOCKS_OF_FOUR)
    empty = type(quantized)(quantized.levels[:0], quantized.low[:0], quantized.step[:0])
    assert dequantize(empty, BLOCKS_OF_FOUR).shape == (0, 10, 6)


@pytest.mark.parametrize(
    ("height", "expected"),
    [
        (8, [BlockRows(0, 0, 2, 4)]),
        (10, [BlockRows(0, 0, 2, 4), BlockRows(2, 8, 1, 2)]),
        (3, [BlockRows(0, 0, 1, 3)]),
    ],
)
def test_block_rows_are_whole_then_cut_short(
    height: int, expected: list[BlockRows]
) -> None:
    assert block_rows(height, 4) == expected


def test_levels_span_every_block() -> None:
    quantized = quantize(_random_field((2, 8, 8)), BLOCKS_OF_FOUR)
    assert quantized.levels.dtype == np.uint16
    blocks = quantized.levels.reshape(2, 2, 4, 2, 4)
    assert np.all(blocks.min(axis=(2, 4)) == 0)
    assert np.all(blocks.max(axis=(2, 4)) == LEVELS)


def test_each_blocks_extremes_decode_to_themselves() -> None:
    data = _random_field((2, 8, 8))
    decoded = dequantize(quantize(data, BLOCKS_OF_FOUR), BLOCKS_OF_FOUR, np.float64)
    original_low, original_high = block_extremes(data, 4)
    decoded_low, decoded_high = block_extremes(decoded, 4)
    np.testing.assert_array_equal(decoded_low, original_low)
    np.testing.assert_allclose(decoded_high, original_high, rtol=1e-14)


def test_a_quiet_block_gets_a_finer_step() -> None:
    data = _random_field((1, 4, 8))
    data[:, :, 4:] *= 1e-3
    step = quantize(data, BLOCKS_OF_FOUR).step
    assert step[0, 0, 1] < step[0, 0, 0] / 100


def test_a_constant_block_decodes_exactly() -> None:
    data = _random_field((2, 4, 8))
    data[:, :, :4] = 0.0
    decoded = dequantize(quantize(data, BLOCKS_OF_FOUR), BLOCKS_OF_FOUR)
    np.testing.assert_array_equal(decoded[:, :, :4], 0.0)


def test_a_block_as_large_as_the_grid_gives_one_range_per_frame() -> None:
    data = _random_field((3, 8, 6))
    quantized = quantize(data, QuantizeConfig(block_size=8))
    assert quantized.low.shape == (3, 1, 1)
    np.testing.assert_array_equal(quantized.low[:, 0, 0], data.min(axis=(1, 2)))


def test_non_finite_values_are_refused() -> None:
    data = _random_field((1, 4, 4))
    data[0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize(data, BLOCKS_OF_FOUR)


def test_block_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        QuantizeConfig(block_size=0)
