import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from boiling_data.boiling_data import BoilingSimulation, Field
from boiling_data.bubbleml import (
    COMPRESS_ATTRIBUTE,
    PARAMETERS_ATTRIBUTE,
    QUANTIZATION_RANGES,
    QUANTIZE_ATTRIBUTE,
    UNITS_ATTRIBUTE,
    HDF5CompressConfig,
    read_bubbleml,
    read_bubbleml_field_names,
    read_bubbleml_num_timesteps,
    read_bubbleml_quantize_config,
    read_bubbleml_quantized,
    read_bubbleml_units,
    write_bubbleml,
)
from boiling_data.quantization import LEVELS, QuantizeConfig, quantize

NUM_FRAMES, HEIGHT, WIDTH = 3, 288, 96
GRID_DATASETS = {"time", "x_centers", "y_centers", "x_faces", "y_faces"}


def test_file_holds_fields_time_grid_and_parameters(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation
) -> None:
    with h5py.File(bubbleml_path, "r") as handle:
        assert set(handle) == set(bubbleml_case.fields) | GRID_DATASETS
        assert (
            json.loads(handle.attrs[PARAMETERS_ATTRIBUTE])
            == bubbleml_case.parameters.to_dict()
        )


def test_fields_are_read_with_their_grids(bubbleml_case: BoilingSimulation) -> None:
    temperature = bubbleml_case.field("temperature")
    velfacex = bubbleml_case.field("velfacex")
    velfacey = bubbleml_case.field("velfacey")
    assert temperature.data.shape == (NUM_FRAMES, HEIGHT, WIDTH)
    assert velfacex.data.shape == (NUM_FRAMES, HEIGHT, WIDTH + 1)
    assert velfacey.data.shape == (NUM_FRAMES, HEIGHT + 1, WIDTH)
    assert (velfacex.grid_x[0], velfacex.grid_x[-1]) == (0.0, 2.0)
    assert (velfacey.grid_y[0], velfacey.grid_y[-1]) == (0.0, 6.0)
    np.testing.assert_allclose(
        temperature.grid_x, 0.5 * (velfacex.grid_x[1:] + velfacex.grid_x[:-1])
    )
    np.testing.assert_array_equal(temperature.grid_y, velfacex.grid_y)


def test_time_and_parameters(bubbleml_case: BoilingSimulation) -> None:
    np.testing.assert_allclose(bubbleml_case.time, [50.0, 52.5, 55.0], atol=1e-8)
    parameters = bubbleml_case.parameters
    assert parameters.physical["wall_temp_scale"] == 70.0
    assert parameters.heaters[0]["wall_temp_fraction"] == 1.0
    assert parameters.heaters[0]["wall_temp"] == 70.0
    assert parameters.non_dimensional["stefan"] == 0.156
    assert parameters.discretization["num_blocks_x"] == 6
    (heater,) = parameters.heaters
    assert heater["advAngle"] == 45.0
    assert heater["nuc_sites_x"] == [0.0]


def test_write_then_read_gives_the_same_simulation(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    restored = read_bubbleml(write_bubbleml(bubbleml_case, tmp_path / "copy.hdf5"))
    assert restored.parameters == bubbleml_case.parameters
    np.testing.assert_array_equal(restored.time, bubbleml_case.time)
    assert set(restored.fields) == set(bubbleml_case.fields)
    for name, field in bubbleml_case.fields.items():
        np.testing.assert_array_equal(restored.field(name).data, field.data)
        np.testing.assert_array_equal(restored.field(name).grid_x, field.grid_x)
        np.testing.assert_array_equal(restored.field(name).grid_y, field.grid_y)


def test_read_then_write_reproduces_the_file(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    rewritten = write_bubbleml(bubbleml_case, tmp_path / "copy.hdf5")
    with h5py.File(bubbleml_path, "r") as original, h5py.File(rewritten, "r") as copy:
        assert copy.attrs[PARAMETERS_ATTRIBUTE] == original.attrs[PARAMETERS_ATTRIBUTE]
        assert set(copy) == set(original)
        for name in original:
            assert copy[name].dtype == original[name].dtype
            np.testing.assert_array_equal(copy[name][()], original[name][()])


def test_methods_on_the_simulation(bubbleml_path: Path, tmp_path: Path) -> None:
    case = BoilingSimulation.from_bubbleml(bubbleml_path)
    restored = BoilingSimulation.from_bubbleml(case.to_bubbleml(tmp_path / "case.hdf5"))
    np.testing.assert_array_equal(restored.field("dfun").data, case.field("dfun").data)


def test_methods_on_the_simulation_quantize_compress_and_select(
    bubbleml_path: Path, tmp_path: Path
) -> None:
    case = BoilingSimulation.from_bubbleml(bubbleml_path)
    path = case.to_bubbleml(
        tmp_path / "case.hdf5", QuantizeConfig(), HDF5CompressConfig()
    )
    with h5py.File(path, "r") as handle:
        assert {QUANTIZE_ATTRIBUTE, COMPRESS_ATTRIBUTE} <= set(handle.attrs)
    window = BoilingSimulation.from_bubbleml(path, ["dfun"], frames=slice(1, 3))
    assert set(window.fields) == {"dfun"}
    np.testing.assert_array_equal(window.time, case.time[1:3])
    dfun = case.field("dfun").data[1:3]
    coarsest_step = (dfun.max() - dfun.min()) / LEVELS
    error = np.abs(window.field("dfun").data - dfun)
    assert error.max() <= coarsest_step / 2 * (1 + 1e-9)


def test_older_file_reads_parameters_from_a_sidecar_json(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    older = Path(shutil.copy(bubbleml_path, tmp_path / "case.hdf5"))
    with h5py.File(older, "r+") as handle:
        del handle.attrs[PARAMETERS_ATTRIBUTE]
    with pytest.raises(ValueError, match=r"no .*parameters"):
        read_bubbleml(older)
    with open(older.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump(bubbleml_case.parameters.to_dict(), handle)
    assert read_bubbleml(older).parameters == bubbleml_case.parameters


def test_file_without_time_gets_uniform_plot_times(
    bubbleml_path: Path, tmp_path: Path
) -> None:
    older = Path(shutil.copy(bubbleml_path, tmp_path / "case.hdf5"))
    with h5py.File(older, "r+") as handle:
        del handle["time"]
    np.testing.assert_array_equal(read_bubbleml(older).time, [0.0, 0.5, 1.0])


def test_field_off_the_grid_is_rejected(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    temperature = bubbleml_case.field("temperature")
    off_grid = Field(temperature.data, temperature.grid_x + 0.1, temperature.grid_y)
    simulation = BoilingSimulation(
        {"temperature": off_grid}, bubbleml_case.parameters, bubbleml_case.time
    )
    with pytest.raises(ValueError, match="cell centers or faces"):
        write_bubbleml(simulation, tmp_path / "case.hdf5")


def test_dataset_of_unknown_extent_is_rejected(
    bubbleml_path: Path, tmp_path: Path
) -> None:
    broken = Path(shutil.copy(bubbleml_path, tmp_path / "case.hdf5"))
    with h5py.File(broken, "r+") as handle:
        handle["bad"] = np.zeros((NUM_FRAMES, HEIGHT, 50))
    with pytest.raises(ValueError, match="neither"):
        read_bubbleml(broken)


def test_flashx_sample_converts_to_the_same_layout(
    half_domain: BoilingSimulation, bubbleml_path: Path, tmp_path: Path
) -> None:
    converted = write_bubbleml(half_domain, tmp_path / "converted.hdf5")
    with h5py.File(bubbleml_path, "r") as sample, h5py.File(converted, "r") as copy:
        assert set(copy) == set(sample)
        for name in sample:
            assert copy[name].shape == sample[name].shape
            assert copy[name].dtype == sample[name].dtype


def test_selected_fields_and_frames_are_read(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation
) -> None:
    window = read_bubbleml(bubbleml_path, field_names=["velx"], frames=slice(1, 3))
    assert set(window.fields) == {"velx"}
    np.testing.assert_array_equal(
        window.field("velx").data, bubbleml_case.field("velx").data[1:3]
    )
    np.testing.assert_array_equal(window.time, bubbleml_case.time[1:3])


def test_selecting_a_missing_field_raises(bubbleml_path: Path) -> None:
    with pytest.raises(KeyError, match="velz"):
        read_bubbleml(bubbleml_path, field_names=["velz"])


def test_num_timesteps(bubbleml_path: Path) -> None:
    assert read_bubbleml_num_timesteps(bubbleml_path) == NUM_FRAMES


def test_field_names_are_the_stored_fields(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation
) -> None:
    assert sorted(read_bubbleml_field_names(bubbleml_path)) == sorted(
        bubbleml_case.fields
    )


def test_units_of_the_dimensional_parameters_are_stored(
    bubbleml_path: Path, bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    rewritten = write_bubbleml(bubbleml_case, tmp_path / "copy.hdf5")
    units = read_bubbleml_units(rewritten)
    assert units["physical"]["wall_temp_scale"] == "degC"
    assert units["physical"]["length_scale"] == "m"
    assert units["heaters"] == {"wall_temp": "degC", "heat_flux": "W/m^2"}
    assert read_bubbleml_units(bubbleml_path) == units


def test_files_without_units_read_as_empty(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    path = write_bubbleml(bubbleml_case, tmp_path / "old.hdf5")
    with h5py.File(path, "r+") as handle:
        del handle.attrs[UNITS_ATTRIBUTE]
    assert read_bubbleml_units(path) == {}


def test_quantized_fields_read_back_within_half_a_step(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    path = write_bubbleml(bubbleml_case, tmp_path / "case.hdf5", QuantizeConfig())
    restored = read_bubbleml(path)
    np.testing.assert_array_equal(restored.time, bubbleml_case.time)
    for name, field in bubbleml_case.fields.items():
        assert restored.field(name).data.dtype == np.float32
        # no block's step is coarser than a single range for the whole field gives,
        # and decoding in float32 rounds by a couple of float32 spacings
        coarsest_step = (field.data.max() - field.data.min()) / LEVELS
        rounding = 2 * np.finfo(np.float32).eps * np.abs(field.data).max()
        error = np.abs(restored.field(name).data - field.data)
        assert error.max() <= coarsest_step / 2 * (1 + 1e-9) + rounding
        np.testing.assert_array_equal(restored.field(name).grid_x, field.grid_x)


def test_a_quantized_file_keeps_levels_block_ranges_and_its_config(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    config = QuantizeConfig(block_size=8)
    path = write_bubbleml(bubbleml_case, tmp_path / "case.hdf5", quantize=config)
    with h5py.File(path, "r") as handle:
        assert json.loads(handle.attrs[QUANTIZE_ATTRIBUTE]) == asdict(config)
        assert COMPRESS_ATTRIBUTE not in handle.attrs
        assert handle["velfacex"].dtype == np.uint16
        # 97 face columns leave the last column of blocks cut short
        low = handle[QUANTIZATION_RANGES]["velfacex"]["low"]
        assert low.shape == (NUM_FRAMES, HEIGHT // 8, 13)
    assert sorted(read_bubbleml_field_names(path)) == sorted(bubbleml_case.fields)
    assert read_bubbleml_num_timesteps(path) == NUM_FRAMES


@pytest.mark.parametrize(
    "config",
    [
        HDF5CompressConfig(level=6),
        HDF5CompressConfig(compression="lzf", shuffle=False, chunk_frames=2),
    ],
    ids=["gzip", "lzf"],
)
def test_compressed_fields_read_back_exactly(
    bubbleml_case: BoilingSimulation, tmp_path: Path, config: HDF5CompressConfig
) -> None:
    path = write_bubbleml(bubbleml_case, tmp_path / "case.hdf5", compress=config)
    with h5py.File(path, "r") as handle:
        assert json.loads(handle.attrs[COMPRESS_ATTRIBUTE]) == asdict(config)
        assert handle["temperature"].compression == config.compression
        assert handle["temperature"].chunks == (config.chunk_frames, HEIGHT, WIDTH)
    restored = read_bubbleml(path)
    for name, field in bubbleml_case.fields.items():
        np.testing.assert_array_equal(restored.field(name).data, field.data)


def test_quantizing_and_compressing_shrink_the_file(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    plain = write_bubbleml(bubbleml_case, tmp_path / "plain.hdf5")
    quantized = write_bubbleml(
        bubbleml_case, tmp_path / "16-bit.hdf5", QuantizeConfig()
    )
    both = write_bubbleml(
        bubbleml_case, tmp_path / "both.hdf5", QuantizeConfig(), HDF5CompressConfig()
    )
    plain_size, quantized_size, both_size = (
        path.stat().st_size for path in (plain, quantized, both)
    )
    # the sample's float64 values take four times the bytes of 16-bit levels
    assert quantized_size < plain_size / 3
    assert both_size < quantized_size


def test_a_window_of_a_quantized_file_matches_reading_all_of_it(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    path = write_bubbleml(
        bubbleml_case, tmp_path / "case.hdf5", QuantizeConfig(), HDF5CompressConfig()
    )
    window = read_bubbleml(path, field_names=["velx"], frames=slice(1, 3))
    every_frame = read_bubbleml(path).field("velx").data
    np.testing.assert_array_equal(window.field("velx").data, every_frame[1:3])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"compression": "zstd"}, "unknown compression"),
        ({"compression": "lzf", "level": 4}, "lzf has no"),
        ({"level": 10}, "0 to 9"),
        ({"chunk_frames": 0}, "positive"),
    ],
)
def test_invalid_compress_configs_are_refused(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        HDF5CompressConfig(**options)


def test_quantized_levels_and_ranges_are_read_as_stored(
    bubbleml_case: BoilingSimulation, tmp_path: Path
) -> None:
    config = QuantizeConfig(block_size=8)
    path = write_bubbleml(bubbleml_case, tmp_path / "case.hdf5", config)
    assert read_bubbleml_quantize_config(path) == config
    stored_config, stored = read_bubbleml_quantized(path, ["velfacex"], slice(1, 3))
    assert stored_config == config
    assert set(stored) == {"velfacex"}
    expected = quantize(bubbleml_case.field("velfacex").data[1:3], config)
    np.testing.assert_array_equal(stored["velfacex"].levels, expected.levels)
    np.testing.assert_array_equal(stored["velfacex"].low, expected.low)
    np.testing.assert_array_equal(stored["velfacex"].step, expected.step)


def test_a_file_holding_values_has_no_levels_to_read(bubbleml_path: Path) -> None:
    assert read_bubbleml_quantize_config(bubbleml_path) is None
    with pytest.raises(ValueError, match="not quantized"):
        read_bubbleml_quantized(bubbleml_path)


def test_a_float32_file_reads_back_its_stored_values(
    clipped_sdf_path: Path, clipped_sdf_case: BoilingSimulation
) -> None:
    assert set(clipped_sdf_case.fields) == {"dfun", "temperature", "velx", "vely"}
    with h5py.File(clipped_sdf_path, "r") as handle:
        for name, field in clipped_sdf_case.fields.items():
            stored = handle[name][()]
            assert stored.dtype == np.float32
            assert field.data.dtype == np.float32
            np.testing.assert_array_equal(field.data, stored)


def test_a_float64_file_reads_back_as_float64(bubbleml_case: BoilingSimulation) -> None:
    for field in bubbleml_case.fields.values():
        assert field.data.dtype == np.float64


def test_a_quantized_clipped_sdf_keeps_its_clipped_cells(
    clipped_sdf_case: BoilingSimulation, tmp_path: Path
) -> None:
    path = clipped_sdf_case.to_bubbleml(tmp_path / "16-bit.hdf5", QuantizeConfig())
    original = clipped_sdf_case.field("dfun").data
    decoded = read_bubbleml(path, ["dfun"]).field("dfun").data
    liquid, vapor = original == -1.0, original == 1.0
    # -1 is the low of every block holding liquid, so liquid cells are level 0
    np.testing.assert_array_equal(decoded[liquid], -1.0)
    # vapor cells are their block's high, decoded in float32 as low + LEVELS * step,
    # which can round off by a few float32 ulps
    rounding = 4 * float(np.finfo(np.float32).eps)
    np.testing.assert_allclose(decoded[vapor], 1.0, rtol=0, atol=rounding)


def test_quantizing_a_float32_file_about_halves_it(
    clipped_sdf_path: Path, clipped_sdf_case: BoilingSimulation, tmp_path: Path
) -> None:
    quantized = clipped_sdf_case.to_bubbleml(tmp_path / "16-bit.hdf5", QuantizeConfig())
    compressed = clipped_sdf_case.to_bubbleml(
        tmp_path / "16-bit-gzip.hdf5", QuantizeConfig(), HDF5CompressConfig()
    )
    float32_size, quantized_size, compressed_size = (
        path.stat().st_size for path in (clipped_sdf_path, quantized, compressed)
    )
    # 16-bit levels take half the bytes of float32, and a float64 low and step
    # for each 16 x 16 block add under 2% of the float32 bytes
    assert quantized_size < 0.55 * float32_size
    assert compressed_size < quantized_size
