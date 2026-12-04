"""Plots a frame of BubbleML fields beside their 16-bit round trip, which
write_bubbleml stores when given a QuantizeConfig, with the derivatives of each along
y and x: the original, the decoded copy, and the difference between them."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from boiling_data.boiling_data import BoilingSimulation, FloatArray
from boiling_data.bubbleml import read_bubbleml
from boiling_data.quantization import (
    QuantizeConfig,
    block_extremes,
    dequantize,
    quantize,
)

MODEL_FIELDS = ("dfun", "temperature", "velx", "vely")
QUANTITIES = ("value", "d/dy", "d/dx")
ROW_LABELS = {"value": "value", "d/dy": "∂/∂y", "d/dx": "∂/∂x"}
COLUMN_TITLES = ("original", "16-bit round trip", "round trip - original")
COLORMAP = "RdBu_r"
# derivatives spike at the interface; letting the largest few cells saturate keeps
# the rest of the field visible
COLOR_PERCENTILE = 99.5

type Extent = tuple[float, float, float, float]


def quantities(frame: FloatArray, spacing: tuple[float, float]) -> list[FloatArray]:
    """The frame and its d/dy and d/dx, by central differences, one-sided at the
    edges."""
    return [frame, *np.gradient(frame, *spacing)]


def step_description(original: FloatArray, step: FloatArray, block_size: int) -> str:
    """The range of the steps of the blocks that vary; constant ones decode exactly."""
    low, high = block_extremes(original[None], block_size)
    varying = step[high > low]
    if varying.size == 0:
        return "every block constant"
    return f"steps from {varying.min():.1e} to {varying.max():.1e}"


def draw_map(axes: Axes, image: FloatArray, limit: float, extent: Extent) -> AxesImage:
    return axes.imshow(
        image,
        origin="lower",
        extent=extent,
        cmap=COLORMAP,
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )


def error_label(original: FloatArray, difference: FloatArray) -> str:
    rms = float(np.sqrt(np.mean(np.square(difference))))
    return (
        f"max {np.abs(difference).max():.1e}\n"
        f"rms {rms:.1e} = {rms / original.std():.0e} std"
    )


def draw_row(
    row_axes: list[Axes], original: FloatArray, decoded: FloatArray, extent: Extent
) -> None:
    """Original and decoded share a color scale; their difference gets its own."""
    figure = row_axes[0].get_figure()
    assert isinstance(figure, Figure)
    limit = float(np.percentile(np.abs(original), COLOR_PERCENTILE)) or 1.0
    image = draw_map(row_axes[0], original, limit, extent)
    draw_map(row_axes[1], decoded, limit, extent)
    figure.colorbar(image, ax=row_axes[:2], shrink=0.8)
    difference = decoded - original
    error_limit = float(np.abs(difference).max()) or 1.0
    error_image = draw_map(row_axes[2], difference, error_limit, extent)
    figure.colorbar(error_image, ax=row_axes[2], shrink=0.8, format="%.1e")
    row_axes[2].text(
        0.03,
        0.97,
        error_label(original, difference),
        transform=row_axes[2].transAxes,
        verticalalignment="top",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )


def plot_quantities(
    originals: list[FloatArray], decodeds: list[FloatArray], extent: Extent
) -> Figure:
    figure, axes = plt.subplots(
        len(QUANTITIES), 3, figsize=(11, 13), layout="constrained", squeeze=False
    )
    for row, quantity in enumerate(QUANTITIES):
        draw_row(list(axes[row]), originals[row], decodeds[row], extent)
        axes[row][0].set_ylabel(f"{ROW_LABELS[quantity]}\n\ny", fontsize=11)
    for column, title in enumerate(COLUMN_TITLES):
        axes[0][column].set_title(title, fontsize=11)
        axes[-1][column].set_xlabel("x")
    return figure


def field_figure(
    simulation: BoilingSimulation, name: str, config: QuantizeConfig
) -> Figure:
    """The first frame of simulation's field name."""
    original = simulation.field(name).data[0]
    quantized = quantize(original[None], config)
    decoded = dequantize(quantized, config)[0]
    spacing = (simulation.dy(name), simulation.dx(name))
    discretization = simulation.parameters.discretization
    extent = tuple(discretization[key] for key in ("x_min", "x_max", "y_min", "y_max"))
    figure = plot_quantities(
        quantities(original, spacing), quantities(decoded, spacing), extent
    )
    blocks = f"{config.block_size}-by-{config.block_size}"
    figure.suptitle(
        f"{name} at t = {simulation.time[0]:g}: 65,536 levels in each {blocks} "
        f"block, {step_description(original, quantized.step, config.block_size)}"
    )
    return figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="a BubbleML file")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fields", nargs="+", default=list(MODEL_FIELDS))
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--block-size",
        type=int,
        default=QuantizeConfig().block_size,
        help="cells along each side of a block; the grid's size gives one per frame",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = slice(args.frame, args.frame + 1)
    simulation = read_bubbleml(args.path, args.fields, frames)
    config = QuantizeConfig(args.block_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.path.stem}_frame{args.frame}_blocks-{args.block_size}"
    for name in args.fields:
        figure = field_figure(simulation, name, config)
        output = args.output_dir / f"{stem}_{name}.png"
        figure.savefig(output, dpi=130)
        plt.close(figure)
        print(output)


if __name__ == "__main__":
    main()
