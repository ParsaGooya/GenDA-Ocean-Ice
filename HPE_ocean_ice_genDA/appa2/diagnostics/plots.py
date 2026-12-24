r"""Visualization helpers."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch

from matplotlib.figure import Figure
from torch import Tensor
from typing import Iterable, List, Optional, Sequence, Union

from appa2.date import format_blanket_date


def plot_spheres_grid(
    blankets: Tensor,
    date: Tensor,
    coordinates: Sequence[Tensor],
    cmap: str = "jet",
    figsize: int = 3,
    vmin: Optional[Union[List[float], float]] = None,
    vmax: Optional[Union[List[float], float]] = None,
    row_titles: Optional[List[str]] = None,
    plot_error: bool = True,
    elev: float = 90,
    azim: float = -50,
) -> Figure:
    """Plot one reference blanket followed by sampled blankets on a sphere.

    blankets has shape (rows, time, nodes), date has shape (time, 4), and
    coordinates contains the x, y, z vectors. Supply one title per input row.
    vmin and vmax may be scalars or lists in row-major order for the input panels.
    With plot_error, append one reference-minus-sample row per sample, sharing
    a symmetric color scale across all difference panels.
    elev and azim are camera angles in degrees. At elev=90 the North Pole
    is centered and the azim meridian runs from the pole toward the bottom.
    """
    rows, blanket_size = blankets.shape[:2]
    x, y, z = coordinates
    # Equal, symmetric limits keep the pole centered even on a filtered mesh.
    radius = max(x.abs().max().item(), y.abs().max().item()) or 1.0
    if row_titles is None:
        row_titles = ["GT"] + [f"Sample {i}" for i in range(1, rows)]
    if len(row_titles) != rows:
        raise ValueError("Expected one title per input blanket.")

    titles = list(row_titles)
    if plot_error and rows > 1:
        errors = blankets[:1] - blankets[1:]
        finite = errors[torch.isfinite(errors)]
        limit = (finite.abs().max().item() if finite.numel() else 0.0) or 1.0
        titles.extend(f"{titles[0]} − {title}" for title in row_titles[1:])

    fig = plt.figure(figsize=(figsize * blanket_size, figsize * len(titles)))
    fig.suptitle(format_blanket_date(date))
    for j, title in enumerate(titles):
        for k in range(blanket_size):
            index = j * blanket_size + k
            ax = fig.add_subplot(
                len(titles), blanket_size, index + 1, projection="3d", elev=elev, azim=azim
            )
            if j < rows:
                lower = vmin[index] if isinstance(vmin, list) else vmin
                upper = vmax[index] if isinstance(vmax, list) else vmax
                ax.scatter(x, y, z, c=blankets[j, k], cmap=cmap, vmin=lower, vmax=upper, s=0.5)
            else:
                ax.scatter(
                    x, y, z, c=errors[j - rows, k], cmap="RdBu_r", vmin=-limit, vmax=limit, s=0.5
                )
            ax.set_xlim(-radius, radius)
            ax.set_ylim(-radius, radius)
            ax.set_axis_off()

            if k == 0:
                ax.text2D(
                    0,
                    0.475,
                    title,
                    transform=ax.transAxes,
                    rotation=90,
                    fontsize=15,
                    horizontalalignment="center",
                    verticalalignment="center",
                )

    fig.tight_layout()
    return fig


def plot_image_grid(
    data: Tensor,
    shape: Sequence[int],
    mask: Tensor = None,
    cmap: str = "jet",
    figsize: int = 8,
    axis: bool = False,
    vmin: Optional[Union[List[float], float]] = None,
    vmax: Optional[Union[List[float], float]] = None,
    x_titles: Optional[List[str]] = None,
    y_titles: Optional[List[str]] = None,
    fontsize: int = 15,
    border=0.1,
    masked_values_color: str = "white",
    tex_font: bool = True,
    origin: Optional[str] = None,
    roll_longitude: bool = False,
    plot_error: bool = False,
) -> Figure:
    """A function to display data images on a grid.

    Arguments:
        data: Tensor containing the sequence of images, with shape :math:`(N, H, W)`.
        For Earth data, H and W are the  and latitudinallongitudinal dimensions.
        shape: The shape of the figure, as a tuple (row, columns) such that N = row * columns.
        mask: The transparency mask (e.g. to highlight land surfaces). Defaults to None.
        cmap: The colormap shared for each plot. Defaults to 'jet'.
        figsize: The size of a figure cell.
        axis: Whether to display axis or not. Defaults to False.
        vmin: The minimum value of the colormap. If a list, it should have the same length as the number of images.
        vmax: The maximum value of the colormap. If a list, it should have the same length as the number of images.
        x_titles: List of titles written below each column. Defaults to None.
        y_titles: List of titles written on the left of each row. Defaults to None.
        fontsize: The fontsize of the x/y titles. Defaults to 32.
        origin: Place the first row at the top ("upper") or bottom ("lower").
                None uses the Matplotlib default.
        plot_error: Append an autoscaled target-minus-prediction row. Requires
            two input rows in target, prediction order.

    Returns:
        The figure containing the differents data images in the specified grid.
    """

    rows, columns = shape
    if plot_error:

        error = data[:columns] - data[columns:]
        data = torch.cat((data, error), dim=0)
        rows += 1
        if y_titles is None:
            y_titles = [r"$y$", r"$\hat{y}$"]
        y_titles = [*y_titles, *[""] * (2 - len(y_titles)), r"$y - \hat{y}$"]

    H, W = data[0].shape

    figsize = (figsize * columns, figsize * rows * H / W)
    f, a = plt.subplots(rows, columns, figsize=figsize, squeeze=False)

    if tex_font:
        plt.rc("text", usetex=True)
        plt.rc("font", family="serif")

    if roll_longitude and mask is not None:
        mask = mask.roll(W // 2, dims=-1)

    if roll_longitude:
        data = data.roll(W // 2, dims=-1)

    cmap = mpl.colormaps.get_cmap(cmap)
    cmap.set_bad(color=masked_values_color)

    for i in range(rows):
        for j in range(columns):
            ax = a[i, j]
            index = i * columns + j

            if not axis:
                ax.axis("off")

            if mask is not None:
                ax.imshow(mask, cmap="grey", origin=origin)
            if vmin is not None and vmax is not None and not (plot_error and i == 2):
                vmin_val = vmin[index] if isinstance(vmin, Iterable) else vmin
                vmax_val = vmax[index] if isinstance(vmax, Iterable) else vmax
                ax.imshow(data[index], cmap=cmap, vmin=vmin_val, vmax=vmax_val, origin=origin)
            else:
                ax.imshow(data[index], cmap=cmap, alpha=0.9, origin=origin)

    plt.tight_layout()
    if isinstance(border, float):
        plt.subplots_adjust(left=border, right=1 - border, top=1 - border, bottom=border)
    else:
        plt.subplots_adjust(*border)

    if x_titles:
        for j, title in enumerate(x_titles):
            col_pos = a[0, j].get_position().bounds
            f.text(
                col_pos[0] + col_pos[2] / 2,
                col_pos[1] + col_pos[3] + 0.005,
                r"\textbf{" + title + r"}" if tex_font else title,
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )

    if y_titles:
        for i, title in enumerate(y_titles):
            row_pos = a[i, 0].get_position().bounds
            f.text(
                row_pos[0] - 0.0095,
                row_pos[1] + row_pos[3] / 2,
                r"\textbf{" + title + r"}" if tex_font else title,
                ha="center",
                va="center",
                rotation=90,
                fontsize=fontsize,
            )

    return f


class HorizontalGradientMagnitude:
    """Compute snapshot gradient magnitudes in field units per grid cell.

    Coordinates are flattened (latitude, longitude) pairs in latitude-major
    order, as returned by OriginalGrid.get_coords without a polar cap filter.
    """

    def __init__(self, grid: str, coords: Tensor):
        self.grid = grid
        if grid == "riops":
            from appa2 import riops
            self.shape = riops.geometry().shape[:2]
            self.periodic_longitude = False
        elif grid in ("glorys", "glorys_25"):
            
            longitudes = coords[coords[:, 0] == coords[0, 0], 1].double()
            self.shape = (coords.shape[0] // longitudes.numel(), longitudes.numel())
            self.periodic_longitude = False
            if longitudes.numel() >= 3:
                spacing = (longitudes[-1] - longitudes[0]).abs() / (longitudes.numel() - 1)
                self.periodic_longitude = abs(spacing.item() * longitudes.numel() - 360) < 1e-3
        else:
            raise NotImplementedError(f"Snapshot gradients are not implemented for {grid!r}.")
            
    def __call__(self, panels: Tensor) -> Tensor:

        if self.grid in ("glorys", "glorys_25", "riops"):
            return self._regular_grid_gradient(panels)
        else:
            raise NotImplementedError(f"Snapshot gradients are not implemented for {self.grid!r}.")
    
    def _regular_grid_gradient(self, panels: Tensor) -> Tensor:
        """Return gradients shaped (dates, 2, lat, lon) on shared valid stencils."""
        if panels.ndim != 4 or panels.shape[-2:] != self.shape:
            raise ValueError(f"Expected panels with shape (dates, N, {self.shape[0]}, {self.shape[1]}).")

        # Mask both fields before differencing so every stencil uses shared support.
        valid = torch.isfinite(panels).all(dim=1, keepdim=True)
        fields = panels.masked_fill(~valid, torch.nan)
        interior = fields[..., 1:-1, :]
        eastward = (interior.roll(-1, dims=-1) - interior.roll(1, dims=-1)) / 2
        northward = (fields[..., 2:, :] - fields[..., :-2, :]) / 2

        magnitude = torch.full_like(panels, torch.nan)
        magnitude[..., 1:-1, :] = torch.hypot(eastward, northward).masked_fill(
            ~valid[..., 1:-1, :], torch.nan
        )
        if not self.periodic_longitude:
            magnitude[..., 0] = torch.nan
            magnitude[..., -1] = torch.nan
        return magnitude


def vorticity(u: Tensor, v: Tensor) -> Tensor:
    """A function that computes the vorticity of given velocity fields.

    Arguments:
        u: The horizontal velocity tensor, with shape :math:`(La, Lo)`.
        v: The vertical velocity tensor, with shape :math:`(La, Lo)`.

    Returns:
        The vorticity tensor, with shape :math:`(La, Lo)`.
    """

    uv = torch.stack((u, v))
    uv = torch.nn.functional.pad(uv, pad=(1, 1), mode="circular")

    (du_dy,) = torch.gradient(uv[0], dim=-2)
    (dv_dx,) = torch.gradient(uv[1], dim=-1)

    y = dv_dx - du_dy
    y = y[..., :, 1:-1]

    return y
