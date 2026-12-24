"""Native grid interfaces shared by data loading, graph construction and losses."""

from abc import ABC, abstractmethod
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch import Tensor


class BaseGrid(ABC):
    """Coordinates and weights share the same flattened native row/column order."""

    horizontal_dims: tuple[str, str]
    plot_origin: str | None = None

    @property
    @abstractmethod
    def resolution(self) -> float:
        """Nominal angular spacing in degrees, used for distance thresholds."""

    @abstractmethod
    def get_coords(self) -> Tensor:
        """Return (N, 2) latitude/longitude pairs in degrees."""

    @abstractmethod
    def areas(self) -> Tensor:
        """Return one nonnegative area weight per native node."""

    @property
    @abstractmethod
    def horizontal_reference(self) -> dict[str, np.ndarray]:
        """Native axes or navigation shared by datasets using this grid instance."""

    @property
    @abstractmethod
    def horizontal_shape(self) -> tuple[int, int]:
        """Read the native row and column counts from an existing reference."""

    @abstractmethod
    def validate_file_horizontal_grid(self, ds: xr.Dataset | xr.DataArray) -> None:
        """Reject a source whose horizontal coordinates differ in value, shape or node order."""

    @abstractmethod
    def get_wet_mask_tensor(self, field: xr.DataArray) -> Tensor:
        """Validate a graph mask and return flat Boolean flags in native order."""

    @property
    @abstractmethod
    def periodic_longitude(self) -> bool:
        """Whether the first and last columns are adjacent across longitude."""


class RectilinearGrid(BaseGrid):
    """Independent latitude and longitude axes on the current uniform grids."""

    horizontal_dims = ("latitude", "longitude")
    plot_origin = "lower"

    @abstractmethod
    def get_axes(self) -> tuple[Tensor, Tensor]:
        """Return 1D latitude and longitude axes in native graph order."""

    def get_coords(self) -> Tensor:
        return torch.cartesian_prod(*(torch.from_numpy(self.horizontal_reference[d]) for d in self.horizontal_dims))

    @cached_property
    def horizontal_reference(self) -> dict[str, np.ndarray]:
        """Keep just the two native axes instead of materializing every node pair."""
        return {d: axis.numpy() for d, axis in zip(self.horizontal_dims, self.get_axes())}

    @property
    def horizontal_shape(self) -> tuple[int, int]:
        rows, cols = self.horizontal_dims
        return len(self.horizontal_reference[rows]), len(self.horizontal_reference[cols])

    def validate_file_horizontal_grid(self, ds: xr.Dataset | xr.DataArray) -> None:
        """Check native axis values and order to 1e-4 degrees without sorting."""
        for dim in self.horizontal_dims:
            if dim not in ds.coords or ds[dim].dims != (dim,):
                raise ValueError(f"Expected a one-dimensional {dim!r} coordinate.")
            axis = ds[dim].values
            expected = self.horizontal_reference[dim]
            if axis.shape != expected.shape or not np.allclose(
                axis, expected, atol=1e-4, rtol=0,
            ):
                raise ValueError(f"Source {dim} coordinates do not match the native grid in order.")

    def areas(self) -> Tensor:
        """Relative weights for uniform angular spacing. Override for nonuniform axes."""
        lat = self.get_coords()[:, 0].double()
        return torch.deg2rad(lat).cos().clamp_min(0).masked_fill(lat.abs() == 90, 0).float()

    def get_wet_mask_tensor(self, field: xr.DataArray) -> Tensor:
        # Graph archives may use descending axes or longitudes in [0, 360).
        field = field.transpose(*self.horizontal_dims)
        lat, lon = (torch.tensor(field[d].values, dtype=torch.float64) for d in self.horizontal_dims)
        lat, rows = lat.sort()
        lon, cols = ((lon + 180) % 360 - 180).sort()
        for axis in (lat, lon):
            if not axis.numel() or not axis.isfinite().all() or (axis.diff() <= 0).any():
                raise ValueError("Wet-mask coordinates must be finite, nonempty and unique.")
        lat_dim, lon_dim = self.horizontal_dims
        field = field.isel({lat_dim: rows.numpy(), lon_dim: cols.numpy()})
        field = field.assign_coords({lat_dim: lat.numpy(), lon_dim: lon.numpy()})
        self.validate_file_horizontal_grid(field)
        return torch.tensor(field.values == 1).flatten()

    @property
    def periodic_longitude(self) -> bool:
        lon = self.horizontal_reference[self.horizontal_dims[1]]
        width = len(lon)
        if width < 3:
            return False
        spacing = abs(float(lon[-1]) - float(lon[0])) / (width - 1)
        return abs(spacing * width - 360) < 1e-3


class CurvilinearGrid(BaseGrid):
    """Paired 2D navigation fields, preserved in native order across the date line."""

    horizontal_dims = ("y", "x")
    navigation_names: tuple[str, str]

    def __init__(self, grid_path: Path):
        self.grid_path = grid_path

    def _extract_navigation(self, ds: xr.Dataset | xr.DataArray) -> np.ndarray:
        """Extract the latitude and longitude of each curvilinear grid cell.

        Navigation consists of two 2D coordinate fields in degrees. Return
        float32 (latitude, longitude) pairs shaped (rows, columns, 2) in native
        grid order, with longitudes wrapped to [-180, 180).
        """
        for key in self.navigation_names:
            if (
                key not in ds.coords
                or ds[key].ndim != 2
                or set(ds[key].dims) != set(self.horizontal_dims)
            ):
                raise ValueError(
                    f"Expected a two-dimensional {key!r} coordinate on {self.horizontal_dims}."
                )
        lat, lon = (ds[key].transpose(*self.horizontal_dims).values.astype("float64")
                    for key in self.navigation_names)
        if not lat.size or not np.isfinite(lat).all() or not np.isfinite(lon).all() or (abs(lat) > 90).any():
            raise ValueError("Invalid navigation coordinates.")
        return np.stack((lat, (lon + 180) % 360 - 180), axis=-1).astype("float32")

    def get_coords(self) -> Tensor:
        # Graph operations may mutate their coordinates. Keep the cached array intact.
        return torch.tensor(self.horizontal_reference["navigation"].reshape(-1, 2))

    @cached_property
    def horizontal_reference(self) -> dict[str, np.ndarray]:
        """Read the reference navigation from the native grid file."""
        with xr.open_dataset(self.grid_path) as ds:
            return {"navigation": self._extract_navigation(ds)}

    @property
    def horizontal_shape(self) -> tuple[int, int]:
        return self.horizontal_reference["navigation"].shape[:2]

    def validate_file_horizontal_grid(self, ds: xr.Dataset | xr.DataArray) -> None:
        """Compare physical navigation at every native index, even when x/y lack labels."""
        expected = self.horizontal_reference["navigation"]
        actual = self._extract_navigation(ds)
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-4, rtol=0):
            raise ValueError("Navigation does not match the reference grid in native order.")

    def get_wet_mask_tensor(self, field: xr.DataArray) -> Tensor:
        field = field.transpose(*self.horizontal_dims)
        self.validate_file_horizontal_grid(field)
        return torch.tensor(field.values == 1).flatten()

    @property
    def periodic_longitude(self) -> bool:
        return False
