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

    @cached_property
    def horizontal_reference(self) -> dict[str, np.ndarray]:
        """Load native coordinates once per grid instance, shared by all its datasets."""
        return self.get_horizontal_reference()

    @abstractmethod
    def get_horizontal_reference(self) -> dict[str, np.ndarray]:
        """Return the graph's native axes or navigation, independent of source files."""

    @property
    @abstractmethod
    def horizontal_shape(self) -> tuple[int, int]:
        """Read the native row and column counts from an existing reference."""

    @abstractmethod
    def validate_file_horizontal_grid(self, ds: xr.Dataset | xr.DataArray) -> None:
        """Reject a source whose horizontal coordinates differ in value, shape or node order."""

    def extract_mask_field(self, ds: xr.Dataset, variable: str) -> xr.DataArray:
        """Select the mask with its horizontal coordinates at all depths."""
        return ds[variable]

    def extract_surface_mask(
        self, ds: xr.Dataset, variable: str, depth_dim: str | None = None,
    ) -> xr.DataArray:
        """Load a 2D mask in native order, selecting the smallest depth if present."""
        field = self.extract_mask_field(ds, variable)
        if depth_dim is not None and depth_dim in field.dims:
            if depth_dim not in field.coords or not field.sizes[depth_dim]:
                raise ValueError(f"Wet mask requires a populated {depth_dim!r} coordinate.")
            field = field.sortby(depth_dim).isel({depth_dim: 0}, drop=True)
        if set(field.dims) != set(self.horizontal_dims):
            raise ValueError(f"Expected surface mask dimensions {self.horizontal_dims}.")
        return field.transpose(*self.horizontal_dims).load()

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

    def get_horizontal_reference(self):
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

    def navigation(self, ds: xr.Dataset | xr.DataArray) -> np.ndarray:
        """Read paired geographic coordinates from a reference, data or mask file."""
        lat, lon = (ds[key].transpose(*self.horizontal_dims).values.astype("float64")
                    for key in self.navigation_names)
        if not lat.size or not np.isfinite(lat).all() or not np.isfinite(lon).all() or (abs(lat) > 90).any():
            raise ValueError("Invalid navigation coordinates.")
        return np.stack((lat, (lon + 180) % 360 - 180), axis=-1).astype("float32")

    def geometry(self) -> np.ndarray:
        """Read the reference (rows, columns, 2) navigation array."""
        with xr.open_dataset(self.grid_path) as ds:
            return self.navigation(ds)

    def get_coords(self) -> Tensor:
        # Graph operations may mutate their coordinates. Keep the cached array intact.
        return torch.tensor(self.horizontal_reference["navigation"].reshape(-1, 2))

    def get_horizontal_reference(self):
        """Read the same paired coordinates used to build the native graph."""
        return {"navigation": self.geometry()}

    @property
    def horizontal_shape(self) -> tuple[int, int]:
        return self.horizontal_reference["navigation"].shape[:2]

    def validate_file_horizontal_grid(self, ds: xr.Dataset | xr.DataArray) -> None:
        """Compare physical navigation at every native index, even when x/y lack labels."""
        expected = self.horizontal_reference["navigation"]
        actual = self.navigation(ds)
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-4, rtol=0):
            raise ValueError("Navigation does not match the reference grid in native order.")

    def extract_mask_field(self, ds: xr.Dataset, variable: str) -> xr.DataArray:
        """Keep navigation attached even when stored as ordinary data variables."""
        return ds.set_coords(self.navigation_names)[variable]

    def get_wet_mask_tensor(self, field: xr.DataArray) -> Tensor:
        field = field.transpose(*self.horizontal_dims)
        self.validate_file_horizontal_grid(field)
        return torch.tensor(field.values == 1).flatten()

    @property
    def periodic_longitude(self) -> bool:
        return False
