"""Native CREG12 tracer geometry shared by the graph, dataset and loss."""

import numpy as np
import torch
import xarray as xr

from appa2.config import PATH_RIOPS_GRID


def navigation(ds):
    """Preserve j,i order even at longitude discontinuities."""
    lat, lon = (ds[key].transpose("y", "x").values.astype("float64")
                for key in ("nav_lat", "nav_lon"))
    if not lat.size or not np.isfinite(lat).all() or not np.isfinite(lon).all() or (abs(lat) > 90).any():
        raise ValueError("Invalid RIOPS navigation coordinates.")
    return np.stack((lat, (lon + 180) % 360 - 180), axis=-1).astype("float32")


def geometry():
    with xr.open_dataset(PATH_RIOPS_GRID) as ds:
        return navigation(ds)


def check_grid(ds, expected):
    actual = navigation(ds)
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-4, rtol=0):
        raise ValueError("RIOPS navigation does not match grid.nc in native order.")


def areas():
    with xr.open_dataset(PATH_RIOPS_GRID) as ds:
        if "cell_area" in ds:
            area = ds.cell_area
        elif {"e1t", "e2t"} <= set(ds.variables):
            area = ds.e1t * ds.e2t
        else:
            raise ValueError("RIOPS area weighting requires cell_area or e1t and e2t in grid.nc.")
        values = area.transpose("y", "x").values
        if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
            raise ValueError("Invalid RIOPS cell areas.")
        return torch.tensor(values.flatten(), dtype=torch.float32)
