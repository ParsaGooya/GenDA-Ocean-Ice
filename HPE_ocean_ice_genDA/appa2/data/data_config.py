"""Source dimensions, file paths and date ranges for structured-grid datasets."""

import dataclasses
from pathlib import Path
from typing import Optional, Sequence

from appa2.data.const import (
    GLORYS_DATASET_DATES_TRAINING,
    GLORYS_DATASET_DATES_VALIDATION,
    GLORYS_DEPTH_LEVELS,
    GLORYS_DEPTH_DIM,
    RIOPS_DATASET_DATES_TRAINING,
    RIOPS_DATASET_DATES_VALIDATION,
    RIOPS_DEPTH_LEVELS,
    RIOPS_DEPTH_DIM,
)
from appa2.config import (
    PATH_GLORYS,
    PATH_GLORYS_FORING,
    PATH_GLORYS_STAT_FORCING,
    PATH_GLORYS_STAT_STATE,
    PATH_GLORYS_CONTEXT,
    PATH_GLORYS_25_WET_MASK,
    PATH_RIOPS,
    PATH_RIOPS_FORCING,
    PATH_RIOPS_CONTEXT,
    PATH_RIOPS_STAT_FORCING,
    PATH_RIOPS_STAT_STATE,
    PATH_RIOPS_WET_MASK,
)
from appa2.grid import SUPPORTED_GRIDS, get_native_grid
from appa2.grids_abc import BaseGrid


NetCDFSource = str | Path | Sequence[str | Path]


@dataclasses.dataclass(frozen=True)
class SourceDimensions:
    """Native NetCDF dimension names for one source, including the depth axis shared with its statistics and masks."""

    grid: BaseGrid
    time_dim: str = "time"
    depth_dim: str | None = "depth"

    @property
    def horizontal_dims(self) -> tuple[str, str]:
        """Native row and column dimensions in model node order."""
        return self.grid.horizontal_dims


@dataclasses.dataclass
class dataset_config:

    grid: SUPPORTED_GRIDS
    state_variables_path: NetCDFSource | None
    time_splits: list[tuple[str, str]]
    state_dims: SourceDimensions
    forcing_dims: SourceDimensions
    depth_levels: list[float]
    rearange_protocol: str = None
    rearange_protocol_inverse: str = None
    surface_path: Optional[NetCDFSource] = None
    depth_path: Optional[NetCDFSource] = None
    forcing_path: Optional[NetCDFSource] = None
    context_path: Optional[NetCDFSource] = None
    wet_mask_path: str | Path | None = None
    wet_mask_variable: str = "mask"
    path_stat_state:  Optional[NetCDFSource] = None
    path_stat_forcing:  Optional[NetCDFSource] = None
    context_dims: SourceDimensions | None = None

    def __post_init__(self):
        self.grid = self.grid.lower()
        if self.state_variables_path is None:
            if all([
                self.surface_path is None,
                self.depth_path is None,
            ]):
                raise ValueError(
                    "When no state_variables_path is provided " 
                    "at least one of surface_path or depth_path "
                    "must be supplied."
                )

        if self.context_dims is None:
            self.context_dims = self.state_dims

    def dataset(self, *args, **kwargs):
        """Build the indexed loader with the source conventions selected for this grid."""
        from .datasets import StructuredGridDataset

        return StructuredGridDataset(
            *args, state_dims=self.state_dims, forcing_dims=self.forcing_dims,
            context_dims=self.context_dims, **kwargs,
        )


def get_dataset_specs(starting_grid: SUPPORTED_GRIDS) -> dataset_config:
    """Select native ocean and ERA5 dimensions without inspecting files or guessing aliases."""

    starting_grid = starting_grid.lower()
    
    if starting_grid == "glorys_25":
        forcing_dims = SourceDimensions(get_native_grid("era5"), depth_dim=None)
        return dataset_config(
            grid = starting_grid,
            state_variables_path = PATH_GLORYS,
            time_splits = [
                GLORYS_DATASET_DATES_TRAINING,
                GLORYS_DATASET_DATES_VALIDATION,
                GLORYS_DATASET_DATES_VALIDATION,
            ],
            depth_levels= GLORYS_DEPTH_LEVELS,
            rearange_protocol= "B T Z Lat Lon -> (B T) (Lat Lon) Z",
            rearange_protocol_inverse= "(B T) (Lat Lon) Z -> B T Z Lat Lon",
            wet_mask_path=PATH_GLORYS_25_WET_MASK,
            forcing_path = PATH_GLORYS_FORING,
            context_path = PATH_GLORYS_CONTEXT,
            path_stat_state = PATH_GLORYS_STAT_STATE,
            path_stat_forcing= PATH_GLORYS_STAT_FORCING,
            state_dims=SourceDimensions(get_native_grid(starting_grid), depth_dim=GLORYS_DEPTH_DIM),
            forcing_dims=forcing_dims,
        )
    elif starting_grid == "riops":
        forcing_dims = SourceDimensions(get_native_grid("era5"), depth_dim=None)
        return dataset_config(
            grid=starting_grid,
            state_variables_path=PATH_RIOPS,
            time_splits=[
                RIOPS_DATASET_DATES_TRAINING,
                RIOPS_DATASET_DATES_VALIDATION,
                RIOPS_DATASET_DATES_VALIDATION,
            ],
            depth_levels=RIOPS_DEPTH_LEVELS,
            rearange_protocol="B T Z Lat Lon -> (B T) (Lat Lon) Z",
            rearange_protocol_inverse="(B T) (Lat Lon) Z -> B T Z Lat Lon",
            wet_mask_path=PATH_RIOPS_WET_MASK,
            forcing_path=PATH_RIOPS_FORCING,
            context_path=PATH_RIOPS_CONTEXT,
            path_stat_state=PATH_RIOPS_STAT_STATE,
            path_stat_forcing=PATH_RIOPS_STAT_FORCING,
            state_dims=SourceDimensions(
                get_native_grid(starting_grid), time_dim="time_counter", depth_dim=RIOPS_DEPTH_DIM,
            ),
            forcing_dims=forcing_dims,
        )
    else:
        raise ValueError(f"Unsupported starting grid: {starting_grid}")
