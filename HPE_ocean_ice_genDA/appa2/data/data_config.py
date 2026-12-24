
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
from appa2.grid import SUPPORTED_GRIDS, RECTILINEAR_GRIDS
from appa2.data.datasets import StructuredGridDataset, RiopsDataset, NetCDFSource
from typing import Optional, get_args
import dataclasses

from torch import Tensor


@dataclasses.dataclass
class dataset_config:

    grid: SUPPORTED_GRIDS
    state_variables_path: Optional[NetCDFSource] | None
    time_splits: list[tuple[str]]
    depth_levels: list[float]
    rearange_protocol: str = None
    rearange_protocol_inverse: str = None
    surface_path: Optional[NetCDFSource] = None
    depth_path: Optional[NetCDFSource] = None
    forcing_path: Optional[NetCDFSource] = None
    context_path: Optional[NetCDFSource] = None
    wet_mask_path: Optional[NetCDFSource] = None
    path_stat_state:  Optional[NetCDFSource] = None
    path_stat_forcing:  Optional[NetCDFSource] = None
    depth_dim_name: Optional[str] = 'depth'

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

        if self.grid in get_args(RECTILINEAR_GRIDS):
            self.dataset = StructuredGridDataset
        elif self.grid == "riops":
            self.dataset = RiopsDataset
        else:
            self.dataset = None


def get_dataset_specs(starting_grid: SUPPORTED_GRIDS):

    if starting_grid.lower() == "glorys_25":
        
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
            depth_dim_name=GLORYS_DEPTH_DIM,
        )
    elif starting_grid.lower() == "riops":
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
            depth_dim_name=RIOPS_DEPTH_DIM,
        )
    else:
        raise ValueError(f"Unsupported starting grid: {starting_grid}")
