r"""Global paths and configuration helpers."""

__all__ = [
    "compose",
]

from pathlib import Path

from .hydra import compose

PROJECT = Path("/lus/scratch/PGooya/experiments") 
# Path(__file__).resolve().parents[2]
DATA = Path("/lus/scratch/PGooya/data")

PATH_AE = PROJECT / "autoencoders"

PATH_GLORYS = DATA / "glorys/glorys_daily_25"
PATH_GLORYS_FORING = DATA / "era5/era5_daily_weatherbench2"
PATH_GLORYS_CONTEXT = DATA / "glorys/static_25"

PATH_GLORYS_STAT_FORCING = DATA / "glorys" / "stats" / "state_forcing_stats.nc"
PATH_GLORYS_STAT_STATE = DATA / "glorys" / "stats" / "state_forcing_stats.nc"

PATH_GLORYS_WET_MASK = DATA / "glorys" / "static" / "glorys_bathymetry_mask.nc"
PATH_GLORYS_25_WET_MASK = DATA / "glorys" / "static_25" / "glorys_mask_3D.nc"

# RIOPS — replace each placeholder with the corresponding directory or file.
PATH_RIOPS = Path("?")
PATH_RIOPS_FORCING = Path("?")
PATH_RIOPS_CONTEXT = Path("?")
PATH_RIOPS_STAT_FORCING = Path("?")
PATH_RIOPS_STAT_STATE = Path("?")
PATH_RIOPS_WET_MASK = Path("?")
PATH_RIOPS_GRID = Path("?")
