r"""Save and load tools for autoencoder models."""

import shutil
import torch
import xarray as xr

from omegaconf import OmegaConf, open_dict
from pathlib import Path
from typing import Union, get_args

from appa2.checkpoint import atomic_save, has_checkpoint, load_latest
from appa2.grid import STRUCTURED_GRIDS, SUPPORTED_GRIDS
from appa2.nn.cae import ConvAE, conv_ae
from appa2.nn.gae import GraphAE
from appa2.nn.triggers import skip_init


def safe_save(obj: object, path: Union[str, Path]) -> None:
    r"""Safely save an object to a file using torch.save

    Arguments:
        obj: Object to save.
        path: Path to save the object.
    """

    path = Path(path)

    if path.exists():
        path_prev = path.with_suffix(".prev.pth")
        shutil.copy2(path, path_prev)

    torch.save(obj, path)


def safe_load(path: Union[str, Path], map_location: str = "cpu") -> object:
    r"""Safely load an object from a file using torch.load

    Arguments:
        path: Path to file to save
        cpu: Whether to load the model on CPU.
    """

    path = Path(path)

    try:
        return torch.load(path, weights_only=False, map_location=map_location)
    except Exception:
        # If loading fails, try to load the previous file
        path_prev = path.with_suffix(".prev.pth")
        return torch.load(path_prev, weights_only=False, map_location=map_location)


def select_ae_architecture(name_ae: str):
    if "ico" in name_ae:
        return GraphAE
    elif "cae" in name_ae:
        return conv_ae
    else:
        raise NotImplementedError(f"Unknown ae type with name {name_ae}")


WET_MASK_ARCHIVE = "graph_wet_mask.nc"


def load_graph_wet_mask(
    path: Path,
    grid_name: SUPPORTED_GRIDS,
    variable: str,
    depth_dim: str | None = None,
) -> xr.DataArray:
    """Load the named surface mask from NetCDF, selecting the shallowest level."""
    if grid_name not in get_args(SUPPORTED_GRIDS):
        raise ValueError(f"Unsupported wet-mask grid {grid_name!r}.")
    if grid_name != "riops" and grid_name not in get_args(STRUCTURED_GRIDS):
        raise NotImplementedError(f"Graph wet-mask loading for {grid_name!r} is not implemented.")
    with xr.open_dataset(path) as dataset:
        field = dataset[variable]
        if depth_dim is not None and depth_dim in field.dims:
            if depth_dim not in field.coords or not field.sizes[depth_dim]:
                raise ValueError(f"Wet mask requires a populated {depth_dim!r} coordinate.")
            field = field.sortby(depth_dim).isel({depth_dim: 0}, drop=True)
        if grid_name == "riops":
            field = field.assign_coords(nav_lat=dataset.nav_lat, nav_lon=dataset.nav_lon)
            return field.transpose("y", "x").load()
        if set(field.dims) != {"latitude", "longitude"}:
            raise ValueError("The graph wet mask must have latitude and longitude dimensions.")
        return field.transpose("latitude", "longitude").load()


def archive_auto_encoder(source: Path, destination: Path, checkpoint: str) -> None:
    """Archive a checkpoint and the inputs needed to rebuild its graph."""
    config = OmegaConf.load(source / "config.yaml")
    mask_archive = config.get("grids", {}).get("wet_mask_archive")
    destination.mkdir(parents=True, exist_ok=True)
    if mask_archive:
        shutil.copy2(source / mask_archive, destination / mask_archive)
    if checkpoint == "model_last" and has_checkpoint(source):
        atomic_save(load_latest(source / "checkpoint_last.pth")["model"], destination / "model.pth")
    else:
        shutil.copy2(source / f"{checkpoint}.pth", destination / "model.pth")
    shutil.copy2(source / "config.yaml", destination / "config.yaml")


def load_auto_encoder(
    path: Path,
    model_name: str = "model_best",
    device: str = "cuda",
    eval_mode: bool = False,
    eval_noise_level: float = 0.0,
) -> Union[GraphAE, ConvAE]:
    r"""Load and return a trained autoencoder model (eval state).

    Arguments:
        path: Directory where autoencoder model is stored.
        model_name: Model file name (e.g., "model_best", "model_last", "model").
        device: Device to load the model on.
        eval: Whether to set the model in eval mode.
        eval_noise_level: Noise level to use if eval is True (default is 0.0). If None, uses the noise level from training.
    """

    with open(path / "config.yaml", "r") as file:
        config = OmegaConf.load(file)
        config_ae = config.ae
        name_ae = config_ae.pop("name", None)

        config_ae.pop("latent_shape", None)

        if eval_mode:
            with open_dict(config_ae):
                config_ae.checkpointing = True
                if eval_noise_level is not None:
                    config_ae.noise_level = eval_noise_level

        # Backward compatible with run cg33oqw8
        config_ae.setdefault("context_channels", 1)

    # Model weights checkpoint
    ckpt_path = path / f"{model_name}.pth"
    if model_name == "model_last" and has_checkpoint(path):
        checkpoint = load_latest(path / "checkpoint_last.pth")["model"]
    else:
        checkpoint = safe_load(ckpt_path, map_location=device)

    ae_arch = select_ae_architecture(name_ae)
    model_kwargs = {}
    grids = config.get("grids", {})
    mask_archive = grids.get("wet_mask_archive")
    if mask_archive:
        if ae_arch is not GraphAE:
            raise ValueError("Graph wet masks require a graph autoencoder.")
        model_kwargs["wet_mask"] = load_graph_wet_mask(
            path / mask_archive, config_ae.starting_grid, grids.get("wet_mask_variable", "mask"),
        )
        model_kwargs["wet_mask_selection"] = grids.get("wet_mask_selection", "nearest")
        model_kwargs["distance_based_masking"] = grids.get("distance_based_masking", False)
    if eval_mode:
        with skip_init():
            ae = ae_arch(**config_ae, **model_kwargs)
    else:
        ae = ae_arch(**config_ae, **model_kwargs)
    ae.load_state_dict(checkpoint)

    if eval_mode:
        ae.eval()

    return ae
