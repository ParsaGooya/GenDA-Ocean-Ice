"""Physical/channel weights and masked losses for graph autoencoder training."""

import math
from pathlib import Path
from typing import Literal, NamedTuple, Optional, Sequence, get_args

import torch
import xarray as xr
from torch import Tensor, nn

from appa2.data.const import GLORYS_DEPTH_LEVELS
from appa2.data.transforms import StandardizeTransform
from appa2.grid import SUPPORTED_GRIDS, RECTILINEAR_GRIDS, CURVILINEAR_GRIDS, OriginalGrid


class AELossOutput(NamedTuple):
    """Total loss, reconstruction loss, and weighted ice BCE (zero without logits)."""

    total: Tensor
    reconstruction: Tensor
    ice_bce: Tensor


def _coordinates(grid_coords: Tensor) -> Tensor:
    """Validate latitude/longitude coordinates without changing node order."""
    if grid_coords.ndim != 2 or grid_coords.shape[1] != 2 or not len(grid_coords):
        raise ValueError("grid_coords must have nonempty shape (N, 2): latitude, longitude.")
    coords = grid_coords.to(dtype=torch.float32)
    if not torch.isfinite(coords).all() or (coords[:, 0].abs() > 90).any():
        raise ValueError("Coordinates must be finite, with latitude in [-90, 90].")
    return coords


def get_area_weights(grid: SUPPORTED_GRIDS) -> Tensor:
    """Use native curvilinear areas or cosine weights for the current uniform lat/lon grids."""
    if grid in get_args(CURVILINEAR_GRIDS):
        return OriginalGrid(grid).grid.areas()
    else:
        coords, _ = OriginalGrid(grid).get_coords()
        # Double precision avoids negative float32 cosine values at the poles.
        areas = torch.deg2rad(coords[:, 0].double()).cos().clamp_min(0)
        areas = torch.where(coords[:, 0].abs() == 90, 0., areas)
        return areas.float()


def get_weights(
    grid: SUPPORTED_GRIDS,
    surface_variables: Sequence[str],
    depth_variables: Sequence[str],
    area_per_grid: Optional[Tensor] = None,
    level_weighting: bool = False,
    wet_mask_path: Optional[str | Path] = None,
    wet_mask_name: str = "mask",
    surface_variable_weights: Optional[Sequence[float]] = None,
    depth_variable_weights: Optional[Sequence[float]] = None,
    levels: Optional[Sequence[float]] = GLORYS_DEPTH_LEVELS,
    depth_dim_name: Optional[str] = 'depth',
    level_weighting_method: Literal['grid_size', 'exponential_decay'] = 'grid_size',
    decay_scale: Optional[float] = None,
) -> Tensor:
    """Build unnormalized float32 weights shaped (channels, N).

    Channel order matches StructuredGridDataset: surface variables, then all selected
    levels of each depth variable. Variable weights default to one. Horizontal
    area_per_grid has shape (N,), defaults to one, and may use any consistent
    area units. Output stays on the grid coordinate device and retains node order.

    levels are depth centres in metres, positive downward, in dataset channel
    order. grid_size methods estimates layer thickness from midpoint boundaries, with
    a zero sea-surface boundary and half-spacing extrapolation at the bottom;
    it requires at least two strictly increasing depths. Thickness weights are
    divided by their maximum, so the thickest layer has weight one.
    exponential_decay uses exp(-depth / decay_scale), requiring a finite positive scale in metres.
    Disabled level weighting uses ones. Surface level factors are always one.

    wet_mask_path points to a NetCDF mask with 1 for wet cells and 0 for dry
    cells. Missing values are treated as dry. The mask is repeated for each
    depth variable, and surface variables use the shallowest selected level.
    Areas, variable weights and vertical factors are multiplied without global
    normalization; AELoss normalizes over included weights at runtime.
    """
    native = OriginalGrid(grid)
    coords, _ = native.get_coords()
    device, n = coords.device, len(coords)

    ns, nd = len(surface_variables), len(depth_variables)
    if not ns + nd:
        raise ValueError("Select at least one surface or depth variable.")
    z = torch.as_tensor([] if levels is None else levels, dtype=torch.float32, device=device)
    if z.ndim != 1 or not torch.isfinite(z).all() or (z < 0).any():
        raise ValueError("levels must be a finite, nonnegative one-dimensional sequence.")
    if nd and not len(z):
        raise ValueError("Depth variables require nonempty levels.")

    def variable_weights(values: Optional[Sequence[float]], count: int) -> Tensor:

        """Validate one nonnegative multiplier per variable."""
        result = torch.ones(count, device=device) if values is None else torch.as_tensor(values, dtype=torch.float32, device=device)
        if result.shape != (count,) or not torch.isfinite(result).all() or (result < 0).any():
            raise ValueError("Variable weights must be finite, nonnegative and match their variable count.")
        return result

    surface = variable_weights(surface_variable_weights, ns)
    depth = variable_weights(depth_variable_weights, nd)
    vertical = torch.ones_like(z)
    if level_weighting and nd:
        if level_weighting_method == 'grid_size':
            if len(z) < 2 or not (z.diff() > 0).all():
                raise ValueError("grid_size requires at least two strictly increasing depth centres.")
            boundaries = torch.cat([z.new_zeros(1), (z[:-1] + z[1:]) / 2,
                                    (z[-1] + (z[-1] - z[-2]) / 2).reshape(1)])
            vertical = boundaries.diff()
            vertical = vertical / vertical.max()
        elif level_weighting_method == 'exponential_decay':
            if decay_scale is None or not math.isfinite(decay_scale) or decay_scale <= 0:
                raise ValueError("exponential_decay requires finite positive decay_scale in metres.")
            vertical = torch.exp(-z / decay_scale)
        else:
            raise ValueError("Unknown level_weighting_method.")
    areas = torch.ones(n, device=device) if area_per_grid is None else area_per_grid.to(device=device, dtype=torch.float32)
    if areas.shape != (n,) or not torch.isfinite(areas).all() or (areas < 0).any():
        raise ValueError("area_per_grid must be finite, nonnegative and shaped (N,).")
    channel_weights = torch.cat([surface, (depth[:, None] * vertical[None, :]).flatten()])
    weights = channel_weights[:, None] * areas[None, :]
    if wet_mask_path is not None:
        if grid in get_args(CURVILINEAR_GRIDS):
            horizontal_dims = native.grid.horizontal_dims
        elif grid in get_args(RECTILINEAR_GRIDS):
            horizontal_dims = ("latitude", "longitude")
        else:
            raise NotImplementedError()
        
        with xr.open_dataset(wet_mask_path) as ds:
            field = ds[wet_mask_name]
            if depth_dim_name in field.dims:
                if depth_dim_name not in field.indexes:
                    raise ValueError("Wet mask must have a depth coordinate.")
                if len(z):
                    field = field.sel({depth_dim_name: list(levels)})
                else:
                    field = field.sortby(depth_dim_name).isel({depth_dim_name: 0})
            elif nd:
                raise ValueError("Depth variables require a wet mask with a depth dimension.")

            dims = (depth_dim_name, *horizontal_dims) if depth_dim_name in field.dims else horizontal_dims
            if grid in get_args(CURVILINEAR_GRIDS):
                navigation = torch.from_numpy(native.grid.navigation(ds))
                expected_shape = tuple(field.sizes[dim] for dim in horizontal_dims)
                if navigation.shape[:2] != expected_shape or not torch.allclose(
                    navigation.reshape(-1, 2).to(coords), coords, atol=1e-4, rtol=0,
                ):
                    raise ValueError("Wet-mask navigation must match the native grid in order.")
            else:
                if set(field.dims) != set(dims) or any(dim not in field.indexes for dim in horizontal_dims):
                    raise ValueError("Wet mask must have latitude and longitude coordinates and an optional depth dimension.")
                mask_coords = torch.cartesian_prod(
                    *(torch.tensor(field[dim].values, dtype=coords.dtype, device=device)
                      for dim in horizontal_dims)
                )
                if not torch.equal(mask_coords, coords):
                    raise ValueError("Wet mask latitude and longitude coordinates must match the model grid in order.")
            field = field.transpose(*dims).load()
            if not bool((field.isnull() | field.isin([0, 1])).all()):
                raise ValueError("Wet mask values must be 0, 1, or missing.")
            wet_mask = torch.as_tensor((field == 1).values, device=device).reshape(-1, n)

        surface_index = z.argmin() if len(z) and wet_mask.shape[0] > 1 else 0
        surface_wet = wet_mask[surface_index].expand(ns, n)
        depth_wet = wet_mask.repeat(nd, 1) if nd else wet_mask.new_empty((0, n))
        weights = weights * torch.cat([surface_wet, depth_wet])
    return weights


class dynamic_ice_loss_config:
    """Blend open-water and ice-covered errors for reconstructed ice channels.

    State variables follow decoder order, with depth levels expanded where needed.
    The open-to-covered ratio applies to the means within each region.
    """

    def __init__(
        self,
        state_variables: Sequence[str],
        open_covered_sic_weight_ratio: float | None,
        stats_path: str | Path,
        criterion: Literal["mse", "mae"] = "mse",
        *,
        ice_presence_threshold: float = 0.0,
        ice_presence_weight: float = 1.0,
        depths: Sequence[float] | None = None,
        depth_dim_name: str = "depth",
    ) -> None:
        ratio = open_covered_sic_weight_ratio
        if ratio is not None and (not math.isfinite(ratio) or ratio < 0):
            raise ValueError("The open-to-covered loss ratio must be finite and nonnegative.")
        if not math.isfinite(ice_presence_threshold) or ice_presence_threshold < 0:
            raise ValueError("The ice-presence threshold must be finite and nonnegative.")
        if not math.isfinite(ice_presence_weight) or ice_presence_weight < 0:
            raise ValueError("ice_presence_weight must be finite and nonnegative.")
        if criterion not in ("mse", "mae"):
            raise ValueError(f"Unknown criterion: {criterion}")
        
        self.criterion = criterion
        self.ice_presence_weight = ice_presence_weight
        self.open_covered_sic_weight_ratio = ratio
        self.state_variables = tuple(state_variables)
        if self.state_variables.count("siconc") != 1:
            raise ValueError("Reconstructed state must contain siconc exactly once.")
        if self.state_variables.count("sithick") > 1:
            raise ValueError("Reconstructed state can contain sithick at most once.")
        ice_variables = tuple(
            name for name in ("siconc", "sithick") if name in self.state_variables
        )
        
        with StandardizeTransform._open_stats(stats_path) as stats:
            if depths is not None and depth_dim_name in stats.dims:
                stats = stats.sel({depth_dim_name: list(depths)})
            for name in ice_variables:
                if stats[name].dims != ("statistic",):
                    raise ValueError(f"{name} must have scalar mean and standard deviation.")
            offsets = {}
            channels = 0
            for name in self.state_variables:
                offsets[name] = channels
                array = stats[name]
                channels += array.size // array.sizes["statistic"]
            self.indices = tuple(offsets[name] for name in ice_variables)
            self.channels = channels
            means, stds = StandardizeTransform._stats_to_tensor(stats, list(self.state_variables))
            mean, std = (values.flatten()[self.indices[0]] for values in (means, stds))
        if not math.isfinite(mean.item()) or not math.isfinite(std.item()) or std.item() <= 0:
            raise ValueError("siconc statistics require a finite mean and positive standard deviation.")
        self.threshold = ((ice_presence_threshold - mean) / std).item()
        self._checked = False

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor,
        weights: Tensor | None = None,
        *,
        ice_presence_logits: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return ice channel losses and, when logits are supplied, a separate BCE."""
        channels = len(self.indices)

        if not self._checked:
            if (
                prediction.ndim != 3
                or prediction.shape != target.shape
                or prediction.shape[-1] != channels
            ):
                raise ValueError(f"Ice predictions and targets must both have shape (B, N, {channels}).")

            if ice_presence_logits is not None:
                if ice_presence_logits.shape != target[..., 0].shape:
                    raise ValueError("Ice-presence logits must have shape (B, N).")
            
        dtype = torch.promote_types(torch.promote_types(prediction.dtype, target.dtype), torch.float32)
        if weights is None:
            weights = torch.ones_like(prediction, dtype=dtype)
        else:
            weights = weights.to(device=prediction.device, dtype=dtype).expand_as(prediction)

        reconstruction = self._reconstruction(prediction, target, weights)
        self._checked = True

        if ice_presence_logits is None:
            return reconstruction
        
        ice_bce = self._ice_presence_loss(ice_presence_logits, target[..., 0], weights[..., 0])
        
        return reconstruction, ice_bce

    def _ice_presence_loss(self, logits: Tensor, concentration: Tensor, weights: Tensor) -> Tensor:
        
        included = torch.isfinite(concentration) & (weights > 0)
        weights = torch.where(included, weights, 0.)
        logits = torch.where(included, logits.to(weights.dtype), 0.)
        labels = (concentration > self.threshold).to(weights.dtype)
        error = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        total = weights.sum()
        return (error * weights).sum() / torch.where(total > 0, total, 1.)

    def _reconstruction(self, prediction, target, weights):
        ratio = self.open_covered_sic_weight_ratio
        if ratio is None:
            return self._region_mean(prediction, target, weights, self.criterion)[0]

        concentration = target[..., :1]
        valid = torch.isfinite(concentration)
        covered = concentration > self.threshold
        open_weights = weights * (valid & ~covered)
        covered_weights = weights * (valid & covered)
        if ratio == 0:
            has_covered = covered_weights.sum(dim=(0, 1)) > 0
            return self._region_mean(
                prediction, target, torch.where(has_covered, covered_weights, open_weights), self.criterion
            )[0]
        open_loss, has_open = self._region_mean(
            prediction, target, open_weights, self.criterion
        )
        covered_loss, has_covered = self._region_mean(
            prediction, target, covered_weights, self.criterion
        )
        open_fraction = ratio / (1 + ratio)
        covered_fraction = 1 / (1 + ratio)
        balanced = open_fraction * open_loss + covered_fraction * covered_loss
        return torch.where(has_open & has_covered, balanced, open_loss + covered_loss)

    @staticmethod
    def _region_mean(prediction, target, weights, criterion):
        included = weights > 0
        error = torch.where(included, prediction.to(weights.dtype) - target.to(weights.dtype), 0.)
        error = error.square() if criterion == "mse" else error.abs()
        total = weights.sum(dim=(0, 1))
        supported = total > 0
        return (error * weights).sum(dim=(0, 1)) / torch.where(supported, total, 1.), supported


class AELoss(nn.Module):
    """Weighted MSE/MAE for predictions and targets shaped (B, N, channels).

    weights: Optional (channels, N) nonnegative tensor, typically get_weights().
    mask at call time: Boolean (N,), (N, channels), or (B, N, channels),
    True for included entries. Masks and zero weights exclude values before
    error evaluation, so masked NaNs/infinities contribute no loss or gradient.
    Reduction divides by the sum of included weights across the batch. Empty
    support raises ValueError; unmasked nonfinite values are not silently hidden.
    An optional ice loss replaces the concentration and, when present, thickness channel means
    while retaining each channel's total valid weight in the overall reduction.
    """

    def __init__(
        self,
        criterion: str = 'mse',
        weights: Optional[Tensor] = None,
        ice_loss_config: dynamic_ice_loss_config | None = None,
    ) -> None:
        
        super().__init__()
        if criterion not in ('mse', 'mae'):
            raise ValueError(f"Unknown criterion: {criterion}")
        if ice_loss_config is not None:
            if criterion != ice_loss_config.criterion:
                raise RuntimeError("Chosen ice_loss_config's criterion is incomptatible with the AELoss class.")
        self.criterion = criterion
        self.ice_loss_config = ice_loss_config
        if weights is not None:
            if weights.ndim != 2 or not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("weights must be finite, nonnegative and shaped (channels, N).")
            weights = weights.detach().T.unsqueeze(0).float().clone()
        self.register_buffer('weights', weights)
        self._checked = False

    def forward(
        self, prediction: Tensor, target: Tensor, mask: Optional[Tensor] = None,
        *, ice_presence_logits: Tensor | None = None,
    ) -> AELossOutput:
        """Return the total, reconstruction, and weighted ice BCE losses."""
        b, n, c = prediction.shape
        ice_config = self.ice_loss_config
        use_ice_loss = ice_config is not None and ice_config.open_covered_sic_weight_ratio is not None

        if not self._checked:
            if prediction.ndim != 3 or prediction.shape != target.shape:
                raise ValueError("prediction and target must have identical shape (B, N, channels).")
            if self.weights is not None and self.weights.shape[1:] != prediction.shape[1:]:
                raise ValueError("weights do not match prediction nodes/channels.")
            if mask is not None:
                if mask.dtype != torch.bool:
                    raise ValueError("mask must be Boolean; True means included.")
                if mask.shape not in ((n,), (n, c), (b, n, c)):
                    raise ValueError("mask must have shape (N,), (N, C) or (B, N, C).")
            if ice_presence_logits is not None and ice_config is None:
                raise ValueError("Ice-presence logits require an ice loss config.") 
            if use_ice_loss or ice_presence_logits is not None:
                if prediction.shape[-1] != ice_config.channels:
                    raise ValueError("Ice loss state channels do not match the reconstruction.")
  
        # Accumulate half-precision errors/weights in float32 to avoid large-grid overflow.
        dtype = torch.promote_types(torch.promote_types(prediction.dtype, target.dtype), torch.float32)
        weights = torch.ones((), device=prediction.device, dtype=dtype) if self.weights is None else self.weights.to(device=prediction.device, dtype=dtype)
        weights = weights.expand(prediction.shape)
        if mask is not None:
            if mask.shape == (n,):
                mask = mask[None, :, None]   
            weights = weights * mask.to(prediction.device)

        if use_ice_loss or ice_presence_logits is not None:
            indices = torch.tensor(ice_config.indices, device=prediction.device)
            ice_target = target.index_select(-1, indices)
            ice_weights = weights.index_select(-1, indices)
        if use_ice_loss:
            ice_weights = ice_weights * torch.isfinite(ice_target[..., :1])
            support = ice_weights.sum(dim=(0, 1))
            other_channels = torch.ones(prediction.shape[-1], dtype=torch.bool, device=prediction.device)
            other_channels[indices] = False
            weights = weights * other_channels
            denominator = weights.sum() + support.sum()
        else:
            denominator = weights.sum()
        if denominator <= 0:
            raise ValueError("No positive-weight unmasked entries remain.")
        
        included = weights > 0
        pred = torch.where(included, prediction.to(dtype), 0.)
        truth = torch.where(included, target.to(dtype), 0.)
        error = (pred - truth).square() if self.criterion == 'mse' else (pred - truth).abs()
        numerator = (error * weights).sum()

        if use_ice_loss or ice_presence_logits is not None:
            ice_loss = ice_config(
                prediction.index_select(-1, indices), ice_target, ice_weights,
                ice_presence_logits=ice_presence_logits,
            )
            if ice_presence_logits is not None:
                ice_loss, ice_bce = ice_loss

        if use_ice_loss:
            numerator = numerator + (ice_loss * support).sum()

        reconstruction = numerator / denominator
        self._checked = True

        if ice_presence_logits is None:
            return AELossOutput(reconstruction, reconstruction, reconstruction.new_zeros(()))
        
        return AELossOutput(reconstruction + ice_bce * ice_config.ice_presence_weight, reconstruction, ice_bce)
