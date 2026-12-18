r"""Diffusion helpers."""

import math
import torch
import torch.nn as nn

from einops import rearrange
from functools import partial
from omegaconf import DictConfig, open_dict
from torch import Tensor
from torch import distributed as dist
from typing import Callable, List, Union, Optional

from appa2.grid import Icosphere, PolarCapFilter, icosphere_nhops_edges
from appa2.math import gmres
from appa2.nn.sptgraph import SpatioTemporalGraphDiT
from appa2.nn.triggers import disable_checkpointing, disable_xfa
import dataclasses

@dataclasses.dataclass
class Denoiserrequest:
    """
    Latent SpatioTemporalGraphDiT input request contract.

    Arguments:
        x: State tensor (clean for the loss, noisy for the denoiser), with shape :math:`(*, D)`.
        sigma_t: The noise std, with shape :math:`(*, 1)`.
        date: The date tensor of the graph sequence used as a timestamp context, with shape :math:`(B, T, 4)`.
        forcing: Flattened forcing embedding (B, T * N * forcing_channels),
            aligned with the state time steps and node order.
        """
    x: Tensor
    sigma_t: Tensor
    date: Tensor
    forcing: Optional[Tensor] = None

    def add_noise(self) -> "Denoiserrequest":
        """Return a noisy request without modifying the state or conditioning."""
        return dataclasses.replace(
            self, x=self.x + self.sigma_t * torch.randn_like(self.x)
        )


class Denoiser(nn.Module):
    r"""Denoiser model with EDM-style preconditioning.

    .. math:: d(x_t) \approx E[x | x_t]

    References:
        | Elucidating the Design Space of Diffusion-Based Generative Models (Karras et al., 2022)
        | https://arxiv.org/abs/2206.00364

    Arguments:
        backbone: A noise conditional network.
        std_data: Positive data standard deviation used for preconditioning.
    """

    def __init__(self, backbone: nn.Module, std_data: float = 1.0):
        super().__init__()

        if not math.isfinite(std_data) or std_data <= 0:
            raise ValueError("std_data must be finite and positive.")
        self.backbone = backbone
        self.std_data = float(std_data)

    def forward(self, input: Denoiserrequest) -> Tensor:
        r"""
        Arguments:
            input: input object containing noised state and sigma_t following 
            Denoiserrequest.

        Returns:
            The denoised tensor :math:`d(x_t)`, with shape :math:`(*, D)`.
        """

        denominator = input.sigma_t**2 + self.std_data**2
        c_skip = self.std_data**2 / denominator
        c_out = input.sigma_t * self.std_data / torch.sqrt(denominator)
        c_in = torch.rsqrt(denominator)
        c_noise = 1e1 * torch.log(input.sigma_t)
        c_noise = c_noise.squeeze(dim=-1)

        x_out = self.backbone(c_in * input.x, c_noise, date = input.date, f = input.forcing)

        return c_skip * input.x + c_out * x_out


class MMPSDenoiser(nn.Module):
    r"""
    Creates an MMPS denoiser module.

    References:
        | Learning Diffusion Priors from Observations by Expectation Maximization (Rozet et al., 2024)
        | https://arxiv.org/abs/2405.13712

    Arguments:
        denoiser: A Gaussian denoiser.
        A: The forward operator :math:`x \mapsto Ax`. It should take in a vector :math:`x` of shape :math:`(B, D)` and a "blanket_id" integer, and return a vector of shape :math:`(M, B)`.
        y: An observation :math:`y \sim \mathcal{N}(Ax, \diag(\sigma_y ^ 2))` of shape :math:`(M)`, or a list thereof. If a list, corresponds to the observation for each different blanket.
        var_y: The observation variance matrix :math:`\diag(\sigma_y ^ 2)`, or a list thereof. The variance is assumed diagonal with shape :math:`()`, :math:`(D)` or :math:`(D, D)`.
        tweedie_covariance: Whether to use the Tweedie covariance formula or not.
            If :py:`False`, use :math:`\Sigma_t` instead.
        iterations: The number of solver iterations.
    """

    def __init__(
        self,
        denoiser: Denoiser,
        A: Callable[[Tensor, int], Tensor],
        y: Union[Tensor, List[Tensor]],
        var_y: Union[Tensor, List[Tensor]],
        tweedie_covariance: bool = True,
        iterations: int = 1,
    ):
        super().__init__()

        self.denoiser = denoiser

        self.A = A

        if isinstance(y, list):
            self.register_buffer("y", torch.nested.as_nested_tensor(y))
            self.register_buffer("var_y", torch.nested.as_nested_tensor(var_y))
        else:
            self.register_buffer("y", torch.as_tensor(y))
            self.register_buffer("var_y", torch.as_tensor(var_y))

        self.tweedie_covariance = tweedie_covariance

        self.solve = partial(gmres, iterations=iterations)

    def forward(self, x_t: Tensor, sigma_t: Tensor, blanket_id: int = 0, **kwargs):
        var_t = sigma_t**2 / (1 + sigma_t**2)

        selfA = partial(self.A, blanket_id=blanket_id)
        selfy = self.y[blanket_id] if self.y.is_nested else self.y
        selfvar_y = self.var_y[blanket_id] if self.var_y.is_nested else self.var_y

        if selfy is None or len(selfy) == 0:
            return self.denoiser(x_t, sigma_t, **kwargs)  # Unconditioned blanket.

        with torch.enable_grad():
            x_t = x_t.detach().requires_grad_()
            x_hat = self.denoiser(x_t, sigma_t, **kwargs)
            y_hat = selfA(x_hat)

        def A(v):
            with (
                disable_xfa(),
                disable_checkpointing(),
            ):  # jvp incompatible with xformers and checkpointing
                return torch.func.jvp(selfA, (x_hat.detach(),), (v,))[1]

        def At(v):
            return torch.autograd.grad(y_hat, x_hat, v, retain_graph=True)[0]

        # fmt: off
        if self.tweedie_covariance:
            def cov_x(v):
                return sigma_t**2 * torch.autograd.grad(x_hat, x_t, v, retain_graph=True)[0]
        else:
            def cov_x(v):
                return var_t * v
        # fmt: on

        def cov_y(v):
            return selfvar_y * v + A(cov_x(At(v)))

        grad = selfy - y_hat
        grad = self.solve(A=cov_y, b=grad)
        score = torch.autograd.grad(y_hat, x_t, grad)[0]

        return x_hat + sigma_t**2 * score


# TODO: Support for blanket_id.
class SDADenoiser(nn.Module):
    r"""Creates an sda-like guided denoiser module.

    References:
        | Score-based Data Assimiliation (Rozet et al., 2023)
        | https://arxiv.org/abs/2306.10574

    Arguments:
        denoiser: A Gaussian denoiser.
        y: An observation :math:`y \sim \mathcal{N}(A(x), \Sigma_y)`, with shape :math:`(*, D)`.
        A: The forward operator :math:`x \mapsto A(x)`.
        var_y: The noise variance :math:`\Sigma_y`.
        gamma: A coefficient :math:`\gamma \approx \diag(A A^\top)`.
    """

    def __init__(
        self,
        denoiser: nn.Module,
        y: Tensor,
        A: Callable[[Tensor], Tensor],
        var_y: Tensor,
        gamma: Tensor = 1.0,
    ):
        super().__init__()

        self.denoiser = denoiser
        self.A = A

        self.register_buffer("y", torch.as_tensor(y))
        self.register_buffer("var_y", torch.as_tensor(var_y))
        self.register_buffer("gamma", torch.as_tensor(gamma))

    def forward(self, x_t: Tensor, sigma_t: Tensor, **kwargs):
        var_t = sigma_t**2 / (1 + sigma_t**2)

        with torch.enable_grad():
            x_t = x_t.detach().requires_grad_()
            x_hat = self.denoiser(x_t, sigma_t, **kwargs)

            y_hat = self.A(x_hat)

            log_p = (self.y - y_hat) ** 2 / (self.var_y + self.gamma * var_t)

            log_p = -1 / 2 * log_p.sum()

        score = torch.autograd.grad(log_p, x_t)[0]

        return x_hat + sigma_t**2 * score


# TODO: Support for blanket_id.
class W2CDenoiser(nn.Module):
    r"""Creates an simplified sda-like guided denoiser module.

    References:
        | A Generative Framework for Probabilistic, Spatiotemporally Coherent Downscaling
        | of Climate Simulation (Schmidt et al., 2024)
        | https://arxiv.org/abs/2412.15361

    Arguments:
        denoiser: A Gaussian denoiser.
        y: An observation :math:`y \sim \mathcal{N}(A(x), \Sigma_y)`, with shape :math:`(*, D)`.
        A: The forward operator :math:`x \mapsto A(x)`.
        var_y: The noise variance :math:`\Sigma_y`.
        gamma: A coefficient :math:`\gamma \approx \diag(A A^\top)`.
    """

    def __init__(
        self,
        denoiser: nn.Module,
        y: Tensor,
        A: Callable[[Tensor], Tensor],
        var_y: Tensor,
        gamma: Tensor = 1.0,
    ):
        super().__init__()

        self.denoiser = denoiser
        self.A = A

        self.register_buffer("y", torch.as_tensor(y))
        self.register_buffer("var_y", torch.as_tensor(var_y))
        self.register_buffer("gamma", torch.as_tensor(gamma))

    def forward(self, x_t: Tensor, sigma_t: Tensor, **kwargs):
        var_t = sigma_t**2 / (1 + sigma_t**2)

        x_hat = self.denoiser(x_t, sigma_t, **kwargs)

        with torch.enable_grad():
            x_hat = x_hat.detach().requires_grad_()
            y_hat = self.A(x_hat)

            log_p = (self.y - y_hat) ** 2 / (self.var_y + self.gamma * var_t)
            log_p = -1 / 2 * log_p.sum()

        grad = torch.autograd.grad(log_p, x_hat)[0]

        return x_hat + var_t * grad


class TrajectoryDenoiser(nn.Module):
    r"""Wraps a blanket denoising model into a full trajectory model.

    Arguments:
        denoiser: A denoiser backbone that operates on blanket.
        blanket_size: The size of the backbone blanket.
        blanket_stride: The stride between two consecutive blankets in a trajectory.
        state_size: The size of an individual state.
        distributed: Whether to use distributed processing.
        pass_blanket_ids: Whether to pass the blanket id to the backbone denoiser (e.g., conditioning).
        mode: Mode of trajectory reconstruction from individual windows.
    """

    def __init__(
        self,
        denoiser: nn.Module,
        blanket_size: int,
        blanket_stride: int,
        state_size: int,
        distributed: bool = False,
        pass_blanket_ids: bool = False,
        mode: str = "symmetrical",
    ):
        super().__init__()
        self.denoiser = denoiser
        self.blanket_size = blanket_size
        self.blanket_stride = blanket_stride
        self.state_size = state_size
        self.distributed = distributed
        self.pass_blanket_ids = pass_blanket_ids
        self.mode = mode

        if distributed:
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    def forward(self, x_t, t, date):
        r"""Processes a trajectory blanket by blanket.

        Arguments:
            x_t: The input flattened trajectory with shape :math:`(B, T * D)`, with D the state size.
            t: The diffusion time tensor with shape :math:`()`.
            date: The date tensor of the trajectory used as a timestamp context, with shape :math:`(B, T, 4)`.

        Returns:
            The output denoised flat trajectory with shape :math:`(B, T * D)`.
        """

        B = x_t.shape[0]

        x_t, date = self.unfold(x_t, date)

        if self.distributed:
            x_t = x_t.tensor_split(self.world_size, dim=0)
            date = date.tensor_split(self.world_size, dim=0)
            sizes = [x.shape[0] for x in x_t]
            max_size = max(sizes)
            x_t, date = x_t[self.rank], date[self.rank]

        x_t_list = []
        for blanket_id, (x, d) in enumerate(
            zip(x_t.tensor_split(x_t.shape[0]), date.tensor_split(x_t.shape[0]))
        ):
            if self.pass_blanket_ids:
                x_t_list.append(self.denoiser(x, t, date=d, blanket_id=blanket_id))
            else:
                x_t_list.append(self.denoiser(x, t, date=d))
        x_t = torch.cat(x_t_list)

        if self.distributed:
            x_t = torch.cat([
                x_t,
                x_t.new_full((max_size - x_t.shape[0], *x_t.shape[1:]), 0),
            ]).contiguous()
            x_ts = [torch.zeros_like(x_t) for _ in range(self.world_size)]
            dist.all_gather(x_ts, x_t)
            x_ts = [x[: sizes[i]] for i, x in enumerate(x_ts)]
            x_t = torch.cat(x_ts, dim=0)

        x_t = self.fold(x_t, batch_size=B)

        return x_t

    def unfold(self, x, d):
        x = rearrange(x, "B (T D) -> B T D", D=self.state_size)
        T = x.shape[1]

        assert (
            (T - self.blanket_size) % self.blanket_stride == 0
        ), f"K={self.blanket_size} and S={self.blanket_stride} do not fit in {T}."
        num_segments = (T - self.blanket_size) // self.blanket_stride + 1

        x = x.unfold(1, self.blanket_size, self.blanket_stride)
        x = rearrange(x, "B N D K -> (B N) (K D)", N=num_segments)

        d = d.unfold(1, self.blanket_size, self.blanket_stride)
        d = rearrange(d, "B N F K -> (B N) K F")

        return x, d

    def fold(self, x, batch_size):
        x = rearrange(x, "(B N) (K D) -> B N K D", B=batch_size, D=self.state_size)

        segments = []
        if x.shape[1] > 1:
            if self.mode == "symmetrical":
                i = (self.blanket_size - self.blanket_stride) // 2
                j = i + self.blanket_stride
                segments.append(x[:, 0, :j])
                segments.extend(x[:, 1:-1, i:j].unbind(1))
                segments.append(x[:, -1, i:])

                x = torch.cat(segments, dim=1)
            elif self.mode == "causal":
                i = self.blanket_size - self.blanket_stride
                segments.append(x[:, 0, :])
                segments.extend(x[:, 1:, i:].unbind(1))

                x = torch.cat(segments, dim=1)
            elif self.mode == "average":
                length = (x.shape[1] - 1) * self.blanket_stride + self.blanket_size
                accum_x = torch.zeros(x.shape[0], length, x.shape[-1])
                accum_count = torch.zeros(x.shape[0], length, 1)
                for i in range(x.shape[1]):
                    accum_x[
                        :, i * self.blanket_stride : i * self.blanket_stride + self.blanket_size
                    ] += x[:, i]
                    accum_count[
                        :, i * self.blanket_stride : i * self.blanket_stride + self.blanket_size
                    ] += 1

                x = accum_x / accum_count
            else:
                raise NotImplementedError(
                    f"Trajectory reconstruction mode {self.mode} not implemented."
                )
        else:
            x = x[:, 0]

        return rearrange(x, "B T D -> B (T D)")


class DenoiserLoss(nn.Module):
    r"""Loss for a denoiser model.

    .. math:: \lambda_t || d(x_t) - x ||^2

    Arguments:
        denoiser: A denoiser model :math:`d(x_t) \approx E[x | x_t]`.
    """

    def __init__(
        self, denoiser: Denoiser, std_data: Optional[float] = None, std_min_penalty: float = 0
    ):
        super().__init__()

        self.denoiser = denoiser
        self.std_min_penalty = std_min_penalty
        if std_data is not None and std_data != denoiser.std_data:
            raise ValueError("Loss std_data must match denoiser.std_data.")
        self.std_data = denoiser.std_data

    def forward(self, input: Denoiserrequest) -> Tensor:
        r"""
        Arguments:
            input: Request containing the clean target and noise standard deviation.
                The clean request is preserved when adding noise.

        Returns:
            The reduced denoising loss, with shape :math:`()`.
        """

        lmb_t = (1 / (input.sigma_t + self.std_min_penalty) ** 2 + 1 / (self.std_data ** 2)).squeeze(-1)
        target = input.x
        dxt = self.denoiser(input.add_noise())
        error = dxt - target

        return torch.mean(lmb_t * torch.mean(error**2, dim=-1))


class Schedule(nn.Module):
    r"""Base class for noise schedules.

    Arguments:
        sigma_min: The minimum noise std :math:`\sigma_\min \in \mathbb{R}_+`.
        sigma_max: The maximum noise std :math:`\sigma_\max \in \mathbb{R}_+`.
        bfloat16: Whether to use bfloat16 precision or not (float32).
    """

    def __init__(self, sigma_min: float = 1e-3, sigma_max: float = 1e3, bfloat16: bool = False):
        super().__init__()

        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.log_sigma_min = math.log(sigma_min)
        self.log_sigma_max = math.log(sigma_max)

        self.t_max = 1 - 1 / 256 if bfloat16 else 1.0

        if bfloat16:
            print(
                "Warning: Using bfloat16 precision, "
                "please make sure to use schedule.sigma_tmax (t_max ≠ 1.0!)."
            )

    def sigma_tmax(self) -> Tensor:
        r"""Returns the maximum noise std :math:`\sigma_{t_{max}}`.

        Returns:
            The noise std :math:`\sigma_{t_{max}}`.
        """

        return self.forward(torch.tensor([self.t_max]))


class LogLinearSchedule(Schedule):
    r"""Log-linear noise schedule.

    .. math:: \sigma_t = \exp(\log(a) (1 - t) + \log(b) t)

    Arguments:
        a: The noise lower bound.
        b: The noise upper bound.
    """

    def forward(self, t: Tensor) -> Tensor:
        r"""
        Arguments:
            t: The schedule time, with shape :math:`(*)`.

        Returns:
            The noise std :math:`\sigma_t`, with shape :math:`(*, 1)`.
        """

        return torch.exp(
            self.log_sigma_min + (self.log_sigma_max - self.log_sigma_min) * t
        ).unsqueeze(-1)


class LogLogitSchedule(Schedule):
    r"""Creates a log-logit noise schedule.

    .. math::
        \sigma_t & = \sqrt{\sigma_\min \sigma_\max} \exp(\rho \logit t)

    See also:
        :func:`torch.logit`

    Arguments:
        sigma_min: The initial noise scale :math:`\sigma_\min \in \mathbb{R}_+`.
        sigma_max: The final noise scale :math:`\sigma_\max \in \mathbb{R}_+`.
        spread: The spread factor :math:`\rho \in \mathbb{R}_+`.
    """

    def __init__(
        self,
        sigma_min: float = 1e-3,
        sigma_max: float = 1e3,
        bfloat16: bool = False,
        spread: float = 2.0,
    ):
        super().__init__(sigma_min=sigma_min, sigma_max=sigma_max, bfloat16=bfloat16)

        self.eps = math.sqrt(sigma_min / sigma_max) ** (1 / spread)
        self.log_sigma_med = math.log(sigma_min * sigma_max) / 2
        self.spread = spread

    def forward(self, t: Tensor) -> Tensor:
        return torch.exp(
            self.spread * torch.logit(t * (1 - 2 * self.eps) + self.eps) + self.log_sigma_med
        ).unsqueeze(-1)


class RectifiedSchedule(Schedule):
    r"""Creates a rectified noise schedule.

    .. math::
        \sigma_t & = \frac{t + (1 - t) \sigma_\min}{t (\sigma_\max^{-1} - 1) + 1}

    Arguments:
        sigma_min: The initial noise scale :math:`\sigma_\min \in \mathbb{R}_+`.
        sigma_max: The final noise scale :math:`\sigma_\max \in \mathbb{R}_+`.
    """

    def forward(self, t: Tensor) -> Tensor:
        return ((t + (1 - t) * self.sigma_min) / (t * (1 / self.sigma_max - 1) + 1)).unsqueeze(-1)


def create_schedule(
    train_cfg: DictConfig,
    bfloat16: bool = False,
    device: str = "cuda",
) -> Schedule:
    r"""Create a noise schedule."""

    schedules = {
        "rectified": RectifiedSchedule,
        "loglogit": LogLogitSchedule,
        "loglinear": LogLinearSchedule,
    }

    noise_schedule = train_cfg.noise_schedule
    sigma_min = train_cfg.sigma_min
    sigma_max = train_cfg.sigma_max

    if noise_schedule not in schedules:
        raise ValueError(f"Invalid noise schedule: {noise_schedule}")

    return schedules[noise_schedule](
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        bfloat16=bfloat16,
    ).to(device)


def get_latent_grid(ae_cfg: DictConfig) -> Tensor:
    """Rebuild the graph AE's final mesh in latent dump node order."""
    ae = ae_cfg.ae
    bands = ae.get("polar_cap_filter_longitude_bands")
    latitudes = ae.get("polar_cap_filter_min_latitudes")
    polar_filter = None
    if bands is not None and latitudes is not None:
        polar_filter = PolarCapFilter(longitude_bands=bands, min_latitudes=latitudes)
    grid, _ = Icosphere(ae.ico_divisions[-1]).get_graph(polar_cap_filter=polar_filter)
    return grid


def create_denoiser(
    diffusion_cfg: DictConfig,
    ae_cfg: DictConfig,
    distributed: bool = False,
    device: str = "cuda",
    overrides: dict = None,
):
    r"""Create a denoiser model with an SPTGraphDiT backbone.

    Arguments:
        diffusion_cfg: Diffusion configuration.
        ae_cfg: Autoencoder configuration.
        distributed: Whether to use distributed data parallel.
        device: Device to use.
        overrides: Optional overrides for the score network configuration.

    Returns:
        A denoiser model.
    """

    denoiser_cfg = diffusion_cfg.backbone
    has_forcing = ae_cfg.grids.get("forcing", None) is not None

    if overrides:
        with open_dict(denoiser_cfg):
            for k in overrides.keys():
                denoiser_cfg[k] = overrides[k]

    if "graphdit" in denoiser_cfg.name:
        grid = get_latent_grid(ae_cfg)

        if denoiser_cfg.self_attention_hops is None or denoiser_cfg.cross_attention_hops is None:
            self_edges = None
            cross_edges = None
        else:
            self_edges = icosphere_nhops_edges(grid, grid, denoiser_cfg.self_attention_hops)
            cross_edges = icosphere_nhops_edges(grid, grid, denoiser_cfg.cross_attention_hops)

        dit = SpatioTemporalGraphDiT(
            input_grid=grid,
            input_channels=ae_cfg.ae.latent_channels,
            self_edges=self_edges,
            cross_edges=cross_edges,
            has_forcing=has_forcing,
            forcing_channels=ae_cfg.ae.hid_channels[-1] if has_forcing else 0,
            **denoiser_cfg,
        ).to(device)

    else:
        raise NotImplementedError(f"Unknown denoiser type with name {denoiser_cfg.name}")

    if distributed:
        dit = torch.nn.parallel.DistributedDataParallel(module=dit, device_ids=[device])

    return Denoiser(dit).to(device)
