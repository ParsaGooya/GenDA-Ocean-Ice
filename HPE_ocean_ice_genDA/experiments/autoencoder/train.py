r"""Autoencoder training script."""

import argparse
import cloudpickle
import dask
import dawgz
import os
import re
import shutil
import wandb
import matplotlib.pyplot as plt
import time
import gc
from einops import rearrange
from math import ceil
from tqdm import trange
from typing import Sequence
from functools import partial
from omegaconf import DictConfig, OmegaConf, open_dict

import torch
import appa2
from pathlib import Path

from appa2.checkpoint import (
    TrainingState, atomic_save, can_resume, restore_checkpoint, resume_ready, save_checkpoint,
)
from appa2.config import PATH_AE
from appa2.config.hydra import compose
from appa2.data.const import (
    CONTEXT_VARIABLES,
    STATE_VARIABLES,
    ATM_FORCING_VARIABLES,
    SURFACE_VARIABLES,
    OCEAN_VARIABLES,
)

from appa2.data.dataloaders import get_dataloader, prepare_batch
from appa2.data.transforms import StandardizeTransform
from appa2.diagnostics.plots import HorizontalGradientMagnitude, plot_image_grid
from appa2.grid import get_native_grid
from appa2.losses import AELoss, dynamic_ice_loss_config, get_weights, get_area_weights
from appa2.optim import get_optimizer, safe_gd_step

from appa2.nn.gae import GraphAE
from appa2.save import (
    WET_MASK_ARCHIVE, load_graph_wet_mask, select_ae_architecture,
)
from appa2.data.data_config import get_dataset_specs
cloudpickle.register_pickle_by_value(appa2)

def log_snapshots_plots(
    logs: dict,
    snapshots: torch.Tensor,
    dates: Sequence[str],
    snapshot_variables: list[str],
    snapshot_grad_variables: list[str],
    channel_by_name: dict[str, int],
    origin: str | None = "lower",
    gradient_calculator: HorizontalGradientMagnitude | None = None,
) -> None:
    """Log snapshots shaped (dates, variables, 2, lat, lon), with truth first."""
    for suffix, variables in (("", snapshot_variables), ("_grad", snapshot_grad_variables)):
        for variable in variables:
            panels = snapshots[:, channel_by_name[variable]]
            if suffix == "_grad":
                if gradient_calculator is None:
                    raise ValueError("Gradient snapshot requests require a gradient_calculator diagnostic.")
                panels = gradient_calculator(panels)

            if variable == "ice_mask":
                vmin, vmax = 0.0, 1.0
            else:
                truth = panels[:, 0]
                finite_truth = truth[torch.isfinite(truth)]
                vmin = finite_truth.min().item() if finite_truth.numel() else None
                vmax = finite_truth.max().item() if finite_truth.numel() else None

            fig = plot_image_grid(
                rearrange(panels, "B P ... -> (P B) ..."),
                shape=(2, len(dates)),
                vmin=vmin,
                vmax=vmax,
                x_titles=dates,
                fontsize=24,
                tex_font=False,
                origin=origin,
                plot_error=True
            )

            logs[f"valid/snapshots_{variable + suffix}"] = wandb.Image(fig)
            plt.close(fig)


def validate_graph_settings(cfg: DictConfig, previous: DictConfig | None = None) -> None:
    """Reject invalid masking and topology changes before constructing a resumed graph."""
    grids = cfg.grids
    if not isinstance(grids.mask_land_on_main_grid, bool) or not isinstance(grids.extend_inland, bool):
        raise ValueError("mask_land_on_main_grid and extend_inland must be booleans.")
    if grids.extend_inland and (not grids.mask_land_on_main_grid or grids.wet_mask_selection != "ocean_distance"):
        raise ValueError("extend_inland requires mask_land_on_main_grid=true and ocean_distance selection.")
    if grids.mask_land_on_main_grid and grids.wet_mask_selection not in ("nearest", "ocean_distance"):
        raise ValueError(f"Unsupported wet-mask selection {grids.wet_mask_selection!r}.")
    if previous is None:
        return

    keys = ["main", "forcing", "mask_land_on_main_grid"]
    if grids.mask_land_on_main_grid:
        keys.extend(["wet_mask_selection", "extend_inland"])
    changed = [f"grids.{key}" for key in keys if grids.get(key) != previous.grids.get(key)]
    for key in (
        "ico_divisions", "polar_cap_filter_longitude_bands", "polar_cap_filter_min_latitudes",
        "use_hop_pooling", "pooling_area", "forcing_pooling_area", "self_attention_hops",
    ):
        if cfg.ae.get(key) != previous.ae.get(key):
            changed.append(f"ae.{key}")
    if changed:
        raise ValueError(f"Graph topology settings changed: {', '.join(changed)}. Start a new run.")


def train(
    runid: str,
    cfg: DictConfig,
    fork_lap: int = 0,
    lap: int = 0,
):
    r"""Train for one lap an autoencoder.

    Args:
        runid: The run id.
        cfg: The training configuration as a DictConfig.
        fork_lap: If starting from a checkpoint, the lap to fork from.
        lap: The current lap number.
    """
    import torch
    import torch.distributed as dist
    from torch.amp.grad_scaler import GradScaler
    from torch.nn.parallel import DistributedDataParallel
    # DDP
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_nodes = ceil(world_size / torch.cuda.device_count())
    num_cpu = len(os.sched_getaffinity(0)) * num_nodes
    device_id = os.environ.get("LOCAL_RANK", rank)
    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)

    run_path = PATH_AE / runid
    previous = None
    if lap > 0:
        prev_run_path = run_path / str(lap - 1)
        if not resume_ready(prev_run_path, device, require_config=True):
            dist.destroy_process_group()
            return
        previous = OmegaConf.load(prev_run_path / "config.yaml")
    validate_graph_settings(cfg, previous)

    dask.config.set(scheduler="synchronous") ##PG: This is often useful with PyTorch’s DataLoader: its worker processes can already load different samples in parallel, so each worker can use synchronous Dask internally. It doesn’t disable DataLoader parallelism or GPU training.

    torch.set_float32_matmul_precision("high")

    assert (
        cfg.train.batch_size_per_step % (cfg.train.batch_element_per_gpu * world_size) == 0
    ), "Batch size must be divisible by number of GPU * samples per GPU"

    # Data
    n_valid_samples = cfg.valid.n_valid_samples
    n_snapshots = cfg.valid.n_valid_snapshots
    snapshot_names = cfg.valid.get("snapshot_variables", ["zos"])
    if (
        not OmegaConf.is_list(snapshot_names) and not isinstance(snapshot_names, list)
    ) or not snapshot_names or any(not isinstance(name, str) for name in snapshot_names):
        raise ValueError("valid.snapshot_variables must be a nonempty list of variable names.")

    predict_ice_presence = cfg.ae.get("predict_ice_presence", False)
    plot_ice_mask = "ice_mask" in snapshot_names
    if plot_ice_mask and not predict_ice_presence:
        raise ValueError("The ice_mask snapshot requires ae.predict_ice_presence=True.")

    snapshot_variables = [name for name in snapshot_names if not name.endswith("_grad")]
    snapshot_grad_variables = [
        name.removesuffix("_grad") for name in snapshot_names if name.endswith("_grad")
    ]
    snapshot_channels = list(dict.fromkeys(
        [name for name in snapshot_variables if name != "ice_mask"] + snapshot_grad_variables
    ))
    unknown = [name for name in snapshot_channels if name not in SURFACE_VARIABLES]
    if unknown:
        raise ValueError(
            f"Unknown snapshot variables {unknown}. Choose from {SURFACE_VARIABLES}, "
            "with an optional '_grad' suffix, or use 'ice_mask' with the ice-presence head."
        )

    channel_by_name = {name: index for index, name in enumerate(snapshot_channels)}
    snapshot_indices = [SURFACE_VARIABLES.index(name) for name in snapshot_channels]
    if plot_ice_mask:
        channel_by_name["ice_mask"] = len(snapshot_channels)
    lnum_samples = [
        None,
        # Keep quantitative padding, but select snapshot dates before sampler padding.
        n_valid_samples + (-n_valid_samples) % world_size,
        n_snapshots,
    ]


    data_configs = get_dataset_specs(cfg.grids.main)
    ae_arch = select_ae_architecture(cfg.ae.name)
    if cfg.grids.mask_land_on_main_grid:
        if ae_arch is not GraphAE:
            raise ValueError("Graph wet masks require a graph autoencoder.")
        if previous is None:
            path = data_configs.wet_mask_path
            if path is None or str(path) in ("", "?"):
                raise ValueError(f"Configure the wet mask path for {data_configs.grid} before masking land.")
            mask_path = Path(path).expanduser()
            mask_variable = data_configs.wet_mask_variable
        else:
            mask_path = prev_run_path / previous.grids.wet_mask_archive
            mask_variable = previous.grids.wet_mask_variable
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing graph wet mask: {mask_path}")
    native_grid = get_native_grid(data_configs.grid)
    snapshot_gradient_calculator = None
    if snapshot_grad_variables:
        if rank == 0:
            snapshot_gradient_calculator = HorizontalGradientMagnitude(data_configs.grid, native_grid.get_coords())

    has_forcing = cfg.grids.get("forcing", None) is not None
    FORCING_VARIABLES = ATM_FORCING_VARIABLES if has_forcing else []

    st_state = StandardizeTransform(
        data_configs.path_stat_state,
        state_variables=STATE_VARIABLES,
        forcing_variables=FORCING_VARIABLES if len(FORCING_VARIABLES)>0 else None,
        depths=data_configs.depth_levels,
        depth_dim_name=data_configs.state_dims.depth_dim
    )

    ice_weight_ratio = cfg.loss.get("open_covered_sic_weight_ratio")
    # Keep missing targets visible to the loss. prepare_batch still fills model inputs.
    fill_nans = cfg.train.get("fill_nans", False) and ice_weight_ratio is None and not predict_ice_presence
    datasets = [
        data_configs.dataset(
            state_variables_path=data_configs.state_variables_path,
            start_date=start_date,
            end_date=end_date,
            num_samples=num_samples,
            transform=st_state,
            trajectory_size=cfg.train.trajectory_size,
            surface_variables= SURFACE_VARIABLES,
            depth_variables= OCEAN_VARIABLES,
            forcing_variables= FORCING_VARIABLES,
            context_variables= CONTEXT_VARIABLES,
            forcing_path = data_configs.forcing_path,
            context_path=data_configs.context_path,
            depths=data_configs.depth_levels,
            fill_nans=fill_nans,
        )
        for (start_date, end_date), num_samples in zip(data_configs.time_splits, lnum_samples)
    ]

    # Validation is always non-shuffled
    shuffles = [cfg.train.shuffle_training, False, False]

    train_loader, valid_quant_loader, valid_quali_loader = (
        get_dataloader(
            dataset=dataset,
            batch_size=(
                cfg.train.batch_element_per_gpu
                if num_samples is None
                else min(cfg.train.batch_element_per_gpu, ceil(num_samples / world_size))
            ),
            num_workers=cfg.train.num_workers,
            prefetch_factor=cfg.train.get("prefetch_factor"),
            shuffle=shuffle,
            drop_last_ddp=dataset is not datasets[2],  # Repeat indices only for snapshots.
            rank=rank,
            world_size=world_size,
        )
        for dataset, shuffle, num_samples in zip(datasets, shuffles, lnum_samples)
    )

    # Model
    with open_dict(cfg):
        num_surface_variables = len(SURFACE_VARIABLES) if SURFACE_VARIABLES else 0
        num_depth_variables = (
            (len(OCEAN_VARIABLES) * len(data_configs.depth_levels))
            if OCEAN_VARIABLES and data_configs.depth_levels
            else 0
        )
        num_forcing_variables = len(FORCING_VARIABLES) if FORCING_VARIABLES else 0
        cfg.ae["in_channels"] = num_surface_variables + num_depth_variables
        cfg.ae["forcing_in_channels"] = num_forcing_variables
        cfg.ae["context_channels"] = datasets[0].context_channels
        cfg.ae["starting_grid"] = data_configs.grid
        cfg.ae["forcing_grid"] = cfg.grids.get("forcing", None)

    runpath = run_path / str(lap)
    runpath.mkdir(parents=True, exist_ok=True)

    model_kwargs = {}
    if cfg.grids.mask_land_on_main_grid:
        archive_path = runpath / WET_MASK_ARCHIVE
        with open_dict(cfg.grids):
            cfg.grids.wet_mask_archive = WET_MASK_ARCHIVE
            cfg.grids.wet_mask_variable = mask_variable
        if rank == 0:
            temp_path = archive_path.with_suffix(".partial.nc")
            if previous is not None:
                # Preserve the exact surface mask even if the dataset has changed.
                shutil.copyfile(mask_path, temp_path)
            else:
                wet_mask = load_graph_wet_mask(
                    mask_path, data_configs.grid, mask_variable,
                    data_configs.state_dims.depth_dim,
                )
                wet_mask.to_netcdf(temp_path)
            temp_path.replace(archive_path)
        dist.barrier()
        model_kwargs["wet_mask"] = load_graph_wet_mask(
            archive_path, data_configs.grid, cfg.grids.wet_mask_variable,
        )
        model_kwargs["wet_mask_selection"] = cfg.grids.wet_mask_selection
        model_kwargs["extend_inland"] = cfg.grids.extend_inland

    ae = ae_arch(**cfg.ae, **model_kwargs).to(device)

    latent_shape = ae.latent_shape

    ae = DistributedDataParallel(
        ae,
        device_ids=[device],
    )

    optimizer, scheduler = get_optimizer(
        params=ae.parameters(),
        update_steps=cfg.train.update_steps,
        **cfg.optim,
    )

    scaler = GradScaler("cuda")
    checkpoint_args = dict(
        model=ae.module,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        loader=train_loader,
        device=device,
        batch_size_per_step=cfg.train.batch_size_per_step,
    )
    state = TrainingState()
    if lap > 0:
        state = restore_checkpoint(prev_run_path, legacy_strict=False, **checkpoint_args)
    start_step = state.start_step

    if start_step >= cfg.train.update_steps:
        dist.destroy_process_group()
        return

    # Logging
    if rank == 0:
        wandb_config = OmegaConf.to_container(cfg).copy()

        # Additional config fields
        wandb_config["num_model_params"] = sum(p.numel() for p in ae.parameters())
        wandb_config["path"] = runpath
        wandb_config["hardware"] = {
            "num_nodes": num_nodes,
            "num_gpus": world_size,
            "num_cpus": num_cpu,
        }
        wandb_config["ae"]["latent_shape"] = latent_shape

        # Run name format
        run_name = f"{runid} {cfg.ae.name}"

        description = f"AE {cfg.ae.name} " + ae.module.description()

        if "forked_from" in cfg:
            description = f"Forked from {cfg.forked_from}.\n" + description

        wandb_args = dict(
            name=run_name,
            project="appa2_ae",
            entity=cfg.wandb_entity,
            config=wandb_config,
            group=f"train_{runid}",
            resume="allow",
            notes=description,
        )

        # WAITING FOR DEPLOYEMENT OF FORK_FROM IN WANDB
        # if cfg.fork_from and lap == fork_lap:
        #     run = wandb.init(fork_from=f"{runid}?step={start_step}", **wandb_args)
        #     runid = run.id

        run = wandb.init(id=runid, **wandb_args)

        OmegaConf.save(wandb_config, runpath / "config.yaml")

        # Kill switch
        open(runpath / ".running", "a").close()

    precision = getattr(torch, cfg.train.precision)

    if cfg.loss.latitude_weighting:
        area_per_grid = get_area_weights(data_configs.grid)
    else:
        area_per_grid = None

    AE_weights = get_weights(data_configs.grid,
                          surface_variables=SURFACE_VARIABLES,
                          depth_variables=OCEAN_VARIABLES,
                          area_per_grid=area_per_grid,
                          level_weighting=cfg.loss.level_weighting,
                          surface_variable_weights=cfg.loss.get("surface_variable_weights", None),
                          depth_variable_weights=cfg.loss.get("depth_variable_weights", None),
                          wet_mask_path=None,  # Use the per-batch validity mask in AELoss.
                          levels = data_configs.depth_levels,
                          level_weighting_method=cfg.loss.get("level_weighting_method", "grid_size"),
                          decay_scale=cfg.loss.get("decay_scale", None))

    ice_config = None
    if ice_weight_ratio is not None or predict_ice_presence:
        ice_config = dynamic_ice_loss_config(
            state_variables=STATE_VARIABLES,
            open_covered_sic_weight_ratio=ice_weight_ratio,
            stats_path=data_configs.path_stat_state,
            criterion=cfg.loss.error,
            ice_presence_threshold=cfg.loss.get("ice_presence_threshold", 0.0),
            ice_presence_weight=cfg.loss.get("ice_presence_weight", 1.0),
            depths=data_configs.depth_levels,
            depth_dim_name=data_configs.state_dims.depth_dim,
        )
    model_loss = AELoss(
        criterion=cfg.loss.error,
        weights=AE_weights,
        ice_loss_config=ice_config,
    )   
    metric_support = AE_weights.T.to(device) > 0

    if rank == 0:
        update_steps = trange(start_step, cfg.train.update_steps, ncols=88, ascii=True)
    else:
        update_steps = range(start_step, cfg.train.update_steps)

    grad_acc_steps = cfg.train.batch_size_per_step // (
        cfg.train.batch_element_per_gpu * world_size
    )

    count_log_save = 0

    ae.train()
    train_iter = state.batches(train_loader)

    dist.barrier()
    
    for step in update_steps:
        start = time.time()

        if rank == 0 and not os.path.isfile(runpath / ".running"):
            print("Run aborted by removing the .running file. Stopping...")
            wandb.finish()
            job_id = os.environ["SLURM_ARRAY_JOB_ID"]
            os.system(f"scancel {job_id}")
            dist.destroy_process_group()
            return

        for acc_step in range(grad_acc_steps):
            batch = next(train_iter)
            input, target, loss_mask = prepare_batch(
                batch=batch, 
                device=device, 
                rearange_protocol=data_configs.rearange_protocol,
                polar_mask=ae.module.polar_mask
            )
                
            # Forward
            with torch.autocast(device_type="cuda", dtype=precision):
                if acc_step + 1 == grad_acc_steps:
                    # Only synchronize the last step
                    output = ae(input)
                else:
                    with ae.no_sync():
                        output = ae(input)
                
                loss_output = model_loss(
                    output.state, target, loss_mask,
                    ice_presence_logits=output.ice_presence_logits,
                )
                loss = loss_output.total
                latent_sparsity_loss = cfg.loss.l2_weight * (output.latent**2).mean()
                if cfg.loss.l2_weight > 0:
                    loss = loss + latent_sparsity_loss
            # if not torch.isfinite(loss.detach()).item():
            #     print(f"rank={rank} step={step} microbatch={acc_step} loss={loss.item()}", flush=True)
            # Backward
            if acc_step + 1 == grad_acc_steps:
                # Only synchronize the last step
                scaler.scale(loss / grad_acc_steps).backward()
                grad = safe_gd_step(optimizer, grad_clip=cfg.optim.grad_clip, scaler=scaler)
                # print(
                # f"[rank={rank} step={step}] after update attempt: grad_norm={grad.item()}",
                # flush=True)
                state.grads.append(grad)
            else:
                with ae.no_sync():
                    scaler.scale(loss / grad_acc_steps).backward()

            state.losses.append(torch.stack((
                loss.detach(),
                loss_output.ice_bce.detach(),
                loss_output.reconstruction.detach(),
                latent_sparsity_loss.detach(),
            )))

            del batch, input, target, loss_mask, output, loss_output, loss, latent_sparsity_loss

        # LR scheduler
        scheduler.step()

        state.count_log_train += cfg.train.batch_size_per_step
        state.count_log_val += cfg.train.batch_size_per_step
        count_log_save += cfg.train.batch_size_per_step

        if rank == 0:
            logs = {}
            logs["train/update_step_time"] = time.time() - start
            logs["train/samples_seen"] = cfg.train.batch_size_per_step * (step + 1)
            logs["train/update_steps_done"] = step + 1

        # Logging
        if cfg.train.log_interval <= state.count_log_train:
            losses = torch.stack(state.losses)
            grads = torch.stack(state.grads)

            if rank == 0:
                losses_list = [torch.empty_like(losses) for _ in range(world_size)]
                grads_list = [torch.empty_like(grads) for _ in range(world_size)]
            else:
                losses_list = None
                grads_list = None

            dist.gather(losses, losses_list, dst=0)
            dist.gather(grads, grads_list, dst=0)

            if rank == 0:
                losses, ice_bce, reconstruction_loss, latent_sparsity_loss = torch.cat(losses_list).cpu().unbind(dim=1)
                grads = torch.cat(grads_list).cpu()
                logs["train/losses/mean"] = losses.mean().item()
                logs["train/losses/std"] = losses.std(unbiased=False).item()
                logs["train/reconstruction_loss/mean"] = reconstruction_loss.mean().item()
                logs["train/reconstruction_loss/std"] = reconstruction_loss.std(unbiased=False).item()
                logs["train/latent_sparsity_loss/mean"] = latent_sparsity_loss.mean().item()
                logs["train/latent_sparsity_loss/std"] = latent_sparsity_loss.std(unbiased=False).item()
                del reconstruction_loss, latent_sparsity_loss
                if predict_ice_presence:
                    logs["train/ice_bce/mean"] = ice_bce.mean().item()
                    logs["train/ice_bce/std"] = ice_bce.std(unbiased=False).item()
                logs["train/grad_norm/mean"] = grads.mean().item()
                logs["train/grad_norm/std"] = grads.std(unbiased=False).item()
                logs["train/lr"] = optimizer.param_groups[0]["lr"]

        # Validation
        log_validation = cfg.valid.log_interval <= state.count_log_val
        if log_validation:
            with torch.no_grad():
                ae.eval()

                # Set all model's gradients to None
                optimizer.zero_grad(set_to_none=True)

                # Quantitative validation
                valid_losses = []
                surf_errors = []
                depth_errors = []
                for batch in valid_quant_loader:
                    input, target, loss_mask = prepare_batch(
                        batch=batch, 
                        device=device, 
                        rearange_protocol=data_configs.rearange_protocol,
                        polar_mask=ae.module.polar_mask
                    )

                    with torch.autocast(
                        device_type="cuda",
                        dtype=precision,
                    ):
                        output = ae(input)
                        x = output.state
                        loss_output = model_loss(
                            x, target, loss_mask, ice_presence_logits=output.ice_presence_logits,
                        )
                    mask = loss_mask & metric_support
                    error = torch.where(mask, x.float() - target.float(), 0.0)
                    rmse = (error.square().sum(dim=1) / mask.sum(dim=1)).sqrt()
                    valid_losses.append(torch.stack((loss_output.reconstruction, loss_output.ice_bce)))
                    surf_errors.append(rmse[:, :len(SURFACE_VARIABLES)])
                    depth_errors.append(rmse[:, len(SURFACE_VARIABLES):])

                    del batch, input, output, x, target, loss_mask, loss_output, mask, error, rmse

                valid_losses = torch.stack(valid_losses)
                surf_errors = torch.cat(surf_errors)
                depth_errors = torch.cat(depth_errors)

                # Qualitative validation
                snapshots = []
                dates = []
                for batch in valid_quali_loader:
                    batch_size, trajectory_size = batch[0].shape[:2]
                    longitude_size = batch[0].shape[-1]
                    input, target, loss_mask = prepare_batch(
                        batch=batch, 
                        device=device, 
                        rearange_protocol=data_configs.rearange_protocol,
                        polar_mask=ae.module.polar_mask
                    )

                    with torch.autocast(device_type="cuda", dtype=precision):
                        output = ae(input)
                    x = output.state
                    # Use the same valid cells for truth and reconstruction.
                    mask = loss_mask[..., snapshot_indices] & metric_support[:, snapshot_indices]
                    pair = torch.stack(
                        (target[..., snapshot_indices], x[..., snapshot_indices].float()), dim=-1
                    )
                    pair = pair.masked_fill(~mask[..., None], torch.nan)
                    if plot_ice_mask:
                        sic_index = ice_config.indices[0]
                        concentration = target[..., sic_index]
                        logits = output.ice_presence_logits
                        valid_ice = (
                            loss_mask[..., sic_index]
                            & metric_support[:, sic_index]
                            & torch.isfinite(concentration)
                            & torch.isfinite(logits)
                        )
                        ice_pair = torch.stack(
                            (concentration > ice_config.threshold, logits >= 0), dim=-1
                        ).to(pair.dtype)
                        ice_pair = ice_pair.masked_fill(~valid_ice[..., None], torch.nan)
                        pair = torch.cat((pair, ice_pair.unsqueeze(-2)), dim=-2)
                        del concentration, logits, valid_ice, ice_pair
                    pair = rearrange(
                        pair.flatten(-2),
                        data_configs.rearange_protocol_inverse,
                        Lon=longitude_size,
                        B=batch_size,
                    )
                    snapshots.append(pair[:, 0].unflatten(1, (len(channel_by_name), 2)).contiguous())
                    dates.append(input.time.reshape(batch_size, trajectory_size, -1)[:, 0])
                    del batch, input, target, loss_mask, output, x, mask, pair

                snapshots = torch.cat(snapshots)
                dates = torch.cat(dates)
                if rank == 0:
                    losses_list = [torch.empty_like(valid_losses) for _ in range(world_size)]
                    surface_rmse = [torch.empty_like(surf_errors) for _ in range(world_size)]
                    depth_rmse = [torch.empty_like(depth_errors) for _ in range(world_size)]
                    snapshots_list = [torch.empty_like(snapshots) for _ in range(world_size)]
                    dates_list = [torch.empty_like(dates) for _ in range(world_size)]
                else:
                    losses_list = None
                    surface_rmse = None
                    depth_rmse = None
                    snapshots_list = None
                    dates_list = None

                dist.gather(valid_losses, losses_list, dst=0)
                dist.gather(surf_errors, surface_rmse, dst=0)
                dist.gather(depth_errors, depth_rmse, dst=0)
                dist.gather(snapshots, snapshots_list, dst=0)
                dist.gather(dates, dates_list, dst=0)
                del snapshots, dates, valid_losses, surf_errors, depth_errors

                if rank == 0:
                    valid_losses, ice_bce = torch.cat(losses_list).cpu().unbind(dim=1)
                    logs["valid/losses/mean"] = valid_losses.mean().item()
                    logs["valid/losses/std"] = valid_losses.std(unbiased=False).item()
                    if predict_ice_presence:
                        logs["valid/ice_bce/mean"] = ice_bce.mean().item()
                        logs["valid/ice_bce/std"] = ice_bce.std(unbiased=False).item()

                    surf_error = torch.cat(surface_rmse, 0).cpu().nanmean(0)
                    depth_error = torch.cat(depth_rmse, 0).cpu().nanmean(0)
                    # Surface
                    for channel_id, var_surf in enumerate(SURFACE_VARIABLES):
                        logs[f"valid/surface_rmse/{var_surf}"] = surf_error[channel_id].item()
                    # Depth
                    for channel_id, var_depth in enumerate(OCEAN_VARIABLES):
                        for level_id, level in enumerate(data_configs.depth_levels):
                            idx = channel_id * len(data_configs.depth_levels) + level_id
                            logs[f"valid/depth_rmse/{var_depth}_{level}m"] = depth_error[
                                idx
                            ].item()

                    # Remove dates repeated by DistributedSampler and restore chronological order.
                    snapshot_candidates = torch.cat(snapshots_list).cpu()
                    del snapshots_list
                    dates = torch.cat(dates_list).cpu()
                    del dates_list
                    dates = [d.tolist() for d in dates]
                    dates = [
                        f"{date[0]:04d}/{date[1]:02d}/{date[2]:02d} {date[3]:02d}h"
                        for date in dates
                    ]
                    first_by_date = {}
                    for index, date in enumerate(dates):
                        first_by_date.setdefault(date, index)
                    dates = sorted(first_by_date)
                    selected = [first_by_date[date] for date in dates]
                    snapshots = snapshot_candidates[selected]
                    del snapshot_candidates
                    origin = native_grid.plot_origin

                    log_snapshots_plots(
                        logs=logs,
                        snapshots=snapshots,
                        dates=dates,
                        snapshot_variables=snapshot_variables,
                        snapshot_grad_variables=snapshot_grad_variables,
                        channel_by_name=channel_by_name,
                        origin=origin,
                        gradient_calculator=snapshot_gradient_calculator,
                    )

                    if logs["valid/losses/mean"] < state.best_val_loss:
                        state.best_val_loss = logs["valid/losses/mean"]
                        atomic_save(
                            ae.module.state_dict(),
                            runpath / "model_best.pth",
                        )

                    del snapshots, valid_losses, ice_bce
                del losses_list, surface_rmse, depth_rmse
                gc.collect()

                # Reset to train after validation
                ae.train()

                state.count_log_val = 0

        if log_validation or cfg.train.log_interval <= state.count_log_train:
            if cfg.train.log_interval <= state.count_log_train:
                state.count_log_train = 0
                state.losses.clear()
                state.grads.clear()
                if rank == 0:
                    update_steps.set_postfix(loss=logs["train/losses/mean"])
            if rank == 0:
                run.log(logs, step=step)

        if count_log_save >= cfg.train.save_interval or step + 1 == cfg.train.update_steps:
            save_checkpoint(
                runpath, state=state, step=step, runid=runid, lap=lap, **checkpoint_args
            )
            count_log_save = 0

    if rank == 0:
        run.finish()

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*", type=str, help="Hydra overrides.")
    parser.add_argument("--cpus-per-gpu", type=int, default=8, help="Number of CPU cores per GPU.")
    parser.add_argument("--gpus", type=int, default=4, help="Total number of GPUs.")
    parser.add_argument(
        "--nodes",
        type=int,
        default=None,
        help="Enforces a number of nodes. Useful to avoid needing full nodes.",
    )
    parser.add_argument("--ram", type=str, default="120GB", help="Amount of RAM per GPU.")
    parser.add_argument("--time", type=str, default="12:00:00", help="Time limit.")
    parser.add_argument(
        "--partition",
        type=str,
        default="parry",
        help="Slurm partition.",
    )
    parser.add_argument("--lap-start", type=int, default=0, help="Lap number to start from.")
    parser.add_argument("--laps", type=int, default=1, help="Maximum number of laps to perform.")
    parser.add_argument(
        "--fork", type=str, default=None, help="Restart the a given runid/lap with a new id."
    )
    parser.add_argument(
        "--continue",
        dest="continue_",
        type=str,
        default=None,
        help="Restart the a given runid/lap with the same id.",
    )

    args = parser.parse_args()

    lap_start = args.lap_start
    laps = args.laps

    assert not (args.continue_ and args.fork), "Cannot continue and fork at the same time."

    if args.continue_ or args.fork:
        source_lap = PATH_AE / (args.continue_ or args.fork)
        if not can_resume(source_lap, require_config=True):
            parser.error(f"Missing config or complete checkpoint in {source_lap}")

    if args.continue_:
        runid, lap_start = args.continue_.split("/")
        lap_start = int(lap_start) + 1
        config_path = PATH_AE / args.continue_ / "config.yaml"
    elif args.fork:
        lap_start = int(args.fork.split("/")[1]) + 1
        config_path = PATH_AE / args.fork / "config.yaml"

        runid = wandb.util.generate_id()
        forked_lap_path = PATH_AE / args.fork
        new_lap_path = PATH_AE / runid / f"{lap_start - 1}"

        # Create symlink to the run we fork from
        os.makedirs(PATH_AE / runid, exist_ok=True)
        new_lap_path.symlink_to(forked_lap_path)

        args.overrides = [f"++forked_from={args.fork}"] + args.overrides
    else:
        # config_path = "/home/users/e45119/GenDA/HPE_ocean_ice_genDA/experiments/autoencoder/configs/train.yaml"
        config_path = Path(__file__).with_name("configs") / "train.yaml"
        runid = wandb.util.generate_id()

    cfg = compose(
        config_file=config_path,
        overrides=args.overrides,
    )

    default_num_gpus_per_node = 4
    if args.nodes is not None:
        assert args.gpus % args.nodes == 0, "Number of GPUs must be divisible by number of nodes."

        num_nodes = args.nodes
        num_gpus = args.gpus // num_nodes

        if num_gpus > default_num_gpus_per_node:
            raise ValueError(
                f"Number of GPUs per node ({num_gpus}) exceeds available GPUs ({default_num_gpus_per_node})."
            )
    else:
        gpu_per_nodes = default_num_gpus_per_node  # gpu
        num_nodes = args.gpus // gpu_per_nodes if args.gpus >= gpu_per_nodes else 1
        num_gpus = min(args.gpus, gpu_per_nodes)  # Local number of GPUs.

    match = re.match(r"(\d+)([A-Za-z]+)", args.ram)
    ram_amount, unit = int(match.group(1)) * num_gpus, match.group(2)
    ram = f"{ram_amount}{unit}"

    if num_nodes > 1:
        interpreter = f"torchrun --nnodes {num_nodes} --nproc-per-node {num_gpus} --rdzv_backend=c10d --rdzv_endpoint=$SLURMD_NODENAME:12345 --rdzv_id=$SLURM_JOB_ID"
    else:
        interpreter = f"torchrun --nnodes 1 --nproc-per-node {num_gpus} --standalone"

    dawgz.schedule(
        dawgz.job(
            f=partial(train, runid, cfg, lap_start),
            name=f"appa2 ae {runid}",
            nodes=num_nodes,
            cpus=args.cpus_per_gpu * num_gpus,
            gpus=num_gpus,
            ram=ram,
            time=args.time,
            partition=args.partition,
            array=range(lap_start, lap_start + args.laps),
            array_throttle=1,
        ),
        name=f"appa2 ae {runid}",
        backend="slurm",
        interpreter=interpreter,
        env=[
            "export OMP_NUM_THREADS=" + f"{args.cpus_per_gpu}",
            "export WANDB_SILENT=true",
            "export XDG_CACHE_HOME=$HOME/.cache",
            "export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor",
        ],
    )
