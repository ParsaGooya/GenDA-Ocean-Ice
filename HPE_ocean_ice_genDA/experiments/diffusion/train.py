r"""Latent diffusion training script."""

import argparse
import cloudpickle
import os
import re
import wandb
import itertools
import os
import time
from math import ceil
from tqdm import trange
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import Tensor
from functools import partial
from pathlib import Path
import matplotlib.pyplot as plt
import appa2

from appa2.config import PATH_AE
from appa2.config.hydra import compose
from appa2.data.const import GLORYS_DATASET_DATES_TRAINING, GLORYS_DATASET_DATES_VALIDATION
from appa2.data.dataloaders import get_dataloader, prepare_blanket_batch
from appa2.data.datasets import LatentBlanketDataset
from appa2.diagnostics.plots import plot_spheres_grid
from appa2.diffusion import DenoiserLoss, create_denoiser, create_schedule
from appa2.grid import latlon_to_xyz
from appa2.optim import get_optimizer, safe_gd_step
from appa2.sampling import DDIMSampler
from appa2.save import load_auto_encoder, safe_load, safe_save

cloudpickle.register_pickle_by_value(appa2)


def load_latent_grid(archive: Path, num_nodes: int, device) -> Tensor:
    """Load the archived AE once and distribute its grid via NCCL."""
    import torch
    import torch.distributed as dist

    grid = torch.empty((num_nodes, 2), dtype=torch.float32, device=device)
    ready = torch.zeros(1, dtype=torch.int32, device=device)
    if dist.get_rank() == 0:
        try:
            ae = load_auto_encoder(archive, model_name="model", device="cpu", eval_mode=True)
            coordinates = ae.latent_grid
            del ae
            if coordinates.shape != grid.shape:
                raise ValueError(
                    f"AE grid shape {tuple(coordinates.shape)} does not match "
                    f"the training dump's expected shape {tuple(grid.shape)}."
                )
            grid.copy_(coordinates)
            del coordinates
            ready.fill_(1)
        except Exception:
            # Release waiting ranks if the archive is missing or incompatible.
            dist.broadcast(ready, src=0)
            raise

    dist.broadcast(ready, src=0)
    if not ready.item():
        raise RuntimeError(f"Rank 0 failed to load the latent grid from {archive}.")
    dist.broadcast(grid, src=0)
    # Graph edge construction uses a CPU KDTree.
    return grid.cpu()


def validation_indices(size: int, count: int, rank: int, world_size: int) -> list[int]:
    """Select evenly spaced blanket starts, then pad and split in gather order."""
    if size < 1 or count < 1:
        raise ValueError("Validation requires at least one available blanket and one sample.")
    # Integer spacing includes both endpoints for count > 1 and selects zero for count == 1.
    indices = [i * (size - 1) // max(count - 1, 1) for i in range(count)]
    indices.extend([indices[-1]] * (-count % world_size))
    per_rank = len(indices) // world_size
    return indices[rank * per_rank : (rank + 1) * per_rank]


def log_snapshots_plots(
    logs: dict,
    snapshots: Tensor,
    dates: Tensor,
    channels: list[int],
    coordinates: tuple[Tensor, Tensor, Tensor],
    plot_error: bool = True,
) -> None:
    """Log (dates, GT + samples, time, nodes, selected channels) by original channel ID."""
    for i, (blankets, date) in enumerate(zip(snapshots, dates)):
        for position, channel_id in enumerate(channels):
            panels = blankets[..., position]
            fig = plot_spheres_grid(
                blankets=panels,
                date=date,
                coordinates=coordinates,
                vmin=panels[0].min().item(),
                vmax=panels[0].max().item(),
                plot_error=plot_error,
            )
            try:
                logs[f"valid/snapshot_{i}/channel_{channel_id}"] = wandb.Image(fig)
            finally:
                plt.close(fig)


def train(
    runid: str,
    cfg: DictConfig,
    fork_lap: int = 0,
    lap: int = 0,
):
    r"""Train for one lap a latent diffusion model.

    Args:
        runid: The run id.
        cfg: The training configuration as a DictConfig.
        fork_lap: If starting from a checkpoint, the lap to fork from.
        lap: The current lap number.
    """

    import torch
    import torch.distributed as dist
    from torch.amp.grad_scaler import GradScaler
    # Parallelism
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_nodes = ceil(world_size / torch.cuda.device_count())
    num_cpu = len(os.sched_getaffinity(0)) * num_nodes
    device_id = os.environ.get("LOCAL_RANK", rank)
    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)

    torch.set_float32_matmul_precision("high")

    assert (
        cfg.train.batch_size_per_step % (cfg.train.batch_element_per_gpu * world_size) == 0
    ), "Batch size must be divisible by number of GPU * samples per GPU"

    assert cfg.ae_run is not None, "Autoencoder run id and lap must be specified."
    assert cfg.latent_dump is not None, "Latent dump id must be specified."

    # Use the configuration archived with the exact checkpoint that produced the dump.
    dump_root = PATH_AE / cfg.ae_run / "latents"
    latent_folder = dump_root / cfg.latent_dump
    archive = latent_folder / "ae"
    ae_cfg = compose(config_file=archive / "config.yaml")
    has_forcing = ae_cfg.grids.get("forcing", None) is not None
    valid_folder = dump_root / (cfg.get("valid_latent_dump") or cfg.latent_dump)
    if has_forcing and not cfg.get("forcing_data"):
        raise ValueError("Specify forcing_data for the configured AE.")

    def make_dataset(split, folder, latent_name, forcing_name, dates):
        latent_path = folder / latent_name
        forcing_path = folder / forcing_name if has_forcing else None
        for path in (latent_path, forcing_path):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Missing {split} dump file: {path}")

        return LatentBlanketDataset(
            latent_path,
            *dates,
            blanket_size=cfg.train.blanket_size,
            standardize=cfg.train.standardize,
            stride=cfg.train.blanket_dt,
            noise_level=ae_cfg.ae.noise_level if cfg.train.get("inject_ae_noise") else 0.0,
            forcing_path=forcing_path,
            stats_path=latent_folder / "stats.pth",
        )

    train_dataset = make_dataset(
        "training", latent_folder, cfg.latent_data, cfg.get("forcing_data"),
        GLORYS_DATASET_DATES_TRAINING,
    )
    valid_dataset = make_dataset(
        "validation",
        valid_folder,
        cfg.get("valid_latent_data") or cfg.latent_data,
        cfg.get("valid_forcing_data") or cfg.get("forcing_data"),
        GLORYS_DATASET_DATES_VALIDATION,
    )

    dataloader_params = dict(
        batch_size=cfg.train.batch_element_per_gpu,
        num_workers=cfg.train.num_workers,
        prefetch_factor=cfg.train.get("prefetch_factor"),
        rank=rank,
        world_size=world_size,
    )

    train_loader = get_dataloader(
        dataset=train_dataset,
        shuffle=cfg.train.shuffle_training,
        **dataloader_params,
    )

    n_valid_dates = cfg.valid.n_valid_dates
    n_quant_valid_samples = cfg.valid.n_valid_samples
    valid_dates_indices = validation_indices(len(valid_dataset), n_valid_dates, rank, world_size)
    valid_quant_indices = validation_indices(
        len(valid_dataset), n_quant_valid_samples, rank, world_size
    )

    if valid_dataset.num_nodes != train_dataset.num_nodes:
        raise ValueError("Training and validation dumps must have the same node count.")
    grid = load_latent_grid(archive, train_dataset.num_nodes, device)
    if rank == 0:
        x, y, z = latlon_to_xyz(grid).unbind(-1)

    schedule = create_schedule(cfg.train, device=device)

    with open_dict(cfg):
        cfg.backbone["blanket_size"] = cfg.train.blanket_size

    denoise = create_denoiser(
        diffusion_cfg=cfg,
        ae_cfg=ae_cfg,
        grid=grid,
        distributed=True,
        device=device,
    )

    del grid, ae_cfg
    model = denoise.backbone
    model_loss = DenoiserLoss(denoise, std_min_penalty=cfg.loss.sigma_min_penalty).to(device)

    optimizer, scheduler = get_optimizer(
        params=model.parameters(),
        update_steps=cfg.train.update_steps,
        **cfg.optim,
    )

    run_path = latent_folder / "denoisers" / f"{runid}"
    lap_path = run_path / f"{lap}"
    lap_path.mkdir(parents=True, exist_ok=True)

    if lap > 0:
        prev_run_path = run_path / f"{lap - 1}"

        if not prev_run_path.exists() or not (prev_run_path / "metadata.yaml").exists():
            raise FileExistsError("Previous lap does not exist or ran for too short. Exiting.")

        for obj, name in zip(
            (model.module, optimizer, scheduler),
            ("model", "optimizer", "scheduler"),
        ):
            ckpt_path = prev_run_path / f"{name}_last.pth"
            ckpt = safe_load(ckpt_path, map_location=device)
            obj.load_state_dict(ckpt)

        with open(prev_run_path / "metadata.yaml", "r") as f:
            metadata = OmegaConf.load(f)
            start_step = metadata["last_step_done"] + 1
            best_val_loss = float(metadata["best_val_loss"])
    else:
        start_step = 0
        best_val_loss = float("inf")

    if start_step >= cfg.train.update_steps:
        dist.destroy_process_group()
        return

    # Logging
    if rank == 0:
        wandb_config = OmegaConf.to_container(cfg).copy()

        # Additional config fields
        wandb_config["num_model_params"] = sum(p.numel() for p in model.parameters())
        wandb_config["path"] = run_path
        wandb_config["ae_path"] = PATH_AE / cfg.ae_run
        wandb_config["latent_dump_path"] = latent_folder
        wandb_config["hardware"] = {
            "num_nodes": num_nodes,
            "num_gpus": world_size,
            "num_cpus": num_cpu,
        }

        ae_id = cfg.ae_run.split("/")[-2]
        run_name = f"{ae_id} K{cfg.train.blanket_size} {cfg.backbone.name}"

        description = f"Denoiser {cfg.backbone.name} " + model.module.description()

        if "forked_from" in cfg:
            description = f"Forked from {cfg.forked_from}.\n" + description

        wandb_args = dict(
            project="appa_denoiser",
            name=run_name,
            entity=cfg.wandb_entity,
            config=wandb_config,
            group=f"train_{runid}",
            resume="allow",
            notes=description,
        )

        run = wandb.init(id=runid, **wandb_args)

        OmegaConf.save(cfg, lap_path / "config.yaml")

        # Kill switch
        open(lap_path / ".running", "a").close()

    scaler = GradScaler("cuda")
    precision = getattr(torch, cfg.train.precision)

    if rank == 0:
        update_steps = trange(start_step, cfg.train.update_steps, ncols=88, ascii=True)
    else:
        update_steps = range(start_step, cfg.train.update_steps)

    grad_acc_steps = cfg.train.batch_size_per_step // (
        cfg.train.batch_element_per_gpu * world_size
    )

    count_log_train = 0
    count_log_val = 0
    count_log_save = 0
    losses = []
    grads = []

    # Train
    model.train()

    def cycle(loader):
        for epoch in itertools.count():
            if loader.sampler is not None:
                loader.sampler.set_epoch(epoch)
            for batch in loader:
                yield batch

    train_iter = cycle(train_loader)

    dist.barrier()

    for step in update_steps:
        start = time.time()

        if rank == 0 and not os.path.isfile(lap_path / ".running"):
            print("Run aborted by removing the .running file. Stopping...")
            wandb.finish()
            job_id = os.environ["SLURM_ARRAY_JOB_ID"]
            os.system(f"scancel {job_id}")
            dist.destroy_process_group()
            return

        for acc_step in range(grad_acc_steps):
            batch = next(train_iter)
            request = prepare_blanket_batch(batch, schedule, device)

            # Forward
            with torch.autocast(device_type="cuda", dtype=precision):
                if acc_step + 1 == grad_acc_steps:
                    # Only synchronize the last step
                    loss = model_loss(request)
                else:
                    with model.no_sync():
                        loss = model_loss(request)

            # Backward
            if acc_step + 1 == grad_acc_steps:
                # Only synchronize the last step
                scaler.scale(loss / grad_acc_steps).backward()
                grad = safe_gd_step(optimizer, grad_clip=cfg.optim.grad_clip, scaler=scaler)
                grads.append(grad)
            else:
                with model.no_sync():
                    scaler.scale(loss / grad_acc_steps).backward()

            losses.append(loss.detach())

            del request, batch, loss

        scheduler.step()

        count_log_train += cfg.train.batch_size_per_step
        count_log_val += cfg.train.batch_size_per_step
        count_log_save += cfg.train.batch_size_per_step

        if rank == 0:
            logs = {}
            logs["train/update_step_time"] = time.time() - start
            logs["train/samples_seen"] = cfg.train.batch_size_per_step * (step + 1)
            logs["train/update_steps_done"] = step + 1

        # Decide before either counter is reset.
        log_train = count_log_train >= cfg.train.log_interval
        log_valid = count_log_val >= cfg.valid.log_interval
        if log_train:
            losses = torch.stack(losses)
            grads = torch.stack(grads)

            if rank == 0:
                losses_list = [torch.empty_like(losses) for _ in range(world_size)]
                grads_list = [torch.empty_like(grads) for _ in range(world_size)]
            else:
                losses_list = None
                grads_list = None

            dist.gather(losses, losses_list, dst=0)
            dist.gather(grads, grads_list, dst=0)

            if rank == 0:
                losses = torch.cat(losses_list).cpu()
                grads = torch.cat(grads_list).cpu()
                logs["train/losses/mean"] = losses.mean().item()
                logs["train/losses/std"] = losses.std(unbiased=False).item()
                logs["train/grad_norm/mean"] = grads.mean().item()
                logs["train/grad_norm/std"] = grads.std(unbiased=False).item()
                logs["train/lr"] = optimizer.param_groups[0]["lr"]

        # Validation
        if log_valid:
            with torch.no_grad():
                model.eval()

                # Set all model's gradients to None
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

                # Qualitative validation
                #   For each date, generate n_valid_samples_per_date samples
                #   conditioned on that time of the year and plot them
                #   alongside ground truth at the same date.
                # Keep only plotted channels between samples and across ranks.
                channels = torch.linspace(
                    0, train_dataset.get_dim() - 1, cfg.valid.n_valid_channels
                ).long()
                channel_indices = channels.to(device)
                snapshots = []
                dates = []
                for idx in valid_dates_indices:
                    gt, date, *extra = valid_dataset[idx]
                    gt = gt[None].to(device)
                    date = date[None].to(device)
                    forcing = extra[0].reshape(1, -1).to(device) if extra else None
                    sampler = DDIMSampler(
                        denoiser=denoise,
                        steps=cfg.valid.denoising_steps,
                        schedule=schedule,
                    )
                    sigma_max = schedule.sigma_tmax().to(device)
                    generated_samples = [gt.index_select(-1, channel_indices)]

                    for _ in range(cfg.valid.n_valid_samples_per_date):
                        x1 = sigma_max * torch.randn_like(gt.flatten(1))
                        sampled_state = sampler(x1, date=date, forcing=forcing).reshape_as(gt)
                        generated_samples.append(sampled_state.index_select(-1, channel_indices))
                        del sampled_state, x1

                    snapshots.append(torch.cat(generated_samples))
                    dates.append(date)

                    del gt, forcing, extra, date, generated_samples

                snapshots = torch.stack(snapshots)
                dates = torch.cat(dates)
                if rank == 0:
                    snapshots_list = [torch.empty_like(snapshots) for _ in range(world_size)]
                    dates_list = [torch.empty_like(dates) for _ in range(world_size)]
                else:
                    snapshots_list = None
                    dates_list = None
                dist.gather(snapshots, snapshots_list, dst=0)
                dist.gather(dates, dates_list, dst=0)

                if rank == 0:
                    # Move to CPU
                    snapshots_list = [snapshots.cpu() for snapshots in snapshots_list]
                    dates_list = [dates.cpu() for dates in dates_list]

                    snapshots_list = torch.cat(snapshots_list)[:n_valid_dates]
                    dates_list = torch.cat(dates_list)[:n_valid_dates]
                    log_snapshots_plots(
                        logs=logs,
                        snapshots=snapshots_list,
                        dates=dates_list,
                        channels=channels.tolist(),
                        coordinates=(x, y, z),
                    )

                del snapshots, dates, snapshots_list, dates_list, channel_indices
                torch.cuda.empty_cache()

                # Quantitative validation
                valid_losses = []
                for idx in valid_quant_indices:
                    batch = tuple(t[None] for t in valid_dataset[idx])
                    request = prepare_blanket_batch(batch, schedule, device)
                    with torch.autocast(device_type="cuda", dtype=precision):
                        loss = model_loss(request)
                    valid_losses.append(loss)
                    del request, batch, loss

                valid_losses = torch.stack(valid_losses)
                if rank == 0:
                    losses_list = [torch.empty_like(valid_losses) for _ in range(world_size)]
                else:
                    losses_list = None
                dist.gather(valid_losses, losses_list, dst=0)

                if rank == 0:
                    valid_losses = torch.cat(losses_list)[:n_quant_valid_samples].cpu()
                    logs["valid/losses/mean"] = valid_losses.mean().item()
                    logs["valid/losses/std"] = valid_losses.std(unbiased=False).item()

                    if logs["valid/losses/mean"] < best_val_loss:
                        best_val_loss = logs["valid/losses/mean"]
                        safe_save(
                            model.module.state_dict(),
                            lap_path / "model_best.pth",
                        )

                del valid_losses, losses_list
                torch.cuda.empty_cache()

            # Reset to train after validation
            model.train()

            count_log_val = 0

        if rank == 0 and count_log_save >= cfg.train.save_interval:
            for obj, name in zip(
                (model.module, optimizer, scheduler), ("model", "optimizer", "scheduler")
            ):
                safe_save(
                    obj.state_dict(),
                    lap_path / f"{name}_last.pth",
                )

            with open(lap_path / "metadata.yaml", "w") as f:
                OmegaConf.save(
                    {
                        "last_step_done": step,
                        "best_val_loss": best_val_loss,
                        "lap": lap,
                        "runid": runid,
                    },
                    f,
                )

            count_log_save = 0

        if log_train:
            count_log_train = 0
            losses = []
            grads = []
            if rank == 0:
                update_steps.set_postfix(loss=logs["train/losses/mean"])
        if rank == 0 and (log_train or log_valid):
            run.log(logs, step=step)

    if rank == 0:
        run.finish()

    # DDP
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

    if args.continue_:
        runid, lap_start = args.continue_.split("/")[-2:]
        lap_start = int(lap_start) + 1
        config_path = f"{args.continue_}/config.yaml"
    elif args.fork:
        lap_start = int(args.fork.split("/")[-1]) + 1
        config_path = f"{args.fork}/config.yaml"

        runid = wandb.util.generate_id()
        forked_lap_path = Path(args.fork)
        new_lap_path = forked_lap_path.parent.parent / runid / f"{lap_start - 1}"

        # Create symlink to the run we fork from
        os.makedirs(new_lap_path.parent, exist_ok=True)
        new_lap_path.symlink_to(forked_lap_path)

        args.overrides = [f"++forked_from={args.fork}"] + args.overrides
    else:
        config_path = Path(__file__).resolve().parent / "configs" / "train.yaml"
        runid = wandb.util.generate_id()

    cfg = compose(
        config_file=config_path,
        overrides=args.overrides,
    )

    gpus_per_node = 8 if args.partition == "ia" else 4
    if args.gpus < 1 or (args.nodes is not None and args.nodes < 1):
        parser.error("--gpus and --nodes must be positive.")
    num_nodes = args.nodes or ceil(args.gpus / gpus_per_node)
    if args.gpus % num_nodes:
        parser.error("GPUs must divide evenly across nodes. Specify a compatible --nodes value.")
    num_gpus = args.gpus // num_nodes
    if num_gpus > gpus_per_node:
        parser.error(f"At most {gpus_per_node} GPUs per node are supported on {args.partition}.")

    match = re.match(r"(\d+)([A-Za-z]+)", args.ram)
    ram_amount, unit = int(match.group(1)) * num_gpus, match.group(2)
    ram = f"{ram_amount}{unit}"

    if num_nodes > 1:
        interpreter = f"torchrun --nnodes {num_nodes} --nproc-per-node {num_gpus} --rdzv_backend=c10d --rdzv_endpoint=$SLURMD_NODENAME:12345 --rdzv_id=$SLURM_JOB_ID"
    else:
        interpreter = f"torchrun --nnodes 1 --nproc-per-node {num_gpus} --standalone"

    import dawgz

    dawgz.schedule(
        dawgz.job(
            f=partial(train, runid, cfg, lap_start),
            name=f"appa dit {runid}",
            nodes=num_nodes,
            cpus=args.cpus_per_gpu * num_gpus,
            gpus=num_gpus,
            ram=ram,
            time=args.time,
            partition=args.partition,
            **({"account": cfg.slurm_account} if cfg.slurm_account else {}),
            array=range(lap_start, lap_start + args.laps),
            array_throttle=1,
        ),
        name=f"appa dit {runid}",
        backend="slurm",
        interpreter=interpreter,
        env=[
            "export OMP_NUM_THREADS=" + f"{args.cpus_per_gpu}",
            "export WANDB_SILENT=true",
            "export XDG_CACHE_HOME=$HOME/.cache",
            "export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor",
        ],
    )
