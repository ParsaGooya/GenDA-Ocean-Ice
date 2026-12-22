"""Update-boundary checkpoints shared by the distributed trainers."""

import itertools
import os
import random
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DistributedSampler


class ResumableSampler(DistributedSampler):
    """Skip already consumed indices before the loader reads any samples."""

    start_index = 0

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.start_index, None)


def atomic_save(obj, path: Path):
    """Publish a complete file, keeping the previous inode until replacement."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            backup = Path(tmp) / "backup"
            os.link(path, backup)
            os.replace(backup, path.with_suffix(".prev.pth"))
        os.replace(staged, path)


def load_latest(path: Path):
    """Load a trusted checkpoint, falling back to the previous complete file."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        backup = path.with_suffix(".prev.pth")
        if not backup.exists():
            raise
        warnings.warn(f"Cannot read {path}: {exc}. Loading {backup}.")
        return torch.load(backup, map_location="cpu", weights_only=False)


def has_checkpoint(folder: Path) -> bool:
    """Check only the unified format, also used for AE weight extraction."""
    return any((folder / name).is_file() for name in (
        "checkpoint_last.pth", "checkpoint_last.prev.pth",
    ))


def can_resume(folder: Path, *, require_config: bool = False) -> bool:
    """Check for a unified checkpoint or all files needed by the legacy loader."""
    if require_config and not (folder / "config.yaml").is_file():
        return False
    if has_checkpoint(folder):
        return True
    ## Legacy checks
    return (folder / "metadata.yaml").is_file() and all(
        (folder / f"{name}_last.pth").is_file() or (folder / f"{name}_last.prev.pth").is_file()
        for name in ("model", "optimizer", "scheduler")
    )


def resume_ready(folder: Path, device: torch.device, *, require_config: bool = False) -> bool:
    """Make all ranks take the same branch before opening the previous lap."""
    ready = torch.zeros(1, dtype=torch.int32, device=device)
    if dist.get_rank() == 0:
        ready.fill_(can_resume(folder, require_config=require_config))
        if not ready.item():
            print(f"Missing required resume files in {folder}. Exiting.")
    dist.broadcast(ready, src=0)
    return bool(ready.item())


def _rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


@dataclass
class TrainingState:
    start_step: int = 0
    best_val_loss: float = float("inf")
    epoch: int = 0
    batch_in_epoch: int = 0
    count_log_train: int = 0
    count_log_val: int = 0
    losses: list = field(default_factory=list)
    grads: list = field(default_factory=list)
    rng: dict | None = None

    def batches(self, loader):
        """Count deliveries to the trainer, independent of worker prefetch."""
        if not len(loader):
            raise ValueError("Training loader has no batches.")
        if self.rng is not None:
            random.setstate(self.rng["python"])
            np.random.set_state(self.rng["numpy"])
            torch.set_rng_state(self.rng["torch"])
            if self.rng["cuda"] is not None:
                torch.cuda.set_rng_state(self.rng["cuda"])
            self.rng = None

        # Start fresh worker noise on resume without advancing the training RNG.
        loader.generator = torch.Generator()
        loader.generator.seed()
        while True:
            loader.sampler.set_epoch(self.epoch)
            loader.sampler.start_index = self.batch_in_epoch * loader.batch_size
            for batch in loader:
                self.batch_in_epoch += 1
                if self.batch_in_epoch == len(loader):
                    self.epoch += 1
                    self.batch_in_epoch = 0
                yield batch


def _layout(loader, batch_size_per_step):
    return {
        "world_size": dist.get_world_size(),
        "dataset_size": len(loader.dataset),
        "batch_size": loader.batch_size,
        "batch_size_per_step": batch_size_per_step,
        "shuffle": loader.sampler.shuffle,
        "seed": loader.sampler.seed,
        "drop_last": loader.drop_last,
    }


def save_checkpoint(folder, *, model, optimizer, scheduler, scaler, loader, device,
                    state, step, runid, lap, batch_size_per_step):
    """All ranks participate. Only rank zero writes the shared checkpoint."""
    rank = dist.get_rank()
    local = {
        "rng": _rng_state(device),
        "losses": torch.stack(state.losses).cpu() if state.losses else None,
        "grads": torch.stack(state.grads).cpu() if state.grads else None,
    }
    ranks = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(local, ranks, dst=0)
    if rank != 0:
        return

    metadata = {
        "last_step_done": step,
        "samples_seen": (step + 1) * batch_size_per_step,
        "best_val_loss": state.best_val_loss,
        "epoch": state.epoch,
        "batch_in_epoch": state.batch_in_epoch,
        "count_log_train": state.count_log_train,
        "count_log_val": state.count_log_val,
        "lap": lap,
        "runid": runid,
    }
    atomic_save({
        **metadata,
        "layout": _layout(loader, batch_size_per_step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "ranks": ranks,
    }, folder / "checkpoint_last.pth")
    # Informational only. Resume always reads metadata from the same binary.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / "metadata.yaml"
        staged.write_text(yaml.safe_dump(metadata))
        os.replace(staged, folder / "metadata.yaml")


def restore_checkpoint(folder, *, model, optimizer, scheduler, scaler, loader, device,
                       batch_size_per_step, legacy_strict=True):
    """Restore optimizer state now and defer RNG restoration until the first batch."""
    if not can_resume(folder):
        raise FileNotFoundError(f"No complete training checkpoint in {folder}")
    if not has_checkpoint(folder):
        # Older laps stored each component separately and did not track the cursor.
        metadata = yaml.safe_load((folder / "metadata.yaml").read_text())
        model.load_state_dict(load_latest(folder / "model_last.pth"), strict=legacy_strict)
        optimizer.load_state_dict(load_latest(folder / "optimizer_last.pth"))
        scheduler.load_state_dict(load_latest(folder / "scheduler_last.pth"))
        step = metadata["last_step_done"] + 1
        accumulation = batch_size_per_step // (dist.get_world_size() * loader.batch_size)
        epoch, offset = divmod(step * accumulation, len(loader))
        warnings.warn("Legacy checkpoint: inferring data position with current batch settings. "
                      "Scaler, logging counters and RNG start fresh.")
        return TrainingState(step, float(metadata["best_val_loss"]), epoch, offset)

    checkpoint = load_latest(folder / "checkpoint_last.pth")
    layout = _layout(loader, batch_size_per_step)
    if checkpoint["layout"] != layout:
        raise ValueError(f"Cannot resume with changed training layout: "
                         f"saved {checkpoint['layout']}, current {layout}")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    local = checkpoint["ranks"][dist.get_rank()]
    return TrainingState(
        start_step=checkpoint["last_step_done"] + 1,
        best_val_loss=checkpoint["best_val_loss"],
        epoch=checkpoint["epoch"],
        batch_in_epoch=checkpoint["batch_in_epoch"],
        count_log_train=checkpoint["count_log_train"],
        count_log_val=checkpoint["count_log_val"],
        losses=list(local["losses"].to(device).unbind()) if local["losses"] is not None else [],
        grads=list(local["grads"].to(device).unbind()) if local["grads"] is not None else [],
        rng=local["rng"],
    )
