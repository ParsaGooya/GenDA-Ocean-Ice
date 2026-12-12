"""Compute per-channel statistics for latent and optional forcing dumps."""

import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

import h5py
import torch
from dawgz import after, job, schedule
from omegaconf import DictConfig

from appa2.config.hydra import compose
from appa2.data.datasets import LatentBlanketDataset
from appa2.date import assert_date_format
from appa2.save import safe_load, safe_save


def compute_latent_statistics(
    latent_path: str,
    start_date: str,
    end_date: str,
    chunk_size: int,
    subchunk_size: int,
    hardware: DictConfig,
    forcing_path: str | None = None,
):
    if chunk_size <= 0 or subchunk_size <= 0:
        raise ValueError("Chunk sizes must be positive.")

    dataset = LatentBlanketDataset(
        latent_path, start_date, end_date, 1,
        standardize=False, forcing_path=forcing_path,
    )
    start_idx, end_idx = dataset.start_idx, dataset.end_idx
    latent_dir = dataset.latents_folder
    fields = {"latent": (dataset.latent_path, "latents")}
    if dataset.forcing_path is not None:
        fields["forcing"] = (dataset.forcing_path, "forcings")

    stats_path = latent_dir / "stats.pth"
    tmp_stats_folder = Path(mkdtemp(prefix="tmp_stats_", dir=latent_dir))
    chunk_starts = range(start_idx, end_idx, chunk_size)

    @job(name="appa2 latent stats (chunk)", array=len(chunk_starts), **hardware.chunk_stats)
    def chunk_stats(chunk_id: int):
        chunk_start = chunk_starts[chunk_id]
        chunk_end = min(chunk_start + chunk_size, end_idx)
        stats = {}

        for name, (path, key) in fields.items():
            with h5py.File(path, "r") as file:
                values = file[key]
                sums = torch.zeros(values.shape[-1], dtype=torch.float64)
                sum_squares = torch.zeros_like(sums)
                count = 0
                for start in range(chunk_start, chunk_end, subchunk_size):
                    stop = min(start + subchunk_size, chunk_end)
                    batch = torch.from_numpy(values[start:stop]).flatten(0, -2).double()
                    if not torch.isfinite(batch).all():
                        raise ValueError(f"Non-finite {key} in {path}, rows {start} through {stop - 1}.")
                    sums += batch.sum(dim=0)
                    sum_squares += batch.square().sum(dim=0)
                    count += batch.shape[0]
                stats[name] = (sums, sum_squares, count)

        safe_save(stats, tmp_stats_folder / f"stats_{chunk_id}.pth")

    @after(chunk_stats)
    @job(name="appa2 latent stats (aggregate)", **hardware.aggregate)
    def aggregate():
        totals = {}
        for chunk_id in range(len(chunk_starts)):
            chunk = safe_load(tmp_stats_folder / f"stats_{chunk_id}.pth")
            for name, (sums, sum_squares, count) in chunk.items():
                if name not in totals:
                    totals[name] = (sums, sum_squares, count)
                else:
                    total_sum, total_squares, total_count = totals[name]
                    totals[name] = (total_sum + sums, total_squares + sum_squares, total_count + count)

        stats = {}
        for name, (sums, sum_squares, count) in totals.items():
            mean = sums / count
            std = (sum_squares / count - mean.square()).clamp_min(0).sqrt()
            stats[f"{name}_mean"] = mean.float()
            stats[f"{name}_std"] = torch.where(std > 0, std, 1.0).float()

        safe_save(stats, stats_path)
        shutil.rmtree(tmp_stats_folder)
        print(f"Saved statistics to {stats_path}.")

    options = {"export": "ALL"}
    if hardware.get("account") is not None:
        options["account"] = hardware.account
    schedule(aggregate, name="appa2 latent stats", backend=hardware.backend, **options)


if __name__ == "__main__":
    config_path = Path(__file__).with_name("configs") / "latent_stats.yaml"
    config = compose(config_path, overrides=sys.argv[1:])
    assert_date_format(config.start_date)
    assert_date_format(config.end_date)
    compute_latent_statistics(**config)
