r"""Data loaders."""

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from typing import Any, Optional
from einops import rearrange
from appa2.diffusion import Denoiserrequest, Schedule

def get_dataloader(
    dataset: Dataset,
    shuffle: bool = False,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    drop_last_ddp: bool = True,
    pin_memory: bool = True,
    prefetch_factor: Optional[int] = None,
    **kwargs: Any,
) -> DataLoader:
    r"""Returns a possibly-distributed data loader for a given dataset.

    The sampler is created only if the rank is provided, and can be
    accessed with `dataloader.sampler`.

    Arguments:
        dataset: A Torch dataset.
        shuffle: Whether to shuffle the dataset or not.
        rank: The rank of the current process for distributed training. Default to None,
        corresponding to non distributed loader without sampler.
        world_size: The total number of processes for distributed training.
        drop_last_ddp: If true, adds indices to make the dataset length divisible by world_size.
                       If false, will ignore the last elements so that the dataset length is divisible.
        pin_memory: Pin the memory for faster move to the GPU.
        prefetch_factor: Batches prefetched per worker. None uses the PyTorch
                         default. Ignored when num_workers is zero.
        kwargs: Additional arguments passed to the DataLoader.
    """

    if rank is None:
        sampler = None
    else:
        sampler = DistributedSampler(
            dataset=dataset,
            drop_last=drop_last_ddp,
            shuffle=shuffle,
            rank=rank,
            num_replicas=world_size,
        )

    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if kwargs.get("num_workers", 0) else None,
        **kwargs,
    )

    return dataloader



def prepare_batch(batch: tuple[torch.Tensor, ...], 
                  device: torch.device | str, 
                  rearange_protocol: str, 
                  polar_mask: torch.Tensor | None = None,
                  return_target: bool = True):
    from appa2.nn.gae import GAErequest
    
    if len(batch) == 3:
        state, context, timestamp = batch
        forcing = None
    elif len(batch) == 4:
        state, context, timestamp, forcing = batch
    else:
        raise ValueError(f"Expected 3 or 4 batch tensors, got {len(batch)}")

    target = rearrange(state.to(device, non_blocking=True), rearange_protocol)
    context = rearrange(context.to(device, non_blocking=True), rearange_protocol)
    timestamp = rearrange(
        timestamp.to(device, non_blocking=True), "B T D -> (B T) D"
    )

    valid = torch.isfinite(target)
    loss_mask = valid & polar_mask[None, :, None] if polar_mask is not None else valid
    state = torch.where(valid, target, 0.0)
    context = torch.where(torch.isfinite(context), context, 0.0)

    if forcing is not None:
        forcing = rearrange(forcing.to(device, non_blocking=True), rearange_protocol)
        forcing = torch.where(torch.isfinite(forcing), forcing, 0.0)

    input = GAErequest(state, timestamp, context, forcing)

    if return_target:
        return input, target, loss_mask
    return input



def prepare_blanket_batch(
    batch: tuple[torch.Tensor, ...],
    schedule: Schedule,
    device: torch.device | str,
) -> Denoiserrequest:
    """Prepare a clean training or validation blanket and sample its noise level."""
    if len(batch) == 2:
        latent, date = batch
        forcing = None
    elif len(batch) == 3:
        latent, date, forcing = batch
    else:
        raise ValueError(f"Expected 2 or 3 batch tensors, got {len(batch)}")

    latent = latent.flatten(1).to(device)
    date = date.to(device)
    if forcing is not None:
        forcing = forcing.flatten(1).to(device)

    sigma_t = schedule(torch.rand(latent.shape[0], device=device))
    return Denoiserrequest(latent, sigma_t, date, forcing)
