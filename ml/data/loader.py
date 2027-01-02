import random
import numpy as np
import torch
from torch.utils.data import DataLoader


def _seed(worker: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def create_dataloader(
    dataset,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = False,
    seed: int = 42,
    pin_memory=None,
    persistent_workers: bool = False,
    prefetch_factor: int = 2,
    drop_last: bool = False,
) -> DataLoader:
    """Use separate seeded generators for independent passes."""
    options = (
        dict(prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
        if num_workers
        else {}
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=_seed,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        **options,
    )
