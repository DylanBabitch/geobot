"""Extract a fitting gallery or separate validation query features in sample order."""

import argparse
import time
from pathlib import Path

import polars as pl
import torch

from ml.data.dataset import OSV5MDataset
from ml.data.loader import create_dataloader
from ml.models.encoders import CHECKPOINTS, FrozenEncoder

from .cache import EmbeddingCache

DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE_COLUMNS = [
    "id",
    "image_path",
    "is_image_valid",
    "crc32",
    "file_size",
    "source_revision",
    "source_split",
    "internal_split",
]


def _validate(source: pl.DataFrame) -> None:
    if (
        not source.height
        or any(source.select(SOURCE_COLUMNS).null_count().row(0))
        or set(source["source_split"].unique()) != {"train"}
        or set(source["internal_split"].unique()) not in ({"fitting"}, {"validation"})
        or not source["is_image_valid"].all()
        or source["id"].n_unique() != source.height
    ):
        raise ValueError(
            "Require a single validated fitting or validation sample with unique IDs"
        )


def extract(
    source: pl.DataFrame,
    image_root: Path,
    encoder: FrozenEncoder,
    output: Path,
    *,
    batch_size: int = 8,
    workers: int = 0,
    shard_size: int = 8192,
    dtype: str = "float32",
) -> EmbeddingCache:
    """Compute only missing embeddings, independent of previous inference batch sizes."""
    _validate(source)
    cache = EmbeddingCache(output, source, encoder.cache_config(dtype), shard_size)
    initial = cache.completed
    print(f"{initial}/{source.height} embeddings already committed", flush=True)
    if initial == source.height:
        return cache
    dataset = OSV5MDataset(
        source.slice(initial),
        image_root,
        encoder.transform,
        include_labels=False,
        verify_crc=True,
    )
    loader = create_dataloader(
        dataset,
        batch_size,
        workers,
        shuffle=False,
        pin_memory=encoder.device.type == "cuda",
    )
    start = time.monotonic()
    count = 0
    for step, batch in enumerate(loader):
        vectors = encoder.encode(batch["image"]).cpu().numpy()
        cache.append(batch["image_id"], vectors)
        count += len(vectors)
        if step % 50 == 0:
            rate = count / (time.monotonic() - start)
            print(
                f"{initial + count}/{source.height} encoded ({rate:.2f} images/s), {cache.completed} committed",
                flush=True,
            )
    cache.finish()
    print(f"Committed {cache.completed} embeddings to {output}", flush=True)
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, choices=CHECKPOINTS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=DATA / "images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use locally cached checkpoints only"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=8192)
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Storage precision",
    )
    args = parser.parse_args()
    if min(args.batch_size, args.shard_size) < 1 or args.workers < 0:
        parser.error("Expected positive batch and shard sizes and nonnegative workers")
    source = pl.read_parquet(args.manifest, columns=SOURCE_COLUMNS)
    _validate(source)
    encoder = FrozenEncoder(args.encoder, args.device, offline=args.offline)
    extract(
        source,
        args.image_root,
        encoder,
        args.output,
        batch_size=args.batch_size,
        workers=args.workers,
        shard_size=args.shard_size,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
