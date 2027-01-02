"""Freeze a fitting-only lookup table in the exact order of an embedding cache."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from ml.data.download import DATA
from ml.data.sampling import _sha256


def gallery_table(
    source: pl.DataFrame, mapping: pl.DataFrame, assignments: pl.DataFrame
) -> pl.DataFrame:
    """Require a contiguous FAISS row map and independently verified fitting membership."""
    keys = ["id", "spatial_block_id", "internal_split"]
    required = [
        *keys,
        "country",
        "sequence",
        "latitude",
        "longitude",
        "sampling_rank",
        "source_split",
        "is_image_valid",
    ]
    if set(required) - set(source.columns) or not source.height:
        raise ValueError("Expected a nonempty validated image manifest")
    if (
        any(source.select(required).null_count().row(0))
        or not source["is_image_valid"].all()
        or (
            "is_valid" in source.columns
            and not source["is_valid"].fill_null(False).all()
        )
        or source["id"].n_unique() != source.height
        or source["sampling_rank"].n_unique() != source.height
        or set(source["source_split"].unique()) != {"train"}
        or set(source["internal_split"].unique()) != {"fitting"}
        or not source["latitude"].is_between(-90, 90).all()
        or not source["longitude"].is_between(-180, 180).all()
    ):
        raise ValueError("Expected unique, valid official train fitting rows")
    if (
        mapping.schema.get("vector_id") != pl.Int64
        or not mapping["vector_id"].equals(pl.arange(0, source.height, eager=True))
        or not mapping["id"].equals(source["id"])
    ):
        raise ValueError("Vector mapping is incomplete or out of order")
    if (
        assignments["id"].n_unique() != assignments.height
        or source.select(keys)
        .join(assignments.select(keys), on=keys, how="anti")
        .height
    ):
        raise ValueError("Gallery does not match split assignments")
    fields = [
        "latitude",
        "longitude",
        "country",
        "sequence",
        "spatial_block_id",
        "sampling_rank",
    ]
    if "creator_id" in source.columns:
        fields.append("creator_id")
    return mapping.select("vector_id", "id").hstack(source.select(fields))


def publish_gallery(
    manifest: Path, cache_folder: Path, assignments: Path, output: Path
) -> None:
    """Bind an immutable gallery version to its source, split, and embedding prefix."""
    from .cache import EmbeddingCache

    if output.exists():
        raise FileExistsError(output)
    digest = _sha256(assignments)
    checks = assignments.parent / "checksums.json"
    if checks.exists() and json.loads(checks.read_text())[assignments.name] != digest:
        raise ValueError("Split checksum mismatch")
    source = pl.read_parquet(manifest)
    cache = EmbeddingCache.open(cache_folder, source)
    table = gallery_table(
        source,
        cache.id_map(),
        pl.read_parquet(
            assignments, columns=["id", "spatial_block_id", "internal_split"]
        ),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        path = stage / "gallery.parquet"
        table.write_parquet(path)
        metadata = {
            "version": output.name,
            "rows": table.height,
            "cache_digest": cache.digest,
            "encoder_config": cache.config,
            "source_sha256": _sha256(manifest),
            "assignments_sha256": digest,
            "gallery_sha256": _sha256(path),
        }
        (stage / "config.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False)
        )
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--assignments", type=Path, default=DATA / "splits/v1_h3_6/assignments.parquet"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish_gallery(args.manifest, args.cache, args.assignments, args.output)
    print(args.output / "gallery.parquet")


if __name__ == "__main__":
    main()
