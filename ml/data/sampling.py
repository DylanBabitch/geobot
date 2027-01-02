"""Build nested fitting manifests with python -m ml.data.sampling."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import polars as pl

BLOCK_ALPHA = 0.75
RANDOM_SEED = 42
SIZES = (500, 10_000, 100_000, 500_000)
BLOCK = "spatial_block_id"
SPLIT = "internal_split"


def create_nested_samples(
    df: pl.DataFrame,
    seed: int = RANDOM_SEED,
    sample_sizes=(500, 10_000, 100_000, 500_000),
) -> dict[int, pl.DataFrame]:
    ordered = generate_sampling_order(df, seed)

    if any(size <= 0 or size > ordered.height for size in sample_sizes):
        raise ValueError("Invalid sample size")

    return {size: ordered.head(size) for size in sorted(sample_sizes)}


def create_sample(
    df: pl.DataFrame, sample_size: int, seed: int = RANDOM_SEED
) -> pl.DataFrame:

    ordered = generate_sampling_order(df, seed)

    if not 0 < sample_size <= ordered.height:
        raise ValueError("Invalid sample size")

    return ordered.head(sample_size)


def generate_sampling_order(df: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Rank only eligible fitting rows."""
    return _order(df, seed, "fitting", BLOCK_ALPHA)


def validation_sample(
    df: pl.DataFrame, size: int = 2000, seed: int = 42
) -> pl.DataFrame:
    """Use linear block weights for validation."""
    ordered = _order(df, seed, "validation", 1.0)
    if not 0 < size <= ordered.height:
        raise ValueError("Invalid validation size")
    return ordered.head(size)


def _order(df: pl.DataFrame, seed: int, label: str, alpha: float) -> pl.DataFrame:
    if (
        "source_split" in df.columns
        and not (df["source_split"] == "train").fill_null(False).all()
    ):
        raise ValueError("Official train only")
    block = ["country", "spatial_block_id"]
    keys = ["id", *block, "sequence"]

    if df["id"].null_count() or df["id"].n_unique() != df.height:
        raise ValueError("Expected one non-null ID per row across all splits")

    # preserve original row indices
    rows = (
        df.select(*keys, "internal_split")
        .with_row_index("_row")
        .filter(pl.col(SPLIT) == label)
        .drop("internal_split")
    )

    if rows.is_empty():
        return df.head(0)

    if any(rows.select(keys).null_count().row(0)):
        raise ValueError("Missing country, spatial block or sequence in fitting data")

    # generate deterministic random offsets between 0 and 1
    def offset(key: pl.Expr) -> pl.Expr:
        return ((key.hash(seed=seed) % (2**32)).cast(pl.Float64) + 0.5) / (2**32)

    # calculate weighted sampling priority
    def position(groups: list[str], key: pl.Expr, alpha: float) -> pl.Expr:

        rank = pl.col("id").cum_count().over(groups).cast(pl.Float64)

        size = pl.len().over(groups).cast(pl.Float64)

        return (rank - 1 + offset(key)) / size.pow(alpha)

    order = (
        rows.with_columns(_random=pl.col("id").hash(seed=seed))
        .sort("_random", "id")
        .with_columns(_round=pl.col("id").cum_count().over(*block, "sequence"))
        .sort("_round", "_random", "id")
        # weighted geographic block ordering
        .with_columns(_local=position(block, pl.struct(block), alpha))
        .sort("country", "_local", "_random", "id")
        # proportional country ordering
        .with_columns(_global=position(["country"], pl.col("country"), 1.0))
        .sort("_global", "_random", "id")
        .get_column("_row")
    )

    return df[order, :]


def validate_sample_nesting(
    samples: dict[int, pl.DataFrame], fitting: pl.DataFrame
) -> dict:
    """audit ID membership independently of row order. Return counts for each size."""
    if not samples:
        raise ValueError("No samples supplied")
    eligible = fitting.filter(pl.col(SPLIT) == "fitting").select("id")
    if eligible["id"].null_count() or eligible["id"].n_unique() != eligible.height:
        raise ValueError("Fitting reference must have unique non-null IDs")

    previous = None
    details = {}
    for size, sample in sorted(samples.items()):
        ids = sample.select("id")
        missing = (
            0 if previous is None else previous.join(ids, on="id", how="anti").height
        )
        details[size] = {
            "rows": sample.height,
            "duplicate_ids": sample.height - ids["id"].n_unique(),
            "null_ids": ids["id"].null_count(),
            "ineligible_ids": ids.join(eligible, on="id", how="anti").height,
            "wrong_split_rows": (sample[SPLIT] != "fitting").fill_null(True).sum(),
            "missing_nested_ids": missing,
        }
        previous = ids

    checks = {
        "correct_sizes": all(n > 0 and d["rows"] == n for n, d in details.items()),
        "unique_ids": all(
            not (d["duplicate_ids"] or d["null_ids"]) for d in details.values()
        ),
        "fitting_only": all(
            not (d["ineligible_ids"] or d["wrong_split_rows"]) for d in details.values()
        ),
        "nested": all(d["missing_nested_ids"] == 0 for d in details.values()),
    }
    return {"passed": all(checks.values()), **checks, "by_size": details}


def _reference(fitting: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    pool = fitting.filter(pl.col(SPLIT) == "fitting")
    if pool.is_empty():
        raise ValueError("Empty fitting reference")
    return pool.group_by("country").len("population"), pool.group_by(BLOCK).len(
        "population"
    )


def compute_sample_statistics(sample: pl.DataFrame, fitting: pl.DataFrame) -> dict:
    """compare a validated sample with the full fitting population."""
    return _statistics(sample, *_reference(fitting))


def _statistics(
    sample: pl.DataFrame, countries: pl.DataFrame, blocks: pl.DataFrame
) -> dict:
    # The CLI reuses population counts across all sample sizes.
    n = sample.height
    if not n:
        raise ValueError("Cannot summarize an empty sample")
    total = countries["population"].sum()

    def compare(population, key):
        counts = sample.group_by(key).len("sample_count")
        joined = population.join(counts, on=key, how="left").fill_null(0)
        if joined["sample_count"].sum() != n:
            raise ValueError(f"Unknown {key} in sample")
        return joined

    by_country = compare(countries, "country")
    tv = (
        by_country["population"] / total - by_country["sample_count"] / n
    ).abs().sum() / 2
    by_block = compare(blocks, BLOCK)
    density = {}
    for low, high in [(1, 5), (6, 20), (21, 50), (51, 100), (101, None)]:
        label = f"{low}-{high}" if high else "101+"
        group = by_block.filter(pl.col("population").is_between(low, high or total))
        density[label] = {
            "fitting_pct": 100 * group["population"].sum() / total,
            "sample_pct": 100 * group["sample_count"].sum() / n,
        }

    b = sample[BLOCK].n_unique()
    c = sample["country"].n_unique()
    s = sample["sequence"].n_unique()
    return {
        "total_images": n,
        "unique_countries": c,
        "unique_blocks": b,
        "unique_sequences": s,
        "unique_contributors": sample["creator_id"].drop_nulls().n_unique()
        if "creator_id" in sample.columns
        else None,
        "mean_images_per_block": n / b,
        "mean_images_per_sequence": n / s,
        "country_coverage_pct": 100 * c / countries.height,
        "block_coverage_pct": 100 * b / blocks.height,
        "block_diversity_pct": 100 * b / n,
        "sequence_diversity_pct": 100 * s / n,
        "country_total_variation": tv,
        "block_density": density,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    data = Path(__file__).resolve().parents[2] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=data / "validated/train_validated.parquet"
    )
    parser.add_argument("--split-dir", type=Path, default=data / "splits/v1_h3_6")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    out = args.output or data / "samples" / args.split_dir.name
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --output directory")

    assignments = args.split_dir / "assignments.parquet"
    source_hash = _sha256(args.input)
    split_hash = _sha256(assignments)
    config_path = args.split_dir / "config.json"
    checks_path = args.split_dir / "checksums.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text())["input_sha256"] != source_hash
    ):
        raise ValueError("Training manifest differs from the one used by splits.py")
    if (
        checks_path.exists()
        and json.loads(checks_path.read_text())[assignments.name] != split_hash
    ):
        raise ValueError("Split assignment checksum mismatch")

    # Keep URL strings and other wide metadata out of the sorting operations.
    source = pl.scan_parquet(args.input)
    schema = source.collect_schema()
    keys = ["id", "country", "sequence", "source_split"]
    keys += [key for key in ("creator_id", "is_valid") if key in schema]
    metadata = source.select(keys).collect()
    splits = pl.read_parquet(assignments, columns=["id", BLOCK, SPLIT])
    if metadata.height != splits.height:
        raise ValueError("Different metadata and assignment counts")
    if not (metadata["source_split"] == "train").fill_null(False).all():
        raise ValueError("Expected official training metadata only")
    if "is_valid" in keys and not metadata["is_valid"].fill_null(False).all():
        raise ValueError("Invalid metadata in training manifest")
    joined = metadata.join(splits, on="id", how="left", validate="1:1")
    allowed = ["fitting", "validation", "calibration", "ranking", "excluded"]
    if not joined[SPLIT].is_in(allowed).fill_null(False).all():
        raise ValueError("Missing assignment or invalid split label")
    fitting = joined.filter(pl.col(SPLIT) == "fitting")
    if joined[BLOCK].null_count():
        raise ValueError("Missing block")
    pool = joined.filter(pl.col(SPLIT) == "validation")
    validation = validation_sample(pool, seed=args.seed)
    if not validation.equals(validation_sample(pool.reverse(), seed=args.seed)):
        raise RuntimeError("Validation replay failed")
    del joined, splits, metadata
    samples = create_nested_samples(fitting, seed=args.seed, sample_sizes=args.sizes)
    largest = samples[max(samples)]
    if (
        not largest.equals(create_sample(fitting.reverse(), largest.height, args.seed))
        or largest.join(validation, on="id").height
    ):
        raise RuntimeError("Replay or isolation failure")
    audit = validate_sample_nesting(samples, fitting)
    if not audit["passed"]:
        raise RuntimeError(json.dumps(audit))
    reference = _reference(fitting)
    stats = {size: _statistics(sample, *reference) for size, sample in samples.items()}

    stats["validation"] = _statistics(
        validation,
        pool.group_by("country").len("population"),
        pool.group_by(BLOCK).len("population"),
    )
    for bucket in stats["validation"]["block_density"].values():
        bucket["validation_pct"] = bucket.pop("fitting_pct")
    audit.update(reversed_replay=True, validation_overlap=0)
    # Restore all original metadata for selected IDs only, preserving sampling order.
    selected = (
        pl.concat([largest, validation])
        .select("id", BLOCK, SPLIT)
        .with_row_index("sampling_rank")
    )
    full = (
        source.select(
            [c for c in schema.names() if c not in (BLOCK, SPLIT, "sampling_rank")]
        )
        .join(selected.lazy(), on="id", how="inner")
        .sort("sampling_rank")
        .collect()
    )
    if not full["id"].equals(selected["id"]):
        raise RuntimeError("Metadata join changed selected IDs or ordering")

    config = {
        "validation_size": validation.height,
        "validation_block_alpha": 1.0,
        "input": str(args.input),
        "input_sha256": source_hash,
        "assignments": str(assignments),
        "assignments_sha256": split_hash,
        "seed": args.seed,
        "sizes": sorted(samples),
        "polars_version": pl.__version__,
        "country_alpha": 1.0,
        "block_alpha": 0.75,
        "fitting_population": fitting.height,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        full.tail(validation.height).write_parquet(stage / "validation_2000.parquet")
        for size in samples:
            full.head(size).write_parquet(
                stage / f"sample_{size}.parquet", compression="zstd"
            )
        _write_json(stage / "config.json", config)
        _write_json(stage / "statistics.json", stats)
        _write_json(stage / "validation.json", audit)
        _write_json(
            stage / "checksums.json",
            {p.name: _sha256(p) for p in sorted(stage.iterdir())},
        )
        stage.rename(out)
    print(f"Validated and saved {sorted(samples)} fitting samples to {out}")


if __name__ == "__main__":
    main()
