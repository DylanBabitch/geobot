import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import polars as pl
import polars_h3 as plh3
from sklearn.neighbors import KDTree

from .spatial import EARTH_RADIUS_KM, assign_spatial_blocks, find_nearby_images

ROOT = Path(__file__).resolve().parents[2]
H3_RESOLUTION = 6
RANDOM_SEED = 42
EXCLUSION_RADIUS_KM = 1.0
SPLIT_RATIOS = {
    "fitting": 0.80,
    "validation": 0.10,
    "calibration": 0.05,
    "ranking": 0.05,
}
BLOCK = "spatial_block_id"
SPLIT = "internal_split"
REASON = "exclusion_reason"
COORDS = ["latitude", "longitude"]
INPUT = ["id", "source_split", "sequence", "country", *COORDS]


def assign_block_splits(
    blocks: pl.DataFrame,
    ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
) -> pl.DataFrame:
    if (
        not {"fitting", "validation", "calibration"}
        <= ratios.keys()
        <= SPLIT_RATIOS.keys()
    ):
        raise ValueError(
            "Require fitting, validation, calibration and optionally ranking"
        )
    if any(not math.isfinite(r) or r <= 0 for r in ratios.values()) or not math.isclose(
        sum(ratios.values()), 1.0, abs_tol=1e-9
    ):
        raise ValueError("Ratios must be positive and sum to 1")
    if blocks.height < len(ratios) or blocks[BLOCK].n_unique() != blocks.height:
        raise ValueError("Need unique blocks and at least one per requested split")
    if blocks.select(
        pl.any_horizontal(
            pl.col(BLOCK).is_null(),
            pl.col("country").is_null(),
            (pl.col("num_images") <= 0).fill_null(True),
        ).any()
    ).item():
        raise ValueError("Missing block or country, or invalid block size")

    names = sorted(ratios)
    rng = random.Random(seed)
    ordered = blocks.select(BLOCK, "country", "num_images").sort(BLOCK)
    rows = list(ordered.iter_rows())
    rng.shuffle(rows)
    rows.sort(key=lambda row: -row[2])
    global_gap = dict.fromkeys(names, 0.0)
    country_gaps = {}
    unused = set(names)
    labels = []
    ids = []
    for i, (block, country, size) in enumerate(rows):
        local = country_gaps.setdefault(country, dict.fromkeys(names, 0.0))
        for name in names:
            increment = size * ratios[name]
            global_gap[name] += increment
            local[name] += increment

        choices = names
        if len(rows) - i == len(unused):
            choices = sorted(unused)
        winner = max(
            choices, key=lambda name: (global_gap[name] + local[name], rng.random())
        )
        global_gap[winner] -= size
        local[winner] -= size
        unused.discard(winner)
        ids.append(block)
        labels.append(winner)

    return pl.DataFrame(
        {BLOCK: pl.Series(BLOCK, ids, dtype=blocks.schema[BLOCK]), SPLIT: labels}
    )


def _exclude(df: pl.DataFrame, condition: pl.Expr, reason: str) -> pl.DataFrame:
    if REASON not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias(REASON))
    return df.with_columns(
        pl.when(condition)
        .then(pl.lit("excluded"))
        .otherwise(pl.col(SPLIT))
        .alias(SPLIT),
        pl.when(condition).then(pl.lit(reason)).otherwise(pl.col(REASON)).alias(REASON),
    )


def resolve_sequence_conflicts(df: pl.DataFrame) -> pl.DataFrame:
    winners = (
        df.filter(pl.col(SPLIT) != "excluded")
        .group_by("sequence", SPLIT)
        .len()
        .sort(["len", SPLIT], descending=[True, False])
        .unique(subset=["sequence"], keep="first")
        .select("sequence", pl.col(SPLIT).alias("_winner"))
    )
    joined = df.join(winners, on="sequence", how="left")
    conflict = (pl.col(SPLIT) != "excluded") & (pl.col(SPLIT) != pl.col("_winner"))
    return _exclude(joined, conflict, "sequence_conflict").drop("_winner")


def _groups(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = df.select("id", *COORDS, SPLIT)
    fitting = rows.filter(pl.col(SPLIT) == "fitting")
    holdout = rows.filter(~pl.col(SPLIT).is_in(["fitting", "excluded"]))
    if fitting.is_empty() or holdout.is_empty():
        raise ValueError("Both fitting and holdout must contain active images")
    return fitting, holdout


def apply_geographic_buffer(
    df: pl.DataFrame, radius_km: float = EXCLUSION_RADIUS_KM
) -> pl.DataFrame:
    if not math.isfinite(radius_km) or radius_km < 0:
        raise ValueError("Radius must be finite and nonnegative")
    fitting, holdout = _groups(df)
    nearby = find_nearby_images(fitting, holdout, radius_km)
    flagged = df.join(
        nearby.select("id", pl.lit(True).alias("_near")), on="id", how="left"
    )
    return _exclude(
        flagged, pl.col("_near").fill_null(False), "geographic_proximity"
    ).drop("_near")


def create_splits(
    df: pl.DataFrame,
    resolution: int = H3_RESOLUTION,
    ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
    radius_km: float = EXCLUSION_RADIUS_KM,
) -> pl.DataFrame:
    missing = set(INPUT) - set(df.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if df.is_empty() or any(df.select(INPUT).null_count().row(0)):
        raise ValueError("Expected nonempty input with complete split fields")
    if df["id"].n_unique() != df.height or set(df["source_split"].unique()) != {
        "train"
    }:
        raise ValueError("Expected unique official training IDs only")
    if "is_valid" in df.columns and not df["is_valid"].fill_null(False).all():
        raise ValueError("Invalid metadata present")
    if df.select(
        pl.any_horizontal(
            pl.col("sequence").cast(pl.String).str.strip_chars() == "",
            ~pl.col("latitude").is_between(-90, 90),
            ~pl.col("longitude").is_between(-180, 180),
        ).any()
    ).item():
        raise ValueError("Invalid sequence or coordinates")

    rows = assign_spatial_blocks(df.select(INPUT), resolution)
    if not rows.select(
        (plh3.get_resolution(BLOCK) == resolution).fill_null(False).all()
    ).item():
        raise ValueError("Unexpected H3 resolution. Check assign_spatial_blocks()")
    blocks = rows.group_by(BLOCK).agg(
        num_images=pl.len(),
        country=pl.col("country").mode().sort().first(),
    )
    mapping = assign_block_splits(blocks, ratios, seed).rename(
        {SPLIT: "original_split"}
    )
    rows = rows.join(mapping, on=BLOCK).with_columns(
        pl.col("original_split").alias(SPLIT)
    )
    rows = resolve_sequence_conflicts(rows)
    rows = apply_geographic_buffer(rows, radius_km)
    if rows.height != df.height or not ratios.keys() <= set(rows[SPLIT].unique()):
        raise ValueError("Missing rows or empty active split after exclusions")
    output = [BLOCK, "original_split", SPLIT, REASON]
    return (
        df.drop([c for c in output if c in df.columns])
        .join(rows.select("id", *output), on="id", how="left")
        .sort("id")
    )


def audit_splits(df: pl.DataFrame, radius_km: float = EXCLUSION_RADIUS_KM) -> dict:
    """Reject incomplete assignments and measure active split leakage."""
    if any(df.select("id", BLOCK, "sequence", SPLIT).null_count().row(0)) or not set(
        df[SPLIT].unique()
    ) <= {*SPLIT_RATIOS, "excluded"}:
        raise ValueError("Missing keys or unknown split")
    if not math.isfinite(radius_km) or radius_km < 0:
        raise ValueError("Invalid radius")
    if df.filter(
        (pl.col(SPLIT) == "excluded")
        & ~pl.col(REASON).is_in(["sequence_conflict", "geographic_proximity"])
    ).height:
        raise ValueError("Unknown exclusion reason")
    active = df.filter(pl.col(SPLIT) != "excluded")
    if df["id"].n_unique() != df.height or df[SPLIT].null_count():
        raise ValueError("Duplicate IDs or missing assignments")
    if df.filter((pl.col(SPLIT) == "excluded") != pl.col(REASON).is_not_null()).height:
        raise ValueError("Exclusion reasons disagree with assignments")
    for key in [BLOCK, "sequence"]:
        if active.select(key, SPLIT).unique().height != active[key].n_unique():
            raise ValueError(f"Active splits share {key}")

    fitting, holdout = _groups(active)

    # Chord distance on the unit sphere is monotone in great-circle distance.
    # This independent check also works across longitude wraparound and poles.
    def xyz(frame: pl.DataFrame) -> np.ndarray:
        lat, lon = np.radians(frame.select(COORDS).to_numpy()).T
        return np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )

    tree = KDTree(xyz(holdout))
    minimum = math.inf
    for batch in fitting.iter_slices(100_000):
        chord = tree.query(xyz(batch), k=1)[0].min()
        minimum = min(minimum, 2 * EARTH_RADIUS_KM * math.asin(min(1, chord / 2)))
    if "original_split" in df.columns:
        replay = resolve_sequence_conflicts(
            df.select("id", "sequence", pl.col("original_split").alias(SPLIT)).reverse()
        )
        expected = df.filter(pl.col(REASON) == "sequence_conflict")["id"].sort()
        if not replay.filter(pl.col(SPLIT) == "excluded")["id"].sort().equals(expected):
            raise ValueError("Sequence exclusions differ on replay")
        if not active[SPLIT].equals(active["original_split"]):
            raise ValueError("Active split was reassigned")
        nearby = df.filter(pl.col(REASON) == "geographic_proximity")
        for batch in nearby.iter_slices(100_000):
            if set(batch["original_split"]) != {"fitting"} or tree.query(
                xyz(batch), k=1
            )[0].max() >= 2 * math.sin(radius_km / (2 * EARTH_RADIUS_KM)):
                raise ValueError("Incorrect proximity exclusion")
    if minimum < radius_km:
        raise ValueError(f"Geographic leakage: minimum distance {minimum} km")
    return {
        "total_records": df.height,
        "minimum_distance_km": minimum,
        "shared_blocks": 0,
        "shared_sequences": 0,
        "counts": df.group_by(SPLIT, REASON)
        .agg(
            images=pl.len(),
            countries=pl.col("country").n_unique(),
            sequences=pl.col("sequence").n_unique(),
            blocks=pl.col(BLOCK).n_unique(),
        )
        .sort(SPLIT, REASON)
        .to_dicts(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data/validated/train_validated.parquet"
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for this split version"
    )
    parser.add_argument("--resolution", type=int, default=H3_RESOLUTION)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--radius-km", type=float, default=EXCLUSION_RADIUS_KM)
    args = parser.parse_args()
    out = args.output or ROOT / "data/splits" / f"v1_h3_{args.resolution}"
    if out.exists():
        parser.error(f"{out} exists. Choose a new version with --output")
    config = dict(
        resolution=args.resolution,
        seed=args.seed,
        radius_km=args.radius_km,
        ratios=SPLIT_RATIOS,
    )
    source = pl.scan_parquet(args.input)
    columns = INPUT + (["is_valid"] if "is_valid" in source.collect_schema() else [])
    rows = create_splits(source.select(columns).collect(), **config)
    report = audit_splits(rows, args.radius_km)
    out.mkdir(parents=True, exist_ok=False)
    rows.select("id", BLOCK, "original_split", SPLIT, REASON).write_parquet(
        out / "assignments.parquet", compression="zstd"
    )
    rows.group_by("country", SPLIT).len().sort("country", SPLIT).write_csv(
        out / "countries.csv"
    )
    config.update(input=str(args.input), input_sha256=_sha256(args.input))
    for name, data in [("config", config), ("audit", report)]:
        (out / f"{name}.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
    checksums = {file.name: _sha256(file) for file in sorted(out.iterdir())}
    (out / "checksums.json").write_text(
        json.dumps(checksums, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
