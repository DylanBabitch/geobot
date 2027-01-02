"""Recheck saved assignments without replacing any split."""

import json
import polars as pl
from .splits import (
    ROOT,
    INPUT,
    SPLIT,
    BLOCK,
    assign_block_splits,
    assign_spatial_blocks,
    audit_splits,
    _sha256,
)
from .validate import validate_split_overlap


def diagnostic(rows: pl.DataFrame) -> pl.DataFrame:
    """Reserve known holdout contributors by removing them from diagnostic fitting."""
    creator = pl.col("creator_id").str.strip_chars().str.to_lowercase()
    known = rows.filter(
        ~creator.is_in(["", "unknown", "nan", "null", "0", "0.0"]),
        pl.col(SPLIT) != "excluded",
    )
    hold = known.filter(pl.col(SPLIT) != "fitting")
    fit = known.filter(pl.col(SPLIT) == "fitting").join(
        hold.select("creator_id"), on="creator_id", how="anti"
    )
    if (
        not fit.height
        or not hold.height
        or fit.join(hold.select("creator_id").unique(), on="creator_id").height
    ):
        raise ValueError("Contributor separation failed")
    return pl.concat([fit, hold])


def main() -> None:
    data = ROOT / "data"
    manifests = data / "manifests"
    report = validate_split_overlap(
        manifests / "train.parquet", manifests / "test.parquet"
    )
    if not report["passed"]:
        raise ValueError(report)
    for split in ("test", "train"):
        path = data / f"validated/{split}_validated.parquet"
        raw = pl.read_parquet(manifests / f"{split}.parquet", columns=INPUT)
        rows = pl.read_parquet(path, columns=INPUT + ["creator_id", "is_valid"])
        if (
            not raw.equals(rows.select(INPUT))
            or not rows["is_valid"].fill_null(False).all()
            or raw["id"].n_unique() != raw.height
            or any(raw.null_count().row(0))
            or raw.filter(
                (pl.col("source_split") != split)
                | ~pl.col("latitude").is_between(-90, 90)
                | ~pl.col("longitude").is_between(-180, 180)
                | (pl.col("id").str.strip_chars() == "")
                | (pl.col("sequence").str.strip_chars() == "")
            ).height
        ):
            raise ValueError(split)
        report[split] = raw.height
        print(split, raw.height, flush=True)
    del raw
    digest = _sha256(path)
    report["unique_coordinates"] = rows.select(
        pl.struct("latitude", "longitude").n_unique()
    ).item()
    report["sequences"] = rows["sequence"].n_unique()
    for res in (5, 7, 6):
        folder = data / f"splits/v1_h3_{res}"
        config = json.loads((folder / "config.json").read_text())
        if digest != config["input_sha256"] or any(
            _sha256(folder / k) != v
            for k, v in json.loads((folder / "checksums.json").read_text()).items()
        ):
            raise ValueError("Checksum mismatch")
        a = pl.read_parquet(folder / "assignments.parquet")
        if a.height != rows.height or not a["id"].sort().equals(rows["id"].sort()):
            raise ValueError("Population mismatch")
        report[str(res)] = dict(
            occupied=a[BLOCK].n_unique(),
            median=a.group_by(BLOCK).len()["len"].median(),
            cross_sequence_pct=100
            * (
                rows.select("id", "sequence")
                .join(a.select("id", BLOCK), on="id")
                .group_by("sequence")
                .agg(pl.col(BLOCK).n_unique())[BLOCK]
                > 1
            ).mean(),
        )
    joined = rows.join(a, on="id", validate="1:1")
    if not assign_spatial_blocks(joined, 6)[BLOCK].equals(joined[BLOCK]):
        raise ValueError("Wrong H3")
    blocks = joined.group_by(BLOCK).agg(
        num_images=pl.len(), country=pl.col("country").mode().sort().first()
    )
    predicted = assign_block_splits(blocks.reverse(), seed=config["seed"]).rename(
        {SPLIT: "original_split"}
    )
    if a.join(predicted, on=[BLOCK, "original_split"], how="anti").height:
        raise ValueError("Block replay failed")
    if set(a[SPLIT].unique()) != {*config["ratios"], "excluded"}:
        raise ValueError("Missing active split")
    print("Checking distances", flush=True)
    report.update(audit_splits(joined))
    population = rows.group_by("country").len()
    for label in joined[SPLIT].unique():
        subset = joined.filter(pl.col(SPLIT) == label)
        dist = population.join(
            subset.group_by("country").len("n"), on="country", how="left"
        ).fill_null(0)
        report[label] = dict(
            country_tv=(dist["len"] / rows.height - dist["n"] / subset.height)
            .abs()
            .sum()
            / 2,
            mean_per_block=subset.height / subset[BLOCK].n_unique(),
            pct=100 * subset.height / rows.height,
        )
    out = data / "diagnostics/v1_h3_6_replay"
    out.mkdir(parents=True, exist_ok=True)
    diag = diagnostic(joined.select("id", "creator_id", SPLIT, BLOCK, "sequence"))
    dest = out / "contributors.parquet"
    if not dest.exists():
        diag.write_parquet(dest)
    report["diagnostic"] = diag.group_by(SPLIT).len().to_dicts()
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
