import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from PIL import Image

REQUIRED_COLUMNS = {
    "id",
    "latitude",
    "longitude",
    "country",
    "source_split",
}


def validate_metadata(
    manifest_path: Path, output_dir: Path, expected_split: str
) -> dict:

    output_dir.mkdir(parents=True, exist_ok=True)

    lf = pl.scan_parquet(manifest_path)

    # validate schema
    schema = lf.collect_schema()
    missing_columns = REQUIRED_COLUMNS - set(schema.names())

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # define validation rules
    rules = {
        "invalid_id": (
            pl.col("id").is_null() | (pl.col("id").str.strip_chars() == "")
        ).fill_null(True),
        "duplicate_id": (pl.col("id").is_duplicated()),
        "invalid_latitude": (
            ~(pl.col("latitude").is_finite() & pl.col("latitude").is_between(-90, 90))
        ).fill_null(True),
        "invalid_longitude": (
            ~(
                pl.col("longitude").is_finite()
                & pl.col("longitude").is_between(-180, 180)
            )
        ).fill_null(True),
        "invalid_split": (pl.col("source_split") != expected_split).fill_null(True),
    }

    lf = lf.with_columns([expression.alias(name) for name, expression in rules.items()])

    lf = lf.with_columns(
        (~pl.any_horizontal([pl.col(name) for name in rules])).alias("is_valid")
    )

    df = lf.collect()

    valid = df.filter(pl.col("is_valid"))
    invalid = df.filter(~pl.col("is_valid"))

    # generate validation stats
    report = {
        "source": str(manifest_path),
        "source_split": expected_split,
        "total_records": df.height,
        "valid_records": valid.height,
        "invalid_records": invalid.height,
        "invalid_rate": (invalid.height / df.height if df.height > 0 else 0.0),
        "errors": {name: int(df[name].sum()) for name in rules},
        "missing_values": (df.select(schema.names()).null_count().to_dicts()[0]),
        "invalid_by_country": (
            invalid.group_by("country")
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
            .to_dicts()
        ),
    }

    valid.drop(list(rules)).write_parquet(
        output_dir / f"{expected_split}_validated.parquet",
        compression="zstd",
    )

    invalid.write_parquet(
        output_dir / f"{expected_split}_quarantined.parquet",
        compression="zstd",
    )

    with open(
        output_dir / f"{expected_split}_validation.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    return report


def validate_split_overlap(train_path: Path, test_path: Path) -> dict:

    train_ids = pl.scan_parquet(train_path).select("id").drop_nulls().unique()

    test_ids = pl.scan_parquet(test_path).select("id").drop_nulls().unique()

    overlap = train_ids.join(
        test_ids,
        on="id",
        how="inner",
    ).collect()

    return {
        "overlapping_ids": overlap.height,
        "passed": overlap.height == 0,
        "examples": overlap.head(10)["id"].to_list(),
    }


def validate_image(image_path: Path) -> dict:

    result = {
        "id": image_path.stem,
        "image_path": str(image_path),
        "image_exists": image_path.is_file(),
        "image_decodable": False,
        "width": None,
        "image_format": None,
        "file_size": image_path.stat().st_size if image_path.is_file() else 0,
        "height": None,
        "error": None,
    }

    if not result["image_exists"]:
        result["error"] = "missing_file"
        return result

    try:
        with Image.open(image_path) as image:
            image.load()
            image.convert("RGB").load()
            if not image.format or min(image.size) <= 0:
                raise ValueError("Invalid dimensions or format")
            result["image_format"] = image.format

            result["width"] = image.width
            result["height"] = image.height
            result["image_decodable"] = True

    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        result["error"] = str(error)

    return result


def validate_image_directory(
    image_dir: Path, output_path: Path, workers: int = 8
) -> pl.DataFrame:

    image_paths = [
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    ]

    if not image_paths:
        raise ValueError(f"No JPEG images found in {image_dir}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(validate_image, image_paths))

    df = pl.DataFrame(results)

    df = df.with_columns(pl.col("id").is_duplicated().alias("duplicate_image_id"))

    df = df.with_columns(
        (
            pl.col("image_exists")
            & pl.col("image_decodable")
            & ~pl.col("duplicate_image_id")
        ).alias("is_image_valid")
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.write_parquet(
        output_path,
        compression="zstd",
    )

    return df


def validate_image_mapping(
    expected_manifest_path: Path, image_manifest_path: Path
) -> dict:

    metadata = pl.read_parquet(expected_manifest_path)

    images = pl.read_parquet(image_manifest_path)

    missing_images = metadata.join(
        images.select("id"),
        on="id",
        how="anti",
    )

    orphan_images = images.join(
        metadata.select("id"),
        on="id",
        how="anti",
    )

    invalid_images = images.filter(~pl.col("is_image_valid"))

    matched = metadata.join(
        images.filter(pl.col("is_image_valid")),
        on="id",
        how="inner",
        validate="1:1",
    )

    return {
        "expected_images": metadata.height,
        "downloaded_images": images.height,
        "matched_images": matched.height,
        "missing_images": missing_images.height,
        "orphan_images": orphan_images.height,
        "invalid_images": invalid_images.height,
        "passed": (
            missing_images.is_empty()
            and orphan_images.is_empty()
            and invalid_images.is_empty()
        ),
    }


def build_image_manifest(
    frame: pl.DataFrame, root: Path, known: set[str], workers: int = 8
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Check expected paths and CRCs, retaining missing rows and unexpected files."""
    import zlib
    from collections import Counter

    files = [p for p in root.rglob("*") if p.is_file() and p.suffix != ".part"]
    counts = Counter(p.stem for p in files)
    expected = set(frame["image_path"])
    known.update(expected)
    extra = [p for p in files if p.relative_to(root).as_posix() not in known]

    def check(row: dict) -> dict:
        rel = row["image_path"]
        path = root / (rel or "unmapped")
        info = validate_image(path)
        error = info.pop("error")
        info.pop("id")
        info.pop("image_path")
        duplicate = counts[row["id"]] > 1
        if duplicate:
            error = "duplicate"
        elif path.stem != row["id"]:
            error = "mapping"
        elif not error and zlib.crc32(path.read_bytes()) != row["crc32"]:
            error = "CRC mismatch"
        return dict(
            id=row["id"],
            **info,
            duplicate_image_id=duplicate,
            is_image_valid=error is None,
            validation_error=error,
        )

    with ThreadPoolExecutor(workers) as pool:
        results = pl.DataFrame(
            pool.map(
                check,
                frame.select(
                    [k for k in ("id", "image_path", "crc32") if k in frame.columns]
                ).iter_rows(named=True),
                buffersize=workers * 2,
            ),
            infer_schema_length=None,
            schema_overrides={
                "validation_error": pl.String,
                "width": pl.Int64,
                "height": pl.Int64,
                "image_format": pl.String,
            },
        )
    joined = frame.join(results, on="id", validate="1:1", maintain_order="left")
    orphans = pl.DataFrame(
        [
            {
                "id": p.stem,
                "image_path": str(p.relative_to(root)),
                "validation_error": "unexpected",
            }
            for p in extra
        ],
        schema={
            "id": pl.String,
            "image_path": pl.String,
            "validation_error": pl.String,
        },
    )
    return joined, orphans


def generate_image_validation_report(df: pl.DataFrame, extra: pl.DataFrame) -> dict:
    """Summarize all expected images and store anomalies."""
    bad = df.filter(~pl.col("is_image_valid"))
    valid = df.filter(pl.col("is_image_valid"))
    return {
        "expected": df.height,
        "downloaded": df["image_exists"].sum(),
        "valid": valid.height,
        "missing": df.height - df["image_exists"].sum(),
        "corrupted": bad.filter(
            pl.col("image_exists") & ~pl.col("image_decodable")
        ).height,
        "duplicates": df["duplicate_image_id"].sum(),
        "unexpected": extra.height,
        "invalid_rate": bad.height / df.height,
        "errors_by_country": bad.group_by("country").len().to_dicts(),
        "dimensions": {
            k: [valid[k].min(), valid[k].mean(), valid[k].max()]
            for k in ("width", "height")
        },
        "formats": valid.group_by("image_format").len().to_dicts(),
        "examples": bad.select("id", "validation_error").head(10).to_dicts(),
    }


def main() -> None:
    import argparse

    from .download import DATA, SAMPLES, get_required_archives, sample_names

    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--sample-dir", type=Path, default=SAMPLES)
    parser.add_argument("--version")
    args = parser.parse_args()
    selected = get_required_archives(args.name, args.sample_dir)
    known = set()
    for name in sample_names(args.sample_dir):
        if name != args.name:
            known.update(
                get_required_archives(name, args.sample_dir, narrow=True)["image_path"]
            )
    df, extra = build_image_manifest(selected, DATA / "images", known)
    report = generate_image_validation_report(df, extra)
    out = DATA / "availability" / (args.version or args.sample_dir.name) / args.name
    out.mkdir(parents=True, exist_ok=False)
    df.write_parquet(out / "images.parquet")
    pl.concat(
        [df.filter(~pl.col("is_image_valid")), extra], how="diagonal"
    ).write_parquet(out / "quarantine.parquet")
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print(report)
    if report["invalid_rate"] or extra.height:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
