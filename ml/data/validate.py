import json
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import polars as pl


REQUIRED_COLUMNS = {
    "id",
    "latitude",
    "longitude",
    "country",
    "source_split",
}


def validate_metadata(manifest_path: Path, output_dir: Path, expected_split: str) -> dict:

    output_dir.mkdir(parents=True, exist_ok=True)

    lf = pl.scan_parquet(manifest_path)

    # validate schema
    schema = lf.collect_schema()
    missing_columns = REQUIRED_COLUMNS - set(schema.names())

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # define validation rules
    rules = {
        "invalid_id": (
            pl.col("id").is_null()
            | (pl.col("id").str.strip_chars() == "")
        ).fill_null(True),

        "duplicate_id": (
            pl.col("id").is_duplicated()
        ),

        "invalid_latitude": (
            ~(
                pl.col("latitude").is_finite()
                & pl.col("latitude").is_between(-90, 90)
            )
        ).fill_null(True),

        "invalid_longitude": (
            ~(
                pl.col("longitude").is_finite()
                & pl.col("longitude").is_between(-180, 180)
            )
        ).fill_null(True),

        "invalid_split": (
            pl.col("source_split") != expected_split
        ).fill_null(True),
    }

    lf = lf.with_columns([
        expression.alias(name)
        for name, expression in rules.items()
    ])

    lf = lf.with_columns(
        (~pl.any_horizontal([
            pl.col(name) for name in rules
        ])).alias("is_valid")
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
        "invalid_rate": (
            invalid.height / df.height
            if df.height > 0 else 0.0
        ),
        "errors": {
            name: int(df[name].sum())
            for name in rules
        },
        "missing_values": (
            df.select(schema.names())
            .null_count()
            .to_dicts()[0]
        ),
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

    train_ids = (
        pl.scan_parquet(train_path)
        .select("id")
        .drop_nulls()
        .unique()
    )

    test_ids = (
        pl.scan_parquet(test_path)
        .select("id")
        .drop_nulls()
        .unique()
    )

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
        "height": None,
        "error": None,
    }

    if not result["image_exists"]:
        result["error"] = "missing_file"
        return result

    try:
        with Image.open(image_path) as image:

            image.load()

            result["width"] = image.width
            result["height"] = image.height
            result["image_decodable"] = True

    except Exception as error:
        result["error"] = str(error)

    return result

def validate_image_directory(image_dir: Path, output_path: Path, workers: int = 8) -> pl.DataFrame:

    image_paths = [
        path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg"}
    ]

    if not image_paths:
        raise ValueError(
            f"No JPEG images found in {image_dir}"
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(validate_image, image_paths)
        )

    df = pl.DataFrame(results)

    df = df.with_columns(
        pl.col("id").is_duplicated().alias(
            "duplicate_image_id"
        )
    )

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

def validate_image_mapping(expected_manifest_path: Path, image_manifest_path: Path) -> dict:

    metadata = pl.read_parquet(
        expected_manifest_path
    )

    images = pl.read_parquet(
        image_manifest_path
    )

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

    invalid_images = images.filter(
        ~pl.col("is_image_valid")
    )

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