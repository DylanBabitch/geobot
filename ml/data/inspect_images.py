"""Produce labeled contact sheets from original images."""

import argparse
from pathlib import Path
import polars as pl
from PIL import Image, ImageDraw, ImageOps
from .download import DATA


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DATA / "availability/v1_h3_6/sample_10000/images.parquet",
    )
    parser.add_argument(
        "--output", type=Path, default=DATA.parent / "reports/inspection"
    )
    args = parser.parse_args()
    df = pl.read_parquet(args.manifest)
    args.output.mkdir(exist_ok=True, parents=True)
    groups = {
        "random": df.sample(n=25, seed=42),
        "latitude": df.sort(pl.col("latitude").abs(), descending=True),
        "antimeridian": df.sort(pl.col("longitude").abs(), descending=True),
    }
    for key in ["sequence", "spatial_block_id"]:
        common = (
            df.group_by(key)
            .len()
            .sort(["len", key], descending=[True, False])
            .row(0)[0]
        )
        groups[key] = df.filter(pl.col(key) == common)
    for title, subset in groups.items():
        sheet = Image.new("RGB", (1400, 210 * ((min(25, len(subset)) + 4) // 5)))
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(subset.head(25).iter_rows(named=True)):
            x, y = i % 5 * 280, i // 5 * 210
            with Image.open(DATA / "images" / row["image_path"]) as im:
                sheet.paste(ImageOps.contain(im.convert("RGB"), (275, 178)), (x, y))
            draw.text(
                (x, y + 180),
                "{country} {latitude:.5f} {longitude:.5f}\n{id}".format(**row),
            )
        sheet.save(args.output / f"{title}.jpg", quality=92)


if __name__ == "__main__":
    main()
