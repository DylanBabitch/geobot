"""Convert the official CSV files without changing string identifiers."""

import polars as pl
from .download import DATA


def main() -> None:
    folder = DATA / "manifests"
    folder.mkdir(exist_ok=True)
    for split in ("train", "test"):
        target = folder / f"{split}.parquet"
        if not target.exists():
            temp = target.with_suffix(".part")
            pl.scan_csv(
                DATA / f"raw/metadata/{split}.csv",
                schema_overrides=dict(
                    id=pl.String, creator_id=pl.String, sequence=pl.String
                ),
            ).with_columns(source_split=pl.lit(split)).sink_parquet(temp)
            temp.rename(target)


if __name__ == "__main__":
    main()
