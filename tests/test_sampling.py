import polars as pl
import pytest
from ml.data.sampling import (
    create_nested_samples,
    create_sample,
    validation_sample,
    compute_sample_statistics,
)


def test_order():
    df = pl.DataFrame(
        dict(
            id=list("abcdefg"),
            sequence=list("aaabbcd"),
            country=list("AAAAABB"),
            internal_split=["fitting"] * 5 + ["validation", "excluded"],
            spatial_block_id=[1] * 5 + [2, 3],
        )
    )
    samples = create_nested_samples(df, sample_sizes=[2, 5])
    assert samples[2].equals(samples[5].head(2))
    assert samples[5].equals(create_sample(df.reverse(), 5))
    assert (
        set(samples[5]["id"]) == set("abcde") and samples[2]["sequence"].n_unique() == 2
    )
    assert validation_sample(df, 1)["id"][0] == "f"
    stats = compute_sample_statistics(samples[2], df)
    assert (
        stats["country_total_variation"] == 0
        and stats["block_density"]["1-5"]["sample_pct"] == 100
    )
    for size in [0, -1, 6]:
        with pytest.raises(ValueError):
            create_sample(df, size)
    with pytest.raises(ValueError):
        create_sample(pl.concat([df, df]), 1)
