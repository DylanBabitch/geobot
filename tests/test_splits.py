import pytest
import polars as pl
from ml.data.splits import (
    create_splits,
    audit_splits,
    resolve_sequence_conflicts,
    BLOCK,
    SPLIT,
)


def test_replay():
    df = pl.DataFrame(
        dict(
            id=list(map(str, range(100))),
            country=["US"] * 100,
            sequence=list(range(100)),
            latitude=[0.0] * 100,
            longitude=list(range(100)),
            source_split=["train"] * 100,
        )
    )
    assert create_splits(df).equals(create_splits(df.reverse()))


@pytest.mark.parametrize(
    "key,value",
    [
        ("sequence", "a"),
        (BLOCK, 1),
        (BLOCK, None),
        (SPLIT, "oops"),
        (SPLIT, None),
        ("id", "a"),
    ],
)
def test_leaks(key, value):
    df = pl.DataFrame(
        dict(
            id=["a", "b"],
            sequence=["a", "b"],
            country=["US", "US"],
            latitude=[0.0, 20.0],
            longitude=[0.0, 0.0],
            spatial_block_id=[1, 2],
            internal_split=["fitting", "validation"],
            exclusion_reason=[None, None],
        )
    )
    df[1, key] = value
    with pytest.raises(ValueError):
        audit_splits(df)
    if key == "sequence":
        assert "excluded" in resolve_sequence_conflicts(df)[SPLIT]
