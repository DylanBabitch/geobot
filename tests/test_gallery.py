import json

import numpy as np
import polars as pl
import pytest

from ml.retrieval.cache import EmbeddingCache
from ml.retrieval.gallery import gallery_table, publish_gallery


@pytest.fixture
def source():
    return pl.DataFrame(
        {
            "id": ["0007", "1234567890123456789"],
            "source_split": ["train"] * 2,
            "internal_split": ["fitting"] * 2,
            "latitude": [60.0, 0.0],
            "longitude": [-179.0, 90.0],
            "country": ["US", "ID"],
            "sequence": ["road", "trail"],
            "spatial_block_id": [100, 200],
            "creator_id": [None, "11"],
            "sampling_rank": [0, 1],
            "is_image_valid": [True, True],
        }
    )


def test_gallery(source, tmp_path):
    src = tmp_path / "images.parquet"
    assignments = tmp_path / "assignments.parquet"
    source.write_parquet(src)
    source.reverse().write_parquet(assignments)
    cache = EmbeddingCache(
        tmp_path / "cache",
        source,
        {
            "encoder": "tiny",
            "revision": "v1",
            "transform": "rgb",
            "pooling": "mean",
            "dimension": 2,
            "dtype": "float32",
        },
    )
    cache.append(source["id"], np.eye(2))
    cache.finish()
    dest = tmp_path / "gallery-v1"
    publish_gallery(src, cache.folder, assignments, dest)
    table = pl.read_parquet(dest / "gallery.parquet")
    assert table.select("vector_id", "id", "sequence").rows() == [
        (0, "0007", "road"),
        (1, "1234567890123456789", "trail"),
    ]
    assert (
        json.loads((dest / "config.json").read_text())["cache_digest"] == cache.digest
    )
    with pytest.raises(FileExistsError):
        publish_gallery(src, cache.folder, assignments, dest)


def test_gallery_rejects_holdout_and_invalid_mappings(source):
    mapping = source.select("id").with_columns(vector_id=pl.int_range(0, pl.len()))
    for changed in (
        source.with_columns(source_split=pl.lit("test")),
        source.with_columns(internal_split=pl.lit("validation")),
        source.with_columns(latitude=pl.lit(float("nan"))),
        source.with_columns(is_image_valid=pl.lit(False)),
    ):
        with pytest.raises(ValueError):
            gallery_table(changed, mapping, source)
    with pytest.raises(ValueError):
        gallery_table(
            source, mapping, source.with_columns(internal_split=pl.lit("ranking"))
        )
    with pytest.raises(ValueError):
        gallery_table(source, mapping.reverse(), source)
