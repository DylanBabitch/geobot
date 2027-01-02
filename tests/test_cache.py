import numpy as np
import polars as pl
import pytest

from ml.retrieval.cache import EmbeddingCache

CONFIG = {
    "encoder": "test",
    "revision": "v1",
    "transform": {"size": 224},
    "pooling": "mean",
    "dimension": 3,
    "dtype": "float32",
}
SOURCE = pl.DataFrame({"id": ["001", "100", "2", "3", "4"], "crc32": range(5)})
VECTORS = np.arange(1, 16, dtype=np.float32).reshape(5, 3)


def test_prefix_growth(tmp_path):
    small = SOURCE.head(2)
    cache = EmbeddingCache(tmp_path, small, CONFIG, shard_size=4)
    cache.append(small["id"], VECTORS[:2])
    assert cache.completed == 0
    cache.finish()
    first = next(tmp_path.rglob("*.npy"))
    modified = first.stat().st_mtime_ns
    larger = EmbeddingCache(tmp_path, SOURCE, CONFIG, shard_size=2)
    assert larger.completed == 2
    larger.append(SOURCE["id"][2:], VECTORS[2:])
    larger.finish()
    prefix = EmbeddingCache.open(tmp_path, small)
    assert prefix.digest == cache.digest != larger.digest
    assert modified == first.stat().st_mtime_ns
    assert larger.id_map().to_dict(as_series=False) == {
        "vector_id": list(range(5)),
        "id": SOURCE["id"].to_list(),
    }
    assert [len(rows) for rows, _ in larger.iter_shards()] == [2, 2, 1]
    mid = EmbeddingCache.open(tmp_path, SOURCE.head(3))
    assert [len(rows) for rows, _ in mid.iter_shards()] == [2, 1]
    assert all(not arr.flags.writeable for _, arr in larger.iter_shards())


def test_checkpoint_crash_and_half_precision(tmp_path, monkeypatch):
    config = dict(CONFIG, dtype="float16")
    cache = EmbeddingCache(tmp_path, SOURCE, config, shard_size=2)
    cache.append(SOURCE["id"][:3], VECTORS[:3])
    assert cache.completed == 2
    with pytest.raises(ValueError, match="Missing"):
        EmbeddingCache.open(tmp_path, SOURCE)

    def crash(meta):
        raise InterruptedError()

    monkeypatch.setattr(cache, "_publish", crash)
    with pytest.raises(InterruptedError):
        cache.flush()
    resumed = EmbeddingCache(tmp_path, SOURCE, config, shard_size=3)
    assert resumed.completed == 2
    resumed.append(SOURCE["id"][2:], VECTORS[2:])
    resumed.finish()
    values = np.concatenate([arr for _, arr in resumed.iter_shards()])
    assert values.dtype == np.float16
    np.testing.assert_allclose(
        values, VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True), atol=3e-4
    )


def test_provenance_and_corruption(tmp_path):
    cache = EmbeddingCache(tmp_path, SOURCE, CONFIG)
    stale = EmbeddingCache(tmp_path, SOURCE, CONFIG)
    cache.append(SOURCE["id"], VECTORS)
    cache.finish()
    stale.append(SOURCE["id"], VECTORS)
    with pytest.raises(ValueError, match="concurrently"):
        stale.finish()
    with pytest.raises(ValueError, match="Incompatible"):
        EmbeddingCache(tmp_path, SOURCE, dict(CONFIG, revision="v2"))
    for bad in (SOURCE.reverse(), SOURCE.with_columns(crc32=pl.col("crc32") + 1)):
        with pytest.raises(ValueError, match="identity"):
            EmbeddingCache.open(tmp_path, bad)
    next(tmp_path.rglob("*.npy")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        EmbeddingCache.open(tmp_path, SOURCE)


def test_invalid_batch(tmp_path):
    cache = EmbeddingCache(tmp_path, SOURCE, CONFIG)
    for data in (
        np.zeros((1, 3)),
        np.full((1, 3), np.nan),
        np.ones((1, 4)),
        np.full((1, 3), np.inf),
    ):
        with pytest.raises(ValueError):
            cache.append(["001"], data)
    with pytest.raises(ValueError, match="out-of-order"):
        cache.append(["100"], VECTORS[:1])
    with pytest.raises(ValueError, match="Missing"):
        cache.finish()
