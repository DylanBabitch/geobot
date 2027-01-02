"""Opt-in checks on locally materialized artifacts."""

import json
import polars as pl
import pytest
from ml.data.download import SAMPLES, DATA, INDEX, PILOTS
from ml.data.sampling import SIZES, _sha256, validate_sample_nesting
from ml.data.dataset import OSV5MDataset
from ml.data.loader import create_dataloader

pytestmark = pytest.mark.integration


def test_saved_samples():
    config = json.loads((SAMPLES / "config.json").read_text())
    for key, path in {
        "input": DATA / "validated/train_validated.parquet",
        "assignments": DATA / "splits/v1_h3_6/assignments.parquet",
    }.items():
        assert _sha256(path) == config[key + "_sha256"]
    for name, digest in json.loads((SAMPLES / "checksums.json").read_text()).items():
        assert _sha256(SAMPLES / name) == digest
    splits = pl.read_parquet(DATA / "splits/v1_h3_6/assignments.parquet")
    samples = {s: pl.read_parquet(SAMPLES / f"sample_{s}.parquet") for s in SIZES}
    assert validate_sample_nesting(samples, splits)["passed"]
    largest = samples[max(samples)]
    for size, sample in samples.items():
        assert sample.equals(largest.head(size))
    val = pl.read_parquet(SAMPLES / "validation_2000.parquet")
    assert val.height == val["id"].n_unique() == 2000
    assert set(val["internal_split"]) == {"validation"}
    assert val.join(largest, on="id").is_empty()
    both = pl.concat([val, largest])
    assert both.join(
        splits, on=["id", "internal_split", "spatial_block_id"], how="anti"
    ).is_empty()
    raw = pl.scan_parquet(DATA / "validated/train_validated.parquet")
    columns = raw.collect_schema().names()
    original = raw.join(both.lazy().select("id"), on="id", how="semi").collect()
    assert both.select(columns).sort("id").equals(original.sort("id"))


def test_archive_mapping():
    index = pl.read_parquet(INDEX / "*.parquet", columns=["id"])
    ids = pl.read_parquet(DATA / "manifests/train.parquet", columns=["id"])
    assert index.height == index["id"].n_unique() == ids.height
    assert ids.join(index, on="id", how="anti").is_empty()


@pytest.mark.parametrize("name", PILOTS)
def test_repeated_pass(name):
    frame = pl.read_parquet(DATA / f"availability/v1_h3_6/{name}/images.parquet")
    ds = OSV5MDataset(frame, DATA / "images")
    for _ in range(2):
        offset = 0
        for batch in create_dataloader(ds, 64, 4):
            n = len(batch["image_id"])
            expected = frame.slice(offset, n)
            assert expected["id"].to_list() == batch["image_id"]
            assert expected["country"].to_list() == batch["country"]
            for field in ("latitude", "longitude"):
                assert expected[field].to_list() == batch[field].tolist()
            offset += n
        assert offset == frame.height
