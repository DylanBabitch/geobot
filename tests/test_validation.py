import polars as pl
from PIL import Image
from ml.data.validate import (
    validate_metadata,
    validate_split_overlap,
    validate_image,
    build_image_manifest,
)


def test_metadata(tmp_path):
    path = tmp_path / "train.parquet"
    pl.DataFrame(
        dict(
            id=[None, "a", "a", "b", "c", "d"],
            country=["UK"] * 6,
            source_split=["train"] * 6,
            latitude=[0, 0, 0, 91, 0, 1],
            longitude=[1, 1, 1, 1, -181, 1],
            city=[None] * 6,
        )
    ).write_parquet(path)
    report = validate_metadata(path, tmp_path, "train")
    assert report["valid_records"] == 1 and report["errors"]["duplicate_id"] == 2
    assert not validate_split_overlap(path, path)["passed"]


def test_bad_images(tmp_path):
    path = tmp_path / "id.jpg"
    assert not validate_image(path)["image_exists"]
    path.touch()
    assert validate_image(path)["error"]
    for mode in ["RGB", "L"]:
        Image.new(mode, (32, 32)).save(path)
        assert validate_image(path)["image_decodable"]
    path.write_bytes(path.read_bytes()[:-20])
    assert validate_image(path)["error"]
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy/id.jpg").touch()
    rows = pl.DataFrame(dict(id=["id", "wrong"], image_path=["id.jpg", "copy/id.jpg"]))
    checked, _ = build_image_manifest(rows, tmp_path, set())
    assert checked["validation_error"].to_list() == ["duplicate", "mapping"]
