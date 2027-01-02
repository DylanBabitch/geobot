import pytest

from ml.data.dataset import OSV5MDataset


def test_index(images, tmp_path):
    ds = OSV5MDataset(images, tmp_path)
    assert len(ds) == 5
    item = ds[2]
    assert item["image_id"] == item["country"] == "c" and item["latitude"] == 2
    assert item["image"].shape == (3, 224, 224)
    assert float(item["image"].mean()) == pytest.approx(200 / 255 - 1, abs=0.001)
    (tmp_path / "c.jpg").unlink()
    with pytest.raises(RuntimeError, match="c.jpg"):
        ds[2]


def test_pixel_only(images, tmp_path):
    ds = OSV5MDataset(images, tmp_path, include_labels=False)
    assert ds.rows.columns == ["id", "image_path"]
    assert ds[0].keys() == {"image", "image_id"}


def test_changed_bytes_are_rejected(images, tmp_path):
    ds = OSV5MDataset(
        images.rename({"latitude": "crc32"}),
        tmp_path,
        include_labels=False,
        verify_crc=True,
    )
    with pytest.raises(RuntimeError, match="a.jpg") as exc:
        ds[0]
    assert "CRC mismatch" in str(exc.value.__cause__)
