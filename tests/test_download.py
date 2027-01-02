import io
import zipfile
from unittest.mock import MagicMock

import polars as pl
import pytest

from ml.data import download as d


def archive(name):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr(name, b"image")
        z.writestr("00/2.jpg", b"x" * 300)
    return stream.getvalue()


def test_extract(tmp_path, monkeypatch):
    with pytest.raises(zipfile.BadZipFile):
        d.entries(b"broken", "x")
    with pytest.raises(ValueError):
        d.entries(archive("../bad.jpg"), "x")
    blob = archive("00/1.jpg")
    row = d.entries(blob, "00.zip").row(0, named=True)
    row["image_path"] = "train/00/1.jpg"
    fetch = MagicMock(side_effect=[FileNotFoundError(), (blob, len(blob))])
    monkeypatch.setattr(d, "fetch", fetch)
    with pytest.raises(FileNotFoundError):
        d.extract_selected_image(row, tmp_path)
    assert d.extract_selected_image(row, tmp_path) == "saved"
    assert d.extract_selected_image(row, tmp_path) == "cached"
    assert (
        fetch.call_count == 2
        and (tmp_path / row["image_path"]).read_bytes() == b"image"
    )


def test_ranges(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr(d._local, "session", session, raising=False)
    monkeypatch.setattr(d.time, "sleep", lambda _: None)
    response = session.get.return_value.__enter__.return_value
    response.status_code = 200
    response.headers = {}
    with pytest.raises(ValueError):
        d.fetch("x", 0, 1)
    response.status_code = 206
    response.headers = {"Content-Range": "bytes 0-1/100"}
    response.content = b"a"
    with pytest.raises(IOError):
        d.fetch("x", 0, 1)


def test_last_range(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr(d._local, "session", session, raising=False)
    response = session.get.return_value.__enter__.return_value
    response.status_code = 206
    response.headers = {"Content-Range": "bytes 98-99/100"}
    response.content = b"ab"
    assert d.fetch("x", -2) == (b"ab", 100)
    assert d.fetch("x", 98, 150) == (b"ab", 100)
    with pytest.raises(ValueError):
        d.fetch("x", 95, 150)


@pytest.mark.parametrize("strategy", ["range", "merged", "whole"])
def test_plans(tmp_path, monkeypatch, strategy):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive_file:
        for i in range(10):
            archive_file.writestr(f"00/{i}.jpg", bytes([i]) * 2000)
            archive_file.writestr(f"00/x{i}.jpg", b"gap" * 32)
    blob = stream.getvalue()
    rows = (
        d.entries(blob, "00.zip")
        .filter(~pl.col("id").str.starts_with("x"))
        .with_columns(image_path=pl.col("member_path"))
    )
    limits = {"00.zip": len(blob) + 1} if strategy == "whole" else None
    gap = 4096 if strategy == "merged" else 0
    [plan] = d.plan_acquisition(rows, tmp_path, gap, limits)
    assert len(plan.spans) == (1 if strategy == "merged" else 10)
    assert bool(plan.full_limit) == (strategy == "whole")
    monkeypatch.setattr(d, "DATA", tmp_path)
    fetch = MagicMock(
        side_effect=lambda path, start, end=None: (
            blob[start : None if end is None else end + 1],
            len(blob),
        )
    )
    monkeypatch.setattr(d, "fetch", fetch)
    with pytest.raises(ValueError, match="exceeds"):
        d.download_sample(rows, workers=1, max_transfer_bytes=1)
    fetch.assert_not_called()
    assert d._run_plan(plan, tmp_path) == 10
    assert fetch.call_count == {"range": 10, "merged": 1, "whole": 2}[strategy]
    assert (tmp_path / "00/9.jpg").read_bytes() == bytes([9]) * 2000
    assert not d.plan_acquisition(rows, tmp_path)
    assert not list(tmp_path.glob("*.zip"))


def test_checksum_and_membership(tmp_path):
    sample = tmp_path / "sample_100000.parquet"
    checks = tmp_path / "checksums.json"
    sample.write_bytes(b"changed")
    checks.write_text('{"sample_100000.parquet":"bad"}')
    with pytest.raises(ValueError, match="checksum"):
        d.get_required_archives("sample_100000", tmp_path)
    with pytest.raises(ValueError):
        d.get_required_archives("../sample_100000", tmp_path)
    sample = tmp_path / "sample_1.parquet"
    pl.DataFrame(
        {"id": ["1"], "source_split": ["train"], "internal_split": ["ranking"]}
    ).write_parquet(sample)
    checks.write_text(d.json.dumps({sample.name: d._sha256(sample)}))
    with pytest.raises(ValueError, match="Ineligible"):
        d.get_required_archives("sample_1", tmp_path)
