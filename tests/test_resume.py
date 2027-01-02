import pytest
import polars as pl
from ml.data.resume import Results


def test_resume(images, tmp_path):
    path = tmp_path / "source.parquet"
    images.write_parquet(path)
    folder = tmp_path / "out"
    state = Results(folder, path, {})
    state.append(images.head(2))
    (folder / "000001.part").write_bytes(b"partial")
    with pytest.raises(ValueError):
        state.finish()
    with pytest.raises(ValueError):
        Results(folder, path, dict(model="other"))
    resumed = Results(folder, path, {})
    with pytest.raises(ValueError):
        resumed.append(images)
    resumed.append(images.tail(3))
    resumed.finish()
    assert pl.read_parquet(folder / "*.parquet").equals(images)
