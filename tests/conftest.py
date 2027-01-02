import pytest
import polars as pl
from PIL import Image


@pytest.fixture
def images(tmp_path):
    keys = list("abcde")
    for i, key in enumerate(keys):
        Image.new("L", (24, 32), i * 50).save(tmp_path / f"{key}.jpg")
    return pl.DataFrame(
        dict(
            id=keys,
            image_path=[k + ".jpg" for k in keys],
            latitude=range(5),
            longitude=range(5),
            country=keys,
            is_image_valid=[True] * 5,
        )
    )
