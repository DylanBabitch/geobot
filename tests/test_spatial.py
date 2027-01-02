import polars as pl
from ml.data.spatial import find_nearby_images
from ml.eval.scoring import calculate_haversine, Coordinate


def test_sphere():
    df = pl.DataFrame(
        dict(
            id=list("abcde"),
            latitude=[0.0, 0.001, 0.02, 0.0, 89.999],
            longitude=[0.0, 0.0, 0.0, 179.999, 0.0],
        )
    )
    hold = pl.DataFrame(
        dict(latitude=[0.0, 0.0, 89.999], longitude=[0.0, -179.999, 180.0])
    )
    assert set(find_nearby_images(df, hold, 1)["id"]) == set("abde")
    assert 111 < calculate_haversine(Coordinate(0, 0), Coordinate(1, 0)) < 112
