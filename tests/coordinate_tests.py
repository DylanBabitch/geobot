import pytest
from ml.geo import geo


@pytest.mark.parametrize(
    "lat, lon, expected",
    [
        # valid standard coordinates
        (0.0, 0.0, True),
        (42.5467, -83.2113, True),
        (-33.8688, 151.2093, True),

        # valid exact boundary values
        (90.0, 0.0, True),
        (-90.0, 0.0, True),
        (0.0, 180.0, True),
        (0.0, -180.0, True),
        (90.0, 180.0, True),
        (-90.0, -180.0, True),

        # invalid latitudes (out of bounds)
        (90.0001, 0.0, False),
        (-90.0001, 0.0, False),
        (100.0, 50.0, False),

        # invalid longitudes (out of bounds)
        (0.0, 180.0001, False),
        (0.0, -180.0001, False),
        (45.0, 200.0, False),

        # both invalid
        (95.0, -190.0, False),
    ],
)
def test_validate_coordinate(lat, lon, expected):
    coord = geo.Coordinate(latitude=lat, longitude=lon)
    assert geo.validate_coordinate(coord) is expected
