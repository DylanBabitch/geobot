from dataclasses import replace

import numpy as np
import pytest

from ml.data import helpers
from ml.geo.projection import (
    RenderConfig,
    generate_camera_rays,
    generate_yaws,
    rays_to_spherical,
    render_views,
    rotate_rays,
    sample_panorama,
)

CONFIG = RenderConfig(
    width=5, height=5, horizontal_fov=90, pitch=0, num_views=4, seed=42
)


def test_compass():
    # Red/green encode circular longitude, blue increases towards the south.
    lon = ((np.arange(360) + 0.5) - 180) * np.pi / 180
    pano = np.empty((180, 360, 3), dtype=np.uint8)
    pano[:, :, 0] = 128 + 120 * np.sin(lon)
    pano[:, :, 1] = 128 + 120 * np.cos(lon)
    pano[:, :, 2] = np.arange(180)[:, None]
    views = helpers.render_views(pano, CONFIG, "compass")
    yaws = generate_yaws(CONFIG.seed, "compass")
    assert len(views) == len(yaws) == 4
    for i, view in enumerate(views):
        angle = np.deg2rad(yaws[0] + i * 90)
        assert view.shape == (5, 5, 3) and view.dtype == np.uint8
        np.testing.assert_allclose(
            view[2, 2],
            [128 + 120 * np.sin(angle), 128 + 120 * np.cos(angle), 90],
            atol=2,
        )
        assert view[0, 2, 2] < view[-1, 2, 2]
    one = render_views(pano, replace(CONFIG, num_views=1), "compass")
    assert len(one) == 1
    np.testing.assert_array_equal(one[0], views[0])
    pitched = render_views(pano, replace(CONFIG, pitch=45), "compass")
    assert abs(int(pitched[0][2, 2, 2]) - 45) <= 1


def test_projection_orientation():
    rays = generate_camera_rays(CONFIG)
    spherical = np.rad2deg(rays_to_spherical(rotate_rays(rays, 90, 0)))
    np.testing.assert_allclose(spherical[2, 2], [90, 0], atol=1e-4)
    assert spherical[2, 0, 0] < 90 < spherical[2, 4, 0]
    assert spherical[0, 2, 1] > 0 > spherical[4, 2, 1]


def test_seam_and_bilinear_interpolation():
    gray = np.array([[0, 20, 40, 60], [100, 120, 140, 160]], dtype=np.uint8)
    pano = np.repeat(gray[..., None], 3, axis=-1)
    coords = np.array(
        [[-0.5, 0.5], [3.5, 0.5], [0.25, 0.75], [0.5, -2], [0.5, 2]], dtype=np.float32
    )
    samples = sample_panorama(pano, coords)
    np.testing.assert_array_equal(samples[:, 0], [80, 80, 80, 10, 110])


@pytest.mark.parametrize(
    "bad", [{"width": 0}, {"num_views": 0}, {"horizontal_fov": 180}, {"pitch": 91}]
)
def test_bad_config(bad):
    with pytest.raises(ValueError):
        render_views(np.zeros((4, 8, 3), dtype=np.uint8), replace(CONFIG, **bad), "a")
