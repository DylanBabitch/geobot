"""Backward-compatible imports for the panorama projection utilities."""

from ml.geo.projection import (
    RenderConfig,
    generate_camera_rays,
    generate_yaws,
    rays_to_spherical,
    render_views,
    rotate_rays,
    sample_panorama,
    spherical_to_pixels,
    validate_parameters,
)

__all__ = [
    "RenderConfig",
    "generate_camera_rays",
    "generate_yaws",
    "rays_to_spherical",
    "render_views",
    "rotate_rays",
    "sample_panorama",
    "spherical_to_pixels",
    "validate_parameters",
]
