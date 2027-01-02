"""Equirectangular projection. Zero yaw faces the image center, positive pitch looks up."""

import random
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RenderConfig:
    width: int
    height: int
    horizontal_fov: float
    pitch: float
    num_views: int
    seed: int


def render_views(
    panorama: NDArray[np.uint8], config: RenderConfig, panorama_id: str
) -> list[NDArray[np.uint8]]:
    """Project evenly spaced perspective headings from a 2:1 RGB panorama."""
    validate_parameters(panorama, config)

    yaws = generate_yaws(config.seed, panorama_id, config.num_views)

    rays = generate_camera_rays(config)

    views = []

    for yaw in yaws:
        rotated_rays = rotate_rays(rays, yaw, config.pitch)

        spherical = rays_to_spherical(rotated_rays)

        pixels = spherical_to_pixels(spherical, panorama.shape)

        view = sample_panorama(panorama, pixels)

        views.append(view)

    return views


def validate_parameters(panorama: NDArray[np.uint8], config: RenderConfig) -> None:
    """Validates parameters"""
    if not isinstance(panorama, np.ndarray):
        raise TypeError("Panorama must be a NumPy array.")

    if panorama.ndim != 3:
        raise ValueError("Panorama must have three dimensions.")

    height, width, channels = panorama.shape

    if height <= 0 or width <= 0:
        raise ValueError("Panorama dimensions must be positive.")

    if width != 2 * height:
        raise ValueError("Panorama must have a 2:1 aspect ratio.")

    if channels != 3:
        raise ValueError("Panorama must have three RGB channels.")

    if panorama.dtype != np.uint8:
        raise TypeError("Panorama must have dtype uint8.")

    # Validate render configuration
    if not isinstance(config, RenderConfig):
        raise TypeError("Config must be a RenderConfig instance.")

    if type(config.width) is not int or config.width <= 0:
        raise ValueError("Output width must be a positive integer.")

    if type(config.height) is not int or config.height <= 0:
        raise ValueError("Output height must be a positive integer.")

    if not 0 < config.horizontal_fov < 180:
        raise ValueError("Horizontal FOV must be strictly between 0 and 180 degrees.")

    if not -90 <= config.pitch <= 90:
        raise ValueError("Pitch must be between -90 and 90 degrees.")

    if type(config.num_views) is not int or config.num_views <= 0:
        raise ValueError("Number of views must be a positive integer.")

    if type(config.seed) is not int:
        raise TypeError("Seed must be an integer.")


def generate_yaws(seed: int, panorama_id: str, num_views: int = 4) -> tuple[float, ...]:
    """Derive a reproducible first heading and clockwise offsets in degrees."""
    if type(num_views) is not int or num_views <= 0:
        raise ValueError("Number of views must be a positive integer.")
    yaw = random.Random(f"{seed}:{panorama_id}").random() * 360
    return tuple((yaw + i * 360 / num_views) % 360 for i in range(num_views))


def generate_camera_rays(config: RenderConfig) -> NDArray[np.float32]:
    """Calculates the 3D direction that every output pixel looks toward when the camera is facing forward"""
    width = config.width
    height = config.height
    hfov = np.deg2rad(config.horizontal_fov)

    focal_length = np.float32(width / (2 * np.tan(hfov / 2)))

    u, v = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )

    x = (u + 0.5 - width / 2) / focal_length
    y = (height / 2 - (v + 0.5)) / focal_length
    z = np.ones_like(x)

    rays = np.stack((x, y, z), axis=-1)

    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)

    return rays


def rotate_rays(
    rays: NDArray[np.float32], yaw: float, pitch: float
) -> NDArray[np.float32]:
    """
    Rotates every camera ray to match the desired camera orientation
    - Yaw rotates horizontally around the Y-axis
    - Pitch rotates vertically around the X-axis
    """
    yaw = np.deg2rad(yaw)
    pitch = np.deg2rad(pitch)

    R_yaw = np.array(
        [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]],
        dtype=np.float32,
    )

    R_pitch = np.array(
        [
            [1, 0, 0],
            [0, np.cos(pitch), np.sin(pitch)],
            [0, -np.sin(pitch), np.cos(pitch)],
        ],
        dtype=np.float32,
    )

    R = R_yaw @ R_pitch

    return rays @ R.T


def rays_to_spherical(rays: NDArray[np.float32]) -> NDArray[np.float32]:
    """Converts each rotated 3D direction vector into the two angles that describe its position on a sphere"""
    x = rays[..., 0]
    y = rays[..., 1]
    z = rays[..., 2]

    longitude = np.arctan2(x, z)
    latitude = np.arcsin(np.clip(y, -1.0, 1.0))

    return np.stack((longitude, latitude), axis=-1)


def spherical_to_pixels(
    spherical: NDArray[np.float32], panorama_shape: tuple[int, int, int]
) -> NDArray[np.float32]:
    """Determine where each spherical direction is located within the original equirectangular image"""
    height, width, _ = panorama_shape

    # extract longitude and latitude
    longitude = spherical[..., 0]
    latitude = spherical[..., 1]

    # convert spherical coordinates to panorama pixel coordinates
    u = (longitude / (2 * np.pi) + 0.5) * width - 0.5
    v = (0.5 - latitude / np.pi) * height - 0.5

    return np.stack((u, v), axis=-1).astype(np.float32)


def sample_panorama(
    panorama: NDArray[np.uint8], pixels: NDArray[np.float32]
) -> NDArray[np.uint8]:
    """Retrieve the RGB color corresponding to every calculated panorama coordinate."""
    height, width, _ = panorama.shape

    # extract pixel coordinates and clamp vertically
    u = pixels[..., 0]
    v = np.clip(pixels[..., 1], 0, height - 1)

    # find lower integer coordinates
    u_floor = np.floor(u)
    v_floor = np.floor(v)

    # Calculate fractional distances for interpolation
    du = (u - u_floor)[..., None]
    dv = (v - v_floor)[..., None]

    # find neighboring pixel indices, by wrapping horizontally and clamping vertically
    u0 = u_floor.astype(np.int32) % width
    u1 = (u0 + 1) % width

    v0 = v_floor.astype(np.int32)
    v1 = np.minimum(v0 + 1, height - 1)

    # retrieve the four neighboring RGB values
    top_left = panorama[v0, u0]
    top_right = panorama[v0, u1]
    bottom_left = panorama[v1, u0]
    bottom_right = panorama[v1, u1]

    # interpolate horizontally
    top = (1 - du) * top_left + du * top_right
    bottom = (1 - du) * bottom_left + du * bottom_right

    # interpolate vertically
    result = (1 - dv) * top + dv * bottom

    # convert back to valid RGB values
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)
