import polars as pl
import polars_h3 as plh3
from sklearn.neighbors import BallTree
import numpy as np

EARTH_RADIUS_KM = 6371.0088

def assign_spatial_blocks(df: pl.DataFrame, resolution: int) -> pl.DataFrame:
    return df.with_columns(plh3.latlng_to_cell("latitude", "longitude", resolution=resolution).alias("spatial_block_id"))

def compute_block_statistics(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by("spatial_block_id").agg(
        num_images=pl.len(),
        num_unique_sequences=pl.col("sequence").n_unique(),
        num_unique_contributors=pl.col("creator_id").drop_nulls().n_unique(),
        num_unique_countries=pl.col("country").n_unique()
    ).with_columns(
        center_lat=plh3.cell_to_lat("spatial_block_id"),
        center_lon=plh3.cell_to_lng("spatial_block_id"),
    )

def find_nearby_images(fitting: pl.DataFrame, holdout: pl.DataFrame, radius_km: float) -> pl.DataFrame:
    if holdout.is_empty():
        raise ValueError("Holdout dataset cannot be empty")

    if fitting.is_empty():
        return fitting.select("id").with_columns(
            pl.lit(None, dtype=pl.Float64)
            .alias("nearest_distance_km")
        )

    fitting_coords = np.radians(fitting.select(["latitude", "longitude"]).to_numpy())
    holdout_coords = np.radians(holdout.select(["latitude", "longitude"]).to_numpy())

    tree = BallTree(holdout_coords, metric="haversine")

    distances, _ = tree.query(fitting_coords, k=1)

    distances_km = distances[:, 0] * EARTH_RADIUS_KM

    return (
        fitting.select("id")
        .with_columns(
            pl.Series("nearest_distance_km", distances_km)
        )
        .filter(
            pl.col("nearest_distance_km") < radius_km
        )
    )

def compute_resolution_statistics(df: pl.DataFrame, resolution: int) -> dict:

    blocked = assign_spatial_blocks(df, resolution)

    blocks = compute_block_statistics(blocked)

    block_stats = blocks.select(
        occupied_blocks=pl.len(),

        mean_images=pl.col("num_images").mean(),

        median_images=pl.col("num_images").median(),

        min_images=pl.col("num_images").min(),

        max_images=pl.col("num_images").max(),

        p95_images=pl.col("num_images").quantile(0.95),

        single_image_blocks=(
            pl.col("num_images") == 1
        ).sum(),

        single_image_blocks_pct=(
            (pl.col("num_images") == 1).mean() * 100
        ),
    ).row(0, named=True)

    sequences = (
        blocked.group_by("sequence")
        .agg(
            num_blocks=pl.col("spatial_block_id").n_unique()
        )
    )

    sequence_stats = sequences.select(
        total_sequences=pl.len(),

        cross_block_sequences=(
            pl.col("num_blocks") > 1
        ).sum(),

        cross_block_sequences_pct=(
            (pl.col("num_blocks") > 1).mean() * 100
        ),

        mean_blocks_per_sequence=pl.col("num_blocks").mean(),

        max_blocks_per_sequence=pl.col("num_blocks").max(),
    ).row(0, named=True)

    return {
        "resolution": resolution,
        **block_stats,
        **sequence_stats,
    }

def compare_resolutions(df: pl.DataFrame,resolutions: tuple[int, ...] = (5, 6, 7)) -> pl.DataFrame:

    results = []

    for resolution in resolutions:
        stats = compute_resolution_statistics(
            df,
            resolution
        )

        results.append(stats)

    return pl.DataFrame(results).sort("resolution")