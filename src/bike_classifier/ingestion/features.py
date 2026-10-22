import h3
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0
MAX_VALID_STEP_SPEED_MS = 32.0   # 115.2 km/h ceiling filters GPS single-point teleports
MOVING_SPEED_THRESHOLD_MS = 0.8  # 2.88 km/h threshold separates moving from stopped
H3_SAMPLE_STEP_M = 15.0          # Sample 1 coordinate every 15 meters before H3 hashing


def extract_features_from_trajectory(
    points: np.ndarray,
    h3_resolution: int = 9,
) -> tuple[list[float], list[str]]:
    """
    Computes 8 kinematic summary floats and a list of H3 Resolution 9 cells.

    Input `points`: float64 array of shape (N, 4) -> [timestamp_s, lat, lon, altitude_m]

    Returns:
      kinematic_8d: [
          0: distance_km,
          1: moving_duration_s,
          2: avg_moving_speed_kmh,
          3: max_speed_kmh,
          4: elevation_gain_m,
          5: elevation_relief_m,
          6: moving_ratio,
          7: climb_rate_m_per_km
      ]
      h3_cells_res9: Deduplicated list of H3 cell strings in visitation order.
    """
    timestamps = points[:, 0]
    lats = points[:, 1]
    lons = points[:, 2]
    altitudes = points[:, 3]

    # 1. Haversine step distances (meters) and time deltas (seconds)
    lat1, lon1 = np.radians(lats[:-1]), np.radians(lons[:-1])
    lat2, lon2 = np.radians(lats[1:]), np.radians(lons[1:])
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    step_dist_m = EARTH_RADIUS_M * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    dt_s = np.maximum(timestamps[1:] - timestamps[:-1], 1e-3)

    raw_step_speed_ms = step_dist_m / dt_s

    # Zero out GPS teleport spikes where implied speed exceeds 32 m/s (115.2 km/h)
    spike_mask = raw_step_speed_ms > MAX_VALID_STEP_SPEED_MS
    step_dist_m = np.where(spike_mask, 0.0, step_dist_m)
    step_speed_ms = np.where(spike_mask, 0.0, raw_step_speed_ms)

    # 2. Distance, duration, and moving ratio
    distance_m = float(np.sum(step_dist_m))
    distance_km = max(distance_m / 1000.0, 0.001)

    elapsed_duration_s = max(float(timestamps[-1] - timestamps[0]), 1.0)
    # Cap gaps longer than 300s when summing moving time so mid-ride pauses do not inflate moving_duration_s
    moving_mask = (step_speed_ms >= MOVING_SPEED_THRESHOLD_MS) & (dt_s <= 300.0)
    moving_duration_s = float(np.sum(dt_s[moving_mask]))
    moving_ratio = float(np.clip(moving_duration_s / elapsed_duration_s, 0.0, 1.0))

    # 3. Average moving speed and spike-filtered max speed (km/h)
    if moving_duration_s > 0.0:
        avg_moving_speed_kmh = float((distance_m / moving_duration_s) * 3.6)
    else:
        avg_moving_speed_kmh = 0.0

    moving_speeds_kmh = step_speed_ms[moving_mask] * 3.6
    if len(moving_speeds_kmh) >= 3:
        rolling_speed = np.convolve(moving_speeds_kmh, np.ones(3) / 3.0, mode="valid")
        max_speed_kmh = float(np.percentile(rolling_speed, 99))
    elif len(moving_speeds_kmh) > 0:
        max_speed_kmh = float(np.max(moving_speeds_kmh))
    else:
        max_speed_kmh = 0.0

    # 4. Elevation gain, elevation relief, and vertical climbing rate
    # Smooth altitude with a 7-point rolling median + mean to unify GPX and barometric FIT elevation
    alt_series = pd.Series(altitudes)
    smooth_alt = (
        alt_series.rolling(window=7, center=True, min_periods=1)
        .median()
        .rolling(window=5, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )
    d_alt = np.diff(smooth_alt)
    # Ignore sub-0.15m barometric jitter per step
    elevation_gain_m = float(np.sum(d_alt[d_alt > 0.15]))
    elevation_relief_m = float(np.max(smooth_alt) - np.min(smooth_alt))
    climb_rate_m_per_km = float(elevation_gain_m / distance_km)

    kinematic_8d = [
        round(distance_km, 4),
        round(moving_duration_s, 2),
        round(avg_moving_speed_kmh, 4),
        round(max_speed_kmh, 4),
        round(elevation_gain_m, 2),
        round(elevation_relief_m, 2),
        round(moving_ratio, 4),
        round(climb_rate_m_per_km, 4),
    ]

    # 5. Downsample trajectory every 15 meters along cumulative distance before H3 lookup
    cum_dist = np.concatenate([[0.0], np.cumsum(step_dist_m)])
    sample_targets = np.arange(0.0, distance_m + H3_SAMPLE_STEP_M, H3_SAMPLE_STEP_M)
    sample_indices = np.unique(np.searchsorted(cum_dist, sample_targets, side="left"))
    sample_indices = np.clip(sample_indices, 0, len(points) - 1)

    visited_cells: list[str] = [
        h3.latlng_to_cell(float(lats[idx]), float(lons[idx]), h3_resolution)
        for idx in sample_indices
    ]
    # Deduplicate while preserving trajectory visitation order
    h3_cells_res9 = list(dict.fromkeys(visited_cells))

    return kinematic_8d, h3_cells_res9
