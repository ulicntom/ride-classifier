from pathlib import Path
import sys

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import h3
import numpy as np
import pytest

from bike_classifier.ingestion.features import (
    EARTH_RADIUS_M,
    H3_SAMPLE_STEP_M,
    MAX_VALID_STEP_SPEED_MS,
    MOVING_SPEED_THRESHOLD_MS,
    extract_features_from_trajectory,
)


def create_straight_trajectory(
    num_points: int = 100,
    speed_ms: float = 10.0,
    start_lat: float = 50.0,
    start_lon: float = 14.0,
    dt_per_step: float = 1.0,
    climb_per_step: float = 0.0,
) -> np.ndarray:
    """Creates a synthetic trajectory with constant speed moving northward."""
    # 1 degree latitude ~ 111,195 meters
    m_per_deg_lat = (2.0 * np.pi * EARTH_RADIUS_M) / 360.0
    lat_step = (speed_ms * dt_per_step) / m_per_deg_lat

    points = np.zeros((num_points, 4), dtype=np.float64)
    for i in range(num_points):
        points[i, 0] = 1700000000.0 + i * dt_per_step  # timestamp_s
        points[i, 1] = start_lat + i * lat_step        # lat
        points[i, 2] = start_lon                       # lon
        points[i, 3] = 200.0 + i * climb_per_step      # altitude_m

    return points


class TestHaversineAndDistanceCalculations:
    """Verifies Haversine formula distance and speed calculation accuracy."""

    def test_known_one_degree_latitude_distance(self):
        # 1 degree of latitude difference along prime meridian
        t0 = 1700000000.0
        # 2 points separated by 1 degree latitude, 10,000 seconds
        points = np.array([
            [t0, 0.0, 0.0, 100.0],
            [t0 + 10000.0, 1.0, 0.0, 100.0],
        ], dtype=np.float64)

        kinematics, _ = extract_features_from_trajectory(points)
        distance_km = kinematics[0]

        expected_m = EARTH_RADIUS_M * np.radians(1.0)
        expected_km = expected_m / 1000.0

        assert distance_km == pytest.approx(expected_km, rel=1e-3)

    def test_stationary_trajectory_clamped_distance(self):
        # Points identical in space, only time moves forward
        t0 = 1700000000.0
        points = np.array([
            [t0 + i, 50.0, 14.0, 200.0] for i in range(20)
        ], dtype=np.float64)

        kinematics, _ = extract_features_from_trajectory(points)
        distance_km = kinematics[0]
        moving_duration_s = kinematics[1]
        moving_ratio = kinematics[6]

        assert distance_km == 0.001  # Clamped minimum to avoid division by zero
        assert moving_duration_s == 0.0
        assert moving_ratio == 0.0


class TestGpsTeleportSpikeFiltering:
    """Verifies rejection of GPS spikes (> 32 m/s / 115.2 km/h)."""

    def test_single_point_teleport_spike_is_zeroed_out(self):
        # 50 points at 10 m/s (36 km/h)
        normal_traj = create_straight_trajectory(num_points=50, speed_ms=10.0, dt_per_step=1.0)

        kin_normal, _ = extract_features_from_trajectory(normal_traj)
        normal_distance = kin_normal[0]
        normal_max_speed = kin_normal[3]

        # Inject teleport spike at index 25: jump 2000 meters in 1 second (2000 m/s >> 32 m/s)
        spiked_traj = normal_traj.copy()
        m_per_deg_lat = (2.0 * np.pi * EARTH_RADIUS_M) / 360.0
        jump_lat = 2000.0 / m_per_deg_lat
        spiked_traj[25, 1] += jump_lat

        kin_spiked, _ = extract_features_from_trajectory(spiked_traj)
        spiked_distance = kin_spiked[0]
        spiked_max_speed = kin_spiked[3]

        # Teleport step is zeroed out: total distance and max speed must NOT surge
        assert spiked_distance <= normal_distance
        assert spiked_max_speed <= MAX_VALID_STEP_SPEED_MS * 3.6 + 1.0
        assert spiked_max_speed < 100.0  # Much less than the 7200 km/h teleport


class TestMovingSpeedAndDuration:
    """Verifies moving threshold, gap capping (>300s), and speed metrics."""

    def test_sub_threshold_moving_speed(self):
        # 0.5 m/s is below MOVING_SPEED_THRESHOLD_MS (0.8 m/s = 2.88 km/h)
        slow_traj = create_straight_trajectory(num_points=30, speed_ms=0.5, dt_per_step=1.0)
        kinematics, _ = extract_features_from_trajectory(slow_traj)

        moving_duration_s = kinematics[1]
        avg_moving_speed_kmh = kinematics[2]
        max_speed_kmh = kinematics[3]

        assert moving_duration_s == 0.0
        assert avg_moving_speed_kmh == 0.0
        assert max_speed_kmh == 0.0

    def test_pause_gap_longer_than_300s_not_counted_as_moving(self):
        # Normal moving points, then a 600s gap with tiny distance
        points = [
            [1700000000.0 + i, 50.0 + i * 0.0001, 14.0, 200.0] for i in range(10)
        ]
        # Add point after 600 seconds with large distance step but implied speed 1.0 m/s
        # dt = 600s > 300s threshold
        t_gap = points[-1][0] + 600.0
        m_per_deg_lat = (2.0 * np.pi * EARTH_RADIUS_M) / 360.0
        lat_step = (1.0 * 600.0) / m_per_deg_lat
        points.append([t_gap, points[-1][1] + lat_step, 14.0, 200.0])

        traj = np.array(points, dtype=np.float64)
        kinematics, _ = extract_features_from_trajectory(traj)

        moving_duration = kinematics[1]
        elapsed_duration = traj[-1, 0] - traj[0, 0]

        # The 600s gap must not be added to moving duration
        assert moving_duration < 300.0
        assert kinematics[6] < 0.1  # moving_ratio is small


class TestSpeedCalculationsRollingAverage:
    """Verifies 3-point rolling average smoothing for max speed."""

    def test_rolling_average_filters_single_step_speed_peak(self):
        # Trajectory with 20 points at 10 m/s (36 km/h)
        traj = create_straight_trajectory(num_points=20, speed_ms=10.0, dt_per_step=1.0)
        # Introduce a 1-step higher speed (25 m/s, under 32 m/s ceiling)
        # Step from index 9 to index 10: 25 meters in 1 second
        m_per_deg_lat = (2.0 * np.pi * EARTH_RADIUS_M) / 360.0
        extra_lat = 15.0 / m_per_deg_lat
        traj[10:, 1] += extra_lat

        kinematics, _ = extract_features_from_trajectory(traj)
        max_speed_kmh = kinematics[3]

        # 25 m/s = 90 km/h. But 3-point rolling average with (36 + 90 + 36)/3 = 54 km/h
        # Max speed should be smoothed below the raw 90 km/h spike
        assert max_speed_kmh < 90.0

    def test_short_trajectory_moving_speeds_fallback(self):
        # 3 points -> 2 steps (fewer than 3 moving speed steps)
        traj = create_straight_trajectory(num_points=3, speed_ms=10.0, dt_per_step=1.0)
        kinematics, _ = extract_features_from_trajectory(traj)
        max_speed = kinematics[3]
        # Should fallback to np.max(moving_speeds_kmh) ~ 36 km/h
        assert max_speed == pytest.approx(36.0, rel=1e-2)


class TestElevationDenoisingAndRelief:
    """Verifies 7-point median + 5-point mean elevation smoothing and relief calculation."""

    def test_sub_015m_barometric_jitter_filtered_out(self):
        # Flat trajectory with +- 0.05m jitter
        num_points = 50
        traj = create_straight_trajectory(num_points=num_points, speed_ms=5.0)
        np.random.seed(42)
        jitter = np.sin(np.linspace(0, 10 * np.pi, num_points)) * 0.05
        traj[:, 3] = 200.0 + jitter

        kinematics, _ = extract_features_from_trajectory(traj)
        elevation_gain_m = kinematics[4]

        # Denoised elevation gain should ignore sub-0.15m oscillations
        assert elevation_gain_m == 0.0

    def test_significant_elevation_gain_and_relief(self):
        # Constant climb: 1m per step for 50 steps = 50m climb
        num_points = 50
        traj = create_straight_trajectory(num_points=num_points, speed_ms=5.0, climb_per_step=1.0)
        kinematics, _ = extract_features_from_trajectory(traj)

        elevation_gain_m = kinematics[4]
        elevation_relief_m = kinematics[5]
        climb_rate = kinematics[7]

        assert elevation_gain_m > 40.0
        assert elevation_relief_m > 40.0
        assert climb_rate > 0.0


class TestH3CellExtraction:
    """Verifies H3 cell resolution, downsampling every 15 meters, and sequence deduplication."""

    def test_h3_cells_resolution_and_order(self):
        # 1 km straight ride: 100 points, 10 m/s
        traj = create_straight_trajectory(num_points=100, speed_ms=10.0, dt_per_step=1.0)
        _, h3_cells = extract_features_from_trajectory(traj, h3_resolution=9)

        assert len(h3_cells) > 0
        # Check validity and resolution of each cell
        for cell in h3_cells:
            assert h3.is_valid_cell(cell)
            assert h3.get_resolution(cell) == 9

        # Verify no consecutive or repeated duplicate cells (dict.fromkeys deduplication)
        assert len(h3_cells) == len(set(h3_cells))

    def test_h3_custom_resolution(self):
        traj = create_straight_trajectory(num_points=50, speed_ms=10.0, dt_per_step=1.0)
        _, h3_cells = extract_features_from_trajectory(traj, h3_resolution=7)

        for cell in h3_cells:
            assert h3.get_resolution(cell) == 7


class TestKinematicVectorContract:
    """Verifies schema conformance of kinematic_8d."""

    def test_output_vector_length_and_types(self):
        traj = create_straight_trajectory(num_points=20, speed_ms=8.0)
        kinematics, h3_cells = extract_features_from_trajectory(traj)

        assert isinstance(kinematics, list)
        assert len(kinematics) == 8
        assert all(isinstance(val, float) for val in kinematics)

        # Vector element contracts:
        # 0: distance_km >= 0
        assert kinematics[0] >= 0.0
        # 1: moving_duration_s >= 0
        assert kinematics[1] >= 0.0
        # 2: avg_moving_speed_kmh >= 0
        assert kinematics[2] >= 0.0
        # 3: max_speed_kmh >= 0
        assert kinematics[3] >= 0.0
        # 4: elevation_gain_m >= 0
        assert kinematics[4] >= 0.0
        # 5: elevation_relief_m >= 0
        assert kinematics[5] >= 0.0
        # 6: 0.0 <= moving_ratio <= 1.0
        assert 0.0 <= kinematics[6] <= 1.0
        # 7: climb_rate_m_per_km >= 0
        assert kinematics[7] >= 0.0
