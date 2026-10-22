import gzip
import io
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pytest

from bike_classifier.ingestion.parsers import (
    IGNORED_DEVICE_TYPES,
    MIN_VALID_GPS_POINTS,
    SEMICIRCLE_TO_DEG,
    InsufficientGpsDataError,
    ParsedTrajectory,
    TrajectoryParser,
)


@pytest.fixture
def parser(tmp_path: Path) -> TrajectoryParser:
    return TrajectoryParser(trajectories_dir=tmp_path / "trajectories")


def generate_valid_points_list(count: int = 15, base_time: float = 1700000000.0) -> list[list[float]]:
    """Generates a list of [timestamp, lat, lon, alt] with valid coordinates."""
    return [
        [
            base_time + i * 5.0,
            49.8175 + i * 0.001,
            18.2618 + i * 0.001,
            250.0 + i * 1.5,
        ]
        for i in range(count)
    ]


def build_gpx_xml(trkpts: list[tuple[float, float, float | None, str | None]]) -> str:
    """Helper to generate GPX XML text from (lat, lon, ele, iso_time) tuples."""
    xml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="TestGenerator" xmlns="http://www.topografix.com/GPX/1/1">',
        "  <trk>",
        "    <name>Test Ride</name>",
        "    <trkseg>",
    ]
    for lat, lon, ele, iso_time in trkpts:
        xml_lines.append(f'      <trkpt lat="{lat}" lon="{lon}">')
        if ele is not None:
            xml_lines.append(f"        <ele>{ele}</ele>")
        if iso_time is not None:
            xml_lines.append(f"        <time>{iso_time}</time>")
        xml_lines.append("      </trkpt>")
    xml_lines.extend(["    </trkseg>", "  </trk>", "</gpx>"])
    return "\n".join(xml_lines)


class TestSemicircleConversion:
    """Verifies semicircle to degree mathematical conversions."""

    def test_semicircle_constant(self):
        expected = 180.0 / (2**31)
        assert SEMICIRCLE_TO_DEG == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize(
        "semicircles,expected_degrees",
        [
            (0, 0.0),
            (2**30, 90.0),
            (-(2**30), -90.0),
            (2**31 - 1, 180.0 * (2**31 - 1) / (2**31)),
        ],
    )
    def test_semicircle_conversion_values(self, semicircles: int, expected_degrees: float):
        result = float(semicircles) * SEMICIRCLE_TO_DEG
        assert result == pytest.approx(expected_degrees, rel=1e-7)


class TestActivityIdComputation:
    """Verifies deterministic SHA-256 ID calculation."""

    def test_compute_activity_id_deterministic(self, tmp_path: Path):
        file_path = tmp_path / "activity.fit"
        file_path.write_bytes(b"FIT_SAMPLE_PAYLOAD_CHUNK_12345")

        id1 = TrajectoryParser.compute_activity_id(file_path)
        id2 = TrajectoryParser.compute_activity_id(file_path)
        assert id1 == id2
        assert len(id1) == 16

    def test_compute_activity_id_changes_on_content_change(self, tmp_path: Path):
        file1 = tmp_path / "act1.fit"
        file2 = tmp_path / "act2.fit"
        file1.write_bytes(b"DATA_A")
        file2.write_bytes(b"DATA_B")

        assert TrajectoryParser.compute_activity_id(file1) != TrajectoryParser.compute_activity_id(file2)


class TestFormatDetection:
    """Verifies file extension parsing and compression detection."""

    @pytest.mark.parametrize(
        "filename,expected_format,expected_is_gz",
        [
            ("ride.fit", "fit", False),
            ("ride.FIT", "fit", False),
            ("ride.fit.gz", "fit", True),
            ("ride.FIT.GZ", "fit", True),
            ("track.gpx", "gpx", False),
            ("track.GPX", "gpx", False),
            ("track.gpx.gz", "gpx", True),
            ("track.GPX.GZ", "gpx", True),
        ],
    )
    def test_detect_format_valid(self, filename: str, expected_format: str, expected_is_gz: bool):
        fmt, is_gz = TrajectoryParser._detect_format(Path(filename))
        assert fmt == expected_format
        assert is_gz is expected_is_gz

    @pytest.mark.parametrize("filename", ["ride.tcx", "data.json", "track.csv", "archive.fit.tar"])
    def test_detect_format_unsupported_raises(self, filename: str):
        with pytest.raises(ValueError, match="Unsupported activity file extension"):
            TrajectoryParser._detect_format(Path(filename))


class TestCleanAndSortPoints:
    """Verifies GPS point cleaning, coordinate boundary filtering, deduplication, and elevation interpolation."""

    def test_happy_path(self, parser: TrajectoryParser):
        raw = generate_valid_points_list(15)
        arr = parser._clean_and_sort_points(raw, Path("test.gpx"))
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (15, 4)
        assert np.all(np.diff(arr[:, 0]) > 0)  # Chronologically sorted

    def test_insufficient_raw_points_raises(self, parser: TrajectoryParser):
        raw = generate_valid_points_list(MIN_VALID_GPS_POINTS - 1)
        with pytest.raises(InsufficientGpsDataError, match="has only .* raw GPS records"):
            parser._clean_and_sort_points(raw, Path("short.gpx"))

    def test_coordinate_filtering_removes_invalid_wgs84(self, parser: TrajectoryParser):
        valid = generate_valid_points_list(12)
        invalid = [
            [1700000000.0, 95.0, 18.0, 100.0],    # lat > 90
            [1700000001.0, -91.0, 18.0, 100.0],   # lat < -90
            [1700000002.0, 50.0, 185.0, 100.0],   # lon > 180
            [1700000003.0, 50.0, -185.0, 100.0],  # lon < -180
            [1700000004.0, 0.00001, 0.00001, 0.0],# Null Island (0, 0)
            [1700000005.0, np.nan, 18.0, 100.0],  # NaN lat
        ]
        arr = parser._clean_and_sort_points(valid + invalid, Path("test.gpx"))
        # Invalid records filtered out, leaving exactly valid 12 records
        assert len(arr) == 12

    def test_filtering_below_threshold_raises(self, parser: TrajectoryParser):
        valid = generate_valid_points_list(8)
        null_island = [[1700000000.0 + i, 0.0, 0.0, 0.0] for i in range(5)]
        with pytest.raises(InsufficientGpsDataError, match="fewer than .* valid coordinates after filtering"):
            parser._clean_and_sort_points(valid + null_island, Path("test.gpx"))

    def test_timestamp_deduplication(self, parser: TrajectoryParser):
        valid = generate_valid_points_list(12)
        # Duplicate timestamp for first record
        dup_record = [valid[0][0], valid[0][1] + 0.0001, valid[0][2], 250.0]
        records = [valid[0], dup_record] + valid[1:]
        arr = parser._clean_and_sort_points(records, Path("test.gpx"))
        assert len(arr) == 12

    def test_timestamp_deduplication_below_threshold_raises(self, parser: TrajectoryParser):
        # 12 records but all having the same timestamp
        same_ts_records = [[1700000000.0, 50.0 + i * 0.001, 18.0, 100.0] for i in range(12)]
        with pytest.raises(InsufficientGpsDataError, match="fewer than .* unique timestamps"):
            parser._clean_and_sort_points(same_ts_records, Path("test.gpx"))

    def test_elevation_interpolation_with_internal_nans(self, parser: TrajectoryParser):
        raw = generate_valid_points_list(10)
        # Introduce NaNs in altitude at indices 3 and 4
        # index 2 has alt 253.0, index 5 has alt 257.5
        raw[3][3] = np.nan
        raw[4][3] = np.nan
        arr = parser._clean_and_sort_points(raw, Path("test.gpx"))

        assert not np.any(np.isnan(arr[:, 3]))
        assert arr[3, 3] == pytest.approx(254.5, abs=1e-3)
        assert arr[4, 3] == pytest.approx(256.0, abs=1e-3)

    def test_elevation_completely_absent_defaults_to_zero(self, parser: TrajectoryParser):
        raw = generate_valid_points_list(10)
        for r in raw:
            r[3] = np.nan

        arr = parser._clean_and_sort_points(raw, Path("test.gpx"))
        assert np.all(arr[:, 3] == 0.0)


class TestGpxParsing:
    """Verifies GPX XML parsing, namespace handling, gzip support, and malformed XML handling."""

    def test_parse_valid_gpx(self, parser: TrajectoryParser, tmp_path: Path):
        data = [
            (49.8 + i * 0.001, 18.2 + i * 0.001, 200.0 + i * 2.0, f"2026-10-20T10:00:{i:02d}Z")
            for i in range(15)
        ]
        xml_content = build_gpx_xml(data)
        gpx_path = tmp_path / "valid.gpx"
        gpx_path.write_text(xml_content, encoding="utf-8")

        trajectory = parser.parse_and_save(gpx_path)
        assert trajectory.source_format == "gpx"
        assert len(trajectory.points) == 15
        assert trajectory.has_power_stream is False
        assert trajectory.has_hr_stream is False
        assert trajectory.detected_sensor_ids == []
        assert trajectory.parquet_path.exists()

    def test_parse_gzipped_gpx(self, parser: TrajectoryParser, tmp_path: Path):
        data = [
            (49.8 + i * 0.001, 18.2 + i * 0.001, 200.0 + i * 2.0, f"2026-10-20T10:00:{i:02d}Z")
            for i in range(15)
        ]
        xml_content = build_gpx_xml(data)
        gz_path = tmp_path / "compressed.gpx.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as f:
            f.write(xml_content)

        trajectory = parser.parse_and_save(gz_path)
        assert trajectory.source_format == "gpx"
        assert len(trajectory.points) == 15

    def test_parse_malformed_gpx_raises_insufficient_gps_data_error(
        self, parser: TrajectoryParser, tmp_path: Path
    ):
        broken_path = tmp_path / "broken.gpx"
        broken_path.write_text("<gpx><trk><trkseg><trkpt lat='49.8'>broken", encoding="utf-8")

        with pytest.raises(InsufficientGpsDataError, match="Malformed GPX XML"):
            parser.parse_and_save(broken_path)


class TestFitParsing:
    """Verifies FIT stream parsing, device ID extraction, sensor streams, and semicircle math."""

    def _create_mock_fit_frame(self, name: str, fields: dict):
        frame = MagicMock()
        frame.name = name
        # Emulate get_value fallback behavior
        frame.get_value.side_effect = lambda key, fallback=None: fields.get(key, fallback)
        return frame

    def test_fit_device_extraction_and_stream_flags(self, parser: TrajectoryParser, tmp_path: Path):
        # Build mock frames
        frames = [
            # Frame 1: Valid ANT+ serial
            self._create_mock_fit_frame(
                "device_info",
                {
                    "source_type": "antplus",
                    "device_type": "bike_power",
                    "serial_number": 987654,
                },
            ),
            # Frame 2: BLE sensor with ant_device_number
            self._create_mock_fit_frame(
                "device_info",
                {
                    "source_type": "bluetooth_low_energy",
                    "device_type": "cadence",
                    "ant_device_number": 1234,
                },
            ),
            # Frame 3: Ignored device type (heart_rate)
            self._create_mock_fit_frame(
                "device_info",
                {
                    "source_type": "antplus",
                    "device_type": "heart_rate",
                    "serial_number": 111111,
                },
            ),
            # Frame 4: Unsupported source_type
            self._create_mock_fit_frame(
                "device_info",
                {
                    "source_type": "local",
                    "device_type": "bike_power",
                    "serial_number": 222222,
                },
            ),
        ]

        # 12 Record frames with GPS, power (>10W), and HR (>30bpm)
        from datetime import datetime, timezone
        for i in range(12):
            ts = datetime(2026, 10, 20, 10, 0, i, tzinfo=timezone.utc)
            # 49.8 deg in semicircles
            lat_sc = int(49.8 * (2**31) / 180.0) + i * 100
            lon_sc = int(18.2 * (2**31) / 180.0) + i * 100
            frames.append(
                self._create_mock_fit_frame(
                    "record",
                    {
                        "timestamp": ts,
                        "position_lat": lat_sc,
                        "position_long": lon_sc,
                        "enhanced_altitude": 250.0 + i,
                        "altitude": 240.0,
                        "power": 180,  # > 10W -> has_power = True
                        "heart_rate": 145,  # > 30bpm -> has_hr = True
                    },
                )
            )

        fit_file = tmp_path / "mock.fit"
        fit_file.write_bytes(b"DUMMY_FIT_BYTES")

        # Patch fitdecode.FitReader to yield our mock frames
        mock_fit_reader = MagicMock()
        mock_fit_reader.__enter__.return_value = frames
        mock_fit_reader.__exit__.return_value = None

        with patch("fitdecode.FitReader", return_value=mock_fit_reader):
            with patch("fitdecode.FitDataMessage", (MagicMock, type(frames[0]))):
                trajectory = parser.parse_and_save(fit_file)

        assert trajectory.source_format == "fit"
        assert trajectory.has_power_stream is True
        assert trajectory.has_hr_stream is True
        assert trajectory.detected_sensor_ids == ["ant:1234", "serial:987654"]
        assert len(trajectory.points) == 12

    def test_fit_altitude_fallback(self, parser: TrajectoryParser, tmp_path: Path):
        """When enhanced_altitude is None, fallback to standard altitude."""
        from datetime import datetime, timezone
        frames = []
        for i in range(12):
            ts = datetime(2026, 10, 20, 10, 0, i, tzinfo=timezone.utc)
            lat_sc = int(49.8 * (2**31) / 180.0) + i * 100
            lon_sc = int(18.2 * (2**31) / 180.0) + i * 100
            frames.append(
                self._create_mock_fit_frame(
                    "record",
                    {
                        "timestamp": ts,
                        "position_lat": lat_sc,
                        "position_long": lon_sc,
                        "enhanced_altitude": None,
                        "altitude": 312.5,
                        "power": 0,
                        "heart_rate": 0,
                    },
                )
            )

        fit_file = tmp_path / "alt_fallback.fit"
        fit_file.write_bytes(b"DUMMY_FIT_BYTES")

        mock_fit_reader = MagicMock()
        mock_fit_reader.__enter__.return_value = frames
        mock_fit_reader.__exit__.return_value = None

        with patch("fitdecode.FitReader", return_value=mock_fit_reader):
            with patch("fitdecode.FitDataMessage", (MagicMock, type(frames[0]))):
                trajectory = parser.parse_and_save(fit_file)

        assert trajectory.points[0, 3] == pytest.approx(312.5)
        assert trajectory.has_power_stream is False
        assert trajectory.has_hr_stream is False


class TestTrajectoryParserIntegration:
    """Verifies end-to-end parquet creation and schema consistency."""

    def test_parquet_file_created_and_readable(self, parser: TrajectoryParser, tmp_path: Path):
        data = [
            (49.8 + i * 0.001, 18.2 + i * 0.001, 200.0 + i, f"2026-10-20T10:00:{i:02d}Z")
            for i in range(15)
        ]
        gpx_path = tmp_path / "test_ride.gpx"
        gpx_path.write_text(build_gpx_xml(data), encoding="utf-8")

        trajectory = parser.parse_and_save(gpx_path, explicit_activity_id="custom_act_123")
        assert trajectory.activity_id == "custom_act_123"
        assert trajectory.parquet_path.name == "custom_act_123.parquet"
        assert trajectory.parquet_path.exists()

        df = pd.read_parquet(trajectory.parquet_path)
        assert list(df.columns) == ["timestamp_s", "lat", "lon", "altitude_m"]
        assert len(df) == 15
        assert np.allclose(df["lat"].values, trajectory.points[:, 1])
