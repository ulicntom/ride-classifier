import json
from pathlib import Path
import sys

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest
from bike_classifier.ingestion.sensor_matcher import SensorMatcher


@pytest.fixture
def sample_config_path(tmp_path: Path) -> Path:
    config_data = {
        "target_classes": {
            "lux_slx": 0,
            "canyon": 1,
            "commute": 2,
        },
        "export_gear_map": {
            "Canyon Lux SLX": "lux_slx",
            "Canyon Endurace": "canyon",
            "Commuter Bike": "commute",
            "Old Inactive Bike": "retired_bike",  # not in target_classes
        },
        "sensor_serial_map": {
            "serial:1001": "lux_slx",
            "serial:1002": "lux_slx",
            "ant:2001": "canyon",
            "serial:3001": "commute",
            "serial:9999": "retired_bike",  # not in target_classes
        },
    }
    cfg_file = tmp_path / "test_config.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(config_data, f)
    return cfg_file


@pytest.fixture
def legacy_config_path(tmp_path: Path) -> Path:
    config_data = {
        "target_classes": {
            "lux_slx": 0,
            "commute": 1,
        },
        "export_folder_map": {
            "Lux Folder": "lux_slx",
        },
        "bike_bound_sensors": {
            "serial:5555": "lux_slx",
        },
    }
    cfg_file = tmp_path / "legacy_config.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(config_data, f)
    return cfg_file


class TestSensorMatcherInitialization:
    """Verifies configuration loading, key fallbacks, and dictionary extraction."""

    def test_init_with_modern_keys(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        assert matcher.target_classes == {"lux_slx": 0, "canyon": 1, "commute": 2}
        assert matcher.export_gear_map["Canyon Lux SLX"] == "lux_slx"
        assert matcher.sensor_serial_map["serial:1001"] == "lux_slx"

    def test_init_with_legacy_keys_fallback(self, legacy_config_path: Path):
        matcher = SensorMatcher(legacy_config_path)
        assert matcher.target_classes == {"lux_slx": 0, "commute": 1}
        assert matcher.export_gear_map["Lux Folder"] == "lux_slx"
        assert matcher.sensor_serial_map["serial:5555"] == "lux_slx"

    def test_init_with_empty_config(self, tmp_path: Path):
        cfg_file = tmp_path / "empty_config.json"
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({}, f)

        matcher = SensorMatcher(cfg_file)
        assert matcher.target_classes == {}
        assert matcher.export_gear_map == {}
        assert matcher.sensor_serial_map == {}


class TestHardwareSensorMatching:
    """Verifies Priority 1: Hardware serial / ANT+ ID matching."""

    def test_single_matching_sensor(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(detected_sensor_ids=["serial:1001"])
        assert bike == "lux_slx"
        assert source == "sensor_serial"

    def test_multiple_sensors_same_bike(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # Both sensors map to "lux_slx"
        bike, source = matcher.resolve(detected_sensor_ids=["serial:1001", "serial:1002"])
        assert bike == "lux_slx"
        assert source == "sensor_serial"

    def test_matching_sensor_with_unknown_sensors(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(
            detected_sensor_ids=["serial:unknown_1", "ant:2001", "serial:unknown_2"]
        )
        assert bike == "canyon"
        assert source == "sensor_serial"

    def test_sensor_mapped_to_non_target_class_ignored(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # serial:9999 maps to 'retired_bike', which is not in target_classes
        bike, source = matcher.resolve(detected_sensor_ids=["serial:9999"])
        assert bike is None
        assert source == "unlabeled"

    def test_hardware_sensor_overrides_conflicting_manifest_gear(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # Sensor says lux_slx, but manifest gear says Commuter Bike
        bike, source = matcher.resolve(
            detected_sensor_ids=["serial:1001"],
            manifest_gear_name="Commuter Bike",
        )
        assert bike == "lux_slx"
        assert source == "sensor_serial"


class TestSensorAmbiguityHandling:
    """Verifies handling when multiple conflicting sensors are attached to an activity."""

    def test_conflicting_sensors_fall_through_to_manifest_gear(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # serial:1001 -> lux_slx, ant:2001 -> canyon
        bike, source = matcher.resolve(
            detected_sensor_ids=["serial:1001", "ant:2001"],
            manifest_gear_name="Commuter Bike",
        )
        # Ambiguous sensors trigger fallback to manifest gear
        assert bike == "commute"
        assert source == "manifest_gear"

    def test_conflicting_sensors_without_manifest_gear_fallback_unlabeled(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(
            detected_sensor_ids=["serial:1001", "ant:2001"],
            manifest_gear_name=None,
        )
        assert bike is None
        assert source == "unlabeled"


class TestManifestGearNameMatching:
    """Verifies Priority 2: Manifest gear name lookup and sanitization."""

    @pytest.mark.parametrize(
        "gear_input,expected_bike",
        [
            ("Canyon Lux SLX", "lux_slx"),
            ("  Canyon Lux SLX  ", "lux_slx"),
            ("Canyon Endurace", "canyon"),
            ("Commuter Bike", "commute"),
        ],
    )
    def test_valid_manifest_gear_mapping(
        self, sample_config_path: Path, gear_input: str, expected_bike: str
    ):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(
            detected_sensor_ids=[],
            manifest_gear_name=gear_input,
        )
        assert bike == expected_bike
        assert source == "manifest_gear"

    def test_direct_target_class_as_manifest_gear(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # 'canyon' is directly in target_classes, even if not explicitly in export_gear_map
        bike, source = matcher.resolve(
            detected_sensor_ids=[],
            manifest_gear_name="canyon",
        )
        assert bike == "canyon"
        assert source == "manifest_gear"

    def test_manifest_gear_mapped_to_non_target_class(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        # Old Inactive Bike -> retired_bike (not in target_classes)
        bike, source = matcher.resolve(
            detected_sensor_ids=[],
            manifest_gear_name="Old Inactive Bike",
        )
        assert bike is None
        assert source == "unlabeled"


class TestUnlabeledFallback:
    """Verifies Priority 3: Fallback to (None, 'unlabeled')."""

    def test_empty_inputs(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(detected_sensor_ids=[], manifest_gear_name=None)
        assert bike is None
        assert source == "unlabeled"

    def test_unknown_sensors_and_unknown_manifest(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(
            detected_sensor_ids=["serial:999999", "ant:888888"],
            manifest_gear_name="Unregistered Brand 5000",
        )
        assert bike is None
        assert source == "unlabeled"

    def test_whitespace_only_manifest_gear(self, sample_config_path: Path):
        matcher = SensorMatcher(sample_config_path)
        bike, source = matcher.resolve(
            detected_sensor_ids=[],
            manifest_gear_name="     ",
        )
        assert bike is None
        assert source == "unlabeled"
