import json
from pathlib import Path


class SensorMatcher:
    def __init__(self, config_path: Path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        self.target_classes: dict[str, int] = config.get("target_classes", {})
        self.export_gear_map: dict[str, str] = config.get(
            "export_gear_map", config.get("export_folder_map", {})
        )
        self.sensor_serial_map: dict[str, str] = config.get(
            "sensor_serial_map", config.get("bike_bound_sensors", {})
        )

    def resolve(
        self,
        detected_sensor_ids: list[str],
        manifest_gear_name: str | None = None,
    ) -> tuple[str | None, str]:
        """
        Determines (ground_truth_bike, ground_truth_source).
        Priority:
          1. Single unambiguous hardware serial match in `sensor_serial_map`
          2. Manifest gear name match in `export_gear_map`
          3. Otherwise (None, "unlabeled")
        """
        # 1. Check bike-bound ANT+/BLE hardware serials
        matched_bikes = {
            self.sensor_serial_map[sensor_id]
            for sensor_id in detected_sensor_ids
            if sensor_id in self.sensor_serial_map
            and self.sensor_serial_map[sensor_id] in self.target_classes
        }
        if len(matched_bikes) == 1:
            return matched_bikes.pop(), "sensor_serial"

        # 2. Check historical export manifest gear name
        if manifest_gear_name is not None:
            cleaned_gear = manifest_gear_name.strip()
            mapped_bike = self.export_gear_map.get(cleaned_gear)
            if mapped_bike and mapped_bike in self.target_classes:
                return mapped_bike, "manifest_gear"
            if cleaned_gear in self.target_classes:
                return cleaned_gear, "manifest_gear"

        return None, "unlabeled"
