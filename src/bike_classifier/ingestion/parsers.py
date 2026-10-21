import gzip
import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import fitdecode
import numpy as np
import pandas as pd

SEMICIRCLE_TO_DEG = 180.0 / (2**31)
MIN_VALID_GPS_POINTS = 10

# Ignore rider-worn sensors and internal head-unit channels when extracting hardware IDs
IGNORED_DEVICE_TYPES = {
    "heart_rate",
    "gps",
    "barometric_pressure",
    "bike_light",
    "fitness_equipment",
}


class InsufficientGpsDataError(ValueError):
    """Raised when an activity file is stationary (indoor) or has fewer than 10 GPS points."""


@dataclass(slots=True)
class ParsedTrajectory:
    activity_id: str
    source_format: str
    start_time_unix: float
    raw_file_path: Path
    parquet_path: Path
    points: np.ndarray  # Shape (N, 4), float64: [timestamp_s, lat, lon, altitude_m]
    detected_sensor_ids: list[str]
    has_power_stream: bool
    has_hr_stream: bool


class TrajectoryParser:
    def __init__(self, trajectories_dir: Path):
        self.trajectories_dir = trajectories_dir
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_activity_id(file_path: Path) -> str:
        """Generates a deterministic 16-character ID from the raw file SHA-256 digest."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    @staticmethod
    def _detect_format(file_path: Path) -> tuple[str, bool]:
        """Returns (format_name, is_gzipped) for .fit, .gpx, .fit.gz, and .gpx.gz files."""
        suffixes = [s.lower() for s in file_path.suffixes]
        is_gz = suffixes[-1] == ".gz" if suffixes else False
        base_ext = suffixes[-2] if (is_gz and len(suffixes) >= 2) else (suffixes[-1] if suffixes else "")

        if base_ext == ".fit":
            return "fit", is_gz
        if base_ext == ".gpx":
            return "gpx", is_gz
        raise ValueError(f"Unsupported activity file extension: {file_path.name}")

    def parse_and_save(
        self,
        raw_file_path: Path,
        explicit_activity_id: str | None = None,
    ) -> ParsedTrajectory:
        source_format, is_gz = self._detect_format(raw_file_path)
        activity_id = explicit_activity_id or self.compute_activity_id(raw_file_path)

        if source_format == "fit":
            raw_points, sensor_ids, has_pwr, has_hr = self._parse_fit(raw_file_path, is_gz)
        else:
            raw_points = self._parse_gpx(raw_file_path, is_gz)
            sensor_ids, has_pwr, has_hr = [], False, False

        cleaned_points = self._clean_and_sort_points(raw_points, raw_file_path)
        parquet_path = self.trajectories_dir / f"{activity_id}.parquet"

        df = pd.DataFrame(
            cleaned_points,
            columns=["timestamp_s", "lat", "lon", "altitude_m"],
        )
        df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)

        return ParsedTrajectory(
            activity_id=activity_id,
            source_format=source_format,
            start_time_unix=float(cleaned_points[0, 0]),
            raw_file_path=raw_file_path,
            parquet_path=parquet_path,
            points=cleaned_points,
            detected_sensor_ids=sorted(sensor_ids),
            has_power_stream=has_pwr,
            has_hr_stream=has_hr,
        )

    def _parse_fit(
        self, file_path: Path, is_gz: bool
    ) -> tuple[list[list[float]], set[str], bool, bool]:
        rows: list[list[float]] = []
        sensor_ids: set[str] = set()
        has_power = False
        has_hr = False

        open_fn = gzip.open if is_gz else open
        with open_fn(file_path, "rb") as stream:
            with fitdecode.FitReader(stream) as fit:
                for frame in fit:
                    if not isinstance(frame, fitdecode.FitDataMessage):
                        continue

                    if frame.name == "device_info":
                        self._extract_fit_device_id(frame, sensor_ids)
                    elif frame.name == "record":
                        ts = frame.get_value("timestamp", fallback=None)
                        lat_sc = frame.get_value("position_lat", fallback=None)
                        lon_sc = frame.get_value("position_long", fallback=None)

                        alt = frame.get_value("enhanced_altitude", fallback=None)
                        if alt is None:
                            alt = frame.get_value("altitude", fallback=np.nan)

                        watts = frame.get_value("power", fallback=None)
                        hr = frame.get_value("heart_rate", fallback=None)
                        if watts is not None and watts > 10:
                            has_power = True
                        if hr is not None and hr > 30:
                            has_hr = True

                        if ts is not None and lat_sc is not None and lon_sc is not None:
                            lat = float(lat_sc) * SEMICIRCLE_TO_DEG
                            lon = float(lon_sc) * SEMICIRCLE_TO_DEG
                            rows.append([ts.timestamp(), lat, lon, float(alt)])

        return rows, sensor_ids, has_power, has_hr

    @staticmethod
    def _extract_fit_device_id(frame: fitdecode.FitDataMessage, sensor_ids: set[str]) -> None:
        src = str(frame.get_value("source_type", fallback="")).lower()
        dev_type = str(frame.get_value("device_type", fallback="")).lower()

        if src not in {"antplus", "bluetooth_low_energy"} or dev_type in IGNORED_DEVICE_TYPES:
            return

        serial = frame.get_value("serial_number", fallback=None)
        ant_num = frame.get_value("ant_device_number", fallback=None)
        if serial is not None:
            sensor_ids.add(f"serial:{serial}")
        elif ant_num is not None:
            sensor_ids.add(f"ant:{ant_num}")

    @staticmethod
    def _parse_gpx(file_path: Path, is_gz: bool) -> list[list[float]]:
        rows: list[list[float]] = []
        open_fn = gzip.open if is_gz else open

        with open_fn(file_path, "rb") as stream:
            try:
                # iterparse avoids loading multi-megabyte XML trees into memory at once
                for _event, elem in ET.iterparse(stream, events=("end",)):
                    if elem.tag.endswith("trkpt"):
                        lat_str = elem.attrib.get("lat")
                        lon_str = elem.attrib.get("lon")
                        if lat_str is None or lon_str is None:
                            elem.clear()
                            continue

                        lat = float(lat_str)
                        lon = float(lon_str)
                        alt = np.nan
                        ts_sec = None

                        for child in elem:
                            if child.tag.endswith("ele") and child.text:
                                try:
                                    alt = float(child.text)
                                except ValueError:
                                    alt = np.nan
                            elif child.tag.endswith("time") and child.text:
                                try:
                                    dt = datetime.fromisoformat(child.text.strip().replace("Z", "+00:00"))
                                    ts_sec = dt.timestamp()
                                except ValueError:
                                    ts_sec = None

                        if ts_sec is not None:
                            rows.append([ts_sec, lat, lon, alt])
                        elem.clear()
            except ET.ParseError as exc:
                raise InsufficientGpsDataError(f"Malformed GPX XML in {file_path.name}") from exc

        return rows

    @staticmethod
    def _clean_and_sort_points(rows: list[list[float]], file_path: Path) -> np.ndarray:
        if len(rows) < MIN_VALID_GPS_POINTS:
            raise InsufficientGpsDataError(
                f"{file_path.name} has only {len(rows)} raw GPS records (minimum {MIN_VALID_GPS_POINTS})."
            )

        arr = np.asarray(rows, dtype=np.float64)

        # Filter out invalid WGS84 coordinates and (0, 0) null-island fixes
        valid_coord = (
            np.isfinite(arr[:, 0])
            & np.isfinite(arr[:, 1])
            & np.isfinite(arr[:, 2])
            & (np.abs(arr[:, 1]) <= 90.0)
            & (np.abs(arr[:, 2]) <= 180.0)
            & ~((np.abs(arr[:, 1]) < 1e-4) & (np.abs(arr[:, 2]) < 1e-4))
        )
        arr = arr[valid_coord]

        if len(arr) < MIN_VALID_GPS_POINTS:
            raise InsufficientGpsDataError(
                f"{file_path.name} has fewer than {MIN_VALID_GPS_POINTS} valid coordinates after filtering."
            )

        # Sort chronologically and drop duplicate timestamps
        order = np.argsort(arr[:, 0], kind="mergesort")
        arr = arr[order]
        _, unique_indices = np.unique(arr[:, 0], return_index=True)
        arr = arr[np.sort(unique_indices)]

        if len(arr) < MIN_VALID_GPS_POINTS:
            raise InsufficientGpsDataError(
                f"{file_path.name} has fewer than {MIN_VALID_GPS_POINTS} unique timestamps."
            )

        # Interpolate internal NaN altitude gaps; default to 0.0 if elevation is completely absent
        alt = arr[:, 3]
        finite_alt = np.isfinite(alt)
        if np.any(finite_alt):
            if not np.all(finite_alt):
                indices = np.arange(len(alt))
                arr[:, 3] = np.interp(indices, indices[finite_alt], alt[finite_alt])
        else:
            arr[:, 3] = 0.0

        return arr
