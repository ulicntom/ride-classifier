from typing import Optional
from pydantic import BaseModel, Field


class ActivityRecord(BaseModel):
    activity_id: str                        # Garmin activity ID or SHA-256 hash of local file
    source_format: str                      # "fit" or "gpx"
    start_time_unix: float                  # Used for per-bike chronological 80/20 splitting
    raw_file_path: str                      # Pointer to data/raw_fit_archive/ or raw_exports/
    parquet_path: str                       # Pointer to data/trajectories/{activity_id}.parquet

    # Pre-computed ML inputs (cached here so PyTorch training reads only db.json)
    kinematic_8d: list[float] = Field(min_length=8, max_length=8)
    h3_cells_res9: list[str]

    # Hardware telemetry & Ground Truth Oracle
    detected_sensor_ids: list[str] = Field(default_factory=list)  # From FIT device_info messages
    has_power_stream: bool = False
    has_hr_stream: bool = False
    ground_truth_bike: Optional[str] = None # "lux_slx", "commute", "canyon", or None for (No gear)
    ground_truth_source: str                # "sensor_serial", "channel_rule", "folder_name", or "unlabeled"

    # Live Model Evaluation Audit Log
    predicted_bike: Optional[str] = None
    prediction_confidence: Optional[float] = None
    model_version_used: Optional[str] = None
    is_prediction_correct: Optional[bool] = None
