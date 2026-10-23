import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from bike_classifier.ingestion.features import extract_features_from_trajectory
from bike_classifier.ingestion.parsers import InsufficientGpsDataError, TrajectoryParser
from bike_classifier.ingestion.sensor_matcher import SensorMatcher
from bike_classifier.schemas import ActivityRecord
from bike_classifier.storage.repository import ActivityRepository

logger = logging.getLogger(__name__)


class PredictorProtocol(Protocol):
    """Interface for Step 3 PyTorch inference service."""
    def is_ready(self) -> bool: ...
    def predict(self, kinematic_8d: list[float], h3_cells: list[str]) -> tuple[str, float, str]: ...


class TrainerProtocol(Protocol):
    """Interface for Step 3 PyTorch retraining hook."""
    def retrain_and_evaluate(self) -> tuple[str, float]: ...


@dataclass(slots=True)
class BackfillSummary:
    total_rows: int = 0
    ingested_verified: int = 0
    ingested_unlabeled: int = 0
    skipped_no_gps: int = 0
    skipped_missing_file: int = 0
    skipped_non_cycling: int = 0


class IngestionService:
    def __init__(
        self,
        parser: TrajectoryParser,
        sensor_matcher: SensorMatcher,
        repository: ActivityRepository,
        predictor: PredictorProtocol | None = None,
        trainer: TrainerProtocol | None = None,
        retrain_threshold: int = 10,
        h3_resolution: int = 9,
    ):
        self.parser = parser
        self.sensor_matcher = sensor_matcher
        self.repository = repository
        self.predictor = predictor
        self.trainer = trainer
        self.retrain_threshold = retrain_threshold
        self.h3_resolution = h3_resolution

    def ingest_file(
        self,
        raw_file_path: Path,
        manifest_gear_name: str | None = None,
        explicit_activity_id: str | None = None,
        enable_retrain_hook: bool = True,
    ) -> ActivityRecord:
        """
        Executes the full ingestion flow for a single .fit or .gpx file:
        Raw File -> Parquet -> 8 Kinematic Floats + H3 Res 9 -> Ground Truth -> Audit -> TinyDB
        """
        parsed = self.parser.parse_and_save(
            raw_file_path=raw_file_path,
            explicit_activity_id=explicit_activity_id,
        )

        kinematic_8d, h3_cells = extract_features_from_trajectory(
            parsed.points,
            h3_resolution=self.h3_resolution,
        )

        gt_bike, gt_source = self.sensor_matcher.resolve(
            detected_sensor_ids=parsed.detected_sensor_ids,
            manifest_gear_name=manifest_gear_name,
        )

        # Run audit inference BEFORE retraining so live accuracy is evaluated out-of-sample
        pred_bike: str | None = None
        pred_conf: float | None = None
        model_ver: str | None = None
        is_correct: bool | None = None

        if self.predictor is not None and self.predictor.is_ready():
            pred_bike, pred_conf, model_ver = self.predictor.predict(kinematic_8d, h3_cells)
            if gt_bike is not None:
                is_correct = pred_bike == gt_bike

        record = ActivityRecord(
            activity_id=parsed.activity_id,
            source_format=parsed.source_format,
            start_time_unix=parsed.start_time_unix,
            raw_file_path=str(parsed.raw_file_path),
            parquet_path=str(parsed.parquet_path),
            kinematic_8d=kinematic_8d,
            h3_cells_res9=h3_cells,
            detected_sensor_ids=parsed.detected_sensor_ids,
            has_power_stream=parsed.has_power_stream,
            has_hr_stream=parsed.has_hr_stream,
            ground_truth_bike=gt_bike,
            ground_truth_source=gt_source,
            predicted_bike=pred_bike,
            prediction_confidence=pred_conf,
            model_version_used=model_ver,
            is_prediction_correct=is_correct,
        )

        self.repository.upsert(record)

        # Trigger Stage 4 retraining only during live operation when threshold is reached
        if (
            enable_retrain_hook
            and self.trainer is not None
            and gt_bike is not None
            and self.repository.count_new_verified_since_last_train() >= self.retrain_threshold
        ):
            new_version, test_acc = self.trainer.retrain_and_evaluate()
            self.repository.record_training_run(new_version, test_acc)

        return record

    def ingest_manifest(
        self,
        manifest_csv_path: Path,
        raw_root_dir: Path,
        file_col: str = "filename",
        gear_col: str = "bike_gear",
        id_col: str | None = "activity_id",
        type_col: str = "type",
        allowed_activity_types: set[str] | None = None,
    ) -> BackfillSummary:
        """
        Batch-ingests all historical activities from `data/activities_manifest.csv`
        with the retraining hook disabled until the backfill finishes.
        Filters out non-cycling activities (e.g. Run, Walk, Hike, Ski).
        """
        if allowed_activity_types is None:
            allowed_activity_types = {"Ride"}

        df = pd.read_csv(manifest_csv_path)
        summary = BackfillSummary(total_rows=len(df))

        for _, row in df.iterrows():
            # 1. Filter out non-cycling activities
            type_val = (
                row.get(type_col)
                if type_col in row and not pd.isna(row.get(type_col))
                else (row.get("type") if "type" in row and not pd.isna(row.get("type")) else row.get("Activity Type"))
            )
            act_type = str(type_val).strip() if not pd.isna(type_val) else ""
            if allowed_activity_types is not None and act_type not in allowed_activity_types:
                summary.skipped_non_cycling += 1
                continue

            # Check requested file column with fallbacks to standard manifest headers
            rel_path_val = (
                row.get(file_col)
                if file_col in row and not pd.isna(row.get(file_col))
                else (row.get("raw_file") if "raw_file" in row and not pd.isna(row.get("raw_file")) else row.get("Filename"))
            )
            if pd.isna(rel_path_val) or not str(rel_path_val).strip():
                summary.skipped_missing_file += 1
                continue

            raw_path = raw_root_dir / str(rel_path_val).strip()
            if not raw_path.exists():
                # Fallback if manifest stores path relative to project root (e.g. data/raw/...)
                alt_path = manifest_csv_path.parent.parent / str(rel_path_val).strip()
                raw_path = alt_path if alt_path.exists() else raw_path

            if not raw_path.exists():
                logger.warning("Missing trajectory file on disk: %s", raw_path)
                summary.skipped_missing_file += 1
                continue

            # Check requested gear column with fallbacks
            gear_val = (
                row.get(gear_col)
                if gear_col in row and not pd.isna(row.get(gear_col))
                else (row.get("gear") if "gear" in row and not pd.isna(row.get("gear")) else row.get("Activity Gear"))
            )
            gear_name = None if pd.isna(gear_val) else str(gear_val).strip()

            explicit_id = None
            if id_col and id_col in row and not pd.isna(row[id_col]):
                explicit_id = str(row[id_col]).strip()

            try:
                record = self.ingest_file(
                    raw_file_path=raw_path,
                    manifest_gear_name=gear_name,
                    explicit_activity_id=explicit_id,
                    enable_retrain_hook=False,
                )
                if record.ground_truth_bike is not None:
                    summary.ingested_verified += 1
                else:
                    summary.ingested_unlabeled += 1
            except InsufficientGpsDataError as exc:
                logger.info("Skipping non-GPS or stationary activity: %s", exc)
                summary.skipped_no_gps += 1
            except Exception as exc:
                logger.error("Failed to ingest %s: %s", raw_path.name, exc)
                summary.skipped_no_gps += 1

        return summary
