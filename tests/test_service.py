from pathlib import Path
import sys
from unittest.mock import MagicMock

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pytest

from bike_classifier.ingestion.parsers import InsufficientGpsDataError, ParsedTrajectory, TrajectoryParser
from bike_classifier.ingestion.sensor_matcher import SensorMatcher
from bike_classifier.ingestion.service import BackfillSummary, IngestionService
from bike_classifier.schemas import ActivityRecord
from bike_classifier.storage.repository import ActivityRepository


@pytest.fixture
def mock_parser(tmp_path: Path):
    parser = MagicMock(spec=TrajectoryParser)
    sample_pts = np.array([
        [1700000000.0, 50.0, 14.0, 200.0],
        [1700000010.0, 50.001, 14.001, 202.0],
    ])
    parser.parse_and_save.return_value = ParsedTrajectory(
        activity_id="test_act_123",
        source_format="fit",
        start_time_unix=1700000000.0,
        raw_file_path=tmp_path / "test.fit",
        parquet_path=tmp_path / "test.parquet",
        points=sample_pts,
        detected_sensor_ids=["serial:12345"],
        has_power_stream=True,
        has_hr_stream=True,
    )
    return parser


@pytest.fixture
def mock_matcher():
    matcher = MagicMock(spec=SensorMatcher)
    matcher.resolve.return_value = ("canyon", "sensor_serial")
    return matcher


@pytest.fixture
def mock_repo():
    repo = MagicMock(spec=ActivityRepository)
    repo.count_new_verified_since_last_train.return_value = 0
    return repo


def test_ingest_file_happy_path(mock_parser, mock_matcher, mock_repo, tmp_path):
    service = IngestionService(
        parser=mock_parser,
        sensor_matcher=mock_matcher,
        repository=mock_repo,
    )

    test_file = tmp_path / "ride.fit"
    test_file.touch()

    record = service.ingest_file(test_file, manifest_gear_name="Canyon")

    assert record.activity_id == "test_act_123"
    assert record.ground_truth_bike == "canyon"
    assert record.ground_truth_source == "sensor_serial"
    assert len(record.kinematic_8d) == 8
    assert isinstance(record.h3_cells_res9, list)

    mock_parser.parse_and_save.assert_called_once_with(
        raw_file_path=test_file,
        explicit_activity_id=None,
    )
    mock_repo.upsert.assert_called_once()


def test_ingest_file_with_audit_prediction(mock_parser, mock_matcher, mock_repo, tmp_path):
    mock_predictor = MagicMock()
    mock_predictor.is_ready.return_value = True
    mock_predictor.predict.return_value = ("canyon", 0.98, "v1.0.0")

    service = IngestionService(
        parser=mock_parser,
        sensor_matcher=mock_matcher,
        repository=mock_repo,
        predictor=mock_predictor,
    )

    test_file = tmp_path / "ride.fit"
    test_file.touch()

    record = service.ingest_file(test_file)

    assert record.predicted_bike == "canyon"
    assert record.prediction_confidence == 0.98
    assert record.model_version_used == "v1.0.0"
    assert record.is_prediction_correct is True  # pred "canyon" == gt "canyon"


def test_retraining_hook_triggered_at_threshold(mock_parser, mock_matcher, mock_repo, tmp_path):
    mock_trainer = MagicMock()
    mock_trainer.retrain_and_evaluate.return_value = ("v1.1.0", 0.955)

    mock_repo.count_new_verified_since_last_train.return_value = 10

    service = IngestionService(
        parser=mock_parser,
        sensor_matcher=mock_matcher,
        repository=mock_repo,
        trainer=mock_trainer,
        retrain_threshold=10,
    )

    test_file = tmp_path / "ride.fit"
    test_file.touch()

    service.ingest_file(test_file, enable_retrain_hook=True)

    mock_trainer.retrain_and_evaluate.assert_called_once()
    mock_repo.record_training_run.assert_called_once_with("v1.1.0", 0.955)


def test_ingest_manifest_batch(mock_parser, mock_matcher, mock_repo, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "101.fit").touch()
    (raw_dir / "102.fit").touch()

    manifest_csv = tmp_path / "activities_manifest.csv"
    df = pd.DataFrame([
        {"activity_id": "101", "raw_file": "101.fit", "gear": "Lux SLX", "type": "Ride"},
        {"activity_id": "102", "raw_file": "102.fit", "gear": "Commute", "type": "Ride"},
        {"activity_id": "103", "raw_file": "missing.fit", "gear": "Canyon", "type": "Ride"},
        {"activity_id": "104", "raw_file": "101.fit", "gear": "Adidas", "type": "Run"},
    ])
    df.to_csv(manifest_csv, index=False)

    service = IngestionService(
        parser=mock_parser,
        sensor_matcher=mock_matcher,
        repository=mock_repo,
    )

    summary = service.ingest_manifest(
        manifest_csv_path=manifest_csv,
        raw_root_dir=raw_dir,
    )

    assert summary.total_rows == 4
    assert summary.ingested_verified == 2
    assert summary.skipped_missing_file == 1
    assert summary.skipped_non_cycling == 1
