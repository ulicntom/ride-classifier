import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bike_classifier.ml.trainer import ModelTrainer
from bike_classifier.schemas import ActivityRecord
from bike_classifier.storage.repository import ActivityRepository


@pytest.fixture
def sample_config(tmp_path: Path) -> Path:
    config_data = {
        "target_classes": {
            "lux_slx": 0,
            "commute": 1,
            "canyon": 2,
            "hardtail": 3,
        }
    }
    cfg_file = tmp_path / "bike_config.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(config_data, f)
    return cfg_file


def make_record(activity_id: str, bike: str, start_time: int) -> ActivityRecord:
    return ActivityRecord(
        activity_id=activity_id,
        source_format="fit",
        start_time_unix=float(start_time),
        raw_file_path=f"data/raw/{activity_id}.fit",
        parquet_path=f"data/trajectories/{activity_id}.parquet",
        kinematic_8d=[22.0, 48.0, 0.88, 450.0, 500.0, 0.12, 25000.0, 3600.0],
        h3_cells_res9=["891f1d48877ffff", "891f1d4887bffff"],
        detected_sensor_ids=[],
        has_power_stream=False,
        has_hr_stream=False,
        ground_truth_bike=bike,
        ground_truth_source="manifest_gear",
    )


def test_chronological_split_by_class(sample_config: Path, tmp_path: Path) -> None:
    repo = ActivityRepository(tmp_path / "db.json")
    trainer = ModelTrainer(
        repository=repo,
        config_path=sample_config,
        models_dir=tmp_path / "models",
        train_ratio=0.80,
    )

    # 10 rides for bike A (timestamps 100 to 109)
    # 5 rides for bike B (timestamps 200 to 204)
    records: list[ActivityRecord] = []
    for i in range(10):
        records.append(make_record(f"lux_{i}", "lux_slx", 100 + i))
    for i in range(5):
        records.append(make_record(f"com_{i}", "commute", 200 + i))

    train_split, test_split = trainer._chronological_split_by_class(records)

    # 10 * 0.8 = 8 train, 2 test for lux_slx
    # 5 * 0.8 = 4 train, 1 test for commute
    assert len(train_split) == 8 + 4
    assert len(test_split) == 2 + 1

    # Check timestamps: oldest 8 of lux in train, newest 2 in test
    lux_train = [r for r in train_split if r.ground_truth_bike == "lux_slx"]
    lux_test = [r for r in test_split if r.ground_truth_bike == "lux_slx"]
    assert [r.start_time_unix for r in lux_train] == [float(x) for x in range(100, 108)]
    assert [r.start_time_unix for r in lux_test] == [108.0, 109.0]


def test_insufficient_rides_raises_error(sample_config: Path, tmp_path: Path) -> None:
    repo = ActivityRepository(tmp_path / "db.json")
    for i in range(5):
        repo.upsert(make_record(f"r_{i}", "lux_slx", 1000 + i))

    trainer = ModelTrainer(
        repository=repo,
        config_path=sample_config,
        models_dir=tmp_path / "models",
    )

    with pytest.raises(RuntimeError, match="Insufficient verified rides"):
        trainer.run_training()


def test_run_training_end_to_end(sample_config: Path, tmp_path: Path) -> None:
    repo = ActivityRepository(tmp_path / "db.json")
    # Insert 6 rides for each of the 4 bikes = 24 rides total
    bikes = ["lux_slx", "commute", "canyon", "hardtail"]
    t = 1000
    for bike in bikes:
        for i in range(6):
            t += 10
            repo.upsert(make_record(f"{bike}_{i}", bike, t))

    models_dir = tmp_path / "models"
    trainer = ModelTrainer(
        repository=repo,
        config_path=sample_config,
        models_dir=models_dir,
        epochs=3,
        batch_size=8,
        min_h3_df=1,
    )

    report = trainer.run_training(force_promote=True)

    assert report.total_verified == 24
    assert report.promoted is True
    assert (models_dir / "model_latest.pt").exists()
    assert (models_dir / "metrics.json").exists()

    # Verify checkpoint can be safely loaded
    bundle = torch.load(models_dir / "model_latest.pt", weights_only=True)
    assert "model_state_dict" in bundle
    assert "kinematic_mean" in bundle
    assert len(bundle["kinematic_mean"]) == 8
    assert "h3_vocab" in bundle
    assert bundle["target_classes"] == {"lux_slx": 0, "commute": 1, "canyon": 2, "hardtail": 3}

    # Test TrainerProtocol compliance
    version, acc = trainer.retrain_and_evaluate()
    assert isinstance(version, str)
    assert isinstance(acc, float)
