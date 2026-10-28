import os
import time
from pathlib import Path

import pytest
import torch

from bike_classifier.ml.model import BikeH3Classifier
from bike_classifier.ml.predictor import BikePredictor


def create_dummy_checkpoint(path: Path, version: str = "v_test_1") -> None:
    target_classes = {"lux_slx": 0, "commute": 1, "canyon": 2, "hardtail": 3}
    vocab = {"cell_a": 1, "cell_b": 2}
    model = BikeH3Classifier(
        vocab_size=len(vocab),
        kinematic_dim=8,
        kin_hidden_dim=16,
        h3_embed_dim=24,
        fusion_hidden_dim=32,
        num_classes=4,
    )
    bundle = {
        "model_version": version,
        "trained_at_utc": "2026-10-27T12:00:00Z",
        "test_accuracy": 0.95,
        "macro_f1": 0.93,
        "target_classes": target_classes,
        "kinematic_mean": [20.0, 40.0, 0.85, 300.0, 450.0, 0.15, 20000.0, 3600.0],
        "kinematic_std": [5.0, 8.0, 0.10, 100.0, 150.0, 0.05, 5000.0, 600.0],
        "h3_vocab": vocab,
        "model_hyperparams": {
            "vocab_size": len(vocab),
            "kinematic_dim": 8,
            "kin_hidden_dim": 16,
            "h3_embed_dim": 24,
            "fusion_hidden_dim": 32,
            "num_classes": 4,
            "dropout_p": 0.20,
            "modality_dropout_p": 0.25,
        },
        "model_state_dict": model.state_dict(),
    }
    torch.save(bundle, path)


def test_predictor_unready_when_file_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "model_missing.pt"
    predictor = BikePredictor(model_path=missing_path)

    assert predictor.is_ready() is False
    assert predictor.model_version == "uninitialized"

    with pytest.raises(RuntimeError, match="Model checkpoint not found or predictor not ready"):
        predictor.predict([20.0] * 8, ["cell_a"])


def test_predictor_loads_checkpoint_and_predicts(tmp_path: Path) -> None:
    model_path = tmp_path / "model_latest.pt"
    create_dummy_checkpoint(model_path, version="v_20261027_001")

    predictor = BikePredictor(model_path=model_path)
    assert predictor.is_ready() is True
    assert predictor.model_version == "v_20261027_001"

    kin = [22.0, 42.0, 0.88, 350.0, 480.0, 0.12, 22000.0, 3700.0]
    h3 = ["cell_a", "cell_b"]

    predicted_bike, confidence, version = predictor.predict(kin, h3)
    assert predicted_bike in {"lux_slx", "commute", "canyon", "hardtail"}
    assert 0.0 <= confidence <= 1.0
    assert version == "v_20261027_001"

    probs = predictor.predict_probabilities(kin, h3)
    assert set(probs.keys()) == {"lux_slx", "commute", "canyon", "hardtail"}
    assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0


def test_predictor_input_validation(tmp_path: Path) -> None:
    model_path = tmp_path / "model_latest.pt"
    create_dummy_checkpoint(model_path)
    predictor = BikePredictor(model_path=model_path)

    # Wrong length
    with pytest.raises(ValueError, match="Expected kinematic_8d to have 8 floats"):
        predictor.predict([20.0] * 7, ["cell_a"])

    with pytest.raises(ValueError, match="Expected kinematic_8d to have 8 floats"):
        predictor.predict([20.0] * 9, ["cell_a"])

    # Non-finite values
    with pytest.raises(ValueError, match="non-finite values"):
        predictor.predict([20.0, float("nan"), 0.8, 300.0, 450.0, 0.1, 20000.0, 3600.0], ["cell_a"])

    with pytest.raises(ValueError, match="non-finite values"):
        predictor.predict([20.0, float("inf"), 0.8, 300.0, 450.0, 0.1, 20000.0, 3600.0], ["cell_a"])


def test_predictor_hot_reloading(tmp_path: Path) -> None:
    model_path = tmp_path / "model_latest.pt"
    create_dummy_checkpoint(model_path, version="v1")

    predictor = BikePredictor(model_path=model_path)
    assert predictor.model_version == "v1"

    # Advance time slightly to guarantee st_mtime updates
    time.sleep(0.05)
    create_dummy_checkpoint(model_path, version="v2")

    # Trigger hot reload via is_ready() or predict()
    assert predictor.is_ready() is True
    assert predictor.model_version == "v2"


def test_predictor_unknown_h3_fallback(tmp_path: Path) -> None:
    model_path = tmp_path / "model_latest.pt"
    create_dummy_checkpoint(model_path)
    predictor = BikePredictor(model_path=model_path)

    # Completely unknown cells
    kin = [20.0] * 8
    h3_unknown = ["cell_unknown_1", "cell_unknown_2"]

    bike, conf, ver = predictor.predict(kin, h3_unknown)
    assert bike in {"lux_slx", "commute", "canyon", "hardtail"}
    assert 0.0 <= conf <= 1.0
