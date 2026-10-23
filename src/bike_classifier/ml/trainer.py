import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from bike_classifier.ml.model import (
    BikeH3Classifier,
    RideTrajectoryDataset,
    build_h3_vocab,
    collate_ride_batch,
    encode_h3_sequence,
)
from bike_classifier.schemas import ActivityRecord
from bike_classifier.storage.repository import ActivityRepository

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ClassMetrics:
    bike_name: str
    class_idx: int
    train_count: int
    test_count: int
    loss_weight: float
    precision: float
    recall: float
    f1_score: float


@dataclass(slots=True)
class TrainingReport:
    model_version: str
    total_verified: int
    train_size: int
    test_size: int
    vocab_size: int
    test_accuracy: float
    macro_f1: float
    previous_best_accuracy: float
    promoted: bool
    epoch_losses: list[tuple[int, float]]
    per_class_metrics: list[ClassMetrics]
    confusion_mat: list[list[int]]
    class_names: list[str]
    checkpoint_path: Path


class ModelTrainer:
    """
    Implements `TrainerProtocol` (`retrain_and_evaluate`) and trains `BikeH3Classifier`
    using a chronological 80/20 split, inverse-frequency class weights, and atomic promotion.
    """

    def __init__(
        self,
        repository: ActivityRepository,
        config_path: Path,
        models_dir: Path,
        train_ratio: float = 0.80,
        min_h3_df: int = 2,
        epochs: int = 45,
        batch_size: int = 32,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
    ):
        self.repository = repository
        self.config_path = config_path
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.train_ratio = train_ratio
        self.min_h3_df = min_h3_df
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.target_classes: dict[str, int] = cfg["target_classes"]
        self.idx_to_bike: dict[int, str] = {v: k for k, v in self.target_classes.items()}
        self.ordered_class_names: list[str] = [
            self.idx_to_bike[i] for i in range(len(self.target_classes))
        ]

    @property
    def latest_model_path(self) -> Path:
        return self.models_dir / "model_latest.pt"

    @property
    def metrics_json_path(self) -> Path:
        return self.models_dir / "metrics.json"

    def retrain_and_evaluate(self) -> tuple[str, float]:
        """Satisfies `TrainerProtocol` for automated retraining from `IngestionService`."""
        report = self.run_training(force_promote=False)
        return report.model_version, report.test_accuracy

    def run_training(self, force_promote: bool = False) -> TrainingReport:
        """Executes the full training, evaluation, and checkpoint packaging workflow."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        allowed_bikes = set(self.target_classes.keys())
        verified_records = self.repository.list_verified(allowed_bikes=allowed_bikes)
        if len(verified_records) < 20:
            raise RuntimeError(
                f"Insufficient verified rides for training ({len(verified_records)} found, need >= 20)."
            )

        # 1. Per-class chronological 80/20 split (oldest 80% to train, newest 20% to test)
        train_records, test_records = self._chronological_split_by_class(verified_records)

        # 2. Fit H3 vocabulary and 8D kinematic standardization strictly on training data
        train_h3_raw = [r.h3_cells_res9 for r in train_records]
        test_h3_raw = [r.h3_cells_res9 for r in test_records]
        vocab = build_h3_vocab(train_h3_raw, min_df=self.min_h3_df)

        X_train_raw = np.asarray([r.kinematic_8d for r in train_records], dtype=np.float32)
        X_test_raw = np.asarray([r.kinematic_8d for r in test_records], dtype=np.float32)

        kin_mean = X_train_raw.mean(axis=0)
        kin_std = np.where(X_train_raw.std(axis=0) < 1e-6, 1.0, X_train_raw.std(axis=0))

        X_train_norm = torch.tensor((X_train_raw - kin_mean) / kin_std, dtype=torch.float32)
        X_test_norm = torch.tensor((X_test_raw - kin_mean) / kin_std, dtype=torch.float32)

        y_train = torch.tensor(
            [self.target_classes[r.ground_truth_bike] for r in train_records],  # type: ignore[index]
            dtype=torch.long,
        )
        y_test = torch.tensor(
            [self.target_classes[r.ground_truth_bike] for r in test_records],  # type: ignore[index]
            dtype=torch.long,
        )

        train_h3_encoded = [encode_h3_sequence(seq, vocab) for seq in train_h3_raw]
        test_h3_encoded = [encode_h3_sequence(seq, vocab) for seq in test_h3_raw]

        train_ds = RideTrajectoryDataset(X_train_norm, train_h3_encoded, y_train)
        test_ds = RideTrajectoryDataset(X_test_norm, test_h3_encoded, y_test)

        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_ride_batch,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=64,
            shuffle=False,
            collate_fn=collate_ride_batch,
        )

        # 3. Compute inverse-frequency class weights to handle 484 lux_slx vs 106 hardtail
        num_classes = len(self.target_classes)
        train_counts = np.bincount(y_train.numpy(), minlength=num_classes)
        test_counts = np.bincount(y_test.numpy(), minlength=num_classes)

        safe_train_counts = np.maximum(train_counts, 1).astype(np.float32)
        class_weights_np = float(len(train_records)) / (num_classes * safe_train_counts)
        class_weights_tensor = torch.tensor(class_weights_np, dtype=torch.float32)

        # 4. Initialize model, weighted CrossEntropyLoss, AdamW, and CosineAnnealingLR
        model = BikeH3Classifier(
            vocab_size=len(vocab),
            kinematic_dim=8,
            num_classes=num_classes,
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
            eta_min=1e-4,
        )

        # 5. CPU training loop
        epoch_losses: list[tuple[int, float]] = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            running_loss = 0.0
            for batch_kin, flat_h3, offsets, batch_y in train_loader:
                optimizer.zero_grad()
                logits = model(batch_kin, flat_h3, offsets)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * batch_y.size(0)

            scheduler.step()
            mean_epoch_loss = running_loss / len(train_ds)
            if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
                epoch_losses.append((epoch, round(mean_epoch_loss, 4)))

        # 6. Held-out 20% test split evaluation
        model.eval()
        all_preds: list[int] = []
        with torch.no_grad():
            for batch_kin, flat_h3, offsets, _ in test_loader:
                logits = model(batch_kin, flat_h3, offsets)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().tolist())

        y_true_np = y_test.numpy()
        y_pred_np = np.asarray(all_preds, dtype=np.int64)

        test_acc = float(accuracy_score(y_true_np, y_pred_np))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true_np,
            y_pred_np,
            labels=list(range(num_classes)),
            zero_division=0,
        )
        macro_f1 = float(np.mean(f1))
        conf_mat = confusion_matrix(
            y_true_np,
            y_pred_np,
            labels=list(range(num_classes)),
        ).tolist()

        per_class_metrics = [
            ClassMetrics(
                bike_name=self.idx_to_bike[idx],
                class_idx=idx,
                train_count=int(train_counts[idx]),
                test_count=int(test_counts[idx]),
                loss_weight=round(float(class_weights_np[idx]), 4),
                precision=round(float(prec[idx]), 4),
                recall=round(float(rec[idx]), 4),
                f1_score=round(float(f1[idx]), 4),
            )
            for idx in range(num_classes)
        ]

        # 7. Atomic checkpoint packaging and promotion check
        timestamp_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        model_version = f"v_{timestamp_str}"
        prev_best_acc = self._read_previous_best_accuracy()
        should_promote = force_promote or (test_acc >= prev_best_acc)

        checkpoint_bundle = {
            "model_version": model_version,
            "trained_at_utc": timestamp_str,
            "test_accuracy": round(test_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "target_classes": self.target_classes,
            "kinematic_mean": [float(x) for x in kin_mean.tolist()],
            "kinematic_std": [float(x) for x in kin_std.tolist()],
            "h3_vocab": vocab,
            "model_hyperparams": {
                "vocab_size": len(vocab),
                "kinematic_dim": model.kinematic_dim,
                "kin_hidden_dim": model.kin_hidden_dim,
                "h3_embed_dim": model.h3_embed_dim,
                "fusion_hidden_dim": model.fusion_hidden_dim,
                "num_classes": model.num_classes,
                "dropout_p": model.dropout_p,
                "modality_dropout_p": model.modality_dropout_p,
            },
            "model_state_dict": model.state_dict(),
        }

        versioned_path = self.models_dir / f"model_{model_version}.pt"
        torch.save(checkpoint_bundle, versioned_path)

        if should_promote:
            tmp_latest = self.models_dir / "model_latest.pt.tmp"
            torch.save(checkpoint_bundle, tmp_latest)
            tmp_latest.replace(self.latest_model_path)
            self._write_metrics_json(
                model_version=model_version,
                test_acc=test_acc,
                macro_f1=macro_f1,
                train_size=len(train_records),
                test_size=len(test_records),
                vocab_size=len(vocab),
                per_class_metrics=per_class_metrics,
                conf_mat=conf_mat,
            )

        return TrainingReport(
            model_version=model_version,
            total_verified=len(verified_records),
            train_size=len(train_records),
            test_size=len(test_records),
            vocab_size=len(vocab),
            test_accuracy=round(test_acc, 4),
            macro_f1=round(macro_f1, 4),
            previous_best_accuracy=round(prev_best_acc, 4),
            promoted=should_promote,
            epoch_losses=epoch_losses,
            per_class_metrics=per_class_metrics,
            confusion_mat=conf_mat,
            class_names=self.ordered_class_names,
            checkpoint_path=self.latest_model_path if should_promote else versioned_path,
        )

    def _chronological_split_by_class(
        self, records: list[ActivityRecord]
    ) -> tuple[list[ActivityRecord], list[ActivityRecord]]:
        """
        Groups records by bike class, sorts each bike's rides chronologically by `start_time_unix`,
        and places the oldest 80% into train and the newest 20% into test.
        """
        by_bike: dict[str, list[ActivityRecord]] = defaultdict(list)
        for rec in records:
            if rec.ground_truth_bike in self.target_classes:
                by_bike[rec.ground_truth_bike].append(rec)

        train_split: list[ActivityRecord] = []
        test_split: list[ActivityRecord] = []

        for bike, bike_records in by_bike.items():
            bike_records.sort(key=lambda r: r.start_time_unix)
            split_idx = int(len(bike_records) * self.train_ratio)
            split_idx = max(1, min(split_idx, len(bike_records) - 1))
            train_split.extend(bike_records[:split_idx])
            test_split.extend(bike_records[split_idx:])

        train_split.sort(key=lambda r: r.start_time_unix)
        test_split.sort(key=lambda r: r.start_time_unix)
        return train_split, test_split

    def _read_previous_best_accuracy(self) -> float:
        if not self.metrics_json_path.exists():
            return 0.0
        try:
            with open(self.metrics_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data.get("test_accuracy", 0.0))
        except (OSError, ValueError, TypeError):
            return 0.0

    def _write_metrics_json(
        self,
        model_version: str,
        test_acc: float,
        macro_f1: float,
        train_size: int,
        test_size: int,
        vocab_size: int,
        per_class_metrics: list[ClassMetrics],
        conf_mat: list[list[int]],
    ) -> None:
        payload = {
            "model_version": model_version,
            "updated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
            "test_accuracy": round(test_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "train_size": train_size,
            "test_size": test_size,
            "h3_vocab_size": vocab_size,
            "class_order": self.ordered_class_names,
            "per_class": [
                {
                    "bike": m.bike_name,
                    "train_count": m.train_count,
                    "test_count": m.test_count,
                    "loss_weight": m.loss_weight,
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1_score": m.f1_score,
                }
                for m in per_class_metrics
            ],
            "confusion_matrix": conf_mat,
        }
        tmp_metrics = self.models_dir / "metrics.json.tmp"
        with open(tmp_metrics, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_metrics.replace(self.metrics_json_path)
