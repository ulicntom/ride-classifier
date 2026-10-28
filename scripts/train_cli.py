import argparse
import sys
from pathlib import Path

# 1. Dynamically add `src/` to sys.path so the script runs directly via `.venv/bin/python scripts/train_cli.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bike_classifier.ml.predictor import BikePredictor  # noqa: E402
from bike_classifier.ml.trainer import ModelTrainer, TrainingReport  # noqa: E402
from bike_classifier.storage.repository import ActivityRepository  # noqa: E402


def print_diagnostics_report(report: TrainingReport) -> None:
    """Formats and prints the executive summary, per-class metrics table, and 4x4 confusion matrix."""
    divider = "=" * 84
    sub_divider = "-" * 84

    print(divider)
    print(f"BIKE ACTIVITY CLASSIFIER: TRAINING & EVALUATION SUMMARY ({report.model_version})")
    print(divider)
    print(f"  Model Version      : {report.model_version}")
    print(
        f"  Verified Rides     : {report.total_verified} total "
        f"(Train 80%: {report.train_size} | Held-Out Test 20%: {report.test_size})"
    )
    print(f"  H3 Vocabulary Size : {report.vocab_size} unique Resolution-9 cells (min_df >= 2)")
    print(f"  Held-Out Accuracy  : {report.test_accuracy:.2%}")
    print(f"  Macro F1 Score     : {report.macro_f1:.4f} ({report.macro_f1:.2%})")
    print(f"  Checkpoint Path    : {report.checkpoint_path}")

    if report.epoch_losses:
        loss_summary = " -> ".join(
            f"Ep {epoch:02d}: {loss:.4f}" for epoch, loss in report.epoch_losses
        )
        print(f"  Loss Progression   : {loss_summary}")

    print(sub_divider)
    print("PER-CLASS METRICS TABLE (HELD-OUT TEST SPLIT)")
    print(sub_divider)
    table_header = (
        f"  {'Bike':<12} | {'Train Count':>11} | {'Test Count':>10} | "
        f"{'Loss Weight':>11} | {'Precision':>9} | {'Recall':>8} | {'F1 Score':>8}"
    )
    print(table_header)
    print("  " + "-" * (len(table_header) - 2))

    for m in report.per_class_metrics:
        print(
            f"  {m.bike_name:<12} | {m.train_count:>11d} | {m.test_count:>10d} | "
            f"{m.loss_weight:>11.4f} | {m.precision:>8.2%} | {m.recall:>7.2%} | {m.f1_score:>7.2%}"
        )

    print(sub_divider)
    print("4x4 CONFUSION MATRIX (Rows = Ground Truth, Columns = Predicted)")
    print(sub_divider)
    col_headers = " | ".join(f"{name:>10}" for name in report.class_names)
    matrix_header = f"  {'Ground Truth \\ Pred':<20} | {col_headers}"
    print(matrix_header)
    print("  " + "-" * (len(matrix_header) - 2))

    for row_idx, actual_bike in enumerate(report.class_names):
        row_counts = " | ".join(
            f"{count:>10d}" for count in report.confusion_mat[row_idx]
        )
        print(f"  {actual_bike:<20} | {row_counts}")

    print(divider)


def run_smoke_test(repo: ActivityRepository, latest_model_path: Path) -> None:
    """Instantiates BikePredictor and verifies inference on the most recent verified ride."""
    print("\nPOST-TRAINING SMOKE TEST")
    print("-" * 84)

    predictor = BikePredictor(model_path=latest_model_path)
    if not predictor.is_ready():
        raise RuntimeError(
            f"Smoke test failed: BikePredictor.is_ready() returned False for {latest_model_path}"
        )

    verified_rides = repo.list_verified()
    if not verified_rides:
        raise RuntimeError("Smoke test failed: No verified rides returned from repository.")

    sample = verified_rides[-1]
    pred_bike, conf, ver = predictor.predict(sample.kinematic_8d, sample.h3_cells_res9)
    probs = predictor.predict_probabilities(sample.kinematic_8d, sample.h3_cells_res9)

    print(
        f"Actual Bike: {sample.ground_truth_bike} | "
        f"Predicted: {pred_bike} ({conf:.2%}) | "
        f"Version: {ver}"
    )
    prob_str = ", ".join(f"{bike}: {p:.2%}" for bike, p in probs.items())
    print(f"Class Probabilities: {{{prob_str}}} (Activity ID: {sample.activity_id})")
    print("=" * 84)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the PyTorch BikeH3Classifier on TinyDB records."
    )
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Chronological train split ratio.")
    parser.add_argument("--epochs", type=int, default=45, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--no-force-promote",
        action="store_true",
        help="Only promote to model_latest.pt if test accuracy beats previous best.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    db_path = PROJECT_ROOT / "data" / "db.json"
    config_path = PROJECT_ROOT / "config" / "bike_config.json"
    models_dir = PROJECT_ROOT / "data" / "models"
    latest_model_path = models_dir / "model_latest.pt"

    repo = ActivityRepository(db_path=db_path)
    try:
        trainer = ModelTrainer(
            repository=repo,
            config_path=config_path,
            models_dir=models_dir,
            train_ratio=args.train_ratio,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )

        force_promote = not args.no_force_promote
        report = trainer.run_training(force_promote=force_promote)

        if report.promoted:
            repo.record_training_run(report.model_version, report.test_accuracy)

        print_diagnostics_report(report)
        run_smoke_test(repo=repo, latest_model_path=latest_model_path)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
