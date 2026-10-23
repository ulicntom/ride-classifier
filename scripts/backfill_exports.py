import logging
import sys
from pathlib import Path

# Ensure src/ is on sys.path
project_root = Path(__file__).resolve().parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from bike_classifier.ingestion.parsers import TrajectoryParser
from bike_classifier.ingestion.sensor_matcher import SensorMatcher
from bike_classifier.ingestion.service import IngestionService
from bike_classifier.storage.repository import ActivityRepository

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    parser = TrajectoryParser(trajectories_dir=project_root / "data" / "trajectories")
    matcher = SensorMatcher(config_path=project_root / "config" / "bike_config.json")
    repo = ActivityRepository(db_path=project_root / "data" / "db.json")

    service = IngestionService(
        parser=parser,
        sensor_matcher=matcher,
        repository=repo,
    )

    summary = service.ingest_manifest(
        manifest_csv_path=project_root / "data" / "activities_manifest.csv",
        raw_root_dir=project_root,
        file_col="raw_file",
        gear_col="gear",
        id_col="activity_id",
        type_col="type",
        allowed_activity_types={"Ride"},
    )

    print(
        f"\nBackfill complete:\n"
        f"  Total manifest rows:   {summary.total_rows}\n"
        f"  Ingested (verified):   {summary.ingested_verified}\n"
        f"  Ingested (unlabeled):  {summary.ingested_unlabeled}\n"
        f"  Skipped (non-cycling): {summary.skipped_non_cycling}\n"
        f"  Skipped (no GPS):      {summary.skipped_no_gps}\n"
        f"  Skipped (missing):     {summary.skipped_missing_file}"
    )
    repo.close()


if __name__ == "__main__":
    main()
