from pathlib import Path
import sys
import pytest

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bike_classifier.schemas import ActivityRecord
from bike_classifier.storage.repository import ActivityRepository


def create_sample_record(
    activity_id: str,
    start_time_unix: float = 1700000000.0,
    ground_truth_bike: str | None = "lux_slx",
    ground_truth_source: str = "sensor_serial",
    source_format: str = "fit",
) -> ActivityRecord:
    """Helper factory for valid ActivityRecord instances."""
    return ActivityRecord(
        activity_id=activity_id,
        source_format=source_format,
        start_time_unix=start_time_unix,
        raw_file_path=f"data/raw/{activity_id}.fit",
        parquet_path=f"data/trajectories/{activity_id}.parquet",
        kinematic_8d=[25.4, 3600.0, 25.4, 45.2, 350.0, 120.0, 0.85, 13.78],
        h3_cells_res9=["891f1d48817ffff", "891f1d4881bffff"],
        detected_sensor_ids=["serial:12345"],
        has_power_stream=True,
        has_hr_stream=True,
        ground_truth_bike=ground_truth_bike,
        ground_truth_source=ground_truth_source,
    )


@pytest.fixture
def repo(tmp_path: Path):
    db_file = tmp_path / "sub_dir" / "test_db.json"
    repository = ActivityRepository(db_file)
    yield repository
    repository.close()


class TestActivityRepositoryInit:
    """Verifies database initialization and table provisioning."""

    def test_creates_parent_directory_and_tables(self, tmp_path: Path):
        nested_db = tmp_path / "nested" / "deep" / "db.json"
        assert not nested_db.parent.exists()

        repository = ActivityRepository(nested_db)
        assert nested_db.parent.exists()
        assert nested_db.exists()

        # Check tables initialized
        assert repository.count_verified() == 0
        assert repository.list_unlabeled() == []
        repository.close()


class TestUpsertAndGetById:
    """Verifies insert, idempotent update, and retrieval by activity_id."""

    def test_insert_and_get_by_id(self, repo: ActivityRepository):
        record = create_sample_record("act_001")
        repo.upsert(record)

        fetched = repo.get_by_id("act_001")
        assert fetched is not None
        assert fetched.activity_id == "act_001"
        assert fetched.start_time_unix == record.start_time_unix
        assert fetched.kinematic_8d == record.kinematic_8d
        assert fetched.ground_truth_bike == "lux_slx"
        assert fetched.has_power_stream is True

    def test_get_nonexistent_returns_none(self, repo: ActivityRepository):
        assert repo.get_by_id("does_not_exist") is None

    def test_idempotent_update(self, repo: ActivityRepository):
        record = create_sample_record("act_002", ground_truth_bike="canyon")
        repo.upsert(record)
        assert repo.count_verified() == 1

        # Mutate prediction audit log fields and re-upsert
        updated_record = record.model_copy(
            update={
                "predicted_bike": "canyon",
                "prediction_confidence": 0.985,
                "model_version_used": "v1.2.0",
                "is_prediction_correct": True,
            }
        )
        repo.upsert(updated_record)

        # Count must remain 1 (no duplicate documents created)
        assert repo.count_verified() == 1

        fetched = repo.get_by_id("act_002")
        assert fetched is not None
        assert fetched.predicted_bike == "canyon"
        assert fetched.prediction_confidence == 0.985
        assert fetched.model_version_used == "v1.2.0"
        assert fetched.is_prediction_correct is True


class TestListVerified:
    """Verifies chronological ordering and filtering for verified rides."""

    def test_chronological_ordering_regardless_of_insertion_order(self, repo: ActivityRepository):
        # Insert out of order: t=3000, t=1000, t=2000
        rec_middle = create_sample_record("rec_mid", start_time_unix=2000.0)
        rec_latest = create_sample_record("rec_late", start_time_unix=3000.0)
        rec_earliest = create_sample_record("rec_early", start_time_unix=1000.0)

        repo.upsert(rec_latest)
        repo.upsert(rec_earliest)
        repo.upsert(rec_middle)

        verified = repo.list_verified()
        assert len(verified) == 3
        assert [r.activity_id for r in verified] == ["rec_early", "rec_mid", "rec_late"]
        assert [r.start_time_unix for r in verified] == [1000.0, 2000.0, 3000.0]

    def test_excludes_unlabeled_records(self, repo: ActivityRepository):
        rec_verified = create_sample_record("rec_ver", ground_truth_bike="lux_slx")
        rec_unlabeled = create_sample_record(
            "rec_unlab", ground_truth_bike=None, ground_truth_source="unlabeled"
        )

        repo.upsert(rec_verified)
        repo.upsert(rec_unlabeled)

        verified = repo.list_verified()
        assert len(verified) == 1
        assert verified[0].activity_id == "rec_ver"

    def test_allowed_bikes_filter(self, repo: ActivityRepository):
        rec1 = create_sample_record("rec_lux", ground_truth_bike="lux_slx")
        rec2 = create_sample_record("rec_canyon", ground_truth_bike="canyon")
        rec3 = create_sample_record("rec_commute", ground_truth_bike="commute")

        for r in [rec1, rec2, rec3]:
            repo.upsert(r)

        filtered = repo.list_verified(allowed_bikes={"lux_slx", "commute"})
        assert len(filtered) == 2
        bike_names = {r.ground_truth_bike for r in filtered}
        assert bike_names == {"lux_slx", "commute"}

    def test_allowed_bikes_empty_match(self, repo: ActivityRepository):
        rec = create_sample_record("rec_1", ground_truth_bike="lux_slx")
        repo.upsert(rec)
        assert repo.list_verified(allowed_bikes={"gravel"}) == []


class TestListUnlabeled:
    """Verifies querying and sorting for unlabeled activities."""

    def test_returns_only_unlabeled_records_sorted_chronologically(self, repo: ActivityRepository):
        u1 = create_sample_record("u1", start_time_unix=2000.0, ground_truth_bike=None, ground_truth_source="unlabeled")
        u2 = create_sample_record("u2", start_time_unix=1000.0, ground_truth_bike=None, ground_truth_source="unlabeled")
        v1 = create_sample_record("v1", start_time_unix=1500.0, ground_truth_bike="lux_slx")

        repo.upsert(u1)
        repo.upsert(v1)
        repo.upsert(u2)

        unlabeled = repo.list_unlabeled()
        assert len(unlabeled) == 2
        assert [r.activity_id for r in unlabeled] == ["u2", "u1"]
        assert all(r.ground_truth_bike is None for r in unlabeled)


class TestCountVerifiedAndRetrainingCounters:
    """Verifies verified counts and retraining threshold detection."""

    def test_count_verified(self, repo: ActivityRepository):
        assert repo.count_verified() == 0

        repo.upsert(create_sample_record("v1", ground_truth_bike="lux_slx"))
        repo.upsert(create_sample_record("v2", ground_truth_bike="canyon"))
        repo.upsert(create_sample_record("u1", ground_truth_bike=None))

        assert repo.count_verified() == 2

    def test_retraining_state_tracking(self, repo: ActivityRepository):
        # 1. Initially, no training run was recorded -> all verified are counted as new
        repo.upsert(create_sample_record("v1", ground_truth_bike="lux_slx"))
        repo.upsert(create_sample_record("v2", ground_truth_bike="canyon"))
        assert repo.count_new_verified_since_last_train() == 2

        # 2. Record training run
        repo.record_training_run(model_version="v1.0.0", test_accuracy=0.9654)
        assert repo.count_new_verified_since_last_train() == 0

        # 3. Add 3 more verified records
        repo.upsert(create_sample_record("v3", ground_truth_bike="commute"))
        repo.upsert(create_sample_record("v4", ground_truth_bike="lux_slx"))
        repo.upsert(create_sample_record("u2", ground_truth_bike=None))  # should not count
        assert repo.count_new_verified_since_last_train() == 2

        # 4. Another training run resets counter
        repo.record_training_run(model_version="v1.1.0", test_accuracy=0.9780)
        assert repo.count_new_verified_since_last_train() == 0

    def test_idempotent_meta_upsert(self, repo: ActivityRepository):
        # Ensure repeated calls do not duplicate _meta entries
        repo.record_training_run("v1", 0.90)
        repo.record_training_run("v2", 0.95)

        # Access _meta table directly to verify single row
        meta_table = repo._db.table("_meta")
        assert len(meta_table) == 1
