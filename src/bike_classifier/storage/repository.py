import time
from pathlib import Path

from tinydb import Query, TinyDB
from tinydb.table import Table

from bike_classifier.schemas import ActivityRecord


class ActivityRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = TinyDB(self.db_path, indent=2)
        self._activities: Table = self._db.table("activities")
        self._meta: Table = self._db.table("_meta")

    def upsert(self, record: ActivityRecord) -> None:
        """Inserts or updates an ActivityRecord keyed by `activity_id`."""
        ActivityQuery = Query()
        payload = record.model_dump(mode="json")
        self._activities.upsert(payload, ActivityQuery.activity_id == record.activity_id)

    def get_by_id(self, activity_id: str) -> ActivityRecord | None:
        ActivityQuery = Query()
        docs = self._activities.search(ActivityQuery.activity_id == activity_id)
        if not docs:
            return None
        return ActivityRecord.model_validate(docs[0])

    def list_verified(self, allowed_bikes: set[str] | None = None) -> list[ActivityRecord]:
        """Returns chronologically sorted records that have a verified ground_truth_bike."""
        ActivityQuery = Query()
        docs = self._activities.search(ActivityQuery.ground_truth_bike.exists() & (ActivityQuery.ground_truth_bike != None))  # noqa: E711
        records = [ActivityRecord.model_validate(doc) for doc in docs]
        if allowed_bikes is not None:
            records = [r for r in records if r.ground_truth_bike in allowed_bikes]
        records.sort(key=lambda r: r.start_time_unix)
        return records

    def list_unlabeled(self) -> list[ActivityRecord]:
        """Returns activities where ground_truth_bike is None (e.g. No gear or sensorless live rides)."""
        ActivityQuery = Query()
        docs = self._activities.search(
            (~ActivityQuery.ground_truth_bike.exists()) | (ActivityQuery.ground_truth_bike == None)  # noqa: E711
        )
        records = [ActivityRecord.model_validate(doc) for doc in docs]
        records.sort(key=lambda r: r.start_time_unix)
        return records

    def count_verified(self) -> int:
        ActivityQuery = Query()
        return self._activities.count(
            ActivityQuery.ground_truth_bike.exists() & (ActivityQuery.ground_truth_bike != None)  # noqa: E711
        )

    def count_new_verified_since_last_train(self) -> int:
        MetaQuery = Query()
        meta_docs = self._meta.search(MetaQuery.key == "training_state")
        last_count = int(meta_docs[0].get("verified_count_at_train", 0)) if meta_docs else 0
        return max(0, self.count_verified() - last_count)

    def record_training_run(self, model_version: str, test_accuracy: float) -> None:
        MetaQuery = Query()
        self._meta.upsert(
            {
                "key": "training_state",
                "verified_count_at_train": self.count_verified(),
                "last_model_version": model_version,
                "last_test_accuracy": round(test_accuracy, 4),
                "updated_at_unix": time.time(),
            },
            MetaQuery.key == "training_state",
        )

    def close(self) -> None:
        self._db.close()
