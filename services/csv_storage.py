import os
import csv
import threading
from datetime import datetime, timezone
from config import AUDIO_STORAGE_DIR

# Legacy CSV (sessions from before hospital codes) stays at audio_storage/master_scores.csv.
# New sessions use audio_storage/<site>/master_scores.csv.
MASTER_CSV_PATH = os.path.join(AUDIO_STORAGE_DIR, "master_scores.csv")


def _site_dir(site: str | None) -> str:
    return os.path.join(AUDIO_STORAGE_DIR, site) if site else AUDIO_STORAGE_DIR


def _csv_path(site: str | None) -> str:
    return os.path.join(_site_dir(site), "master_scores.csv")


def _folder_path(participant_id: str, site: str | None) -> str:
    return f"audio_storage/{site}/{participant_id}" if site else f"audio_storage/{participant_id}"
_csv_lock = threading.Lock()

FIELDNAMES = [
    "participant_id",
    "folder_path",
    "language",
    "task_1_prediction",
    "task_1_score",
    "task_2_prediction",
    "task_2_score",
    "task_3_prediction",
    "task_3_score",
    "task_4_prediction",
    "task_4_score",
    "task_5_prediction",
    "task_5_score",
    "task_6_prediction",
    "task_6_score",
    "final_prediction",
    "final_score",
    "status",
    "updated_at",
]


def _read_rows(site: str | None = None) -> dict[str, dict]:
    """Read all rows from the master CSV into a dict keyed by participant_id."""
    path = _csv_path(site)
    rows = {}
    if not os.path.exists(path):
        return rows

    try:
        with open(path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = row.get("participant_id")
                if pid:
                    rows[pid] = row
    except Exception as e:
        print(f"[csv_storage] Error reading master CSV: {e}")
    return rows


def _write_rows(rows: dict[str, dict], site: str | None = None):
    """Write all rows atomically to master CSV."""
    path = _csv_path(site)
    os.makedirs(_site_dir(site), exist_ok=True)
    temp_path = path + ".tmp"
    try:
        with open(temp_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            for row in rows.values():
                # Ensure all fields exist
                full_row = {fn: row.get(fn, "") for fn in FIELDNAMES}
                writer.writerow(full_row)
        
        # Atomic replace
        os.replace(temp_path, path)
        print(f"[csv_storage] Updated {path} ({len(rows)} participants)")
    except Exception as e:
        print(f"[csv_storage] Error writing master CSV: {e}")
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def update_master_csv_task(
    participant_id: str,
    task_id: int,
    language: str,
    label: int,
    confidence: float,
    site: str | None = None,
):
    """Update or insert task-level prediction and confidence score for a participant."""
    with _csv_lock:
        rows = _read_rows(site)
        row = rows.get(participant_id, {
            "participant_id": participant_id,
            "folder_path": _folder_path(participant_id, site),
            "language": language or "english",
            "status": "in_progress",
        })

        pred_text = "Parkinson's" if label == 1 else "Healthy"
        score_val = f"{confidence:.4f}" if confidence is not None else ""

        row[f"task_{task_id}_prediction"] = pred_text
        row[f"task_{task_id}_score"] = score_val
        if language:
            row["language"] = language
        row["folder_path"] = _folder_path(participant_id, site)
        row["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        rows[participant_id] = row
        _write_rows(rows, site)


def clear_master_csv_task(participant_id: str, task_id: int, site: str | None = None):
    """Clear a single task's score and prediction when user retries or refreshes."""
    with _csv_lock:
        if not os.path.exists(_csv_path(site)):
            return
        rows = _read_rows(site)
        if participant_id in rows:
            rows[participant_id][f"task_{task_id}_prediction"] = ""
            rows[participant_id][f"task_{task_id}_score"] = ""
            rows[participant_id]["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            _write_rows(rows, site)


def update_master_csv_final(participant_id: str, final_label: int, avg_confidence: float, site: str | None = None):
    """Update the final prediction and final confidence score for a completed session."""
    with _csv_lock:
        rows = _read_rows(site)
        if participant_id not in rows:
            rows[participant_id] = {
                "participant_id": participant_id,
                "folder_path": _folder_path(participant_id, site),
            }
        row = rows[participant_id]
        pred_text = "Parkinson's" if final_label == 1 else "Healthy"
        row["final_prediction"] = pred_text
        row["final_score"] = f"{avg_confidence:.4f}" if avg_confidence is not None else ""
        row["status"] = "completed"
        row["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        rows[participant_id] = row
        _write_rows(rows, site)


def remove_master_csv_participant(participant_id: str, site: str | None = None):
    """Remove participant row completely when they retake the assessment."""
    with _csv_lock:
        if not os.path.exists(_csv_path(site)):
            return
        rows = _read_rows(site)
        if participant_id in rows:
            del rows[participant_id]
            _write_rows(rows, site)
