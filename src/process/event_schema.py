"""Shared schema and atomic JSONL helpers for v2 session/event data."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 2
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
PARTITIONS = {"development", "holdout"}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must match [A-Za-z0-9_-]+")
    return value


def read_jsonl(path: str | Path, *, missing_ok: bool = False) -> list[dict[str, Any]]:
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number} is not a JSON object")
        rows.append(value)
    return rows


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name); handle.write(payload); handle.flush(); os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    ordered = list(rows)
    payload = b"".join(
        (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        for row in ordered
    )
    atomic_write_bytes(path, payload)


def validate_session_row(row: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "session_id", "source_path", "source_size", "source_mtime_ns",
        "scene_id", "subject_id", "camera_id", "protocol_id", "frame_count",
        "duration_seconds", "saved_fps_est", "partition",
    }
    missing = required - set(row)
    if missing:
        raise ValueError(f"session row missing fields: {sorted(missing)}")
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("session schema_version must be 2")
    validate_id(row["session_id"], "session_id"); validate_id(row["scene_id"], "scene_id")
    validate_id(row["camera_id"], "camera_id"); validate_id(row["protocol_id"], "protocol_id")
    if row["subject_id"] is not None:
        validate_id(row["subject_id"], "subject_id")
    elif row.get("subject_status") != "legacy_unverified":
        raise ValueError("null subject_id requires subject_status=legacy_unverified")
    if row["partition"] not in PARTITIONS:
        raise ValueError("partition must be development or holdout")
    if int(row["frame_count"]) <= 0 or float(row["duration_seconds"]) < 0 or float(row["saved_fps_est"]) <= 0:
        raise ValueError("invalid session frame count, duration, or FPS")
    if int(row["source_size"]) <= 0 or int(row["source_mtime_ns"]) < 0:
        raise ValueError("invalid session source identity")
    return row


def validate_event_row(row: dict[str, Any], sessions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    required = {
        "schema_version", "session_id", "event_id", "event_type", "start_frame",
        "end_frame", "annotation_status", "annotator_id", "updated_utc",
    }
    missing = required - set(row)
    if missing:
        raise ValueError(f"event row missing fields: {sorted(missing)}")
    if row["schema_version"] != SCHEMA_VERSION or row["event_type"] != "fall":
        raise ValueError("only schema-v2 fall events are supported")
    session_id = validate_id(row["session_id"], "session_id")
    validate_id(row["event_id"], "event_id"); validate_id(row["annotator_id"], "annotator_id")
    if session_id not in sessions:
        raise ValueError(f"event references unknown session: {session_id}")
    start = int(row["start_frame"]); end = int(row["end_frame"])
    if not 0 <= start < end <= int(sessions[session_id]["frame_count"]):
        raise ValueError(f"event interval is outside session bounds: {row['event_id']}")
    if row["annotation_status"] not in {"candidate", "approved", "rejected"}:
        raise ValueError("invalid annotation_status")
    return row


def validate_tables(
    sessions: Iterable[dict[str, Any]], events: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    session_rows = [validate_session_row(dict(row)) for row in sessions]
    session_map: dict[str, dict[str, Any]] = {}
    for row in session_rows:
        if row["session_id"] in session_map:
            raise ValueError(f"duplicate session_id: {row['session_id']}")
        session_map[row["session_id"]] = row
    event_rows = [validate_event_row(dict(row), session_map) for row in events]
    event_ids: set[str] = set()
    approved: dict[str, list[dict[str, Any]]] = {}
    for row in event_rows:
        if row["event_id"] in event_ids:
            raise ValueError(f"duplicate event_id: {row['event_id']}")
        event_ids.add(row["event_id"])
        if row["annotation_status"] == "approved":
            approved.setdefault(row["session_id"], []).append(row)
    for session_id, rows in approved.items():
        rows.sort(key=lambda row: (int(row["start_frame"]), int(row["end_frame"])))
        for left, right in zip(rows, rows[1:]):
            if int(right["start_frame"]) < int(left["end_frame"]):
                raise ValueError(f"approved fall events overlap in {session_id}")
    return session_rows, event_rows


def save_tables(
    sessions_path: str | Path,
    events_path: str | Path,
    sessions: Iterable[dict[str, Any]],
    events: Iterable[dict[str, Any]],
) -> None:
    session_rows, event_rows = validate_tables(sessions, events)
    atomic_write_jsonl(sessions_path, sorted(session_rows, key=lambda row: row["session_id"]))
    atomic_write_jsonl(events_path, sorted(event_rows, key=lambda row: (row["session_id"], row["event_id"])))
