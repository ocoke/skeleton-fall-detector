#!/usr/bin/env python3
"""Annotate fall intervals on complete session NPZ timelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.process.event_schema import (
    SCHEMA_VERSION, read_jsonl, save_tables, utc_now, validate_id, validate_tables,
)


def decode_meta(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray): value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)): value = bytes(value).decode("utf-8")
    parsed = json.loads(value)
    if not isinstance(parsed, dict): raise ValueError("meta_json must encode an object")
    return parsed


def inspect_session(path: Path, root: Path, partition: str = "development") -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    if path.name != "session.npz" or not path.is_file():
        raise ValueError(f"not a session archive: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"depth", "conf", "times", "meta_json"}
        if not required.issubset(archive.files):
            raise ValueError(f"session missing keys: {sorted(required - set(archive.files))}")
        depth = archive["depth"].copy(); conf = archive["conf"].copy()
        times = archive["times"].astype(np.float64); meta = decode_meta(archive["meta_json"])
    if depth.ndim != 3 or conf.shape != depth.shape or times.shape != (len(depth),) or len(depth) == 0:
        raise ValueError("session arrays are not temporally aligned")
    if not np.isfinite(times).all() or (len(times) > 1 and np.any(np.diff(times) <= 0)):
        raise ValueError("session timestamps must be finite and strictly increasing")
    session_id = str(meta.get("session_id", path.parent.name))
    scene_id = str(meta.get("scene_id", "legacy")); subject_id = meta.get("subject_id")
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    fps = float(meta.get("saved_fps_est") or ((len(times) - 1) / duration if duration > 0 else meta.get("target_fps", 8)))
    stat = path.stat()
    row = {
        "schema_version": SCHEMA_VERSION, "session_id": session_id, "source_path": relative,
        "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
        "scene_id": scene_id, "subject_id": subject_id,
        "camera_id": str(meta.get("camera_id", "legacy_camera")),
        "protocol_id": str(meta.get("protocol_id", "legacy_capture")),
        "frame_count": len(depth), "duration_seconds": duration, "saved_fps_est": fps,
        "partition": partition,
    }
    if meta.get("created_utc"):row["created_utc"]=str(meta["created_utc"])
    if subject_id is None: row["subject_status"] = "legacy_unverified"
    return row, depth, times


def discover_sessions(root: Path, partition: str = "development") -> tuple[list[dict[str, Any]], dict[str, Path]]:
    rows = []; arrays = {}
    for path in sorted(root.rglob("session.npz")):
        row, _, _ = inspect_session(path, root, partition)
        rows.append(row); arrays[row["session_id"]] = path
    validate_tables(rows, [])
    return rows, arrays


def next_event_id(session_id: str, events: list[dict[str, Any]]) -> str:
    used = {row["event_id"] for row in events if row["session_id"] == session_id}
    number = 1
    while f"{session_id}_fall_{number:03d}" in used: number += 1
    return f"{session_id}_fall_{number:03d}"


def add_event(
    events: list[dict[str, Any]], sessions: list[dict[str, Any]], session_id: str,
    start: int, end: int, annotator_id: str, event_id: str | None = None,
) -> dict[str, Any]:
    row = {
        "schema_version": SCHEMA_VERSION, "session_id": session_id,
        "event_id": event_id or next_event_id(session_id, events), "event_type": "fall",
        "start_frame": int(start), "end_frame": int(end), "annotation_status": "approved",
        "annotator_id": annotator_id, "updated_utc": utc_now(),
    }
    candidate = [existing for existing in events if existing.get("event_id") != row["event_id"]] + [row]
    validate_tables(sessions, candidate)
    events[:] = candidate
    return row


def _draw_timeline(canvas: np.ndarray, frame: int, count: int, events: list[dict[str, Any]], candidate: tuple[int | None, int | None]) -> None:
    width = canvas.shape[1]; y = canvas.shape[0] - 12
    cv2.line(canvas, (4, y), (width - 5, y), (120, 120, 120), 2)
    scale = (width - 10) / max(1, count)
    for event in events:
        cv2.line(canvas, (5 + int(event["start_frame"] * scale), y), (5 + int(event["end_frame"] * scale), y), (0, 0, 255), 5)
    for value, color in zip(candidate, ((0, 255, 255), (255, 255, 0))):
        if value is not None: cv2.circle(canvas, (5 + int(value * scale), y), 4, color, -1)
    cv2.circle(canvas, (5 + int(frame * scale), y), 3, (255, 255, 255), -1)


def run_ui(
    sessions: list[dict[str, Any]], arrays: dict[str, Path],
    events: list[dict[str, Any]], sessions_out: Path, events_out: Path, annotator_id: str,
) -> None:
    window = "Fall event labeler"; cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    session_index = 0; frame_index = 0; paused = False; start = end = None; delete_pending = None;loaded_session=None;depth=times=None
    while sessions:
        session = sessions[session_index]
        if loaded_session!=session["session_id"]:
            with np.load(arrays[session["session_id"]],allow_pickle=False) as archive:depth=archive["depth"].astype(np.float32);times=archive["times"].astype(np.float64)
            loaded_session=session["session_id"]
        count = len(depth)
        frame_index = min(frame_index, count - 1)
        gray = np.clip(depth[frame_index] * 255.0, 0, 255).astype(np.uint8)
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        current = [row for row in events if row["session_id"] == session["session_id"] and row["annotation_status"] == "approved"]
        elapsed = float(times[frame_index] - times[0])
        cv2.putText(canvas, f"{session['session_id']} scene={session['scene_id']}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .40, (255,255,255), 1)
        cv2.putText(canvas, f"frame {frame_index}/{count-1} t={elapsed:.3f}s fps={session['saved_fps_est']:.2f}", (5, 36), cv2.FONT_HERSHEY_SIMPLEX, .40, (255,255,255), 1)
        _draw_timeline(canvas, frame_index, count, current, (start, end)); cv2.imshow(window, canvas)
        key = cv2.waitKeyEx(0 if paused else max(1, round(1000 / session["saved_fps_est"])))
        if key in (ord("q"), 27): save_tables(sessions_out, events_out, sessions, events); break
        if key == ord(" "): paused = not paused
        elif key == ord("["): start = frame_index
        elif key == ord("]"): end = min(count, frame_index + 1)
        elif key == ord("a") and start is not None and end is not None:
            corrections=[row for row in current if max(start,int(row["start_frame"]))<min(end,int(row["end_frame"]))]
            if len(corrections)>1:raise ValueError("candidate correction overlaps multiple approved events")
            add_event(events,sessions,session["session_id"],start,end,annotator_id,corrections[0]["event_id"] if corrections else None);start=end=None
            save_tables(sessions_out, events_out, sessions, events)
        elif key == ord("d") and current:
            selected = min(current, key=lambda row: abs((row["start_frame"] + row["end_frame"]) / 2 - frame_index))
            if delete_pending == selected["event_id"]:
                events.remove(selected); delete_pending = None; save_tables(sessions_out, events_out, sessions, events)
            else: delete_pending = selected["event_id"]
        elif key == ord("s"): save_tables(sessions_out, events_out, sessions, events)
        elif key == ord("n"): session_index = min(len(sessions)-1, session_index+1); frame_index = 0; start = end = None
        elif key == ord("p"): session_index = max(0, session_index-1); frame_index = 0; start = end = None
        elif key in (81, 2424832): frame_index = max(0, frame_index - 1); paused = True
        elif key in (83, 2555904): frame_index = min(count - 1, frame_index + 1); paused = True
        elif key in (2162688,): frame_index = max(0, frame_index - 8); paused = True
        elif key in (2228224,): frame_index = min(count - 1, frame_index + 8); paused = True
        elif not paused: frame_index = (frame_index + 1) % count
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-root", required=True)
    parser.add_argument("--sessions-out", required=True)
    parser.add_argument("--events-out", required=True)
    parser.add_argument("--annotator-id", required=True)
    parser.add_argument("--partition", choices=("development", "holdout"), default="development")
    args = parser.parse_args(); validate_id(args.annotator_id, "annotator_id")
    discovered, arrays = discover_sessions(Path(args.sessions_root), args.partition)
    existing_sessions = {row["session_id"]: row for row in read_jsonl(args.sessions_out, missing_ok=True)}
    existing_sessions.update({row["session_id"]: row for row in discovered})
    sessions = sorted(existing_sessions.values(), key=lambda row: row["session_id"])
    events = read_jsonl(args.events_out, missing_ok=True); validate_tables(sessions, events)
    missing={row["session_id"] for row in sessions}-set(arrays)
    if missing:raise ValueError(f"sessions-out contains sessions outside --sessions-root: {sorted(missing)}")
    save_tables(args.sessions_out, args.events_out, sessions, events)
    run_ui(sessions, arrays, events, Path(args.sessions_out), Path(args.events_out), args.annotator_id)


if __name__ == "__main__": main()
