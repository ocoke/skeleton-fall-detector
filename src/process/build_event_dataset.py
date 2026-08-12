#!/usr/bin/env python3
"""Build the immutable session-grouped v2 development clip/fold tables."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.process.event_schema import atomic_write_bytes, atomic_write_jsonl, read_jsonl, validate_tables


def readable_clip_id(session_id: str, start: int, end: int) -> str:
    return f"clip_{session_id}_{start:08d}_{end:08d}"


def overlap(start: int, end: int, event: dict[str, Any]) -> int:
    return max(0, min(end, int(event["end_frame"])) - max(start, int(event["start_frame"])))


def associate_event(
    session_id: str, start: int, end: int, label: int, events_by_session: dict[str, list[dict[str, Any]]],
) -> str | None:
    overlaps = [(overlap(start, end, event), event["event_id"]) for event in events_by_session.get(session_id, [])]
    positive = sorted(((amount, event_id) for amount, event_id in overlaps if amount > 0), reverse=True)
    if label == 0:
        if positive: raise ValueError(f"negative clip overlaps approved fall event: {session_id}:{start}-{end}")
        return None
    if label != 1: return None
    if not positive: raise ValueError(f"positive clip has no approved fall overlap: {session_id}:{start}-{end}")
    if len(positive) > 1 and positive[0][0] == positive[1][0]:
        raise ValueError(f"positive clip has equal-overlap event tie: {session_id}:{start}-{end}")
    return positive[0][1]


def assign_folds(session_stats: dict[str, dict[str, float]], folds: int = 5, seed: int = 42) -> dict[str, int]:
    if folds < 2 or len(session_stats) < folds: raise ValueError("fold count must be between 2 and the session count")
    rng = random.Random(seed); ties = {session: rng.random() for session in session_stats}
    order = sorted(
        session_stats,
        key=lambda session: (
            -session_stats[session]["event_count"], -session_stats[session]["positive_clips"],
            -session_stats[session]["nonfall_duration"], ties[session], session,
        ),
    )
    totals = {key: sum(value[key] for value in session_stats.values()) for key in ("event_count", "positive_clips", "nonfall_duration")}
    buckets = [{"event_count": 0.0, "positive_clips": 0.0, "nonfall_duration": 0.0, "sessions": 0.0} for _ in range(folds)]
    assignments = {}
    for session in order:
        stat = session_stats[session]
        choices = []
        for fold in range(folds):
            candidate = [dict(bucket) for bucket in buckets]
            for key in ("event_count", "positive_clips", "nonfall_duration"):
                candidate[fold][key] += stat[key]
            candidate[fold]["sessions"] += 1
            # Priority-ordered imbalance tuple from the handoff.
            objective = []
            for key in ("event_count", "positive_clips", "nonfall_duration", "sessions"):
                values = [bucket[key] for bucket in candidate]
                normalizer = totals.get(key, len(session_stats)) or 1.0
                objective.append((max(values) - min(values)) / normalizer)
            choices.append((tuple(objective), fold))
        chosen = min(choices)[1]; assignments[session] = chosen
        for key in ("event_count", "positive_clips", "nonfall_duration"):
            buckets[chosen][key] += stat[key]
        buckets[chosen]["sessions"] += 1
    return assignments


def _source_identity(path: Path, strict: bool) -> dict[str, Any]:
    stat = path.stat(); result = {"source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns}
    if strict:
        from src.process.pose import sha256_file
        result["source_sha256"] = sha256_file(path)
    return result


def _session_source_identity(session:dict[str,Any],data_root:Path,strict:bool)->dict[str,Any]:
    identity=_source_identity(data_root/session["source_path"],strict)
    if identity["source_size"]!=int(session["source_size"]) or identity["source_mtime_ns"]!=int(session["source_mtime_ns"]):raise ValueError(f"session source identity changed: {session['session_id']}")
    return identity


def _legacy_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def build_dataset(
    legacy_rows: Iterable[dict[str, Any]], sessions: list[dict[str, Any]], events: list[dict[str, Any]],
    data_root: Path, folds: int, seed: int, strict_integrity: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    sessions, events = validate_tables(sessions, events)
    if any(row["partition"] != "development" for row in sessions):
        raise ValueError("development dataset builder rejects holdout session rows")
    session_map = {row["session_id"]: row for row in sessions}
    events_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event["annotation_status"] == "approved": events_by_session[event["session_id"]].append(event)

    clips: list[dict[str, Any]] = []; audit = Counter(); identities: set[tuple[str, int, int]] = set()
    represented_sessions: set[str] = set()
    for original in legacy_rows:
        label = int(original["label"]); audit[f"legacy_label_{label}"] += 1
        if label not in (-1, 0, 1): raise ValueError("legacy label must be -1, 0, or 1")
        session_id = str(original["session_id"]); start = int(original["start_frame"]); end = int(original["end_frame"])
        if session_id not in session_map: raise ValueError(f"legacy clip session is not annotated: {session_id}")
        identity = (session_id, start, end)
        if identity in identities: raise ValueError(f"duplicate clip identity: {identity}")
        identities.add(identity); represented_sessions.add(session_id)
        # Re-slice the canonical full session so measured timestamps survive
        # into pose extraction and streaming replay. Legacy clip paths remain
        # only an input-label audit source.
        source_identity=_session_source_identity(session_map[session_id],data_root,strict_integrity)
        event_id = associate_event(session_id, start, end, label, events_by_session)
        row = {
            "schema_version": 2, "clip_id": readable_clip_id(session_id, start, end),
            "source_path": session_map[session_id]["source_path"], **source_identity,
            "source_frame_start": start, "source_frame_end": end,
            "session_id": session_id, "start_frame": start, "end_frame": end,
            "label": label, "label_name": "pos" if label == 1 else "neg" if label == 0 else "unsure",
            "event_id": event_id, "scene_id": session_map[session_id]["scene_id"],
            "saved_fps_est": session_map[session_id]["saved_fps_est"], "partition": "development",
        }
        clips.append(row)

    # New session archives are sliced deterministically into the same 3-second,
    # one-second-stride development windows without destroying the timeline.
    for session in sessions:
        if session["session_id"] in represented_sessions: continue
        frame_count = int(session["frame_count"]); fps = float(session["saved_fps_est"])
        window = max(1, round(3 * fps)); stride = max(1, round(fps))
        source_identity = _session_source_identity(session,data_root,strict_integrity)
        for start in range(0, frame_count - window + 1, stride):
            end = start + window; matching = [(overlap(start, end, event), event) for event in events_by_session.get(session["session_id"], [])]
            matching = [(amount, event) for amount, event in matching if amount > 0]
            if len(matching) > 1:
                matching.sort(key=lambda item: item[0], reverse=True)
                if matching[0][0] == matching[1][0]: raise ValueError("derived window has equal-overlap event tie")
            label = 1 if matching else 0; event_id = max(matching, key=lambda item: item[0])[1]["event_id"] if matching else None
            identity = (session["session_id"], start, end)
            if identity in identities: raise ValueError(f"duplicate clip identity: {identity}")
            identities.add(identity)
            clips.append({
                "schema_version": 2, "clip_id": readable_clip_id(session["session_id"], start, end),
                "source_path": session["source_path"], **source_identity,
                "source_frame_start": start, "source_frame_end": end,
                "session_id": session["session_id"], "start_frame": start, "end_frame": end,
                "label": label, "label_name": "pos" if label else "neg", "event_id": event_id,
                "scene_id": session["scene_id"], "saved_fps_est": fps, "partition": "development",
            })

    session_stats = {}
    for session in sessions:
        sid = session["session_id"]; session_clips = [row for row in clips if row["session_id"] == sid]
        event_duration = sum((event["end_frame"] - event["start_frame"]) / session["saved_fps_est"] for event in events_by_session.get(sid, []))
        session_stats[sid] = {
            "event_count": float(len(events_by_session.get(sid, []))),
            "positive_clips": float(sum(row["label"] == 1 for row in session_clips)),
            "nonfall_duration": max(0.0, float(session["duration_seconds"]) - event_duration),
        }
    assignments = assign_folds(session_stats, folds, seed)
    for row in clips: row["fold"] = assignments[row["session_id"]]
    clips.sort(key=lambda row: (row["session_id"], row["start_frame"], row["end_frame"]))
    report = {
        "schema_version": 2, "seed": seed, "fold_count": folds,
        "counts": {"sessions": len(sessions), "events": len([e for e in events if e["annotation_status"] == "approved"]), "clips": len(clips), "labels": dict(Counter(row["label_name"] for row in clips))},
        "audit": dict(audit),
        "folds": {str(fold): {"sessions": sum(value == fold for value in assignments.values()), "clips": sum(row["fold"] == fold for row in clips)} for fold in range(folds)},
        "assertions": {"unique_clip_identity": len(identities) == len(clips), "session_isolated": all(len({row["fold"] for row in clips if row["session_id"] == sid}) <= 1 for sid in assignments), "no_holdout": all(row["partition"] == "development" for row in clips)},
    }
    return clips, assignments, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-manifest", required=True); parser.add_argument("--sessions", required=True)
    parser.add_argument("--events", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", default="."); parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--strict-integrity", action="store_true")
    args = parser.parse_args(); output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):raise SystemExit("event dataset output directory is not empty")
    output.mkdir(parents=True, exist_ok=True)
    sessions = read_jsonl(args.sessions); events = read_jsonl(args.events)
    clips, folds, report = build_dataset(_legacy_rows(Path(args.legacy_manifest)), sessions, events, Path(args.data_root), args.folds, args.seed, args.strict_integrity)
    atomic_write_jsonl(output / "clips.jsonl", clips); atomic_write_jsonl(output / "sessions.jsonl", sorted(sessions, key=lambda row: row["session_id"]))
    atomic_write_jsonl(output / "events.jsonl", sorted(events, key=lambda row: (row["session_id"], row["event_id"])))
    atomic_write_bytes(output / "folds.json", (json.dumps({"schema_version": 2, "fold_table_id": f"folds-{args.folds}-seed-{args.seed}", "seed": args.seed, "assignments": dict(sorted(folds.items()))}, indent=2, sort_keys=True) + "\n").encode())
    atomic_write_bytes(output / "validation_report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__": main()
