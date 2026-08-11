#!/usr/bin/env python3
"""Validate labeled clips and build the deterministic v1 split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


class ManifestConflict(RuntimeError):
    """A logical clip has conflicting labels or bytes."""


REQUIRED_META = (
    "session_id", "clip_index", "start_frame", "end_frame", "range_mm",
    "padded_240x240",
)
ROW_KEYS = (
    "schema_version", "clip_id", "source_path", "source_sha256",
    "session_id", "clip_index", "start_frame", "end_frame", "label",
    "label_name", "split",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_json_scalar(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise ValueError("meta_json_not_scalar")
        value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        value = bytes(value).decode("utf-8")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("meta_json_not_object")
    return parsed


def load_split_config(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("split config must have schema_version: 1")
    splits = raw.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        raise ValueError("split config must define train, val, and test")
    assignments: dict[str, str] = {}
    for split in ("train", "val", "test"):
        sessions = splits[split]
        if not isinstance(sessions, list) or not all(isinstance(v, str) for v in sessions):
            raise ValueError(f"split {split} must be a session list")
        for session in sessions:
            if session in assignments:
                raise ValueError(f"session appears in multiple splits: {session}")
            assignments[session] = split
    if len(assignments) != 55:
        raise ValueError(f"fall split v1 must assign exactly 55 sessions, got {len(assignments)}")
    return assignments, raw


def _relative_source(path_text: str, data_root: Path) -> tuple[Path, str]:
    declared = Path(path_text)
    resolved = declared if declared.is_absolute() else data_root / declared
    resolved = resolved.resolve()
    root = data_root.resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("source_outside_data_root") from exc
    return resolved, relative


def validate_candidate(
    source_text: str,
    label: Any,
    data_root: Path,
    assignments: dict[str, str],
) -> tuple[dict[str, Any] | None, str | None, int]:
    """Return (validated row, rejection code, nonfinite depth count)."""
    try:
        path, relative = _relative_source(source_text, data_root)
    except Exception:
        return None, "source_outside_data_root", 0
    if not path.is_file():
        return None, "missing_file", 0
    if path.stat().st_size == 0:
        return None, "zero_byte_file", 0
    if type(label) is not int or label not in (0, 1):
        return None, "unsupported_label", 0

    try:
        with np.load(path, allow_pickle=False) as archive:
            if any(key not in archive.files for key in ("depth", "conf", "meta_json")):
                return None, "missing_required_key", 0
            depth = archive["depth"]
            conf = archive["conf"]
            if not (np.issubdtype(depth.dtype, np.number) and np.issubdtype(conf.dtype, np.number)):
                return None, "nonnumeric_array", 0
            if depth.ndim != 3 or conf.ndim != 3 or depth.shape != conf.shape:
                return None, "array_shape_mismatch", 0
            if depth.shape[0] != 24:
                return None, "wrong_frame_count", 0
            try:
                meta = _decode_json_scalar(archive["meta_json"])
            except Exception:
                return None, "invalid_metadata", 0
            if any(key not in meta for key in REQUIRED_META):
                return None, "missing_metadata_field", 0
            padded = meta["padded_240x240"]
            if type(padded) is not bool:
                return None, "invalid_padding_metadata", 0
            expected_shape = (24, 240, 240) if padded else (24, 180, 240)
            if depth.shape != expected_shape:
                return None, "shape_padding_mismatch", 0
            range_mm = float(meta["range_mm"])
            if not np.isfinite(range_mm) or range_mm <= 0:
                return None, "invalid_range_mm", 0
            finite_positive = np.isfinite(depth) & (depth > 0)
            if not finite_positive.any():
                return None, "all_zero_or_invalid_depth", int((~np.isfinite(depth)).sum())
            nonfinite = int((~np.isfinite(depth)).sum())
            if "times" in archive.files:
                times = archive["times"]
                if times.shape != (24,) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
                    return None, "invalid_times", nonfinite
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return None, "unreadable_npz", 0
    except Exception:
        return None, "unreadable_npz", 0

    try:
        session_id = str(meta["session_id"])
        clip_index = int(meta["clip_index"])
        start_frame = int(meta["start_frame"])
        end_frame = int(meta["end_frame"])
    except (TypeError, ValueError):
        return None, "invalid_metadata_value", nonfinite
    if session_id not in assignments:
        return None, "unknown_session", nonfinite
    identity = f"{session_id}|{clip_index}|{start_frame}|{end_frame}"
    clip_id = "clip_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    row = {
        "schema_version": 1,
        "clip_id": clip_id,
        "source_path": relative,
        "source_sha256": sha256_file(path),
        "session_id": session_id,
        "clip_index": clip_index,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "label": label,
        "label_name": "pos" if label == 1 else "neg",
        "split": assignments[session_id],
        "_identity": identity,
    }
    return row, None, nonfinite


def build_manifest(
    labels_path: Path,
    split_config_path: Path,
    data_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    assignments, split_config = load_split_config(split_config_path)
    labels_raw = labels_path.read_bytes()
    store = json.loads(labels_raw)
    items = store.get("items")
    if not isinstance(items, dict):
        raise ValueError("labels JSON must contain an items object")

    candidates = [
        (str(source), value.get("label") if isinstance(value, dict) else None)
        for source, value in items.items()
        if "clip_" in str(source)
    ]
    candidates.sort(key=lambda item: item[0])
    rejections: dict[str, str] = {}
    rejection_counts: Counter[str] = Counter()
    nonfinite_samples = 0
    by_identity: dict[str, dict[str, Any]] = {}
    clip_identities: dict[str, str] = {}
    duplicate_count = 0
    conflict_count = 0

    for source, label in candidates:
        row, reason, nonfinite = validate_candidate(source, label, data_root, assignments)
        nonfinite_samples += nonfinite
        if reason:
            try:
                _, report_path = _relative_source(source, data_root)
            except Exception:
                report_path = Path(source).name
            rejections[report_path] = reason
            rejection_counts[reason] += 1
            continue
        assert row is not None
        identity = row.pop("_identity")
        prior = by_identity.get(identity)
        if prior is not None:
            if prior["label"] != row["label"]:
                conflict_count += 1
                raise ManifestConflict(f"label_conflict: {identity}")
            if prior["source_sha256"] != row["source_sha256"]:
                conflict_count += 1
                raise ManifestConflict(f"content_conflict: {identity}")
            duplicate_count += 1
            continue
        previous_identity = clip_identities.get(row["clip_id"])
        if previous_identity is not None and previous_identity != identity:
            conflict_count += 1
            raise ManifestConflict(f"clip_id_hash_collision: {row['clip_id']}")
        clip_identities[row["clip_id"]] = identity
        by_identity[identity] = row

    rows = sorted(by_identity.values(), key=lambda row: row["clip_id"])
    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        counts[split] = {
            "neg": sum(row["label"] == 0 for row in split_rows),
            "pos": sum(row["label"] == 1 for row in split_rows),
            "total": len(split_rows),
        }
    counts["all"] = {
        "neg": sum(row["label"] == 0 for row in rows),
        "pos": sum(row["label"] == 1 for row in rows),
        "total": len(rows),
    }
    expected = split_config.get("expected_counts")
    if expected and counts != expected:
        raise ValueError(f"manifest counts do not match split config: {counts} != {expected}")

    sessions = {
        split: sorted({row["session_id"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
    session_sets = [set(sessions[name]) for name in ("train", "val", "test")]
    zero_overlap = not any(session_sets[i] & session_sets[j] for i in range(3) for j in range(i + 1, 3))
    report = {
        "schema_version": 1,
        "source_label_sha256": hashlib.sha256(labels_raw).hexdigest(),
        "split_config_sha256": sha256_file(split_config_path),
        "manifest_sha256": "",
        "counts": {
            "candidate": len(candidates),
            "valid": len(rows),
            "rejected": len(rejections),
            "duplicate": duplicate_count,
            "conflict": conflict_count,
            "nonfinite_depth_samples": nonfinite_samples,
            "by_split_label": counts,
        },
        "sessions": sessions,
        "rejections": {path: rejections[path] for path in sorted(rejections)},
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "assertions": {
            "unique_identities": len(by_identity) == len(rows),
            "unique_clip_ids": len(clip_identities) == len(rows),
            "full_split_coverage": {row["session_id"] for row in rows} == set(assignments),
            "zero_session_overlap": zero_overlap,
        },
    }
    return rows, report


def manifest_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps({key: row[key] for key in ROW_KEYS}, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def materialize(rows: list[dict[str, Any]], data_root: Path, out_dir: Path, copy: bool) -> None:
    for row in rows:
        destination = out_dir / row["split"] / row["label_name"] / f"{row['clip_id']}.npz"
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = (data_root / row["source_path"]).resolve()
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() and destination.resolve() == source and not copy:
                continue
            destination.unlink()
        if copy:
            shutil.copy2(source, destination)
        else:
            destination.symlink_to(source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-json", "--labels_json", dest="labels_json", required=True)
    parser.add_argument("--split-config", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--materialize-dir", "--out-dir", "--out_dir", dest="materialize_dir")
    parser.add_argument("--copy", action="store_true", help="copy instead of symlink when materializing")
    args = parser.parse_args()

    labels_path = Path(args.labels_json)
    split_path = Path(args.split_config)
    manifest_path = Path(args.manifest_out)
    report_path = Path(args.report_out)
    rows, report = build_manifest(labels_path, split_path, Path(args.data_root))
    serialized = manifest_bytes(rows)
    report["manifest_sha256"] = hashlib.sha256(serialized).hexdigest()
    report_payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")

    targets = [report_path] if args.validate_only else [manifest_path, report_path]
    if not args.force and any(path.exists() for path in targets):
        raise SystemExit("output exists; pass --force to replace generated files atomically")
    if not args.validate_only:
        atomic_write(manifest_path, serialized)
    atomic_write(report_path, report_payload)
    if args.materialize_dir:
        materialize(rows, Path(args.data_root), Path(args.materialize_dir), args.copy)
    print(f"validated {len(rows)} unique clips; manifest_sha256={report['manifest_sha256']}")


if __name__ == "__main__":
    main()
