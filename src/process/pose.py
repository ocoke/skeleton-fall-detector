#!/usr/bin/env python3
"""Default manifest-driven Macchiato v9 / YOLO26 Nano pose extractor."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import tempfile
import platform
from collections import defaultdict
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np


POSE_SCHEMA_VERSION = 9
ESTIMATOR_NAME = "macchiato-v9-yolo26n-pose"
UPSTREAM_TAG = "v9.0.0"
UPSTREAM_COMMIT = "b4310dec801ea442b8609909dce4ebd3eff03185"
RAW_HEIGHT = 180
RAW_WIDTH = 240
PAD_TOP = 30
FRAME_DIAGONAL = math.hypot(RAW_WIDTH, RAW_HEIGHT)

COCO17_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
COCO17_EDGES = (
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
)


class Predictor(Protocol):
    def predict(self, *, source: Any, imgsz: int, conf: float, device: str, verbose: bool) -> Sequence[Any]: ...


@dataclass(frozen=True)
class Candidate:
    bbox: np.ndarray
    box_conf: float
    xy: np.ndarray
    kp_conf: np.ndarray
    source_index: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(path: Path, expected_sha256: str | None = None, expected_size: int | None = None) -> str | None:
    """Validate readability; checksums are opt-in release metadata."""
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("model file is empty")
    if expected_size is not None and size != expected_size:
        raise ValueError(f"checkpoint size mismatch: expected {expected_size}, got {size}")
    actual = sha256_file(path) if expected_sha256 is not None else None
    if expected_sha256 is not None and actual != expected_sha256.lower():
        raise ValueError(f"checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return actual


def verify_ultralytics_version() -> str:
    try:
        actual = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("ultralytics is not installed") from exc
    return actual


def model_file_identity(path: Path, model_id: str, notes: str | None, strict_integrity: bool) -> dict[str, Any]:
    if not model_id or not all(character.isalnum() or character in "_-" for character in model_id):
        raise ValueError("model_id must match [A-Za-z0-9_-]+")
    verify_checkpoint(path); stat = path.stat()
    result = {
        "model_id": model_id, "filename": path.name, "file_size": stat.st_size,
        "file_mtime_ns": stat.st_mtime_ns, "notes": notes or None,
    }
    if strict_integrity: result["sha256"] = sha256_file(path)
    return result


def predictor_contract(predictor: Any) -> dict[str, Any]:
    task = getattr(predictor, "task", None) or getattr(getattr(predictor, "model", None), "task", None)
    model = getattr(predictor, "model", None); keypoint_shape = getattr(model, "kpt_shape", None)
    if keypoint_shape is None and isinstance(getattr(model, "yaml", None), dict):
        keypoint_shape = model.yaml.get("kpt_shape")
    if task != "pose": raise ValueError(f"model task must be pose, got {task!r}")
    if keypoint_shape is None or int(keypoint_shape[0]) != 17:
        raise ValueError(f"model must expose exactly 17 keypoints, got {keypoint_shape!r}")
    metadata = getattr(model, "yaml", {}) if model is not None else {}
    return {"task": "pose", "keypoint_count": 17, "keypoint_shape": list(keypoint_shape), "metadata": {key: metadata.get(key) for key in ("nc", "names", "scale") if key in metadata}}


def probe_predictor(predictor: Predictor, real_frame: np.ndarray, imgsz: int, conf: float, device: str) -> dict[str, Any]:
    contract = predictor_contract(predictor)
    probes = [np.zeros((RAW_HEIGHT, RAW_WIDTH, 3), dtype=np.uint8), real_frame]
    results = list(predictor.predict(source=probes, imgsz=imgsz, conf=conf, device=device, verbose=False))
    if len(results) != 2: raise ValueError("model contract probe did not return one result per frame")
    for result in results: candidates_from_result(result)
    contract["synthetic_probe"] = "pass"; contract["development_frame_probe"] = "pass"
    return contract


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def decode_meta(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise ValueError("meta_json must be a scalar")
        value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        value = bytes(value).decode("utf-8")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("meta_json must contain a JSON object")
    return parsed


def canonical_raw_depth(stored_frame: np.ndarray, padded_240x240: bool) -> np.ndarray:
    if stored_frame.shape == (240, 240) and padded_240x240 is True:
        return stored_frame[30:210, :]
    if stored_frame.shape == (180, 240) and padded_240x240 is False:
        return stored_frame
    raise ValueError(
        f"unsupported depth shape/padding combination: {stored_frame.shape}, "
        f"padded_240x240={padded_240x240!r}"
    )


def depth_to_v9_image(stored_frame: np.ndarray, range_mm: float, padded_240x240: bool) -> np.ndarray:
    if not np.isfinite(range_mm) or range_mm <= 0:
        raise ValueError("range_mm must be finite and positive")
    raw = canonical_raw_depth(np.asarray(stored_frame), padded_240x240).astype(np.float32, copy=False)
    depth_mm = np.nan_to_num(raw * np.float32(range_mm), nan=0.0, posinf=0.0, neginf=0.0)
    gray = np.rint(np.clip(depth_mm, 0.0, 4000.0) * np.float32(255.0 / 4000.0)).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def raw_to_padded_xy(xy_raw: np.ndarray) -> np.ndarray:
    result = np.asarray(xy_raw, dtype=np.float32).copy()
    result[..., 1] += PAD_TOP
    return result


def padded_to_raw_xy(xy_240: np.ndarray) -> np.ndarray:
    result = np.asarray(xy_240, dtype=np.float32).copy()
    result[..., 1] -= PAD_TOP
    return result


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0])); y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2])); y2 = min(float(a[3]), float(b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _box_center(box: np.ndarray) -> np.ndarray:
    return np.asarray([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float32)


class TemporalAssociator:
    def __init__(self, joint_threshold: float = 0.30, max_gap: int = 2):
        self.joint_threshold = float(joint_threshold)
        self.max_gap = int(max_gap)
        self._previous: Candidate | None = None
        self._missed = 0

    def _miss(self) -> None:
        if self._previous is None:
            return
        self._missed += 1
        if self._missed > self.max_gap:
            self._previous = None
            self._missed = 0

    def select(self, candidates: Sequence[Candidate]) -> Candidate | None:
        if not candidates:
            self._miss()
            return None
        if self._previous is None:
            chosen = min(candidates, key=lambda c: (-c.box_conf, c.source_index))
            self._previous = chosen
            self._missed = 0
            return chosen

        scored: list[tuple[float, float, int, Candidate]] = []
        previous = self._previous
        previous_finite = np.isfinite(previous.xy).all(axis=1)
        for candidate in candidates:
            iou = box_iou(previous.bbox, candidate.bbox)
            common = (
                previous_finite
                & np.isfinite(candidate.xy).all(axis=1)
                & (previous.kp_conf >= self.joint_threshold)
                & (candidate.kp_conf >= self.joint_threshold)
            )
            if int(common.sum()) >= 3:
                displacement = float(np.median(np.linalg.norm(candidate.xy[common] - previous.xy[common], axis=1)))
            else:
                displacement = float(np.linalg.norm(_box_center(candidate.bbox) - _box_center(previous.bbox)))
            normalized = displacement / FRAME_DIAGONAL
            if iou < 0.05 and normalized > 0.25:
                continue
            cost = 0.5 * (1.0 - iou) + 0.5 * normalized
            scored.append((cost, -candidate.box_conf, candidate.source_index, candidate))
        if not scored:
            self._miss()
            return None
        chosen = min(scored, key=lambda item: item[:3])[3]
        self._previous = chosen
        self._missed = 0
        return chosen


def _to_numpy(value: Any) -> np.ndarray:
    if value is None:
        return np.empty((0,), dtype=np.float32)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def candidates_from_result(result: Any) -> list[Candidate]:
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None:
        return []
    xyxy = _to_numpy(getattr(boxes, "xyxy", None)).astype(np.float32, copy=False)
    box_conf = _to_numpy(getattr(boxes, "conf", None)).astype(np.float32, copy=False).reshape(-1)
    xy = _to_numpy(getattr(keypoints, "xy", None)).astype(np.float32, copy=False)
    kp_conf_value = getattr(keypoints, "conf", None)
    if kp_conf_value is None:
        return []
    kp_conf = _to_numpy(kp_conf_value).astype(np.float32, copy=False)
    if xyxy.ndim != 2 or xyxy.shape[1:] != (4,) or box_conf.ndim != 1:
        raise ValueError(f"unexpected YOLO box shapes: xyxy={xyxy.shape}, conf={box_conf.shape}")
    if xy.ndim != 3 or kp_conf.ndim != 2 or xy.shape[1:] != (17, 2) or kp_conf.shape[1:] != (17,):
        raise ValueError(f"unexpected YOLO keypoint shapes: xy={xy.shape}, conf={kp_conf.shape}")
    lengths = {len(xyxy), len(box_conf), len(xy), len(kp_conf)}
    if len(lengths) != 1:
        raise ValueError("YOLO box/keypoint candidate counts do not match")
    count = len(xyxy)
    return [
        Candidate(xyxy[i].copy(), float(box_conf[i]), xy[i].copy(), kp_conf[i].copy(), i)
        for i in range(count)
    ]


def predict_frames(
    predictor: Predictor,
    frames: Sequence[np.ndarray],
    batch_size: int,
    imgsz: int,
    det_conf: float,
    device: str,
) -> list[Any]:
    results: list[Any] = []
    for start in range(0, len(frames), batch_size):
        chunk = list(frames[start:start + batch_size])
        chunk_results = list(predictor.predict(
            source=chunk, imgsz=imgsz, conf=det_conf, device=device, verbose=False,
        ))
        if len(chunk_results) != len(chunk):
            raise RuntimeError(f"predictor returned {len(chunk_results)} results for {len(chunk)} frames")
        results.extend(chunk_results)
    if len(results) != len(frames):
        raise RuntimeError("predictor result order/count mismatch")
    return results


def selections_to_arrays(
    results: Sequence[Any], kp_conf_threshold: float, min_kps: int, track_max_gap: int,
) -> dict[str, np.ndarray]:
    count = len(results)
    xy_raw = np.full((count, 17, 2), np.nan, dtype=np.float32)
    kp_conf = np.zeros((count, 17), dtype=np.float32)
    detected = np.zeros(count, dtype=np.uint8)
    det_conf = np.zeros(count, dtype=np.float32)
    bbox = np.full((count, 4), np.nan, dtype=np.float32)
    associator = TemporalAssociator(joint_threshold=0.30, max_gap=track_max_gap)
    for frame_index, result in enumerate(results):
        selected = associator.select(candidates_from_result(result))
        if selected is None:
            continue
        coordinates = selected.xy.astype(np.float32, copy=True)
        confidence = np.clip(selected.kp_conf.astype(np.float32, copy=True), 0.0, 1.0)
        finite = np.isfinite(coordinates).all(axis=1)
        coordinates[~finite] = np.nan
        confidence[~finite] = 0.0
        xy_raw[frame_index] = coordinates
        kp_conf[frame_index] = confidence
        detected[frame_index] = 1
        det_conf[frame_index] = np.clip(selected.box_conf, 0.0, 1.0)
        bbox[frame_index] = selected.bbox
    finite = np.isfinite(xy_raw).all(axis=2)
    valid_kps = (finite & (kp_conf >= kp_conf_threshold)).sum(axis=1).astype(np.uint8)
    present = ((detected > 0) & (valid_kps >= min_kps)).astype(np.uint8)
    frame_conf = np.zeros(count, dtype=np.float32)
    top_count = min(6, kp_conf.shape[1])
    if top_count:
        top = np.partition(kp_conf, -top_count, axis=1)[:, -top_count:]
        frame_conf[present > 0] = top[present > 0].mean(axis=1)
    return {
        "xy_raw": xy_raw,
        "xy_240": raw_to_padded_xy(xy_raw),
        "kp_conf": kp_conf,
        "frame_conf": frame_conf,
        "valid_kps": valid_kps,
        "present": present,
        "detected": detected,
        "det_conf": det_conf,
        "bbox_xyxy_raw": bbox,
    }


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = path.read_bytes()
    rows = []
    seen: set[str] = set(); identities: set[tuple[str, int, int]] = set(); schemas = set()
    for line_number, line in enumerate(payload.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = {"schema_version", "clip_id", "source_path", "session_id", "label", "label_name"}
        if not required.issubset(row) or row["schema_version"] not in (1, 2):
            raise ValueError(f"invalid manifest row {line_number}")
        if row["clip_id"] in seen:
            raise ValueError(f"duplicate clip_id in manifest: {row['clip_id']}")
        if row["label_name"] not in ("pos", "neg", "unsure") or int(row["label"]) not in (-1, 0, 1):
            raise ValueError(f"invalid label in manifest row {line_number}")
        start = int(row.get("start_frame", row.get("clip_index", 0))); end = int(row.get("end_frame", start + 24))
        identity = (str(row["session_id"]), start, end)
        if identity in identities: raise ValueError(f"duplicate source identity in manifest: {identity}")
        identities.add(identity); schemas.add(row["schema_version"])
        seen.add(row["clip_id"])
        rows.append(row)
    stat = path.stat()
    return rows, {"path": portable_path(path), "file_size": stat.st_size, "file_mtime_ns": stat.st_mtime_ns, "row_count": len(rows), "schema_versions": sorted(schemas)}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


def portable_path(path: str | Path) -> str:
    value = Path(path)
    if not value.is_absolute():
        return value.as_posix()
    try:
        return value.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return value.name


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name); handle.write(payload); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_npz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez_compressed(temp, **payload)
        validate_pose_archive(temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def validate_pose_archive(path: Path) -> dict[str, Any]:
    required = {
        "xy_raw", "xy_240", "kp_conf", "frame_conf", "valid_kps", "present",
        "detected", "det_conf", "bbox_xyxy_raw", "pad", "label", "model_json", "meta_json",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"pose archive missing fields: {sorted(missing)}")
        xy_raw = archive["xy_raw"]; xy_240 = archive["xy_240"]; kp_conf = archive["kp_conf"]
        frame_conf = archive["frame_conf"]; valid_kps = archive["valid_kps"]; present = archive["present"]
        detected = archive["detected"]; det_conf = archive["det_conf"]; bbox = archive["bbox_xyxy_raw"]
        pad = archive["pad"]; label = archive["label"]; model_raw = archive["model_json"]
        frames = xy_raw.shape[0] if xy_raw.ndim == 3 else -1
        shapes = {
            "xy_raw": (frames, 17, 2), "xy_240": (frames, 17, 2), "kp_conf": (frames, 17),
            "frame_conf": (frames,), "valid_kps": (frames,), "present": (frames,),
            "detected": (frames,), "det_conf": (frames,), "bbox_xyxy_raw": (frames, 4),
        }
        values = {"xy_raw": xy_raw, "xy_240": xy_240, "kp_conf": kp_conf, "frame_conf": frame_conf,
                  "valid_kps": valid_kps, "present": present, "detected": detected,
                  "det_conf": det_conf, "bbox_xyxy_raw": bbox}
        for name, expected in shapes.items():
            if values[name].shape != expected:
                raise ValueError(f"invalid {name} shape: {values[name].shape}, expected {expected}")
        expected_dtypes = {
            "xy_raw": np.float32, "xy_240": np.float32, "kp_conf": np.float32,
            "frame_conf": np.float32, "valid_kps": np.uint8, "present": np.uint8,
            "detected": np.uint8, "det_conf": np.float32, "bbox_xyxy_raw": np.float32,
        }
        for name, expected in expected_dtypes.items():
            if values[name].dtype != expected:
                raise ValueError(f"invalid {name} dtype: {values[name].dtype}")
        if pad.dtype != np.int16 or pad.shape != (4,) or pad.tolist() != [0, 30, 0, 30]:
            raise ValueError("invalid canonical padding")
        if label.shape != () or label.dtype != np.int8 or int(label) not in (0, 1):
            raise ValueError("invalid label scalar")
        if model_raw.shape != () or model_raw.dtype.kind != "S":
            raise ValueError("model_json must be scalar bytes")
        info = decode_meta(model_raw)
        if not np.isfinite(kp_conf).all() or np.any((kp_conf < 0) | (kp_conf > 1)):
            raise ValueError("keypoint confidence is outside [0,1]")
        if not np.isfinite(det_conf).all() or np.any((det_conf < 0) | (det_conf > 1)):
            raise ValueError("detection confidence is outside [0,1]")
        finite = np.isfinite(xy_raw).all(axis=2)
        if not np.allclose(raw_to_padded_xy(xy_raw), xy_240, equal_nan=True):
            raise ValueError("raw/padded coordinates are inconsistent")
        if np.any(kp_conf[~finite] != 0):
            raise ValueError("non-finite joints must have zero confidence")
        missing_frames = detected == 0
        if np.any(~np.isnan(xy_raw[missing_frames])) or np.any(kp_conf[missing_frames] != 0):
            raise ValueError("missing frames contain pose coordinates or confidence")
        if np.any(~np.isnan(bbox[missing_frames])) or np.any(det_conf[missing_frames] != 0):
            raise ValueError("missing frames contain box data")
        threshold = float(info.get("joint_threshold", 0.30)); minimum = int(info.get("minimum_joints", 6))
        expected_valid = (finite & (kp_conf >= threshold)).sum(axis=1).astype(np.uint8)
        expected_present = ((detected > 0) & (expected_valid >= minimum)).astype(np.uint8)
        if not np.array_equal(valid_kps, expected_valid) or not np.array_equal(present, expected_present):
            raise ValueError("valid_kps/present do not match feature gates")
        if np.any(frame_conf[present == 0] != 0):
            raise ValueError("non-present frames must have zero frame_conf")
    return info


def _existing_is_compatible(path: Path, row: dict[str, Any], model_info: dict[str, Any]) -> bool:
    try:
        info = validate_pose_archive(path)
        return (
            info.get("pose_schema_version") == POSE_SCHEMA_VERSION
            and info.get("clip_id") == row["clip_id"]
            and info.get("source_identity") == model_info_for_row(row)["source_identity"]
            and info.get("model_id") == model_info["model_id"]
            and info.get("model_file_size") == model_info["model_file_size"]
            and info.get("model_file_mtime_ns") == model_info["model_file_mtime_ns"]
            and info.get("preprocessing_id") == model_info["preprocessing_id"]
        )
    except Exception:
        return False


def model_info_for_row(row: dict[str, Any]) -> dict[str, Any]:
    return {"source_identity": {"session_id": str(row["session_id"]), "start_frame": int(row.get("start_frame", 0)), "end_frame": int(row.get("end_frame", 0)), "source_size": int(row.get("source_size", -1)), "source_mtime_ns": int(row.get("source_mtime_ns", -1))}}


def _write_overlay(path: Path, frames: Sequence[np.ndarray], arrays: dict[str, np.ndarray], fps: int) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    # MPEG-4 Part 2 (``mp4v``) decodes as a solid green frame in several
    # browser/WebKit players even though OpenCV and FFmpeg can read it.  AVC in
    # an MP4 container is the broadly supported playback contract we need for
    # diagnostic artifacts.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), float(fps), (240, 240))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(
            f"could not open H.264 overlay writer: {path}; "
            "install an OpenCV/FFmpeg build with AVC encoding support"
        )
    missing_run = 0
    try:
        for index, frame in enumerate(frames):
            canvas = np.zeros((240, 240, 3), dtype=np.uint8)
            canvas[30:210] = frame
            if arrays["detected"][index]:
                reacquired = missing_run > 0
                missing_run = 0
                box = arrays["bbox_xyxy_raw"][index].copy(); box[[1, 3]] += 30
                cv2.rectangle(canvas, tuple(np.rint(box[:2]).astype(int)), tuple(np.rint(box[2:]).astype(int)), (255, 128, 0), 1)
                xy = arrays["xy_240"][index]; conf = arrays["kp_conf"][index]
                for a, b in COCO17_EDGES:
                    if conf[a] >= 0.30 and conf[b] >= 0.30 and np.isfinite(xy[[a, b]]).all():
                        cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), (0, 220, 220), 1)
                for point, score in zip(xy, conf):
                    if score >= 0.30 and np.isfinite(point).all():
                        cv2.circle(canvas, tuple(np.rint(point).astype(int)), 2, (0, 255, 0), -1)
                status = "reacquired" if reacquired else "present" if arrays["present"][index] else "partial"
            else:
                missing_run += 1
                status = "missing" if missing_run <= 2 else "reset"
            cv2.putText(canvas, f"{status} det={arrays['det_conf'][index]:.2f} frame={arrays['frame_conf'][index]:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            writer.write(canvas)
    finally:
        writer.release()


def process_row(
    row: dict[str, Any],
    predictor: Predictor,
    data_root: Path,
    output_path: Path,
    model_info: dict[str, Any],
    *,
    batch_size: int,
    imgsz: int,
    det_conf: float,
    kp_conf_threshold: float,
    min_kps: int,
    track_max_gap: int,
    device: str,
    overlay_path: Path | None = None,
    strict_integrity: bool = False,
) -> None:
    source_path = data_root / row["source_path"]
    if not source_path.is_file() or source_path.stat().st_size <= 0: raise ValueError(f"unreadable source: {source_path}")
    stat = source_path.stat()
    if "source_size" in row and int(row["source_size"]) != stat.st_size: raise ValueError(f"source size changed for {row['clip_id']}")
    if "source_mtime_ns" in row and int(row["source_mtime_ns"]) != stat.st_mtime_ns: raise ValueError(f"source mtime changed for {row['clip_id']}")
    if strict_integrity and row.get("source_sha256") and sha256_file(source_path) != row["source_sha256"]:
        raise ValueError(f"strict source SHA-256 mismatch for {row['clip_id']}")
    with np.load(source_path, allow_pickle=False) as archive:
        depth = archive["depth"]; conf = archive["conf"]
        meta_scalar = archive["meta_json"].copy()
        meta = decode_meta(meta_scalar)
        times = archive["times"].copy() if "times" in archive.files else None
    if depth.ndim != 3 or conf.shape != depth.shape:
        raise ValueError(f"invalid source arrays for {row['clip_id']}")
    source_frame_count=len(depth);source_start = int(row.get("source_frame_start", 0)); source_end = int(row.get("source_frame_end", source_frame_count))
    if not 0 <= source_start < source_end <= len(depth): raise ValueError("source frame slice is outside archive")
    depth = depth[source_start:source_end]
    score_timestamp_seconds = None
    if times is not None:
        if times.shape != (source_frame_count,): raise ValueError("source timestamps are not aligned with frames")
        if len(times) and (not np.isfinite(times).all() or (len(times)>1 and np.any(np.diff(times)<=0))): raise ValueError("source timestamps must be finite and strictly increasing")
        score_timestamp_seconds=float(times[source_end-1]-times[0]);times = times[source_start:source_end]
    frames = [depth_to_v9_image(frame, float(meta["range_mm"]), meta["padded_240x240"]) for frame in depth]
    results = predict_frames(predictor, frames, batch_size, imgsz, det_conf, device)
    arrays = selections_to_arrays(results, kp_conf_threshold, min_kps, track_max_gap)
    identity_row = {**row, "session_id": row.get("session_id", meta.get("session_id", "unknown")), "start_frame": row.get("start_frame", 0), "end_frame": row.get("end_frame", len(depth))}
    provenance = dict(model_info)
    provenance.update({"clip_id": row["clip_id"], **model_info_for_row(identity_row), "event_id": row.get("event_id"), "scene_id": row.get("scene_id"), "fold": row.get("fold"), "start_frame": identity_row["start_frame"], "end_frame": identity_row["end_frame"], "saved_fps_est": row.get("saved_fps_est"),"score_timestamp_seconds":score_timestamp_seconds})
    if strict_integrity: provenance["source_sha256"] = sha256_file(source_path)
    payload: dict[str, Any] = {
        **arrays,
        "pad": np.asarray([0, 30, 0, 30], dtype=np.int16),
        "label": np.int8(row["label"]),
        "model_json": np.bytes_(json.dumps(provenance, sort_keys=True, separators=(",", ":"))),
        "meta_json": meta_scalar,
    }
    if times is not None:
        payload["times"] = times
    atomic_npz(output_path, payload)
    if overlay_path is not None:
        _write_overlay(overlay_path, frames, arrays, int(meta.get("fps", 8)))


def build_model_info(args: argparse.Namespace, identity: dict[str, Any], contract: dict[str, Any], manifest_info: dict[str, Any], device: str) -> dict[str, Any]:
    import torch
    import cv2
    return {
        "pose_schema_version": POSE_SCHEMA_VERSION,
        "estimator": ESTIMATOR_NAME,
        "upstream_tag": UPSTREAM_TAG,
        "upstream_commit": UPSTREAM_COMMIT,
        "model_id": identity["model_id"], "model_notes": identity["notes"],
        "checkpoint_filename": identity["filename"], "model_file_size": identity["file_size"],
        "model_file_mtime_ns": identity["file_mtime_ns"],
        "checkpoint_sha256": identity.get("sha256"),
        "ultralytics_version": verify_ultralytics_version(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(), "numpy_version": np.__version__, "opencv_version": cv2.__version__,
        "model_contract": contract,
        "keypoint_order": list(COCO17_NAMES),
        "imgsz": args.imgsz,
        "detection_threshold": args.det_conf,
        "joint_threshold": args.kp_conf_thresh,
        "minimum_joints": args.min_kps,
        "depth_max_mm": 4000,
        "depth_conversion": "unpad to 180x240; stored_depth*range_mm; nonfinite=0; clip[0,4000]; rint(mm/4000*255); repeat 3 channels",
        "tracking": {"joint_threshold": 0.30, "min_iou": 0.05, "max_displacement": 0.25, "max_gap": args.track_max_gap},
        "source_manifest": manifest_info,
        "preprocessing_id": f"depth-v9-img{args.imgsz}-det{args.det_conf:g}-kp{args.kp_conf_thresh:g}-min{args.min_kps}-gap{args.track_max_gap}",
        "device": device,
        "batch_size": args.batch_size,
        "repository_commit": _git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True); parser.add_argument("--model-notes")
    parser.add_argument("--strict-integrity", action="store_true")
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--kp-conf-thresh", type=float, default=0.30)
    parser.add_argument("--min-kps", type=int, default=6)
    parser.add_argument("--track-max-gap", type=int, default=2)
    parser.add_argument("--save-video", action="store_true"); parser.add_argument("--save-video-sample-rate", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.imgsz != 256 or args.track_max_gap < 0:
        parser.error("batch-size must be positive, imgsz must be 256, and track-max-gap cannot be negative")

    if not 0 <= args.save_video_sample_rate <= 1: parser.error("save-video-sample-rate must be in [0,1]")
    model_path = Path(args.model); identity = model_file_identity(model_path, args.model_id, args.model_notes, args.strict_integrity)
    rows, manifest_info = load_manifest(Path(args.manifest)); structural_row_count = len(rows)
    rows = [row for row in rows if int(row["label"]) in (0, 1)]
    if args.limit:
        rows = rows[:args.limit]
    device = resolve_device(args.device)
    from ultralytics import YOLO
    predictor = YOLO(str(model_path), task="pose")
    if not rows: raise ValueError("manifest contains no trainable clips")
    first_source = Path(args.data_root) / rows[0]["source_path"]
    with np.load(first_source, allow_pickle=False) as probe_archive:
        probe_meta = decode_meta(probe_archive["meta_json"]); probe_depth = probe_archive["depth"]
    probe_index = int(rows[0].get("source_frame_start", 0))
    probe_frame = depth_to_v9_image(probe_depth[probe_index], float(probe_meta["range_mm"]), bool(probe_meta["padded_240x240"]))
    contract = probe_predictor(predictor, probe_frame, args.imgsz, args.det_conf, device)
    model_info = build_model_info(args, identity, contract, manifest_info, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run_manifest.json"
    run = {
        "schema_version": 2, "run_id": f"pose-{args.model_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}", "status": "running", "estimator": ESTIMATOR_NAME,
        "model": model_info, "manifest_rows_selected": len(rows), "completed": 0,
        "manifest_rows_structural": structural_row_count, "skipped": 0, "failed": [], "completed_clip_ids": [], "skipped_clip_ids": [], "started_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {
            "manifest": portable_path(args.manifest), "model": Path(args.model).name, "model_id": args.model_id,
            "out_dir": portable_path(args.out_dir), "device": args.device,
            "resolved_device": device, "batch_size": args.batch_size, "imgsz": args.imgsz,
            "det_conf": args.det_conf, "kp_conf_thresh": args.kp_conf_thresh,
            "min_kps": args.min_kps, "track_max_gap": args.track_max_gap,
            "save_video": args.save_video, "save_video_sample_rate": args.save_video_sample_rate, "strict_integrity": args.strict_integrity, "overwrite": args.overwrite, "limit": args.limit,
        },
    }
    atomic_json(run_path, run)
    try:
        for index, row in enumerate(rows, 1):
            run["last_clip_id"] = row["clip_id"]
            group = f"fold_{row['fold']}" if "fold" in row else row.get("split", "development")
            output = out_dir / group / row["label_name"] / f"{row['clip_id']}.pose.npz"
            if output.exists() and not args.overwrite:
                if not _existing_is_compatible(output, row, model_info):
                    raise RuntimeError(f"incompatible existing output: {output}; use --overwrite explicitly")
                run["skipped"] += 1; run["skipped_clip_ids"].append(row["clip_id"])
            else:
                sampled = int(hashlib.sha256(row["clip_id"].encode()).hexdigest()[:8], 16) / 0xffffffff < args.save_video_sample_rate
                overlay = out_dir / "vis" / group / row["label_name"] / f"{row['clip_id']}.mp4" if (args.save_video or sampled) else None
                process_row(
                    row, predictor, Path(args.data_root), output, model_info,
                    batch_size=args.batch_size, imgsz=args.imgsz, det_conf=args.det_conf,
                    kp_conf_threshold=args.kp_conf_thresh, min_kps=args.min_kps,
                    track_max_gap=args.track_max_gap, device=device, overlay_path=overlay, strict_integrity=args.strict_integrity,
                )
                run["completed"] += 1; run["completed_clip_ids"].append(row["clip_id"])
            atomic_json(run_path, run)
            print(f"[{index}/{len(rows)}] {row['clip_id']}")
    except Exception as exc:
        run["status"] = "failed"; run["failed"].append({"clip_id": run.get("last_clip_id"), "error": str(exc)})
        atomic_json(run_path, run)
        raise
    quality = defaultdict(lambda: {"clips": 0, "frames": 0, "present_frames": 0})
    for row in rows:
        group = f"fold_{row['fold']}" if "fold" in row else row.get("split", "development")
        path = out_dir / group / row["label_name"] / f"{row['clip_id']}.pose.npz"
        if not path.is_file(): continue
        with np.load(path, allow_pickle=False) as archive: present = archive["present"]
        key = f"{row['session_id']}|{row['label_name']}"; quality[key]["clips"] += 1; quality[key]["frames"] += len(present); quality[key]["present_frames"] += int(present.sum())
    for value in quality.values(): value["present_rate"] = value["present_frames"] / max(1, value["frames"])
    run["pose_quality"] = dict(sorted(quality.items()))
    run["status"] = "complete"; run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(run_path, run)


if __name__ == "__main__":
    main()
