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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np


V9_CHECKPOINT_SHA256 = "fc85d9d618ecd9b052a509ff56d982f1e93721950a7163b9f83b47790ec84231"
V9_CHECKPOINT_SIZE = 7_771_630
V9_ULTRALYTICS_VERSION = "8.4.103"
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


def verify_checkpoint(
    path: Path,
    expected_sha256: str = V9_CHECKPOINT_SHA256,
    expected_size: int = V9_CHECKPOINT_SIZE,
) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    size = path.stat().st_size
    if size != expected_size:
        raise ValueError(f"checkpoint size mismatch: expected {expected_size}, got {size}")
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return actual.lower()


def verify_ultralytics_version(expected: str = V9_ULTRALYTICS_VERSION) -> str:
    try:
        actual = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("ultralytics is not installed") from exc
    if actual != expected:
        raise RuntimeError(f"ultralytics version mismatch: expected {expected}, got {actual}")
    return actual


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


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], str]:
    payload = path.read_bytes()
    rows = []
    seen: set[str] = set()
    for line_number, line in enumerate(payload.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = {"schema_version", "clip_id", "source_path", "source_sha256", "session_id", "label", "label_name", "split"}
        if not required.issubset(row) or row["schema_version"] != 1:
            raise ValueError(f"invalid manifest row {line_number}")
        if row["clip_id"] in seen:
            raise ValueError(f"duplicate clip_id in manifest: {row['clip_id']}")
        if row["split"] not in ("train", "val", "test") or row["label_name"] not in ("pos", "neg"):
            raise ValueError(f"invalid split/label in manifest row {line_number}")
        seen.add(row["clip_id"])
        rows.append(row)
    return rows, hashlib.sha256(payload).hexdigest()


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
            and info.get("source_sha256") == row["source_sha256"]
            and info.get("checkpoint_sha256") == model_info["checkpoint_sha256"]
            and info.get("manifest_sha256") == model_info["manifest_sha256"]
        )
    except Exception:
        return False


def _write_overlay(path: Path, frames: Sequence[np.ndarray], arrays: dict[str, np.ndarray], fps: int) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (240, 240))
    if not writer.isOpened():
        raise RuntimeError(f"could not open overlay writer: {path}")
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
) -> None:
    source_path = data_root / row["source_path"]
    if sha256_file(source_path) != row["source_sha256"]:
        raise ValueError(f"source SHA-256 mismatch for {row['clip_id']}")
    with np.load(source_path, allow_pickle=False) as archive:
        depth = archive["depth"]
        conf = archive["conf"]
        meta_scalar = archive["meta_json"].copy()
        meta = decode_meta(meta_scalar)
        times = archive["times"].copy() if "times" in archive.files else None
    if depth.ndim != 3 or conf.shape != depth.shape:
        raise ValueError(f"invalid source arrays for {row['clip_id']}")
    frames = [depth_to_v9_image(frame, float(meta["range_mm"]), meta["padded_240x240"]) for frame in depth]
    results = predict_frames(predictor, frames, batch_size, imgsz, det_conf, device)
    arrays = selections_to_arrays(results, kp_conf_threshold, min_kps, track_max_gap)
    provenance = dict(model_info)
    provenance.update({"clip_id": row["clip_id"], "source_sha256": row["source_sha256"]})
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


def build_model_info(args: argparse.Namespace, model_hash: str, manifest_hash: str, split_hash: str | None, device: str) -> dict[str, Any]:
    import torch
    return {
        "pose_schema_version": POSE_SCHEMA_VERSION,
        "estimator": ESTIMATOR_NAME,
        "upstream_tag": UPSTREAM_TAG,
        "upstream_commit": UPSTREAM_COMMIT,
        "checkpoint_filename": Path(args.model).name,
        "checkpoint_size": V9_CHECKPOINT_SIZE,
        "checkpoint_sha256": model_hash,
        "ultralytics_version": V9_ULTRALYTICS_VERSION,
        "torch_version": torch.__version__,
        "keypoint_order": list(COCO17_NAMES),
        "imgsz": args.imgsz,
        "detection_threshold": args.det_conf,
        "joint_threshold": args.kp_conf_thresh,
        "minimum_joints": args.min_kps,
        "depth_max_mm": 4000,
        "depth_conversion": "unpad to 180x240; stored_depth*range_mm; nonfinite=0; clip[0,4000]; rint(mm/4000*255); repeat 3 channels",
        "tracking": {"joint_threshold": 0.30, "min_iou": 0.05, "max_displacement": 0.25, "max_gap": args.track_max_gap},
        "manifest_path": portable_path(args.manifest),
        "manifest_sha256": manifest_hash,
        "split_config_sha256": split_hash,
        "device": device,
        "batch_size": args.batch_size,
        "repository_commit": _git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-sha256", default=V9_CHECKPOINT_SHA256)
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--kp-conf-thresh", type=float, default=0.30)
    parser.add_argument("--min-kps", type=int, default=6)
    parser.add_argument("--track-max-gap", type=int, default=2)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.imgsz != 256 or args.track_max_gap < 0:
        parser.error("batch-size must be positive, imgsz must be 256, and track-max-gap cannot be negative")

    model_path = Path(args.model)
    model_hash = verify_checkpoint(model_path, args.model_sha256)
    verify_ultralytics_version()
    rows, manifest_hash = load_manifest(Path(args.manifest))
    if args.limit:
        rows = rows[:args.limit]
    report_path = Path(args.manifest).with_suffix(".report.json")
    split_hash = None
    if report_path.is_file():
        split_hash = json.loads(report_path.read_text(encoding="utf-8")).get("split_config_sha256")
    device = resolve_device(args.device)
    from ultralytics import YOLO
    predictor = YOLO(str(model_path), task="pose")
    model_info = build_model_info(args, model_hash, manifest_hash, split_hash, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run_manifest.json"
    run = {
        "schema_version": 1, "status": "running", "estimator": ESTIMATOR_NAME,
        "model": model_info, "manifest_rows_selected": len(rows), "completed": 0,
        "skipped": 0, "failed": [], "started_unix": time.time(),
        "arguments": {
            "manifest": portable_path(args.manifest), "model": Path(args.model).name,
            "out_dir": portable_path(args.out_dir), "device": args.device,
            "resolved_device": device, "batch_size": args.batch_size, "imgsz": args.imgsz,
            "det_conf": args.det_conf, "kp_conf_thresh": args.kp_conf_thresh,
            "min_kps": args.min_kps, "track_max_gap": args.track_max_gap,
            "save_video": args.save_video, "overwrite": args.overwrite, "limit": args.limit,
        },
    }
    atomic_json(run_path, run)
    try:
        for index, row in enumerate(rows, 1):
            run["last_clip_id"] = row["clip_id"]
            output = out_dir / row["split"] / row["label_name"] / f"{row['clip_id']}.pose.npz"
            if output.exists() and not args.overwrite:
                if not _existing_is_compatible(output, row, model_info):
                    raise RuntimeError(f"incompatible existing output: {output}; use --overwrite explicitly")
                run["skipped"] += 1
            else:
                overlay = out_dir / "vis" / row["split"] / row["label_name"] / f"{row['clip_id']}.mp4" if args.save_video else None
                process_row(
                    row, predictor, Path(args.data_root), output, model_info,
                    batch_size=args.batch_size, imgsz=args.imgsz, det_conf=args.det_conf,
                    kp_conf_threshold=args.kp_conf_thresh, min_kps=args.min_kps,
                    track_max_gap=args.track_max_gap, device=device, overlay_path=overlay,
                )
                run["completed"] += 1
            atomic_json(run_path, run)
            print(f"[{index}/{len(rows)}] {row['clip_id']}")
    except Exception as exc:
        run["status"] = "failed"; run["failed"].append({"clip_id": run.get("last_clip_id"), "error": str(exc)})
        atomic_json(run_path, run)
        raise
    run["status"] = "complete"; run["finished_unix"] = time.time()
    atomic_json(run_path, run)


if __name__ == "__main__":
    main()
