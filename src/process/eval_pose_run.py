#!/usr/bin/env python3
"""
Evaluate a v6 or v9 pose run folder for quality/stability metrics.

This script reads the *.pose.npz outputs and summarizes:
  - presence/dropout rates
  - valid keypoints per frame
  - frame_conf statistics
  - motion speed and jump/teleport rates

It validates estimator provenance but does not measure extraction speed.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def find_pose_files(run_dir: Path) -> List[Path]:
    return sorted([p for p in run_dir.rglob("*.pose.npz") if "vis" not in p.parts])


def infer_label(path: Path) -> str:
    for part in reversed(path.parts):
        if part in ("pos", "neg", "unsure"):
            return part
    return "unknown"


def decode_json_scalar(value) -> Dict[str, object]:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        value = bytes(value).decode("utf-8")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("model_json must encode an object")
    return parsed


def validate_provenance(pose_files: List[Path]) -> Dict[str, object]:
    estimators = set()
    model_ids = set()
    checkpoint_hashes = set()
    schema_versions = set()
    manifest_hashes = set()
    for path in pose_files:
        with np.load(path, allow_pickle=False) as archive:
            if "model_json" not in archive.files:
                raise ValueError(f"missing model_json: {path}")
            info = decode_json_scalar(archive["model_json"])
        estimator = info.get("estimator", info.get("arch", "unknown"))
        estimators.add(str(estimator))
        if info.get("model_id"):
            model_ids.add(str(info["model_id"]))
        if info.get("checkpoint_sha256"):
            checkpoint_hashes.add(str(info["checkpoint_sha256"]))
        if info.get("pose_schema_version") is not None:
            schema_versions.add(int(info["pose_schema_version"]))
        if info.get("manifest_sha256"):
            manifest_hashes.add(str(info["manifest_sha256"]))
    if len(estimators) != 1 or len(model_ids) > 1 or len(checkpoint_hashes) > 1 or len(schema_versions) > 1 or len(manifest_hashes) > 1:
        raise ValueError("pose run mixes incompatible estimator provenance")
    return {
        "estimator": next(iter(estimators)),
        "model_id": next(iter(model_ids), None),
        "checkpoint_sha256": next(iter(checkpoint_hashes), None),
        "pose_schema_version": next(iter(schema_versions), None),
        "manifest_sha256": next(iter(manifest_hashes), None),
    }


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p5": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }


class Aggregator:
    def __init__(self):
        self.clip_count = 0
        self.frame_count = 0
        self.present_frames = 0
        self.frame_ok_frames = 0
        self.valid_kps_sum = 0
        self.valid_joint_conf_sum = 0.0
        self.valid_joint_count = 0
        self.frame_conf_all: List[float] = []
        self.frame_conf_present: List[float] = []
        self.valid_kps_all: List[float] = []
        self.valid_kps_present: List[float] = []
        self.delta_vals: List[float] = []
        self.jump_count = 0
        self.teleport_count = 0
        self.delta_count = 0
        self.dropouts = 0
        self.transitions = 0

    def update(self, clip: Dict[str, object]):
        self.clip_count += 1
        self.frame_count += int(clip["frames"])
        self.present_frames += int(clip["present_frames"])
        self.frame_ok_frames += int(clip["frame_ok_frames"])
        self.valid_kps_sum += int(clip["valid_kps_sum"])
        self.valid_joint_conf_sum += float(clip["valid_joint_conf_sum"])
        self.valid_joint_count += int(clip["valid_joint_count"])
        self.frame_conf_all.extend(clip["frame_conf_all"])
        self.frame_conf_present.extend(clip["frame_conf_present"])
        self.valid_kps_all.extend(clip["valid_kps_all"])
        self.valid_kps_present.extend(clip["valid_kps_present"])
        self.delta_vals.extend(clip["delta_vals"])
        self.jump_count += int(clip["jump_count"])
        self.teleport_count += int(clip["teleport_count"])
        self.delta_count += int(clip["delta_count"])
        self.dropouts += int(clip["dropouts"])
        self.transitions += int(clip["transitions"])

    def summary(self) -> Dict[str, object]:
        present_rate = (self.present_frames / self.frame_count) if self.frame_count else 0.0
        frame_ok_rate = (self.frame_ok_frames / self.frame_count) if self.frame_count else 0.0
        avg_valid_kps = (self.valid_kps_sum / self.frame_count) if self.frame_count else 0.0
        mean_kp_conf_valid = (self.valid_joint_conf_sum / self.valid_joint_count) if self.valid_joint_count else 0.0
        jump_rate = (self.jump_count / self.delta_count) if self.delta_count else 0.0
        teleport_rate = (self.teleport_count / self.delta_count) if self.delta_count else 0.0
        dropout_rate = (self.dropouts / self.transitions) if self.transitions else 0.0

        return {
            "clips": self.clip_count,
            "frames": self.frame_count,
            "present_rate": float(present_rate),
            "frame_ok_rate": float(frame_ok_rate),
            "avg_valid_kps": float(avg_valid_kps),
            "mean_kp_conf_valid": float(mean_kp_conf_valid),
            "frame_conf_all": summarize(self.frame_conf_all),
            "frame_conf_present": summarize(self.frame_conf_present),
            "valid_kps_all": summarize(self.valid_kps_all),
            "valid_kps_present": summarize(self.valid_kps_present),
            "speed_px": summarize(self.delta_vals),
            "jump_rate": float(jump_rate),
            "teleport_rate": float(teleport_rate),
            "dropout_rate": float(dropout_rate),
        }


def compute_clip_metrics(path: Path,
                         conf_thresh: float,
                         min_kps: int,
                         jump_px: float,
                         teleport_px: float) -> Dict[str, object]:
    with np.load(str(path)) as Z:
        xy = Z["xy_240"].astype(np.float32)   # (T,K,2)
        kp_conf = Z["kp_conf"].astype(np.float32)  # (T,K)
        present = Z["present"].astype(np.uint8)    # (T,)
        frame_conf = Z["frame_conf"].astype(np.float32) if "frame_conf" in Z.files else None
        valid_kps = Z["valid_kps"].astype(np.uint8) if "valid_kps" in Z.files else None

    T, K, _ = xy.shape
    finite = np.isfinite(xy).all(axis=2)
    conf_ok = kp_conf >= float(conf_thresh)
    valid_joint = finite & conf_ok

    if valid_kps is None:
        valid_kps = valid_joint.sum(axis=1).astype(np.uint8)

    if frame_conf is None:
        k_top = min(6, kp_conf.shape[1])
        topk = np.partition(kp_conf, -k_top, axis=1)[:, -k_top:]
        frame_conf = topk.mean(axis=1).astype(np.float32)
        frame_conf[present == 0] = 0.0

    present_frames = int(present.sum())
    frame_ok = (valid_kps >= int(min_kps)) & (present > 0)
    frame_ok_frames = int(frame_ok.sum())

    valid_joint_conf_sum = float(kp_conf[valid_joint].sum()) if valid_joint.any() else 0.0
    valid_joint_count = int(valid_joint.sum())

    delta_vals: List[float] = []
    jump_count = 0
    teleport_count = 0
    delta_count = 0
    if T > 1:
        delta = np.linalg.norm(xy[1:] - xy[:-1], axis=2)
        pair_valid = valid_joint[1:] & valid_joint[:-1]
        if pair_valid.any():
            vals = delta[pair_valid]
            delta_vals = vals.astype(np.float32).tolist()
            delta_count = int(vals.size)
            jump_count = int((vals > jump_px).sum())
            teleport_count = int((vals > teleport_px).sum())

    dropouts = 0
    transitions = 0
    if T > 1:
        transitions = int(T - 1)
        dropouts = int(((present[1:] == 0) & (present[:-1] == 1)).sum())

    clip_metrics = {
        "path": str(path),
        "frames": int(T),
        "present_frames": int(present_frames),
        "frame_ok_frames": int(frame_ok_frames),
        "valid_kps_sum": int(valid_kps.sum()),
        "valid_joint_conf_sum": float(valid_joint_conf_sum),
        "valid_joint_count": int(valid_joint_count),
        "frame_conf_all": frame_conf.astype(np.float32).tolist(),
        "frame_conf_present": frame_conf[present > 0].astype(np.float32).tolist(),
        "valid_kps_all": valid_kps.astype(np.float32).tolist(),
        "valid_kps_present": valid_kps[present > 0].astype(np.float32).tolist(),
        "delta_vals": delta_vals,
        "jump_count": int(jump_count),
        "teleport_count": int(teleport_count),
        "delta_count": int(delta_count),
        "dropouts": int(dropouts),
        "transitions": int(transitions),
    }

    clip_brief = {
        "path": str(path),
        "label": infer_label(path),
        "frames": int(T),
        "present_rate": float(present_frames / T) if T else 0.0,
        "frame_ok_rate": float(frame_ok_frames / T) if T else 0.0,
        "avg_valid_kps": float(valid_kps.mean()) if T else 0.0,
        "frame_conf_mean": float(frame_conf.mean()) if T else 0.0,
        "speed_p95": float(np.percentile(delta_vals, 95)) if delta_vals else 0.0,
        "jump_rate": float(jump_count / delta_count) if delta_count else 0.0,
        "teleport_rate": float(teleport_count / delta_count) if delta_count else 0.0,
        "dropout_rate": float(dropouts / transitions) if transitions else 0.0,
    }

    return {"agg": clip_metrics, "brief": clip_brief}


def main():
    ap = argparse.ArgumentParser("Evaluate a pose run folder (.pose.npz outputs)")
    ap.add_argument("--run-dir", required=True, type=str, help="Path to a whole run or one split")
    ap.add_argument("--conf-thresh", type=float, default=0.30, help="KP confidence threshold")
    ap.add_argument("--min-kps", type=int, default=6, help="Min confident kps per frame")
    ap.add_argument("--jump-px", type=float, default=30.0, help="Large motion threshold in pixels")
    ap.add_argument("--teleport-px", type=float, default=80.0, help="Teleport threshold in pixels")
    ap.add_argument("--per-clip-csv", type=str, default="", help="Optional CSV path for per-clip summary")
    ap.add_argument("--out", type=str, default="", help="Output JSON path")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"run_dir not found: {run_dir}")

    pose_files = find_pose_files(run_dir)
    if not pose_files:
        raise SystemExit(f"No .pose.npz files found under: {run_dir}")

    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file() and (run_dir.parent / "run_manifest.json").is_file():
        manifest_path = run_dir.parent / "run_manifest.json"
    run_manifest = None
    if manifest_path.is_file():
        try:
            with open(manifest_path, "r") as f:
                run_manifest = json.load(f)
        except Exception:
            run_manifest = None

    overall = Aggregator()
    per_label: Dict[str, Aggregator] = {}
    per_clip_brief: List[Dict[str, object]] = []

    for p in pose_files:
        res = compute_clip_metrics(
            p,
            conf_thresh=float(args.conf_thresh),
            min_kps=int(args.min_kps),
            jump_px=float(args.jump_px),
            teleport_px=float(args.teleport_px),
        )
        overall.update(res["agg"])
        label = res["brief"]["label"]
        if label not in per_label:
            per_label[label] = Aggregator()
        per_label[label].update(res["agg"])
        per_clip_brief.append(res["brief"])

    provenance = validate_provenance(pose_files)
    if run_manifest:
        run_model = run_manifest.get("model", {})
        run_estimator = run_model.get("estimator", run_manifest.get("estimator"))
        run_checkpoint = run_model.get("checkpoint_sha256", run_manifest.get("model_sha256"))
        if run_estimator and run_estimator != provenance["estimator"]:
            raise ValueError("run manifest estimator does not match pose archives")
        if run_checkpoint and provenance["checkpoint_sha256"] and run_checkpoint != provenance["checkpoint_sha256"]:
            raise ValueError("run manifest checkpoint does not match pose archives")

    summary = {
        "run_dir": str(run_dir),
        "run_manifest": run_manifest,
        "provenance": provenance,
        "args": vars(args),
        "overall": overall.summary(),
        "per_label": {k: v.summary() for k, v in per_label.items()},
    }

    out_path = Path(args.out) if args.out else (run_dir / "eval_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    if args.per_clip_csv:
        import csv
        csv_path = Path(args.per_clip_csv)
        fields = list(per_clip_brief[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(per_clip_brief)

    print(f"[OK] Wrote summary → {out_path}")
    if args.per_clip_csv:
        print(f"[OK] Wrote per-clip CSV → {args.per_clip_csv}")


if __name__ == "__main__":
    main()
