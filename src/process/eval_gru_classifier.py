#!/usr/bin/env python3
"""Evaluate a GRU bundle on one explicit fixed split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier


def _torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older Torch
        return torch.load(path, map_location=device)


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, torch.Tensor], bool]:
    value = _torch_load(path, device)
    if isinstance(value, dict) and "format_version" in value and "model_state" in value:
        return value, value["model_state"], True
    if isinstance(value, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(value.get(key), dict):
                return {}, value[key], False
    if not isinstance(value, dict):
        raise ValueError("checkpoint does not contain a state dictionary")
    return {}, value, False


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    prediction = p >= threshold
    return (
        int((prediction & (y == 1)).sum()), int((~prediction & (y == 0)).sum()),
        int((prediction & (y == 0)).sum()), int((~prediction & (y == 1)).sum()),
    )


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    positive = int((y == 1).sum()); negative = int((y == 0).sum())
    if not positive or not negative:
        return float("nan")
    order = np.argsort(-p, kind="stable"); ranked = y[order]
    tpr = np.concatenate(([0.0], np.cumsum(ranked == 1) / positive, [1.0]))
    fpr = np.concatenate(([0.0], np.cumsum(ranked == 0) / negative, [1.0]))
    return float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    positive = int((y == 1).sum())
    if not positive:
        return float("nan")
    ranked = y[np.argsort(-p, kind="stable")]
    tp = np.cumsum(ranked == 1); fp = np.cumsum(ranked == 0)
    precision = tp / np.maximum(tp + fp, 1); recall = tp / positive
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    tp, tn, fp, fn = confusion(y, p, threshold)
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp); total = max(1, len(y))
    denominator = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / total,
        "precision": precision, "fall_recall": recall,
        "false_positive_rate": fp / max(1, fp + tn), "specificity": specificity,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "roc_auc": roc_auc(y, p), "pr_auc": pr_auc(y, p),
        "mcc": (tp * tn - fp * fn) / denominator,
        "brier_score": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, dict[str, float | int]]:
    selected = 0.5; selected_metrics = metrics(y, p, selected)
    for threshold in np.unique(np.concatenate(([0.0, 0.5, 1.0], p))):
        candidate = metrics(y, p, float(threshold))
        if (candidate["f1"], candidate["fall_recall"], -float(threshold)) > (selected_metrics["f1"], selected_metrics["fall_recall"], -selected):
            selected, selected_metrics = float(threshold), candidate
    return selected, selected_metrics


def _decode_meta(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        value = bytes(value).decode("utf-8")
    parsed = json.loads(value)
    return parsed if isinstance(parsed, dict) else {}


def item_metadata(items: list[tuple[str, int]], data_root: Path) -> list[dict[str, str]]:
    result = []
    for path_text, _ in items:
        path = Path(path_text); session = ""; clip_id = path.name.removesuffix(".pose.npz")
        with np.load(path, allow_pickle=False) as archive:
            if "meta_json" in archive.files:
                meta = _decode_meta(archive["meta_json"]); session = str(meta.get("session_id", ""))
            if "model_json" in archive.files:
                model = _decode_meta(archive["model_json"]); clip_id = str(model.get("clip_id", clip_id))
        if not session:
            raise ValueError(f"session_id missing from pose archive: {path}")
        try:
            portable = path.resolve().relative_to(data_root.resolve()).as_posix()
        except ValueError:
            portable = path.name
        result.append({"path": portable, "clip_id": clip_id, "session_id": session})
    return result


def validate_bundle_provenance(bundle: dict[str, Any], data_root: Path) -> None:
    run_path = data_root / "run_manifest.json"
    if not run_path.is_file():
        raise ValueError(f"pose run manifest not found: {run_path}")
    run = json.loads(run_path.read_text(encoding="utf-8")); model = run.get("model", {})
    estimator = bundle.get("estimator", {}); data = bundle.get("data", {})
    if bundle.get("format_version") == 2:
        comparisons = {
            "model ID": (estimator.get("model_id"), model.get("model_id")),
            "pose schema": (estimator.get("pose_schema_version"), model.get("pose_schema_version")),
        }
        for label, (checkpoint_value, run_value) in comparisons.items():
            if checkpoint_value in (None, "") or checkpoint_value != run_value:
                raise ValueError(f"checkpoint/data provenance mismatch for {label}")
        return
    comparisons = {
        "estimator name": (estimator.get("name"), model.get("estimator")),
        "pose checkpoint": (estimator.get("checkpoint_sha256"), model.get("checkpoint_sha256")),
        "pose schema": (estimator.get("pose_schema_version"), model.get("pose_schema_version")),
        "source manifest": (data.get("manifest_sha256"), model.get("manifest_sha256")),
        "split config": (data.get("split_config_sha256"), model.get("split_config_sha256")),
    }
    for label, (checkpoint_value, run_value) in comparisons.items():
        if checkpoint_value in (None, "") or checkpoint_value != run_value:
            raise ValueError(f"checkpoint/data provenance mismatch for {label}")


def bootstrap_by_session(
    y: np.ndarray, p: np.ndarray, sessions: np.ndarray, threshold: float, iterations: int, seed: int,
) -> dict[str, dict[str, float]]:
    if iterations <= 0:
        return {}
    unique = np.unique(sessions)
    if unique.size < 2:
        raise ValueError("session bootstrap requires at least two sessions")
    groups = {session: np.flatnonzero(sessions == session) for session in unique}
    rng = np.random.default_rng(seed); samples: dict[str, list[float]] = {}
    for _ in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([groups[session] for session in chosen])
        current = metrics(y[indices], p[indices], threshold)
        for name, value in current.items():
            if name not in ("tp", "tn", "fp", "fn") and np.isfinite(value):
                samples.setdefault(name, []).append(float(value))
    return {
        name: {"low": float(np.percentile(values, 2.5)), "high": float(np.percentile(values, 97.5))}
        for name, values in sorted(samples.items()) if values
    }


def timing_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    array = np.asarray(values) * 1000.0
    return {"count": len(values), "mean_ms": float(array.mean()), "p50_ms": float(np.percentile(array, 50)), "p95_ms": float(np.percentile(array, 95))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--predictions-out")
    parser.add_argument("--bootstrap-sessions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--fit-threshold", action="store_true")
    parser.add_argument("--threshold", type=float, default=None, help="legacy validation-only override")
    parser.add_argument("--T", type=int, default=24, help="legacy bare-checkpoint sequence length")
    parser.add_argument("--min-kps", type=int, default=6, help="legacy bare-checkpoint feature setting")
    parser.add_argument("--conf-thresh", type=float, default=0.30, help="legacy bare-checkpoint feature setting")
    parser.add_argument("--ema", type=float, default=0.0, help="legacy bare-checkpoint feature setting")
    args = parser.parse_args()
    if args.split == "test" and (args.fit_threshold or args.threshold is not None):
        parser.error("test evaluation must use the checkpoint's frozen threshold")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    bundle, state, is_bundle = load_checkpoint(Path(args.checkpoint), device)
    if args.split == "test" and (not is_bundle or "decision_threshold" not in bundle):
        parser.error("test evaluation requires a self-describing bundle with a frozen threshold")
    if is_bundle:
        validate_bundle_provenance(bundle, Path(args.data_root))
    model_config = bundle.get("model_config", {"k": 17, "f": 6, "hidden_size": 128, "mlp_size": 128, "dropout": 0.10})
    feature_config = bundle.get("feature_config", {"sequence_length": args.T, "kp_conf_threshold": args.conf_thresh, "min_kps": args.min_kps, "ema": args.ema})
    dataset = PoseSequenceDataset(
        args.data_root, split=args.split, T=int(feature_config["sequence_length"]),
        conf_thresh=float(feature_config["kp_conf_threshold"]), min_kps=int(feature_config["min_kps"]),
        ema=float(feature_config.get("ema", 0.0)),
    )
    model = PoseGRUAttnClassifier(
        k=int(model_config["k"]), f=int(model_config["f"]), hid=int(model_config["hidden_size"]),
        mlp=int(model_config["mlp_size"]), dropout=float(model_config["dropout"]),
    ).to(device)
    model.load_state_dict(state); model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    probabilities = []; labels = []; batch_seconds = []; sample_seconds = []
    with torch.no_grad():
        for index, (features, target, frame_mask) in enumerate(loader):
            features = features.to(device).float(); frame_mask = frame_mask.to(device).float()
            if device.type == "cuda": torch.cuda.synchronize()
            elif device.type == "mps": torch.mps.synchronize()
            started = time.perf_counter(); logits = model(features, mask_t=frame_mask)
            if device.type == "cuda": torch.cuda.synchronize()
            elif device.type == "mps": torch.mps.synchronize()
            elapsed = time.perf_counter() - started
            if index >= args.warmup_batches:
                batch_seconds.append(elapsed); sample_seconds.extend([elapsed / len(features)] * len(features))
            probabilities.append(torch.sigmoid(logits).cpu().numpy()); labels.append(target.numpy())
    p = np.concatenate(probabilities); y = np.concatenate(labels).astype(np.int64)
    metadata = item_metadata(dataset.items, Path(args.data_root)); sessions = np.asarray([item["session_id"] for item in metadata])
    threshold = float(bundle.get("decision_threshold", 0.5)) if args.threshold is None else args.threshold
    if args.fit_threshold:
        threshold, _ = best_threshold(y, p)
    result_metrics = metrics(y, p, threshold)
    summary = {
        "schema_version": 1, "split": args.split, "checkpoint": Path(args.checkpoint).as_posix(),
        "checkpoint_format": "bundle" if is_bundle else "legacy_state_dict",
        "decision_threshold": threshold, "threshold_source": "validation_fit" if args.fit_threshold else "checkpoint" if is_bundle else "legacy_default_or_override",
        "num_samples": len(y), "num_sessions": len(np.unique(sessions)), "metrics": result_metrics,
        "session_bootstrap_95": bootstrap_by_session(y, p, sessions, threshold, args.bootstrap_sessions, args.seed),
        "timing": {"batch": timing_summary(batch_seconds), "clip": timing_summary(sample_seconds)},
        "model_config": model_config, "feature_config": feature_config,
    }
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.predictions_out:
        prediction_path = Path(args.predictions_out); prediction_path.parent.mkdir(parents=True, exist_ok=True)
        with prediction_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("clip_id", "session_id", "label", "probability", "prediction", "source_path")); writer.writeheader()
            for item, label, probability in zip(metadata, y, p):
                writer.writerow({"clip_id": item["clip_id"], "session_id": item["session_id"], "label": int(label), "probability": float(probability), "prediction": int(probability >= threshold), "source_path": item["path"]})
    print(f"wrote {args.split} evaluation to {out_path}")


if __name__ == "__main__":
    main()
