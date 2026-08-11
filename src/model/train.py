#!/usr/bin/env python3
"""Train and select the v9 GRU using only fixed train and validation splits."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    prediction = p >= threshold
    return (
        int((prediction & (y == 1)).sum()), int((~prediction & (y == 0)).sum()),
        int((prediction & (y == 0)).sum()), int((~prediction & (y == 1)).sum()),
    )


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    positives = int((y == 1).sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-p, kind="stable")
    ranked = y[order]
    tp = np.cumsum(ranked == 1); fp = np.cumsum(ranked == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    tp, tn, fp, fn = confusion(y, p, threshold)
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "pr_auc": pr_auc(y, p),
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, dict[str, float | int]]:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    best_threshold = 0.5; best_metrics = classification_metrics(y, p, best_threshold)
    for threshold in candidates:
        metrics = classification_metrics(y, p, float(threshold))
        key = (float(metrics["f1"]), float(metrics["recall"]), -float(threshold))
        best_key = (float(best_metrics["f1"]), float(best_metrics["recall"]), -best_threshold)
        if key > best_key:
            best_threshold, best_metrics = float(threshold), metrics
    return best_threshold, best_metrics


@dataclass(frozen=True)
class Trial:
    stage: int
    trial_id: str
    kp_conf_threshold: float
    min_kps: int
    hidden_size: int
    mlp_size: int
    dropout: float
    learning_rate: float


def _loaders(data_root: Path, trial: Trial, config: dict[str, Any], seed: int, device: torch.device):
    common = dict(
        T=int(config["sequence_length"]), min_kps=trial.min_kps,
        conf_thresh=trial.kp_conf_threshold,
        ema=float(config["feature_defaults"].get("ema", 0.0)),
    )
    train_set = PoseSequenceDataset(data_root, split="train", **common)
    val_set = PoseSequenceDataset(data_root, split="val", **common)
    if len(train_set) != 924 or len(val_set) != 198:
        raise RuntimeError(f"fixed split artifact counts must be train=924 and val=198, got {len(train_set)} and {len(val_set)}")
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(
        batch_size=int(config["batch_size"]), num_workers=int(config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    return (
        DataLoader(train_set, shuffle=True, generator=generator, **kwargs),
        DataLoader(val_set, shuffle=False, **kwargs),
        train_set, val_set,
    )


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval(); probabilities = []; labels = []; total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()
    for features, target, frame_mask in loader:
        features = features.to(device).float(); target_float = target.to(device).float()
        logits = model(features, mask_t=frame_mask.to(device).float())
        total_loss += float(criterion(logits, target_float).item())
        probabilities.append(torch.sigmoid(logits).cpu().numpy()); labels.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(labels).astype(np.int64), total_loss / max(1, len(loader))


def run_trial(
    trial: Trial, data_root: Path, config: dict[str, Any], seed: int, device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    seed_everything(seed)
    train_loader, val_loader, train_set, _ = _loaders(data_root, trial, config, seed, device)
    model = PoseGRUAttnClassifier(
        k=17, f=6, hid=trial.hidden_size, mlp=trial.mlp_size, dropout=trial.dropout,
    ).to(device)
    labels = np.asarray([label for _, label in train_set.items], dtype=np.int64)
    positive = int((labels == 1).sum()); negative = int((labels == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative / max(1, positive)], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=trial.learning_rate, weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    best_key = (-float("inf"), -float("inf"), -float("inf")); best_state = None
    best_probs = np.empty(0); best_labels = np.empty(0, dtype=np.int64); patience = 0; best_epoch = 0
    for epoch in range(1, int(config["max_epochs"]) + 1):
        model.train()
        for features, target, frame_mask in train_loader:
            features = features.to(device).float(); target = target.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, mask_t=frame_mask.to(device).float())
            loss = criterion(logits, target); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_norm"]))
            optimizer.step()
        probabilities, y_true, val_loss = predict(model, val_loader, device)
        metrics = classification_metrics(y_true, probabilities, 0.5)
        key = (float(metrics["pr_auc"]), float(metrics["f1"]), float(metrics["recall"]))
        scheduler.step(key[0])
        if key > best_key:
            best_key = key; best_epoch = epoch; patience = 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            best_probs = probabilities.copy(); best_labels = y_true.copy(); best_val_loss = val_loss
        else:
            patience += 1
            if patience >= int(config["early_stopping_patience"]):
                break
    assert best_state is not None
    best_metrics = classification_metrics(best_labels, best_probs, 0.5)
    result = {
        **trial.__dict__, "seed": seed, "best_epoch": best_epoch,
        "epochs_ran": epoch, "validation_loss": best_val_loss,
        **{f"validation_{key}": value for key, value in best_metrics.items()},
    }
    return result, best_state, best_probs, best_labels


def _trial_key(result: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(result["validation_pr_auc"]),
        float(result["validation_f1"]),
        float(result["validation_recall"]),
    )


def _stage1_trials(config: dict[str, Any]) -> list[Trial]:
    stage = config["stage1"]
    values = itertools.product(stage["kp_conf_threshold"], stage["min_kps"])
    return [Trial(1, f"stage1_{index:02d}", float(conf), int(min_kps), int(stage["hidden_size"]), int(stage["mlp_size"]), float(stage["dropout"]), float(stage["learning_rate"])) for index, (conf, min_kps) in enumerate(values, 1)]


def _stage2_trials(config: dict[str, Any], feature_trial: Trial) -> list[Trial]:
    stage = config["stage2"]
    values = itertools.product(stage["hidden_size"], stage["mlp_size"], stage["dropout"], stage["learning_rate"])
    return [Trial(2, f"stage2_{index:02d}", feature_trial.kp_conf_threshold, feature_trial.min_kps, int(hidden), int(mlp), float(dropout), float(lr)) for index, (hidden, mlp, dropout, lr) in enumerate(values, 1)]


def _provenance(data_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    run_path = data_root / "run_manifest.json"
    if not run_path.is_file():
        raise RuntimeError(f"pose run manifest not found: {run_path}")
    run = json.loads(run_path.read_text(encoding="utf-8")); model = run.get("model", {})
    if run.get("status") != "complete" or model.get("estimator") != "macchiato-v9-yolo26n-pose":
        raise RuntimeError("training requires one completed macchiato-v9 pose run")
    if run.get("manifest_rows_selected") != 1320 or run.get("completed", 0) + run.get("skipped", 0) != 1320:
        raise RuntimeError("training requires all 1,320 clean v9 pose artifacts")
    for key in ("checkpoint_sha256", "pose_schema_version", "manifest_sha256", "split_config_sha256"):
        if model.get(key) in (None, ""):
            raise RuntimeError(f"pose run manifest is missing provenance: {key}")
    estimator = {
        "name": model.get("estimator", run.get("estimator")),
        "checkpoint_sha256": model.get("checkpoint_sha256"),
        "pose_schema_version": model.get("pose_schema_version"),
    }
    data = {
        "manifest_sha256": model.get("manifest_sha256"),
        "split_config_sha256": model.get("split_config_sha256"),
    }
    return estimator, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", default="configs/gru_v9.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    data_root = Path(args.data_root); output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if (data_root / "test").resolve() == (data_root / "train").resolve() or (data_root / "test").resolve() == (data_root / "val").resolve():
        raise RuntimeError("test split aliases a training split")
    device = resolve_device(args.device)
    estimator, data = _provenance(data_root)

    if args.search:
        stage1 = _stage1_trials(config)
    else:
        defaults = config["feature_defaults"]; base = config["stage1"]
        stage1 = [Trial(1, "baseline", float(defaults["kp_conf_threshold"]), int(defaults["min_kps"]), int(base["hidden_size"]), int(base["mlp_size"]), float(base["dropout"]), float(base["learning_rate"]))]
    results: list[dict[str, Any]] = []; states: dict[str, tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray, Trial]] = {}
    for trial in stage1:
        result, state, probabilities, labels = run_trial(trial, data_root, config, args.seed, device)
        results.append(result); states[trial.trial_id] = (state, probabilities, labels, trial)
        print(trial.trial_id, _trial_key(result))
    best_stage1_result = max((row for row in results if row["stage"] == 1), key=_trial_key)
    best_feature_trial = states[best_stage1_result["trial_id"]][3]

    if args.search:
        for trial in _stage2_trials(config, best_feature_trial):
            result, state, probabilities, labels = run_trial(trial, data_root, config, args.seed, device)
            results.append(result); states[trial.trial_id] = (state, probabilities, labels, trial)
            print(trial.trial_id, _trial_key(result))
        candidates = [row for row in results if row["stage"] == 2]
    else:
        candidates = results
    best_result = max(candidates, key=_trial_key)
    best_state, probabilities, labels, best_trial = states[best_result["trial_id"]]
    threshold, threshold_metrics = best_f1_threshold(labels, probabilities)
    bundle = {
        "format_version": 1,
        "model_state": best_state,
        "model_config": {"k": 17, "f": 6, "hidden_size": best_trial.hidden_size, "mlp_size": best_trial.mlp_size, "dropout": best_trial.dropout},
        "feature_config": {"sequence_length": int(config["sequence_length"]), "kp_conf_threshold": best_trial.kp_conf_threshold, "min_kps": best_trial.min_kps, "ema": float(config["feature_defaults"].get("ema", 0.0))},
        "decision_threshold": threshold,
        "estimator": estimator,
        "data": data,
        "training": {"seed": args.seed, "optimizer": "Adam", "learning_rate": best_trial.learning_rate, "weight_decay": float(config["weight_decay"]), "epoch": int(best_result["best_epoch"]), "trial_id": best_trial.trial_id},
        "validation_metrics": {**classification_metrics(labels, probabilities, threshold), "decision_threshold": threshold},
    }
    torch.save(bundle, output_dir / "best.pt")
    fields = list(results[0].keys())
    with (output_dir / "search_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(results)
    validation = {"selected_trial": best_result, "decision_threshold": threshold, "metrics": threshold_metrics}
    (output_dir / "validation_metrics.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved validation-selected bundle to {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
