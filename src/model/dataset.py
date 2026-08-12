"""Split/fold-aware pose sequence dataset for v1 and event-aware v2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .helpers import build_sequence_features, build_sequence_features_geometry


def _json_scalar(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray): value = value.item()
    if isinstance(value, (bytes, bytearray, np.bytes_)): value = bytes(value).decode("utf-8")
    result = json.loads(value)
    return result if isinstance(result, dict) else {}


class PoseSequenceDataset(Dataset):
    """Load one explicit split/fold, preserving the legacy three-value tuple."""

    def __init__(
        self,
        root: str | Path,
        split: Optional[str] = None,
        fold: int | Iterable[int] | None = None,
        T: int = 24,
        feature_variant: str = "f6",
        pose_dropout_probability: float = 0.0,
        return_metadata: bool = False,
        include_unsure: bool = False,
        min_kps: int = 6,
        ema: float = 0.0,
        conf_thresh: float = 0.30,
        training: bool = False,
        augmentation_seed: int = 42,
    ):
        super().__init__(); self.root = Path(root)
        if split is not None and fold is not None: raise ValueError("select split or fold, not both")
        if split is not None and split not in ("train", "val", "test", "development", "holdout"):
            raise ValueError("unsupported split")
        self.split = split; self.T = int(T); self.feature_variant = feature_variant
        self.pose_dropout_probability = float(pose_dropout_probability); self.return_metadata = bool(return_metadata)
        self.include_unsure = bool(include_unsure); self.min_kps = int(min_kps); self.ema = float(ema)
        self.conf_thresh = float(conf_thresh); self.training = bool(training); self.augmentation_seed = int(augmentation_seed); self.epoch = 0
        if feature_variant not in ("f6", "f4_geometry"): raise ValueError("feature_variant must be f6 or f4_geometry")
        if self.T <= 0 or self.min_kps < 0 or not 0 <= self.conf_thresh <= 1 or not 0 <= self.pose_dropout_probability <= 1:
            raise ValueError("invalid sequence, confidence, or augmentation configuration")
        if self.pose_dropout_probability and not self.training:
            raise ValueError("pose dropout is training-only")

        if fold is None: folds = None
        elif isinstance(fold, int): folds = [fold]
        else: folds = sorted({int(value) for value in fold})
        directories: list[Path] = []
        if split is not None: directories = [self.root / split]
        elif folds is not None: directories = [self.root / f"fold_{value}" for value in folds]
        elif any((self.root / label).is_dir() for label in ("pos", "neg", "unsure")): directories = [self.root]
        else: directories = sorted({path.parent for path in self.root.rglob("pos") if path.is_dir() and "vis" not in path.parts})
        if not directories or any(not directory.is_dir() for directory in directories):
            raise RuntimeError(f"pose split/fold directory not found under {self.root}")

        self.items: List[Tuple[str, int]] = []; self.metadata: list[dict[str, Any]] = []
        for directory in directories:
            folder_fold = int(directory.name.split("_", 1)[1]) if directory.name.startswith("fold_") else None
            for label_name, label in (("pos", 1), ("neg", 0), ("unsure", -1)):
                if label == -1 and not include_unsure: continue
                for path in sorted((directory / label_name).glob("*.pose.npz")) if (directory / label_name).is_dir() else []:
                    with np.load(path, allow_pickle=False) as archive:
                        model_info = _json_scalar(archive["model_json"]) if "model_json" in archive.files else {}
                        source_info = _json_scalar(archive["meta_json"]) if "meta_json" in archive.files else {}
                    info = {
                        "clip_id": str(model_info.get("clip_id", path.name.removesuffix(".pose.npz"))),
                        "session_id": str(model_info.get("source_identity", {}).get("session_id", source_info.get("session_id", "")) or f"legacy_{path.stem}"),
                        "event_id": str(model_info.get("event_id") or ""), "start_frame": int(model_info.get("start_frame", source_info.get("start_frame", 0)) or 0),
                        "end_frame": int(model_info.get("end_frame", source_info.get("end_frame", len(source_info))) or 0),
                        "fps": float(model_info.get("saved_fps_est") or source_info.get("saved_fps_est") or source_info.get("fps", 8)),
                        "timestamp": float(model_info.get("score_timestamp_seconds")) if model_info.get("score_timestamp_seconds") is not None else -1.0,
                        "scene_id": str(model_info.get("scene_id", source_info.get("scene_id", "")) or ""),
                        "fold": int(model_info.get("fold", folder_fold) if model_info.get("fold", folder_fold) is not None else -1), "path": path.as_posix(), "label": label,
                    }
                    self.items.append((str(path), label)); self.metadata.append(info)
        if not self.items: raise RuntimeError(f"No .pose.npz found under selected directories: {directories}")

    def __len__(self) -> int: return len(self.items)
    def set_epoch(self, epoch: int) -> None: self.epoch = int(epoch)

    def _fix_length(self, array: np.ndarray, pad_value: float | int = 0) -> np.ndarray:
        length = array.shape[0]
        if length == self.T: return array
        if length > self.T:
            start = (length - self.T) // 2; return array[start:start + self.T]
        pad = np.full((self.T - length,) + array.shape[1:], pad_value, dtype=array.dtype)
        return np.concatenate((array, pad), axis=0)

    def _drop_pose(self, features: np.ndarray, mask: np.ndarray, clip_id: str) -> tuple[np.ndarray, np.ndarray]:
        if not self.training or self.pose_dropout_probability <= 0: return features, mask
        digest = hashlib.sha256(f"{self.augmentation_seed}|{self.epoch}|{clip_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        if rng.random() >= self.pose_dropout_probability: return features, mask
        length = int(rng.integers(1, min(4, self.T) + 1)); start = int(rng.integers(0, self.T - length + 1))
        features = features.copy(); mask = mask.copy(); features[start:start+length] = 0; mask[start:start+length] = 0
        return features, mask

    def __getitem__(self, index: int):
        path, label = self.items[index]
        with np.load(path, allow_pickle=False) as archive:
            xy = archive["xy_240"].astype(np.float32); confidence = archive["kp_conf"].astype(np.float32)
            archived_present = archive["present"].astype(np.uint8)
            detected = archive["detected"].astype(np.uint8) if "detected" in archive.files else archived_present
        if xy.ndim != 3 or xy.shape[1:] != (17, 2) or confidence.shape != xy.shape[:2] or archived_present.shape != (len(xy),):
            raise ValueError(f"inconsistent pose arrays in {path}")
        xy = self._fix_length(xy, np.nan); confidence = self._fix_length(confidence, 0.0); detected = self._fix_length(detected, 0)
        finite = np.isfinite(xy).all(axis=2); valid_kps = (finite & (confidence >= self.conf_thresh)).sum(axis=1).astype(np.uint8)
        present = ((detected > 0) & (valid_kps >= self.min_kps)).astype(np.uint8)
        if self.feature_variant == "f6":
            features, _ = build_sequence_features(xy, confidence, present, ema=self.ema, conf_thresh=self.conf_thresh)
            top = np.partition(confidence, -min(6, confidence.shape[1]), axis=1)[:, -min(6, confidence.shape[1]):]
            frame_conf = top.mean(axis=1).astype(np.float32); frame_conf[present == 0] = 0
            frame_mask = ((valid_kps >= self.min_kps) & (present > 0)).astype(np.float32) * frame_conf
        else:
            features, _ = build_sequence_features_geometry(xy, confidence, present, ema=self.ema, conf_thresh=self.conf_thresh)
            frame_mask = ((valid_kps >= self.min_kps) & (present > 0)).astype(np.float32)
        features, frame_mask = self._drop_pose(features, frame_mask, self.metadata[index]["clip_id"])
        result = (torch.from_numpy(features), torch.tensor(1 if label == 1 else 0, dtype=torch.long), torch.from_numpy(frame_mask))
        return result + (dict(self.metadata[index]),) if self.return_metadata else result
