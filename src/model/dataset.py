"""Split-aware pose sequence dataset for the COCO-17 GRU contract."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .helpers import build_sequence_features
except ImportError:  # pragma: no cover - direct script compatibility
    from src.model.helpers import build_sequence_features


class PoseSequenceDataset(Dataset):
    """Load only ``root/<split>/<label>`` (or a legacy label root)."""

    def __init__(
        self,
        root: str | Path,
        split: Optional[str] = None,
        T: int = 24,
        include_unsure: bool = False,
        min_kps: int = 6,
        ema: float = 0.0,
        conf_thresh: float = 0.30,
    ):
        super().__init__()
        self.root = Path(root)
        if split is not None and split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        self.split = split
        self.data_dir = self.root / split if split is not None else self.root
        if not self.data_dir.is_dir():
            raise RuntimeError(f"pose split directory not found: {self.data_dir}")
        self.T = int(T)
        self.include_unsure = bool(include_unsure)
        self.min_kps = int(min_kps)
        self.ema = float(ema)
        self.conf_thresh = float(conf_thresh)
        if self.T <= 0 or self.min_kps < 0 or not 0.0 <= self.conf_thresh <= 1.0:
            raise ValueError("invalid sequence or feature threshold configuration")

        self.items: List[Tuple[str, int]] = []
        for label_name, label in (("pos", 1), ("neg", 0), ("unsure", -1)):
            directory = self.data_dir / label_name
            if not directory.is_dir():
                continue
            if label == -1 and not include_unsure:
                continue
            self.items.extend((str(path), label) for path in sorted(directory.glob("*.pose.npz")))
        if not self.items:
            raise RuntimeError(f"No .pose.npz found under {self.data_dir}")

    def __len__(self) -> int:
        return len(self.items)

    def _fix_length(self, array: np.ndarray, pad_value: float | int = 0) -> np.ndarray:
        """Center-crop or right-pad the temporal axis to the configured length."""
        length = array.shape[0]
        if length == self.T:
            return array
        if length > self.T:
            start = (length - self.T) // 2
            return array[start:start + self.T]
        pad_shape = (self.T - length,) + array.shape[1:]
        pad = np.full(pad_shape, pad_value, dtype=array.dtype)
        return np.concatenate((array, pad), axis=0)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        with np.load(path, allow_pickle=False) as archive:
            xy_240 = archive["xy_240"].astype(np.float32)
            kp_conf = archive["kp_conf"].astype(np.float32)
            archived_present = archive["present"].astype(np.uint8)
            detected = archive["detected"].astype(np.uint8) if "detected" in archive.files else archived_present

        if xy_240.ndim != 3 or xy_240.shape[1:] != (17, 2):
            raise ValueError(f"invalid xy_240 shape in {path}: {xy_240.shape}")
        if kp_conf.shape != xy_240.shape[:2] or archived_present.shape != (xy_240.shape[0],):
            raise ValueError(f"inconsistent temporal arrays in {path}")

        xy_240 = self._fix_length(xy_240, np.nan)
        kp_conf = self._fix_length(kp_conf, 0.0)
        detected = self._fix_length(detected, 0)
        finite = np.isfinite(xy_240).all(axis=2)
        valid_kps = (finite & (kp_conf >= self.conf_thresh)).sum(axis=1).astype(np.uint8)
        # V9 feature masks are deliberately recomputed for every tuning trial.
        present = ((detected > 0) & (valid_kps >= self.min_kps)).astype(np.uint8)
        top_count = min(6, kp_conf.shape[1])
        top_scores = np.partition(kp_conf, -top_count, axis=1)[:, -top_count:]
        frame_conf = top_scores.mean(axis=1).astype(np.float32)
        frame_conf[present == 0] = 0.0

        features, _ = build_sequence_features(
            xy_240, kp_conf, present, ema=self.ema, conf_thresh=self.conf_thresh,
        )
        frame_ok = (valid_kps >= self.min_kps) & (present > 0)
        mask_t = frame_ok.astype(np.float32) * frame_conf
        return (
            torch.from_numpy(features),
            torch.tensor(1 if label == 1 else 0, dtype=torch.long),
            torch.from_numpy(mask_t),
        )
