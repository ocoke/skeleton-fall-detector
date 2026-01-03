import os, json, math, random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model.helpers import build_sequence_features

class PoseSequenceDataset(Dataset):
    """
    Expects:
      root/
        pos/*.pose.npz
        neg/*.pose.npz
        (unsure/*.pose.npz)   # skipped by default
    Returns:
      feats: (T, K, F) float32
      label: int64 in {0,1}
      mask_t: (T,) float32  -- frame-level mask (>= min_kps confident kps)
    """
    def __init__(self,
                 root: str,
                 T: int = 24,
                 include_unsure: bool = False,
                 min_kps: int = 6,
                 ema: float = 0.0):
        super().__init__()
        self.root = Path(root)
        self.T = T
        self.include_unsure = include_unsure
        self.min_kps = int(min_kps)
        self.ema = float(ema)

        self.items: List[Tuple[str, int]] = []  # (path, label)
        for lbl, y in [("pos", 1), ("neg", 0), ("unsure", -1)]:
            d = self.root / lbl
            if not d.is_dir(): continue
            for f in sorted(d.glob("*.pose.npz")):
                if y == -1 and not include_unsure:
                    continue
                self.items.append((str(f), y))
        if len(self.items) == 0:
            raise RuntimeError(f"No .pose.npz found under {self.root}")

    def __len__(self):
        return len(self.items)

    def _fix_length(self, arr: np.ndarray) -> np.ndarray:
        """Center-crop or pad along time to length T."""
        t = arr.shape[0]
        if t == self.T:
            return arr
        if t > self.T:
            # center crop
            s = (t - self.T) // 2
            return arr[s:s+self.T]
        # pad at end
        pad_shape = (self.T - t,) + arr.shape[1:]
        pad = np.zeros(pad_shape, dtype=arr.dtype)
        return np.concatenate([arr, pad], axis=0)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        Z = np.load(path)
        xy_240 = Z["xy_240"].astype(np.float32)   # (t,K,2)
        kp_conf = Z["kp_conf"].astype(np.float32) # (t,K)
        present = Z["present"].astype(np.uint8)   # (t,)
        frame_conf = Z["frame_conf"].astype(np.float32) if "frame_conf" in Z.files else None
        valid_kps  = Z["valid_kps"].astype(np.uint8)    if "valid_kps"  in Z.files else None

        if valid_kps is not None:
            frame_ok = (valid_kps >= self.min_kps) & (present > 0)
        else:
            frame_ok = (kp_conf >= 0.30).sum(axis=1) >= self.min_kps
            frame_ok = frame_ok & (present > 0)

        X, _ = build_sequence_features(xy_240, kp_conf, present, ema=self.ema, conf_thresh=0.30)

        if frame_conf is None:
            # fallback if older npz: top-6 mean
            k_top = min(6, kp_conf.shape[1])
            topk = np.partition(kp_conf, -k_top, axis=1)[:, -k_top:]
            frame_conf = topk.mean(axis=1).astype(np.float32)
            frame_conf[present == 0] = 0.0

        mask_t = frame_ok.astype(np.float32) * frame_conf.astype(np.float32)


        X = torch.from_numpy(X)              # float32
        y = torch.tensor(1 if y == 1 else 0, dtype=torch.long)
        mask_t = torch.from_numpy(mask_t)
        return X, y, mask_t