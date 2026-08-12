import os, json, math, random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# -------------------------
# COCO17 joint indices (for readability)
# -------------------------
NOSE=0; L_EYE=1; R_EYE=2; L_EAR=3; R_EAR=4
L_SHO=5; R_SHO=6; L_ELB=7; R_ELB=8; L_WRI=9; R_WRI=10
L_HIP=11; R_HIP=12; L_KNE=13; R_KNE=14; L_ANK=15; R_ANK=16

K = 17
F = 6  # [x', y', vx, vy, conf, valid]

# -------------------------
# Robust per-frame center/scale
# -------------------------
def _safe_center_scale(xy: np.ndarray, conf: np.ndarray, min_scale: float = 8.0):
    def mid(a, b):
        return (xy[a] + xy[b]) * 0.5

    finite = np.isfinite(xy).all(axis=1)

    has_hips = finite[L_HIP] and finite[R_HIP] and conf[L_HIP] >= 0.15 and conf[R_HIP] >= 0.15
    has_shoulders = finite[L_SHO] and finite[R_SHO] and conf[L_SHO] >= 0.15 and conf[R_SHO] >= 0.15

    if has_hips:
        center = mid(L_HIP, R_HIP)
    elif has_shoulders:
        center = mid(L_SHO, R_SHO)
    else:
        v = (conf >= 0.15) & finite
        center = np.nanmedian(np.where(v[:, None], xy, np.nan), axis=0)
        if np.isnan(center).any():
            center = np.array([120.0, 120.0], dtype=np.float32)

    cands = []
    if has_shoulders:
        cands.append(np.linalg.norm(xy[L_SHO] - xy[R_SHO]))
    if has_hips:
        cands.append(np.linalg.norm(xy[L_HIP] - xy[R_HIP]))
    if has_hips and has_shoulders:
        cands.append(np.linalg.norm((xy[L_SHO] + xy[R_SHO]) * 0.5 - (xy[L_HIP] + xy[R_HIP]) * 0.5))

    if cands:
        s = float(np.median(cands))
    else:
        d = np.linalg.norm(xy - center[None, :], axis=1)
        d = np.where(finite, d, np.nan)
        s = float(np.nanmedian(d))

    if not np.isfinite(s):
        s = 24.0
    s = max(min_scale, min(s, 200.0))
    return center.astype(np.float32), np.float32(s)

def _build_features_xy(
    xy_t: np.ndarray,
    conf_t: np.ndarray,
    present_t: int,
    conf_thresh: float = 0.30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      feat: (K,F) [x', y', vx, vy, conf, valid] with coords/conf zeroed when invalid
      vmask: (K,) bool
    """
    feat = np.zeros((K, F), dtype=np.float32)

    # If no person, skip center/scale entirely (prevents all-NaN nanmedian warnings)
    if present_t <= 0:
        vmask = np.zeros((K,), dtype=bool)
        return feat, vmask

    finite = np.isfinite(xy_t).all(axis=1)
    vmask = (conf_t >= conf_thresh) & finite

    # If no valid joints, also skip center/scale
    if not vmask.any():
        return feat, vmask

    cx, s = _safe_center_scale(xy_t, conf_t)
    xy_norm = (xy_t - cx[None, :]) / (s + 1e-6)
    xy_norm = np.nan_to_num(xy_norm, nan=0.0, posinf=0.0, neginf=0.0)

    w = (conf_t * vmask.astype(np.float32)).astype(np.float32)  # 0 when invalid

    feat[:, 0:2] = xy_norm * w[:, None]  # confidence-weighted coords
    feat[:, 4]   = w                     # conf feature (0 when invalid)
    feat[:, 5]   = vmask.astype(np.float32)

    return feat, vmask



def build_sequence_features(xy_240: np.ndarray, kp_conf: np.ndarray, present: np.ndarray,
                           ema: float = 0.0, conf_thresh: float = 0.30):
    T = xy_240.shape[0]
    X = np.zeros((T, K, F), dtype=np.float32)
    valid_t = np.zeros((T, K), dtype=bool)

    xy_s = xy_240.copy()

    # EMA only when joint is valid+finite, otherwise reset that joint’s EMA state
    if 0.0 < ema < 1.0:
        for k in range(K):
            prev = None
            for t in range(T):
                ok = (present[t] > 0) and (kp_conf[t, k] >= conf_thresh) and np.isfinite(xy_s[t, k]).all()
                if not ok:
                    prev = None
                    continue
                if prev is None:
                    prev = xy_s[t, k].copy()
                else:
                    xy_s[t, k] = ema * prev + (1.0 - ema) * xy_s[t, k]
                    prev = xy_s[t, k].copy()

    for t in range(T):
        feat, vmask = _build_features_xy(xy_s[t], kp_conf[t], int(present[t]), conf_thresh=conf_thresh)
        X[t] = feat
        valid_t[t] = vmask

    for t in range(1, T):
        dv = X[t, :, 0:2] - X[t-1, :, 0:2]
        V = (valid_t[t] & valid_t[t-1])[:, None]
        X[t, :, 2:4] = np.where(V, dv, 0.0)

    return X, valid_t


def build_sequence_features_geometry(
    xy_240: np.ndarray, kp_conf: np.ndarray, present: np.ndarray,
    ema: float = 0.0, conf_thresh: float = 0.30,
):
    """Build unweighted normalized x/y/velocity geometry features."""
    time_count = xy_240.shape[0]
    features = np.zeros((time_count, K, 4), dtype=np.float32)
    valid = np.zeros((time_count, K), dtype=bool)
    coordinates = xy_240.copy()
    if 0.0 < ema < 1.0:
        for joint in range(K):
            previous = None
            for frame in range(time_count):
                okay = present[frame] > 0 and kp_conf[frame, joint] >= conf_thresh and np.isfinite(coordinates[frame, joint]).all()
                if not okay: previous = None; continue
                if previous is None: previous = coordinates[frame, joint].copy()
                else:
                    coordinates[frame, joint] = ema * previous + (1.0 - ema) * coordinates[frame, joint]
                    previous = coordinates[frame, joint].copy()
    for frame in range(time_count):
        finite = np.isfinite(coordinates[frame]).all(axis=1)
        mask = finite & (kp_conf[frame] >= conf_thresh) & (present[frame] > 0)
        valid[frame] = mask
        if not mask.any(): continue
        center, scale = _safe_center_scale(coordinates[frame], kp_conf[frame])
        normalized = np.nan_to_num((coordinates[frame] - center) / (scale + 1e-6), nan=0.0, posinf=0.0, neginf=0.0)
        features[frame, mask, :2] = normalized[mask]
    for frame in range(1, time_count):
        both = valid[frame] & valid[frame - 1]
        features[frame, both, 2:4] = features[frame, both, :2] - features[frame - 1, both, :2]
    return features, valid
