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
    """
    xy: (K,2) in 240x240 coords
    conf: (K,)
    Returns center (cx,cy) and scale s (pixels) for normalization.
    """
    # Prefer pelvis (mid-hips). Fallback to mid-shoulders. Else median of confident points.
    def mid(a,b):
        return (xy[a] + xy[b]) * 0.5

    has_hips = conf[L_HIP] >= 0.15 and conf[R_HIP] >= 0.15
    has_shoulders = conf[L_SHO] >= 0.15 and conf[R_SHO] >= 0.15

    if has_hips:
        center = mid(L_HIP, R_HIP)
    elif has_shoulders:
        center = mid(L_SHO, R_SHO)
    else:
        v = conf >= 0.15
        center = np.nanmedian(np.where(v[:,None], xy, np.nan), axis=0)
        if np.isnan(center).any():
            center = np.array([120.0, 120.0], dtype=np.float32)

    # Scale: torso metric (avg of shoulder width & hip width & shoulder-hip dist)
    cands = []
    if has_shoulders:
        cands.append(np.linalg.norm(xy[L_SHO]-xy[R_SHO]))
    if has_hips:
        cands.append(np.linalg.norm(xy[L_HIP]-xy[R_HIP]))
    if has_hips and has_shoulders:
        cands.append(np.linalg.norm((xy[L_SHO]+xy[R_SHO])*0.5 - (xy[L_HIP]+xy[R_HIP])*0.5))
    s = float(np.median(cands)) if cands else float(np.nanmedian(np.linalg.norm(xy - center, axis=1)))
    if not np.isfinite(s): s = 24.0
    s = max(min_scale, min(s, 200.0))
    return center.astype(np.float32), np.float32(s)

def _build_features_xy(xy_t: np.ndarray, conf_t: np.ndarray, present_t: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    xy_t: (K,2) in 240x240
    conf_t: (K,)
    present_t: 0/1
    Returns:
      feat: (K, F) with [x', y', vx, vy, conf, valid]
      vmask: (K,) boolean valid-for-this-frame
    """
    # If no person, mark invalid
    vmask = (conf_t >= 0.15) & (present_t > 0)
    cx, s = _safe_center_scale(xy_t, conf_t)
    xy_norm = (xy_t - cx[None, :]) / (s + 1e-6)
    feat = np.zeros((K, F), dtype=np.float32)
    feat[:, 0:2] = xy_norm
    feat[:, 4] = conf_t.astype(np.float32)
    feat[:, 5] = vmask.astype(np.float32)
    return feat, vmask

def build_sequence_features(xy_240: np.ndarray, kp_conf: np.ndarray, present: np.ndarray, ema: float = 0.0):
    """
    Inputs:
      xy_240: (T, K, 2)
      kp_conf: (T, K)
      present: (T,)
    Returns:
      X: (T, K, F) features with vx, vy filled later
      valid_t: (T, K) boolean mask
    """
    T = xy_240.shape[0]
    X = np.zeros((T, K, F), dtype=np.float32)
    valid_t = np.zeros((T, K), dtype=bool)

    # Optionally smooth coordinates before velocity (simple EMA)
    xy_s = xy_240.copy()
    if 0.0 < ema < 1.0:
        for k in range(K):
            prev = None
            for t in range(T):
                if prev is None:
                    prev = xy_s[t, k]
                else:
                    xy_s[t, k] = ema * prev + (1.0 - ema) * xy_s[t, k]
                    prev = xy_s[t, k].copy()

    for t in range(T):
        feat, vmask = _build_features_xy(xy_s[t], kp_conf[t], int(present[t]))
        X[t] = feat
        valid_t[t] = vmask

    # Velocities on normalized coords (masked; zeros if invalid or first frame)
    for t in range(1, T):
        dv = X[t, :, 0:2] - X[t-1, :, 0:2]
        V = (valid_t[t] & valid_t[t-1])[:, None]
        X[t, :, 2:4] = np.where(V, dv, 0.0)

    return X, valid_t
