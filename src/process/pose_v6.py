#!/usr/bin/env python3
"""
Batch apply EdgePoseUNetV2 (v6) pose model to labeled clips and save joints.

Input tree (created by your label pipeline):
  clips_labeled/
    pos/*.npz
    neg/*.npz
    unsure/*.npz

Each clip *.npz contains (at least):
  depth: (T, H, W) float in [0,1]  (normalized by range)
  conf:  (T, H, W) float in [0,1]
  times: (optional) (T,) timestamps
  meta_json: (optional) NPZ stringified JSON
This script builds a 3-channel input per frame:
  [depth, conf_log1p, depth * conf_log1p]

This script:
  • Runs EdgePoseUNetV2 on every frame (with optional ROI/person mask, smoothing, soft/argmax)
  • Saves *separate* joints files under out_dir/<label>/<stem>.pose.npz
  • Optionally writes an overlay MP4 per clip for quick visual inspection
  • Skips already-processed clips unless --overwrite

Notes:
  • Coordinates are saved both in the padded 240x240 space (xy_240) and mapped back to raw sensor space (xy_raw).
  • Person presence flag per frame is based on # of keypoints above heatmap threshold AND ROI area.

Usage (CPU on Pi 5):
  python batch_apply_pose.py \
    --model /path/to/edge_pose_best_bce_sce_coord.pth \
    --clips_root ./clips_labeled \
    --out_dir ./builds/pose_run_$(date +%Y%m%d_%H%M%S) \
    --device cpu --batch-size 8 --save-video

"""

import os
import json
import argparse
import time
import hashlib
import math
from pathlib import Path
from typing import Tuple, Optional, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------- Model (EdgePoseUNetV2) -------------------------- #
from math import ceil

def make_divisible(v, divisor=8):
    return int(ceil(v / divisor) * divisor)

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True) if act else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DWSeparable(nn.Module):
    def __init__(self, in_ch, out_ch, s=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, s, 1, groups=in_ch, bias=False)
        self.bn1= nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn2= nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.use_res = (s==1 and in_ch==out_ch)
    def forward(self, x):
        y = self.act(self.bn1(self.dw(x)))
        y = self.act(self.bn2(self.pw(y)))
        return x + y if self.use_res else y

class DownDS(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = max(in_ch, out_ch)
        self.block = nn.Sequential(
            DWSeparable(in_ch, mid, s=2),
            DWSeparable(mid, out_ch, s=1),
        )
    def forward(self, x):
        return self.block(x)

class UpLite(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.reduce = ConvBNReLU(in_ch, out_ch, k=1, s=1, p=0)
        self.refine = DWSeparable(out_ch + skip_ch, out_ch, s=1)
    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reduce(x)
        dh = skip.shape[2] - x.shape[2]
        dw = skip.shape[3] - x.shape[3]
        if dh or dw:
            x = F.pad(x, (0, dw, 0, dh))
        x = torch.cat([skip, x], dim=1)
        return self.refine(x)

class EdgePoseUNetV2(nn.Module):
    def __init__(self, in_ch=3, n_kpts=17, width_mult=1.15):
        super().__init__()
        c1 = make_divisible(24 * width_mult)
        c2 = make_divisible(48 * width_mult)
        c3 = make_divisible(96 * width_mult)
        c4 = make_divisible(192 * width_mult)
        self.stem = ConvBNReLU(in_ch, c1, k=3, s=2, p=1)
        self.e1 = DWSeparable(c1, c1, s=1)
        self.d1 = DownDS(c1, c2)
        self.e2 = DWSeparable(c2, c2, s=1)
        self.d2 = DownDS(c2, c3)
        self.e3 = DWSeparable(c3, c3, s=1)
        self.d3 = DownDS(c3, c4)
        self.e4 = DWSeparable(c4, c4, s=1)
        self.up1 = UpLite(c4, c3, c3)
        self.up2 = UpLite(c3, c2, c2)
        self.up3 = UpLite(c2, c1, c1)
        self.up4x2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(c1, c1, k=1, s=1, p=0)
        )
        self.head = nn.Conv2d(c1, n_kpts, kernel_size=1, bias=True)
    def forward(self, x):
        x1 = self.stem(x); x1 = self.e1(x1)
        x2 = self.d1(x1);  x2 = self.e2(x2)
        x3 = self.d2(x2);  x3 = self.e3(x3)
        x4 = self.d3(x3);  x4 = self.e4(x4)
        y3 = self.up1(x4, x3)
        y2 = self.up2(y3, x2)
        y1 = self.up3(y2, x1)
        y0 = self.up4x2(y1)
        return self.head(y0)

# -------------------------- Utils -------------------------- #
COCO17_EDGES = [
    (5, 7), (7, 9),      # Left arm
    (6, 8), (8, 10),     # Right arm
    (5, 6),              # Shoulders
    (5, 11), (6, 12),    # Torso
    (11, 12),            # Hips
    (11, 13), (13, 15),  # Left leg
    (12, 14), (14, 16),  # Right leg
    (0, 1), (0, 2), (1, 3), (2, 4)  # Face
]

STABLE = {0, 5, 6, 11, 12}  # head/nose + shoulders + hips in COCO17

SCALE_BONES = [(5, 6), (11, 12), (5, 11), (6, 12)]
BONE_RATIO_MIN = 0.15
BONE_RATIO_MAX = 3.0
BONE_RATIO_EMA = 0.05

CONF_HI = 350.0  # Match training confidence normalization (log1p scaling)

def normalize_conf_for_model(conf_01: np.ndarray, conf_hi: float = CONF_HI) -> np.ndarray:
    """conf_01 (0..1 from conf/255) -> log1p(conf_255)/log1p(CONF_HI)."""
    conf_raw = np.clip(conf_01 * 255.0, 0.0, conf_hi)
    return np.log1p(conf_raw) / np.log1p(conf_hi)

@torch.no_grad()
def argmax_decode(logits: torch.Tensor):
    """logits: (B,K,H,W) -> (B,K,2), (B,K) with sigmoid peak at argmax."""
    B, K, H, W = logits.shape
    flat = logits.view(B, K, -1)
    idx  = flat.argmax(dim=-1)  # (B,K)
    x = (idx % W).float()
    y = (idx // W).float()
    sig = torch.sigmoid(logits).view(B, K, -1)
    peak = torch.gather(sig, 2, idx.unsqueeze(-1)).squeeze(-1)
    xy = torch.stack([x, y], dim=-1)
    return xy, peak

@torch.no_grad()
def softargmax_decode(logits: torch.Tensor, beta: float = 2.0):
    """(B,K,H,W) -> (B,K,2), (B,K) using softmax over H*W (beta tempering)."""
    B, K, H, W = logits.shape
    sm = torch.softmax((logits * beta).view(B, K, -1), dim=-1)
    xs = torch.linspace(0, W-1, W, device=logits.device).view(1,1,1,W).expand(B,K,H,W).reshape(B,K,-1)
    ys = torch.linspace(0, H-1, H, device=logits.device).view(1,1,H,1).expand(B,K,H,W).reshape(B,K,-1)
    ex = (sm * xs).sum(dim=-1)
    ey = (sm * ys).sum(dim=-1)
    peak, _ = sm.max(dim=-1)
    xy = torch.stack([ex, ey], dim=-1)
    return xy, peak

def topk_mean(x: np.ndarray, k: int) -> float:
    """Mean of top-k values of a 1D array."""
    if x.size == 0:
        return 0.0
    k = int(min(k, x.size))
    return float(np.partition(x, -k)[-k:].mean())

def conf_aware_ema(prev_xy: Optional[np.ndarray],
                   cur_xy: np.ndarray,
                   cur_conf: np.ndarray,
                   ema: float,
                   heatmap_thresh: float) -> np.ndarray:
    """
    NaN-safe, confidence-aware EMA per joint.
    - If cur joint is invalid (NaN or conf < thresh): keep prev if available.
    - If prev is NaN: take cur.
    - Otherwise EMA with stronger smoothing when confidence is low.
    """
    if prev_xy is None:
        return cur_xy

    out = cur_xy.copy()
    prev = prev_xy

    cur_valid = np.isfinite(cur_xy[:, 0]) & np.isfinite(cur_xy[:, 1]) & (cur_conf >= heatmap_thresh)
    prev_valid = np.isfinite(prev[:, 0]) & np.isfinite(prev[:, 1])

    # if current invalid, but prev valid, keep prev
    use_prev = (~cur_valid) & prev_valid
    out[use_prev] = prev[use_prev]

    # if both valid, blend with confidence-dependent alpha
    both = cur_valid & prev_valid
    if both.any() and (0.0 < ema < 1.0):
        # alpha_eff = ema when conf=1, alpha_eff -> 1 when conf->0
        c = np.clip(cur_conf[both], 0.0, 1.0)
        alpha_eff = 1.0 - (1.0 - ema) * c  # conf low => alpha closer to 1 => rely on prev
        alpha_eff = alpha_eff[:, None]     # (n,1)

        out[both] = alpha_eff * prev[both] + (1.0 - alpha_eff) * out[both]

    return out

def apply_joint_legality(xy: np.ndarray,
                         kc: np.ndarray,
                         conf_gate: float,
                         heatmap_thresh: float,
                         bone_ratio_ref: np.ndarray,
                         frame_size: float = 240.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounds/finite/conf + bone-length consistency check. Invalid joints -> NaN + zero conf."""
    xy_out = xy.copy()
    kc_out = kc.copy()
    K = xy_out.shape[0]

    finite = np.isfinite(xy_out).all(axis=1)
    in_bounds = (
        (xy_out[:, 0] >= 0.0) & (xy_out[:, 0] <= frame_size - 1.0) &
        (xy_out[:, 1] >= 0.0) & (xy_out[:, 1] <= frame_size - 1.0)
    )
    conf_ok = kc_out >= float(conf_gate)
    valid = finite & in_bounds & conf_ok

    xy_out[~valid] = np.nan
    kc_out[~valid] = 0.0

    xy_norm = xy_out / float(frame_size)

    # Estimate body scale from stable bones (fallback to any bones)
    scale_vals = []
    for a, b in SCALE_BONES:
        if a < K and b < K and valid[a] and valid[b]:
            scale_vals.append(np.linalg.norm(xy_norm[a] - xy_norm[b]))
    if not scale_vals:
        for a, b in COCO17_EDGES:
            if a < K and b < K and valid[a] and valid[b]:
                scale_vals.append(np.linalg.norm(xy_norm[a] - xy_norm[b]))
    scale = float(np.median(scale_vals)) if scale_vals else 0.0

    invalid = np.zeros(K, dtype=bool)
    if scale > 1e-6:
        for i, (a, b) in enumerate(COCO17_EDGES):
            if a >= K or b >= K:
                continue
            if not (valid[a] and valid[b]):
                continue
            length = np.linalg.norm(xy_norm[a] - xy_norm[b])
            ratio = length / scale
            ref = bone_ratio_ref[i]
            if np.isfinite(ref):
                if ratio < ref * BONE_RATIO_MIN or ratio > ref * BONE_RATIO_MAX:
                    invalid[a] = True
                    invalid[b] = True

        if invalid.any():
            xy_out[invalid] = np.nan
            kc_out[invalid] = 0.0
            valid[invalid] = False

        ref_conf = max(conf_gate, heatmap_thresh)
        for i, (a, b) in enumerate(COCO17_EDGES):
            if a >= K or b >= K:
                continue
            if not (valid[a] and valid[b]):
                continue
            if kc_out[a] < ref_conf or kc_out[b] < ref_conf:
                continue
            length = np.linalg.norm(xy_norm[a] - xy_norm[b])
            ratio = length / scale
            if not np.isfinite(bone_ratio_ref[i]):
                bone_ratio_ref[i] = ratio
            else:
                bone_ratio_ref[i] = (1.0 - BONE_RATIO_EMA) * bone_ratio_ref[i] + BONE_RATIO_EMA * ratio

    return xy_out, kc_out, bone_ratio_ref

def reject_jumps(prev_xy, cur_xy, cur_conf,
                 conf_thresh: float,
                 base_step_stable: float = 0.10,
                 base_step_other: float = 0.18,
                 global_gain: float = 1.5):
    """
    prev_xy, cur_xy: (K,2) normalized [0..1] (can contain NaNs)
    cur_conf: (K,) in [0..1]
    If a joint teleports too far in one frame, keep prev.
    Allows larger steps when global body motion is large.
    """
    out = cur_xy.copy()

    prev_ok = np.isfinite(prev_xy).all(axis=1)
    cur_ok  = np.isfinite(cur_xy).all(axis=1) & (cur_conf >= conf_thresh)
    d = np.linalg.norm(cur_xy - prev_xy, axis=1)

    stable_mask = np.zeros(cur_xy.shape[0], dtype=bool)
    for k in STABLE:
        if k < stable_mask.size:
            stable_mask[k] = True
    stable_ok = stable_mask & prev_ok & cur_ok
    global_d = 0.0
    if stable_ok.sum() >= 2:
        prev_center = prev_xy[stable_ok].mean(axis=0)
        cur_center = cur_xy[stable_ok].mean(axis=0)
        global_d = float(np.linalg.norm(cur_center - prev_center))

    for k in range(cur_xy.shape[0]):
        if not (prev_ok[k] and cur_ok[k]):
            continue
        step0 = base_step_stable if k in STABLE else base_step_other

        c = float(np.clip(cur_conf[k], 0.0, 1.0))
        step = step0 * (0.35 + 0.65 * c) + (global_gain * global_d)  # low conf => stricter
        if d[k] > step:
            out[k] = prev_xy[k]
    return out

def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)

class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0, dt=1/30):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.dt = float(dt)
        self.x_prev = None
        self.dx_prev = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = None

    def step(self, x):
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x

        dx = (x - self.x_prev) / self.dt
        a_d = _alpha(self.d_cutoff, self.dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = _alpha(cutoff, self.dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat

def pad_to_square(a: np.ndarray, out_hw=(240,240)) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    """Pad single HxW array to out_hw. Returns padded, (l,t,r,b)."""
    H, W = a.shape
    outH, outW = out_hw
    pad_left = (outW - W) // 2
    pad_right = outW - W - pad_left
    pad_top = (outH - H) // 2
    pad_bottom = outH - H - pad_top
    ap = np.pad(a, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
    return ap, (pad_left, pad_top, pad_right, pad_bottom)

def build_person_mask(depth_raw: np.ndarray,
                      conf_raw: np.ndarray,
                      out_hw=(240, 240),
                      conf_thr: int = 30,
                      depth_min: int = 300,
                      depth_max: int = 3000,
                      close_iter: int = 1,
                      dilate_iter: int = 0,
                      kernel_size: int = 5) -> Tuple[np.ndarray, int]:
    mask = (conf_raw * 255.0 >= conf_thr) & (depth_raw * 4000.0 >= depth_min) & (depth_raw * 4000.0 <= depth_max)
    mask = mask.astype(np.uint8) * 255
    k = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if close_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if dilate_iter > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iter)
    mask_p, pads = pad_to_square(mask, out_hw)
    area = int((mask_p > 0).sum())
    mask_f = (mask_p > 0).astype(np.float32)
    return mask_f, area


def make_foreground_mask(depth_raw: np.ndarray,
                         conf_raw: np.ndarray,
                         bg_depth: np.ndarray,
                         bg_conf: Optional[np.ndarray],
                         diff_thr: float = 0.03,
                         conf_thr: int = 30,
                         close_iter: int = 1,
                         dilate_iter: int = 0,
                         kernel_size: int = 5) -> Optional[np.ndarray]:
    """
    Build a binary mask (1=foreground, 0=background) by comparing current depth
    to a background reference. Pixels similar to background (and with adequate
    confidence) are suppressed.
    """
    if bg_depth.shape != depth_raw.shape:
        return None
    valid = np.ones_like(depth_raw, dtype=bool)
    if conf_raw is not None:
        valid &= (conf_raw * 255.0 >= conf_thr)
    if bg_conf is not None and bg_conf.shape == bg_depth.shape:
        valid &= (bg_conf * 255.0 >= conf_thr)

    diff = np.abs(depth_raw - bg_depth)
    # background if depth is close *and* valid; otherwise keep as foreground
    fg = ~(valid & (diff < diff_thr))
    fg = fg.astype(np.uint8) * 255
    k = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if close_iter > 0:
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if dilate_iter > 0:
        fg = cv2.dilate(fg, kernel, iterations=dilate_iter)
    return fg.astype(np.float32) / 255.0


def apply_roi_mask_to_logits(logits: torch.Tensor, mask_01: np.ndarray) -> torch.Tensor:
    if mask_01 is None:
        return logits
    with torch.no_grad():
        m = torch.from_numpy(mask_01).to(logits.device, dtype=torch.bool)
        m = m.view(1,1,*m.shape).expand_as(logits)
        out = logits.clone()
        out = out.masked_fill(~m, -1e4)
        return out

def draw_pose(img: np.ndarray, xy: np.ndarray, conf: np.ndarray,
              heatmap_thresh: float = 0.3, draw_lines: bool = True,
              hide_low_conf_points: bool = True,
              mask_keep: Optional[np.ndarray] = None) -> np.ndarray:
    H, W = img.shape[:2]
    K = xy.shape[0]
    def on_mask(pt):
        if mask_keep is None:
            return True
        if mask_keep.ndim != 2:
            return True
        x, y = pt
        xi = int(round(x))
        yi = int(round(y))
        if not (0 <= xi < mask_keep.shape[1] and 0 <= yi < mask_keep.shape[0]):
            return False
        return mask_keep[yi, xi] >= 0.5
    if draw_lines:
        for a,b in COCO17_EDGES:
            if a < K and b < K:
                xa,ya = xy[a]; xb,yb = xy[b]
                ca,cb = float(conf[a]), float(conf[b])
                if 0 <= xa < W and 0 <= ya < H and 0 <= xb < W and 0 <= yb < H:
                    if (ca+cb)*0.5 >= heatmap_thresh and on_mask((xa,ya)) and on_mask((xb,yb)):
                        cv2.line(img, (int(xa),int(ya)), (int(xb),int(yb)), (0,255,255), 2)
    for i in range(K):
        x,y = xy[i]; c = float(conf[i])
        if 0 <= x < W and 0 <= y < H and on_mask((x,y)):
            if c >= heatmap_thresh:
                cv2.circle(img, (int(x),int(y)), 4, (0,255,0), -1)
                cv2.circle(img, (int(x),int(y)), 6, (255,255,255), 1)
            elif not hide_low_conf_points:
                cv2.circle(img, (int(x),int(y)), 2, (128,128,128), -1)
    return img


def infer_scene_dir(npz_path: Path, clips_root: Path) -> Optional[Path]:
    """
    If clips are organized as clips_root/<scene>/<label>/<file>, return the scene dir.
    Returns None for flat layouts clips_root/<label>/<file>.
    """
    try:
        rel = npz_path.relative_to(clips_root)
    except ValueError:
        return None
    parts = rel.parts
    if not parts:
        return None
    if parts[0] in ("pos", "neg", "unsure"):
        return None
    return clips_root / parts[0]


def find_background_path(npz_path: Path, scene_dir: Optional[Path]) -> Optional[Path]:
    """
    Locate a background.npz for the clip. Prefer scene_dir/background.npz if provided,
    otherwise search a few parent directories of the resolved clip path.
    """
    candidates = []
    if scene_dir is not None:
        candidates.append(scene_dir / "background.npz")

    res = npz_path.resolve()
    parents = list(res.parents)[:4]  # clip dir, scene dir, data dir, repo
    for p in parents:
        candidates.append(p / "background.npz")

    seen = set()
    for c in candidates:
        c = c.resolve()
        if c in seen:
            continue
        seen.add(c)
        if c.is_file():
            return c
    return None


def load_background_npz(bg_path: Path) -> Optional[dict]:
    """Load background depth/conf and collapse time with median for robustness."""
    try:
        with np.load(str(bg_path)) as Z:
            depth = Z["depth"].astype(np.float32)
            conf = Z.get("conf", None)
            if conf is not None:
                conf = conf.astype(np.float32)
    except Exception as e:
        print(f"[BG] failed to load {bg_path}: {e}")
        return None

    if depth.ndim == 3:
        depth_bg = np.median(depth, axis=0)
    elif depth.ndim == 2:
        depth_bg = depth
    else:
        print(f"[BG] unexpected depth shape {depth.shape} in {bg_path}")
        return None

    conf_bg = None
    if conf is not None:
        if conf.ndim == 3:
            conf_bg = np.median(conf, axis=0)
        elif conf.ndim == 2:
            conf_bg = conf
        else:
            conf_bg = None

    return {"depth": depth_bg, "conf": conf_bg}


def gather_clips(clips_root: Path) -> List[Tuple[str, Path, Optional[Path]]]:
    """
    Returns list of (label, npz_path, scene_dir). Supports both:
      clips_root/pos|neg|unsure/*.npz
      clips_root/<scene>/pos|neg|unsure/*.npz
    """
    label_names = ("pos", "neg", "unsure")
    all_files: List[Tuple[str, Path, Optional[Path]]] = []

    top_level = {lbl: clips_root / lbl for lbl in label_names}
    if any(p.is_dir() for p in top_level.values()):
        for lbl, p in top_level.items():
            if p.is_dir():
                files = sorted([f for f in p.glob("*.npz") if f.is_file()])
                all_files += [(lbl, f, None) for f in files]
        return all_files

    for scene_dir in sorted([d for d in clips_root.iterdir() if d.is_dir()]):
        for lbl in label_names:
            p = scene_dir / lbl
            if not p.is_dir():
                continue
            files = sorted([f for f in p.glob("*.npz") if f.is_file()])
            all_files += [(lbl, f, scene_dir) for f in files]
    return all_files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gather_manifest(manifest_path: Path, data_root: Path):
    payload = manifest_path.read_bytes()
    rows = []
    for line_number, line in enumerate(payload.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("schema_version") != 1 or row.get("split") not in ("train", "val", "test"):
            raise ValueError(f"invalid manifest row {line_number}")
        source = data_root / row["source_path"]
        if sha256_file(source) != row["source_sha256"]:
            raise ValueError(f"source hash mismatch: {row['clip_id']}")
        scene_dir = source.parent.parent if source.parent.name.startswith("clips_") else None
        rows.append((row["label_name"], source, scene_dir, row["split"], row["clip_id"], row))
    return rows, hashlib.sha256(payload).hexdigest()

# -------------------------- Core Processing -------------------------- #

def decode_batch(logits: torch.Tensor, use_soft: bool, beta: float):
    if use_soft:
        return softargmax_decode(logits, beta)
    else:
        return argmax_decode(logits)

def open_video_writer(base_path: str, fps: int, wh=(240,240)):
    """
    Tries a few safe codecs on macOS/AVFoundation first, then falls back to MJPG/AVI.
    Returns (writer, final_path, fourcc_str).
    """
    W, H = wh
    candidates = [
        (".mp4", "avc1"),  # H.264 via VideoToolbox (best if present)
        (".mov", "avc1"),  # same codec, different container (often more reliable on macOS)
        (".mp4", "mp4v"),  # MPEG-4 Part 2 (sometimes OK)
        (".avi", "MJPG"),  # Very compatible, big files
    ]
    stem, _ = os.path.splitext(base_path)
    for ext, four in candidates:
        out_path = stem + ext
        vw = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*four),
            float(fps),
            (W, H),
            True
        )
        if vw.isOpened():
            print(f"[VIDEO] Using {four} -> {out_path}")
            return vw, out_path, four
        else:
            try: vw.release()
            except: pass
    print("[VIDEO] Failed to open any codec; disabling video output.")
    return None, None, None


def process_clip(npz_path: Path,
                 label_name: str,
                 model: nn.Module,
                 device: torch.device,
                 out_dir: Path,
                 batch_size: int = 8,
                 use_soft: bool = False,
                 beta: float = 2.0,
                 heatmap_thresh: float = 0.30,
                 min_kps: int = 6,
                 no_roi_mask: bool = False,
                 roi_conf: int = 30,
                 roi_depth_min: int = 300,
                 roi_depth_max: int = 3000,
                 roi_kernel: int = 5,
                 roi_close: int = 1,
                 roi_dilate: int = 0,
                 bg_data: Optional[dict] = None,
                 bg_diff: float = 0.03,
                 bg_conf: int = 30,
                 bg_close: int = 1,
                 bg_dilate: int = 0,
                 mask_thresh: float = 0.50,
                 med_window: int = 1,
                 ema: float = 0.0,
                 save_video: bool = False,
                 vis_mask: bool = False,
                 fps_default: int = 8,
                 overwrite: bool = False,
                 output_stem: Optional[str] = None,
                 model_info_extra: Optional[dict] = None) -> bool:
    """Returns True if processed (or already exists and skipped)."""
    stem = output_stem or npz_path.stem
    out_label_dir = out_dir / label_name
    out_label_dir.mkdir(parents=True, exist_ok=True)
    pose_npz = out_label_dir / f"{stem}.pose.npz"
    if pose_npz.exists() and not overwrite:
        if model_info_extra and model_info_extra.get("manifest_sha256"):
            try:
                with np.load(pose_npz, allow_pickle=False) as existing:
                    raw = existing["model_json"].item()
                if isinstance(raw, (bytes, bytearray, np.bytes_)):
                    raw = bytes(raw).decode("utf-8")
                existing_info = json.loads(raw)
                keys = ("clip_id", "source_sha256", "checkpoint_sha256", "manifest_sha256")
                if any(existing_info.get(key) != model_info_extra.get(key) for key in keys):
                    raise RuntimeError(f"incompatible existing v6 artifact: {pose_npz}")
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"cannot validate existing v6 artifact: {pose_npz}") from exc
        return True

    with np.load(str(npz_path)) as Z:
        depth = Z["depth"].astype(np.float32)  # (T,H,W) 0..1
        conf  = Z["conf"].astype(np.float32)   # (T,H,W) 0..1
        times = Z.get("times", None)
        meta_raw = Z.get("meta_json", None)
    T, H, W = depth.shape

    fps = fps_default
    if meta_raw is not None:
        try:
            meta_val = meta_raw.tolist() if isinstance(meta_raw, np.ndarray) else meta_raw
            if isinstance(meta_val, (bytes, bytearray, np.bytes_)):
                meta_val = meta_val.decode("utf-8", errors="ignore")
            md = json.loads(str(meta_val))
            fps = int(md.get("fps", fps))
        except Exception:
            pass

    dt = 1.0 / float(max(1, fps))
    filters = []
    for k in range(17):
        if k in STABLE:
            filters.append(OneEuro(min_cutoff=1.4, beta=0.8, d_cutoff=1.0, dt=dt))
        else:
            filters.append(OneEuro(min_cutoff=2.2, beta=1.4, d_cutoff=1.0, dt=dt))

    prev_xy_norm: Optional[np.ndarray] = None  # (17,2) normalized
    bone_ratio_ref = np.full((len(COCO17_EDGES),), np.nan, dtype=np.float32)

    # Pad offsets (constant per clip given fixed H,W)
    _, pads = pad_to_square(depth[0])  # (l,t,r,b)
    lpad, tpad, rpad, bpad = pads
    bg_depth = bg_data["depth"] if bg_data else None
    bg_conf_arr = bg_data.get("conf") if bg_data else None

    # Optional video writer
    vw = None
    if save_video:
        vis_dir = out_dir / "vis" / label_name
        vis_dir.mkdir(parents=True, exist_ok=True)
        vid_base = str(vis_dir / f"{stem}")  # no extension here
        vw, vid_path, fourcc_str = open_video_writer(vid_base, fps, wh=(240,240))

    # Smoothing buffers
    medN = max(1, int(med_window))
    med_buf: List[np.ndarray] = []  # list of (K,2) with NaNs for low-conf
    conf_gate = max(0.10, heatmap_thresh * 0.5)

    # Outputs per frame
    xy_240_out = np.zeros((T, 17, 2), dtype=np.float32)
    xy_raw_out = np.zeros((T, 17, 2), dtype=np.float32)
    kp_conf_out= np.zeros((T, 17),    dtype=np.float32)
    present    = np.zeros((T,),       dtype=np.uint8)
    frame_conf_out = np.zeros((T,), dtype=np.float32)   # scalar quality 0..1
    valid_kps_out  = np.zeros((T,), dtype=np.uint8)     # how many kps >= heatmap_thresh

    # Batch over time
    b = 0
    while b < T:
        b_end = min(T, b + batch_size)
        # Prepare batch (B,3,240,240): depth, conf_log1p, depth*conf_log1p
        batch_in = []
        batch_masks = []  # ROI masks for decoding
        batch_masks_vis = []
        for t in range(b, b_end):
            d = np.nan_to_num(depth[t], nan=0.0, posinf=0.0, neginf=0.0)
            c_lin = np.nan_to_num(conf[t], nan=0.0, posinf=1.0, neginf=0.0)
            fg_raw_mask = None
            fg_mask = None
            if bg_depth is not None:
                fg_raw = make_foreground_mask(
                    depth_raw=d, conf_raw=c_lin, bg_depth=bg_depth, bg_conf=bg_conf_arr,
                    diff_thr=bg_diff, conf_thr=bg_conf, close_iter=bg_close,
                    dilate_iter=bg_dilate, kernel_size=roi_kernel
                )
                if fg_raw is not None:
                    fg_raw_mask = fg_raw
                    fg_pad, _ = pad_to_square(fg_raw, out_hw=(240,240))
                    fg_mask = (fg_pad > 0).astype(np.float32)

            # Pre-mask inputs to model to suppress background signal
            if fg_raw_mask is not None:
                d = d * fg_raw_mask
                c_lin = c_lin * fg_raw_mask

            dp, _ = pad_to_square(d)
            c_model = normalize_conf_for_model(c_lin)
            cp, _ = pad_to_square(c_model)
            dcp = dp * cp
            inp = np.stack([dp, cp, dcp], axis=0)  # (3,240,240)
            batch_in.append(inp)
            roi_mask = None
            if not no_roi_mask:
                roi_mask_01, roi_area = build_person_mask(
                    depth_raw=d, conf_raw=c_lin,
                    out_hw=(240,240), conf_thr=roi_conf,
                    depth_min=roi_depth_min, depth_max=roi_depth_max,
                    close_iter=roi_close, dilate_iter=roi_dilate, kernel_size=roi_kernel
                )
                roi_mask = roi_mask_01 if roi_area >= 200 else None

            combined_mask = None
            if fg_mask is not None and roi_mask is not None:
                combined_mask = fg_mask * roi_mask
            elif fg_mask is not None:
                combined_mask = fg_mask
            else:
                combined_mask = roi_mask

            mask_for_logits = None
            if combined_mask is not None:
                mask_bin = (combined_mask >= mask_thresh).astype(np.float32)
                mask_for_logits = mask_bin
                batch_masks_vis.append(mask_bin)
            else:
                batch_masks_vis.append(None)
            batch_masks.append(mask_for_logits)
        batch_np = np.stack(batch_in, axis=0).astype(np.float32)  # (B,3,240,240)
        batch_t = torch.from_numpy(batch_np).to(device)
        batch_t = batch_t.contiguous(memory_format=torch.channels_last)

        with torch.inference_mode():
            logits = model(batch_t)  # (B,17,240,240)
            # Per-frame mask application before decoding
            if any(m is not None for m in batch_masks):
                # Apply one-by-one (cheap) to avoid large temp tensor copies
                for i, m in enumerate(batch_masks):
                    if m is not None:
                        li = logits[i:i+1]
                        logits[i:i+1] = apply_roi_mask_to_logits(li, m)

            xy_b, conf_b = decode_batch(logits, use_soft, beta)
            xy_b = xy_b.cpu().numpy()      # (B,17,2) in 240x240
            conf_b = conf_b.clamp(0,1).cpu().numpy()  # (B,17)

        # Write out and (optionally) visualize per frame
        for i, t in enumerate(range(b, b_end)):
            xy = xy_b[i]
            kc = conf_b[i]
            mask_bin_cur = batch_masks_vis[i] if i < len(batch_masks_vis) else None
            if mask_bin_cur is not None:
                Wm = mask_bin_cur.shape[1]
                Hm = mask_bin_cur.shape[0]
                xi = np.clip(np.round(xy[:,0]).astype(np.int32), 0, Wm-1)
                yi = np.clip(np.round(xy[:,1]).astype(np.int32), 0, Hm-1)
                mask_vals = mask_bin_cur[yi, xi]
                bad = mask_vals < 0.5
                if bad.any():
                    kc[bad] = 0.0  # zero confidence if keypoint lands on suppressed region
                    xy[bad] = np.nan  # invalidate coords for suppressed points

            xy, kc, bone_ratio_ref = apply_joint_legality(
                xy, kc, conf_gate=conf_gate, heatmap_thresh=heatmap_thresh, bone_ratio_ref=bone_ratio_ref
            )

            # Person present?
            valid_mask = kc >= heatmap_thresh
            present[t] = 1 if int(valid_mask.sum()) >= int(min_kps) else 0
            valid_kps = int(valid_mask.sum())
            valid_kps_out[t] = np.uint8(valid_kps)

            # quality signal: mean of top-6 kp confidences (or fewer if K < 6)
            frame_conf_out[t] = np.float32(topk_mean(kc, k=6) if present[t] else 0.0)

            # Smoothing (median over last medN frames, ignoring low-conf with NaNs)
            if medN > 1:
                xy_for_med = xy.copy()
                xy_for_med[~valid_mask] = np.nan
                med_buf.append(xy_for_med)
                if len(med_buf) > medN:
                    med_buf.pop(0)
                med_stack = np.stack(med_buf, axis=0)
                med_xy = np.nanmedian(med_stack, axis=0)
                if mask_bin_cur is not None:
                    # Keep masked-out joints invalid even if previous frames had values
                    med_xy[np.isnan(xy)] = np.nan
                xy = np.where(np.isnan(med_xy), xy, med_xy)

            if present[t]:
                # Work in normalized coordinates
                xy_norm = xy / 240.0

                # 1) kill teleports first
                if prev_xy_norm is not None:
                    xy_norm = reject_jumps(prev_xy_norm, xy_norm, kc, conf_thresh=conf_gate)

                # 2) one euro filter per joint, only update when joint is confident+finite
                for k in range(17):
                    if (kc[k] < conf_gate) or (not np.isfinite(xy_norm[k]).all()):
                        # if joint is unreliable, do not update filter, keep last filtered output if it exists
                        if filters[k].x_prev is not None:
                            xy_norm[k] = filters[k].x_prev
                        else:
                            xy_norm[k] = np.nan
                        continue
                    xy_norm[k] = filters[k].step(xy_norm[k])

                prev_xy_norm = xy_norm.copy()
                xy = xy_norm * 240.0
            else:
                prev_xy_norm = None
                for f in filters:
                    f.reset()

            # Save coords both in padded and raw sensor space
            xy_240_out[t] = xy.astype(np.float32)
            # map back to raw HxW by removing pads
            xr = xy[:,0] - lpad
            yr = xy[:,1] - tpad
            # clip to image bounds (raw)
            xr = np.clip(xr, 0, W-1)
            yr = np.clip(yr, 0, H-1)
            xy_raw = np.stack([xr, yr], axis=-1).astype(np.float32)
            xy_raw_out[t] = xy_raw
            kp_conf_out[t] = kc.astype(np.float32)

            # Optional video frame
            if vw is not None:
                # Build display from *raw* then pad for 240x240 view
                d_raw = (depth[t] * 255.0).astype(np.uint8)
                cr_raw= (conf[t] * 255.0).astype(np.uint8)
                dp, _ = pad_to_square(d_raw)
                cp, _ = pad_to_square(cr_raw)
                disp = cv2.cvtColor(dp, cv2.COLOR_GRAY2BGR)
                # Overdraw low-confidence as black (preview style) but only for display
                disp[cp < 30] = (0,0,0)
                if vis_mask:
                    mask_vis = batch_masks_vis[i]
                    if mask_vis is not None:
                        mv = np.clip(mask_vis, 0.0, 1.0)
                        inv = (1.0 - mv)
                        color = np.zeros_like(disp, dtype=np.uint8)
                        color[...,2] = (inv * 255).astype(np.uint8)  # red for suppressed background
                        color[...,1] = (mv * 64).astype(np.uint8)    # soft green for kept area
                        disp = cv2.addWeighted(disp, 1.0, color, 0.4, 0)
                draw_pose(disp, xy, kc, heatmap_thresh=heatmap_thresh, draw_lines=True,
                          hide_low_conf_points=True, mask_keep=mask_vis)
                disp = np.ascontiguousarray(disp, dtype=np.uint8)
                vw.write(disp)

        b = b_end

    # Write pose npz
    model_info = {"arch":"EdgePoseUNetV2","width_mult":1.15,
                  "in_ch":3,"input_ch":["depth","conf","depth_x_conf"],
                  "decode":"softargmax" if use_soft else "argmax",
                  "beta":float(beta),"heatmap_thresh":float(heatmap_thresh),
                  "min_kps":int(min_kps),"med_window":int(med_window),"ema":float(ema)}
    if model_info_extra:
        model_info.update(model_info_extra)
    label_val = 1 if label_name=="pos" else (0 if label_name=="neg" else -1)

    out_payload = {
        "xy_240": xy_240_out,         # (T,17,2) in padded space
        "xy_raw": xy_raw_out,         # (T,17,2) in raw sensor space (H,W)
        "kp_conf": kp_conf_out,       # (T,17)
        "frame_conf": frame_conf_out, # (T,) float32
        "valid_kps": valid_kps_out,   # (T,) uint8
        "present": present,           # (T,)
        "pad": np.array([lpad, tpad, rpad, bpad], dtype=np.int16),
        "label": np.int8(label_val),
        "model_json": np.bytes_(json.dumps(model_info))
    }
    if times is not None:
        out_payload["times"] = times.astype(np.float32)
    if meta_raw is not None:
        out_payload["meta_json"] = meta_raw

    np.savez_compressed(str(pose_npz), **out_payload)
    if vw is not None:
        vw.release()

    return True

# -------------------------- Main -------------------------- #

def main():
    ap = argparse.ArgumentParser("Batch apply EdgePoseUNetV2 to labeled clips")
    ap.add_argument("--model", required=True, type=str)
    source = ap.add_mutually_exclusive_group(required=False)
    source.add_argument("--manifest", type=str)
    source.add_argument("--clips-root", "--clips_root", dest="clips_root", type=str)
    ap.add_argument("--data-root", default=".", type=str)
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="./builds/pose_run", type=str)
    ap.add_argument("--device", choices=["auto","cpu","cuda", "mps"], default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--use-soft", action="store_true", help="Use soft-argmax decoding")
    ap.add_argument("--beta", type=float, default=2.0, help="Softmax temperature for soft-argmax")
    ap.add_argument("--heatmap-thresh", type=float, default=0.30)
    ap.add_argument("--min-kps", type=int, default=6)
    # ROI/person mask
    ap.add_argument("--no-roi-mask", action="store_true")
    ap.add_argument("--roi-conf", type=int, default=30)
    ap.add_argument("--roi-depth-min", type=int, default=300)
    ap.add_argument("--roi-depth-max", type=int, default=3000)
    ap.add_argument("--roi-kernel", type=int, default=5)
    ap.add_argument("--roi-close", type=int, default=1)
    ap.add_argument("--roi-dilate", type=int, default=0)
    # Background suppression (scene-level background.npz)
    ap.add_argument("--bg-diff", type=float, default=0.03, help="Depth delta (0-1) vs background to consider foreground")
    ap.add_argument("--bg-conf", type=int, default=30, help="Min conf (0-255) for background suppression")
    ap.add_argument("--bg-close", type=int, default=1, help="Morph close iterations for background mask")
    ap.add_argument("--bg-dilate", type=int, default=0, help="Dilate iterations for background mask")
    ap.add_argument("--mask-thresh", type=float, default=0.20, help="Threshold on combined ROI/bg mask before suppressing heatmaps")
    # Smoothing
    ap.add_argument("--med-window", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.0)
    # Video
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--vis-mask", action="store_true", help="Overlay ROI/background mask in saved video")
    ap.add_argument("--fps-default", type=int, default=8)
    # Misc
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="process up to N clips")
    args = ap.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)
    print(f"[INFO] device={device}")

    # Model
    model = EdgePoseUNetV2(in_ch=3, n_kpts=17, width_mult=1.15).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state)
    model.eval()
    if device.type == "cpu":
        model = model.to(memory_format=torch.channels_last)

    # Warm-up
    with torch.inference_mode():
        dummy = torch.zeros(1,3,240,240, dtype=torch.float32, device=device).contiguous(memory_format=torch.channels_last)
        _ = model(dummy)

    clips_root = Path(args.clips_root or "./clips_labeled")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enumerate clips (supports scene/<label> or flat <label>)
    manifest_hash = None
    split_config_hash = None
    if args.manifest:
        all_files, manifest_hash = gather_manifest(Path(args.manifest), Path(args.data_root))
        report_path = Path(args.manifest).with_suffix(".report.json")
        if report_path.is_file():
            split_config_hash = json.loads(report_path.read_text()).get("split_config_sha256")
        print(f"[INFO] Found {len(all_files)} clips in {args.manifest}")
    else:
        all_files = [(label, path, scene, None, None, None) for label, path, scene in gather_clips(clips_root)]
        print(f"[INFO] Found {len(all_files)} labeled clips under {clips_root}")

    bg_cache = {}
    processed = 0
    model_hash = sha256_file(Path(args.model))
    for i, (lbl, f, scene_dir, split, clip_id, source_row) in enumerate(all_files):
        if args.limit and processed >= args.limit:
            break

        bg_data = None
        # Try scene-specific background once per scene
        bg_key = None
        if scene_dir is not None:
            bg_key = scene_dir.resolve()
            if bg_key not in bg_cache:
                bg_path = find_background_path(f, scene_dir)
                bg_cache[bg_key] = load_background_npz(bg_path) if bg_path else None
                if bg_cache[bg_key] is not None:
                    print(f"[BG] Loaded {bg_path} for scene {scene_dir.name}")
        else:
            # Flat layout: still try to find a nearby background alongside the clip
            bg_path = find_background_path(f, None)
            if bg_path:
                bg_key = bg_path.resolve()
                if bg_key not in bg_cache:
                    bg_cache[bg_key] = load_background_npz(bg_path)
                    if bg_cache[bg_key] is not None:
                        print(f"[BG] Loaded {bg_path} for clips under {clips_root}")

        if bg_key is not None:
            bg_data = bg_cache.get(bg_key)

        t0 = time.time()
        artifact_root = out_dir / split if split else out_dir
        extra = {
            "estimator": "edgepose-unet-v2-v6",
            "checkpoint_sha256": model_hash,
            "manifest_sha256": manifest_hash,
            "split_config_sha256": split_config_hash,
        }
        if source_row:
            extra.update({"clip_id": source_row["clip_id"], "source_sha256": source_row["source_sha256"]})
        ok = process_clip(
            npz_path=f, label_name=lbl, model=model, device=device, out_dir=artifact_root,
            batch_size=args.batch_size, use_soft=args.use_soft, beta=args.beta,
            heatmap_thresh=args.heatmap_thresh, min_kps=args.min_kps,
            no_roi_mask=args.no_roi_mask, roi_conf=args.roi_conf,
            roi_depth_min=args.roi_depth_min, roi_depth_max=args.roi_depth_max,
            roi_kernel=args.roi_kernel, roi_close=args.roi_close, roi_dilate=args.roi_dilate,
            bg_data=bg_data, bg_diff=args.bg_diff, bg_conf=args.bg_conf,
            bg_close=args.bg_close, bg_dilate=args.bg_dilate, mask_thresh=args.mask_thresh,
            med_window=args.med_window, ema=args.ema, save_video=args.save_video,
            vis_mask=args.vis_mask,
            fps_default=args.fps_default, overwrite=args.overwrite,
            output_stem=clip_id, model_info_extra=extra,
        )
        dt = time.time() - t0
        processed += 1 if ok else 0
        print(f"[{i+1}/{len(all_files)}] {lbl} :: {f.name} -> {ok} ({dt:.2f}s)")

    # Write a small manifest
    manifest = {
        "model_path": Path(args.model).name,
        "model_sha256": model_hash,
        "manifest": Path(args.manifest).name if args.manifest else None,
        "manifest_sha256": manifest_hash,
        "split_config_sha256": split_config_hash,
        "clips_root": clips_root.as_posix() if not args.manifest else None,
        "out_dir": out_dir.as_posix(),
        "total": len(all_files),
        "processed": processed,
        "args": {
            **vars(args),
            "model": Path(args.model).name,
            "manifest": Path(args.manifest).name if args.manifest else None,
            "data_root": Path(args.data_root).name,
            "out_dir": out_dir.as_posix(),
            "clips_root": Path(args.clips_root).name if args.clips_root else None,
        },
    }
    with open(out_dir/"run_manifest.json", "w") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"[DONE] processed={processed}/{len(all_files)} → {out_dir}")

if __name__ == "__main__":
    main()
