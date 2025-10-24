#!/usr/bin/env python3
"""
Batch apply EdgePoseUNetV2 (v5) pose model to labeled clips and save joints.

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
    def __init__(self, in_ch=2, n_kpts=17, width_mult=1.15):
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
              hide_low_conf_points: bool = True) -> np.ndarray:
    H, W = img.shape[:2]
    K = xy.shape[0]
    if draw_lines:
        for a,b in COCO17_EDGES:
            if a < K and b < K:
                xa,ya = xy[a]; xb,yb = xy[b]
                ca,cb = float(conf[a]), float(conf[b])
                if 0 <= xa < W and 0 <= ya < H and 0 <= xb < W and 0 <= yb < H:
                    if (ca+cb)*0.5 >= heatmap_thresh:
                        cv2.line(img, (int(xa),int(ya)), (int(xb),int(yb)), (0,255,255), 2)
    for i in range(K):
        x,y = xy[i]; c = float(conf[i])
        if 0 <= x < W and 0 <= y < H:
            if c >= heatmap_thresh:
                cv2.circle(img, (int(x),int(y)), 4, (0,255,0), -1)
                cv2.circle(img, (int(x),int(y)), 6, (255,255,255), 1)
            elif not hide_low_conf_points:
                cv2.circle(img, (int(x),int(y)), 2, (128,128,128), -1)
    return img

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
                 med_window: int = 1,
                 ema: float = 0.0,
                 save_video: bool = False,
                 fps_default: int = 8,
                 overwrite: bool = False) -> bool:
    """Returns True if processed (or already exists and skipped)."""
    stem = npz_path.stem
    out_label_dir = out_dir / label_name
    out_label_dir.mkdir(parents=True, exist_ok=True)
    pose_npz = out_label_dir / f"{stem}.pose.npz"
    if pose_npz.exists() and not overwrite:
        return True

    with np.load(str(npz_path)) as Z:
        depth = Z["depth"].astype(np.float32)  # (T,H,W) 0..1
        conf  = Z["conf"].astype(np.float32)   # (T,H,W) 0..1
        times = Z.get("times", None)
        meta_raw = Z.get("meta_json", None)
    T, H, W = depth.shape

    # Pad offsets (constant per clip given fixed H,W)
    _, pads = pad_to_square(depth[0])  # (l,t,r,b)
    lpad, tpad, rpad, bpad = pads

    # Optional video writer
    vw = None
    if save_video:
        vis_dir = out_dir / "vis" / label_name
        vis_dir.mkdir(parents=True, exist_ok=True)
        vid_base = str(vis_dir / f"{stem}")  # no extension here
        fps = fps_default
        if meta_raw is not None:
            try:
                md = json.loads(str(meta_raw.tolist() if isinstance(meta_raw, np.ndarray) else meta_raw))
                fps = int(md.get("fps", fps))
            except Exception:
                pass
        vw, vid_path, fourcc_str = open_video_writer(vid_base, fps, wh=(240,240))

    # Smoothing buffers
    medN = max(1, int(med_window))
    med_buf: List[np.ndarray] = []  # list of (K,2) with NaNs for low-conf
    prev_xy: Optional[np.ndarray] = None

    # Outputs per frame
    xy_240_out = np.zeros((T, 17, 2), dtype=np.float32)
    xy_raw_out = np.zeros((T, 17, 2), dtype=np.float32)
    kp_conf_out= np.zeros((T, 17),    dtype=np.float32)
    present    = np.zeros((T,),       dtype=np.uint8)

    # Batch over time
    b = 0
    while b < T:
        b_end = min(T, b + batch_size)
        # Prepare batch (B,2,240,240)
        batch_in = []
        batch_masks = []  # ROI masks for decoding
        for t in range(b, b_end):
            d = depth[t]
            c = conf[t]
            dp, _ = pad_to_square(d)
            cp, _ = pad_to_square(c)
            inp = np.stack([dp, cp], axis=0)  # (2,240,240)
            batch_in.append(inp)
            if no_roi_mask:
                batch_masks.append(None)
            else:
                roi_mask_01, roi_area = build_person_mask(
                    depth_raw=d, conf_raw=c,
                    out_hw=(240,240), conf_thr=roi_conf,
                    depth_min=roi_depth_min, depth_max=roi_depth_max,
                    close_iter=roi_close, dilate_iter=roi_dilate, kernel_size=roi_kernel
                )
                # Only use mask if area is reasonable; tiny areas likely noise
                batch_masks.append(roi_mask_01 if roi_area >= 200 else None)
        batch_np = np.stack(batch_in, axis=0).astype(np.float32)  # (B,2,240,240)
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

            # Person present?
            valid_mask = kc >= heatmap_thresh
            present[t] = 1 if int(valid_mask.sum()) >= int(min_kps) else 0

            # Smoothing (median over last medN frames, ignoring low-conf with NaNs)
            if medN > 1:
                xy_for_med = xy.copy()
                xy_for_med[~valid_mask] = np.nan
                med_buf.append(xy_for_med)
                if len(med_buf) > medN:
                    med_buf.pop(0)
                med_stack = np.stack(med_buf, axis=0)
                med_xy = np.nanmedian(med_stack, axis=0)
                xy = np.where(np.isnan(med_xy), xy, med_xy)

            if 0.0 < ema < 1.0 and present[t]:
                if prev_xy is None:
                    prev_xy = xy.copy()
                xy = ema * prev_xy + (1.0 - ema) * xy
                prev_xy = xy.copy()
            else:
                prev_xy = None if not present[t] else xy.copy()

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
                draw_pose(disp, xy, kc, heatmap_thresh=heatmap_thresh, draw_lines=True, hide_low_conf_points=True)
                disp = np.ascontiguousarray(disp, dtype=np.uint8)
                vw.write(disp)

        b = b_end

    # Write pose npz
    model_info = {"arch":"EdgePoseUNetV2","width_mult":1.15,
                  "decode":"softargmax" if use_soft else "argmax",
                  "beta":float(beta),"heatmap_thresh":float(heatmap_thresh),
                  "min_kps":int(min_kps),"med_window":int(med_window),"ema":float(ema)}
    label_val = 1 if label_name=="pos" else (0 if label_name=="neg" else -1)

    out_payload = {
        "xy_240": xy_240_out,         # (T,17,2) in padded space
        "xy_raw": xy_raw_out,         # (T,17,2) in raw sensor space (H,W)
        "kp_conf": kp_conf_out,       # (T,17)
        "present": present,           # (T,)
        "pad": np.array([lpad, tpad, rpad, bpad], dtype=np.int16),
        "label": np.int8(label_val),
        "model_json": np.string_(json.dumps(model_info))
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
    ap.add_argument("--clips_root", default="./clips_labeled", type=str)
    ap.add_argument("--out_dir", default="./builds/pose_run", type=str)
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
    # Smoothing
    ap.add_argument("--med-window", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.0)
    # Video
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--fps-default", type=int, default=8)
    # Misc
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="process up to N clips")
    args = ap.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] device={device}")

    # Model
    model = EdgePoseUNetV2(in_ch=2, n_kpts=17, width_mult=1.15).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state)
    model.eval()
    if device.type == "cpu":
        model = model.to(memory_format=torch.channels_last)

    # Warm-up
    with torch.inference_mode():
        dummy = torch.zeros(1,2,240,240, dtype=torch.float32, device=device).contiguous(memory_format=torch.channels_last)
        _ = model(dummy)

    clips_root = Path(args.clips_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enumerate pos/neg/unsure
    label_dirs = [("pos", clips_root/"pos"), ("neg", clips_root/"neg"), ("unsure", clips_root/"unsure")]
    all_files: List[Tuple[str, Path]] = []
    for lbl, p in label_dirs:
        if p.is_dir():
            files = sorted([f for f in p.glob("*.npz") if f.is_file()])
            all_files += [(lbl, f) for f in files]
    print(f"[INFO] Found {len(all_files)} labeled clips under {clips_root}")

    processed = 0
    for i, (lbl, f) in enumerate(all_files):
        if args.limit and processed >= args.limit:
            break
        t0 = time.time()
        ok = process_clip(
            npz_path=f, label_name=lbl, model=model, device=device, out_dir=out_dir,
            batch_size=args.batch_size, use_soft=args.use_soft, beta=args.beta,
            heatmap_thresh=args.heatmap_thresh, min_kps=args.min_kps,
            no_roi_mask=args.no_roi_mask, roi_conf=args.roi_conf,
            roi_depth_min=args.roi_depth_min, roi_depth_max=args.roi_depth_max,
            roi_kernel=args.roi_kernel, roi_close=args.roi_close, roi_dilate=args.roi_dilate,
            med_window=args.med_window, ema=args.ema, save_video=args.save_video,
            fps_default=args.fps_default, overwrite=args.overwrite
        )
        dt = time.time() - t0
        processed += 1 if ok else 0
        print(f"[{i+1}/{len(all_files)}] {lbl} :: {f.name} -> {ok} ({dt:.2f}s)")

    # Write a small manifest
    manifest = {
        "model_path": str(Path(args.model).resolve()),
        "clips_root": str(clips_root.resolve()),
        "out_dir": str(out_dir.resolve()),
        "total": len(all_files),
        "processed": processed,
        "args": vars(args),
    }
    with open(out_dir/"run_manifest.json", "w") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"[DONE] processed={processed}/{len(all_files)} → {out_dir}")

if __name__ == "__main__":
    main()
