#!/usr/bin/env python3
"""
Evaluate GRU pose classifiers on a pose_run-style folder (pos/neg/*.pose.npz).

Supports:
  - v6 model/dataset (current code)
  - original model/dataset (simpler mask, no quality bias)

Reports accuracy/precision/recall/F1, ROC-AUC, PR-AUC, MCC, and inference timing.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

from src.model.helpers import build_sequence_features


class PoseGRUAttnClassifierOriginal(nn.Module):
    """
    Frame encoder: flatten (K*F) -> MLP -> 128
    Temporal encoder: GRU(128 -> H)
    Mask-aware attention pooling over time -> logits
    """
    def __init__(self, k: int, f: int, hid: int = 128, mlp: int = 128, dropout: float = 0.10):
        super().__init__()
        self.kf = k * f
        self.mlp = nn.Sequential(
            nn.Linear(self.kf, mlp),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp, 128),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(input_size=128, hidden_size=hid, num_layers=1, batch_first=True)
        self.att = nn.Sequential(
            nn.Linear(hid, hid // 2),
            nn.Tanh(),
            nn.Linear(hid // 2, 1)
        )
        self.head = nn.Linear(hid, 1)

    def forward(self, X: torch.Tensor, mask_t: Optional[torch.Tensor] = None):
        B, T, K_, F_ = X.shape
        x = X.view(B, T, K_ * F_)
        x = self.mlp(x)
        h, _ = self.gru(x)

        if mask_t is not None:
            mask_t = mask_t.to(h.device).float()
            a = self.att(h).squeeze(-1)
            a_masked = a.masked_fill(mask_t <= 0, -1e9)
            w = torch.softmax(a_masked, dim=1)

            all_zero = (mask_t.sum(dim=1, keepdim=True) == 0)
            if all_zero.any():
                w_fallback = torch.softmax(a, dim=1)
                w = torch.where(all_zero, w_fallback, w)

            pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        else:
            pooled = h.mean(dim=1)

        logit = self.head(pooled).squeeze(-1)
        return logit


class PoseSequenceDatasetOriginal(torch.utils.data.Dataset):
    """
    Original dataset: mask_t based only on kp_conf threshold and present flag.
    """
    def __init__(self,
                 root: str,
                 T: int = 24,
                 include_unsure: bool = False,
                 min_kps: int = 6,
                 ema: float = 0.0,
                 conf_thresh: float = 0.30):
        super().__init__()
        self.root = Path(root)
        self.T = int(T)
        self.include_unsure = include_unsure
        self.min_kps = int(min_kps)
        self.ema = float(ema)
        self.conf_thresh = float(conf_thresh)

        self.items = []
        for lbl, y in [("pos", 1), ("neg", 0), ("unsure", -1)]:
            d = self.root / lbl
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.pose.npz")):
                if y == -1 and not include_unsure:
                    continue
                self.items.append((str(f), y))
        if len(self.items) == 0:
            raise RuntimeError(f"No .pose.npz found under {self.root}")

    def __len__(self):
        return len(self.items)

    def _fix_length(self, arr: np.ndarray) -> np.ndarray:
        t = arr.shape[0]
        if t == self.T:
            return arr
        if t > self.T:
            s = (t - self.T) // 2
            return arr[s:s+self.T]
        pad_shape = (self.T - t,) + arr.shape[1:]
        pad = np.zeros(pad_shape, dtype=arr.dtype)
        return np.concatenate([arr, pad], axis=0)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        Z = np.load(path)
        xy_240 = Z["xy_240"].astype(np.float32)
        kp_conf = Z["kp_conf"].astype(np.float32)
        present = Z["present"].astype(np.uint8)

        frame_ok = (kp_conf >= self.conf_thresh).sum(axis=1) >= self.min_kps
        frame_ok = frame_ok & (present > 0)

        X, _ = build_sequence_features(xy_240, kp_conf, present, ema=self.ema, conf_thresh=self.conf_thresh)
        mask_t = frame_ok.astype(np.float32)

        X = self._fix_length(X)
        mask_t = self._fix_length(mask_t)

        X = torch.from_numpy(X)
        y = torch.tensor(1 if y == 1 else 0, dtype=torch.long)
        mask_t = torch.from_numpy(mask_t)
        return X, y, mask_t


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    state = torch.load(str(path), map_location=device)
    if isinstance(state, dict):
        for k in ("state_dict", "model_state_dict", "model"):
            if k in state and isinstance(state[k], dict):
                return state[k]
    return state


def confusion_from_probs(probs: np.ndarray, y_true: np.ndarray, thr: float):
    pred = (probs >= thr).astype(np.int64)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return tp, tn, fp, fn


def metrics_from_confusion(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-8, (prec + rec))
    tnr = tn / max(1, tn + fp)
    bal_acc = 0.5 * (rec + tnr)
    denom = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, bal_acc=bal_acc, mcc=mcc)


def roc_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-probs)
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    tpr = np.concatenate([[0.0], tpr, [1.0]])
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    return float(np.trapz(tpr, fpr))


def pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-probs)
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(1, (tp + fp))
    recall = tp / n_pos
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def best_threshold_f1(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        tp, tn, fp, fn = confusion_from_probs(probs, y_true, float(t))
        m = metrics_from_confusion(tp, tn, fp, fn)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t, best_f1


def summarize_times(ms: np.ndarray) -> Dict[str, float]:
    if ms.size == 0:
        return {"count": 0}
    return {
        "count": int(ms.size),
        "mean": float(ms.mean()),
        "min": float(ms.min()),
        "max": float(ms.max()),
        "p50": float(np.percentile(ms, 50)),
        "p75": float(np.percentile(ms, 75)),
        "p90": float(np.percentile(ms, 90)),
        "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)),
        "p995": float(np.percentile(ms, 99.5)),
    }


def main():
    ap = argparse.ArgumentParser("Evaluate GRU classifier on pose_run data")
    ap.add_argument("--checkpoint", required=True, type=str)
    ap.add_argument("--data-root", required=True, type=str)
    ap.add_argument("--variant", choices=["v6", "original"], default="v6")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--T", type=int, default=24, help="sequence length (3s at 8fps)")
    ap.add_argument("--min-kps", type=int, default=6)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--conf-thresh", type=float, default=0.30)
    ap.add_argument("--include-unsure", action="store_true")
    ap.add_argument("--warmup-batches", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="limit number of batches (0=all)")
    ap.add_argument("--out", type=str, default="", help="output JSON path")
    args = ap.parse_args()

    device = torch.device(args.device)
    ckpt = Path(args.checkpoint)
    data_root = Path(args.data_root)
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    if not data_root.is_dir():
        raise SystemExit(f"data_root not found: {data_root}")

    if args.variant == "v6":
        from src.model.model import PoseGRUAttnClassifier
        from src.model.dataset import PoseSequenceDataset
        ds = PoseSequenceDataset(
            root=str(data_root),
            T=args.T,
            include_unsure=args.include_unsure,
            min_kps=args.min_kps,
            ema=args.ema,
        )
        X0, _, _ = ds[0]
        K = X0.shape[1]
        F_IN = X0.shape[2]
        model = PoseGRUAttnClassifier(k=K, f=F_IN, hid=128, mlp=128, dropout=0.10).to(device)
    else:
        ds = PoseSequenceDatasetOriginal(
            root=str(data_root),
            T=args.T,
            include_unsure=args.include_unsure,
            min_kps=args.min_kps,
            ema=args.ema,
            conf_thresh=args.conf_thresh,
        )
        X0, _, _ = ds[0]
        K = X0.shape[1]
        F_IN = X0.shape[2]
        model = PoseGRUAttnClassifierOriginal(k=K, f=F_IN, hid=128, mlp=128, dropout=0.10).to(device)

    state = load_checkpoint(ckpt, device)
    model.load_state_dict(state)
    model.eval()

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_probs = []
    all_y = []
    batch_times = []
    batch_sizes = []

    with torch.no_grad():
        for i, (X, y, mask_t) in enumerate(loader):
            if args.limit and i >= args.limit:
                break

            X = X.to(device).float()
            y = y.to(device).float()
            mask_t = mask_t.to(device).float()

            if i >= args.warmup_batches:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elif device.type == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                logits = model(X, mask_t=mask_t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elif device.type == "mps":
                    torch.mps.synchronize()
                t1 = time.perf_counter()
                batch_times.append(t1 - t0)
                batch_sizes.append(int(X.shape[0]))
            else:
                logits = model(X, mask_t=mask_t)

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_y.append(y.detach().cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    y_np = np.concatenate(all_y, axis=0).astype(np.int64)

    tp, tn, fp, fn = confusion_from_probs(probs_np, y_np, args.threshold)
    metrics = metrics_from_confusion(tp, tn, fp, fn)
    metrics.update({
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "roc_auc": roc_auc(y_np, probs_np),
        "pr_auc": pr_auc(y_np, probs_np),
        "brier": brier_score(y_np, probs_np),
        "log_loss": log_loss(y_np, probs_np),
    })

    best_t, best_f1 = best_threshold_f1(y_np, probs_np)
    tp_b, tn_b, fp_b, fn_b = confusion_from_probs(probs_np, y_np, best_t)
    metrics_best = metrics_from_confusion(tp_b, tn_b, fp_b, fn_b)
    metrics_best.update({"tp": tp_b, "tn": tn_b, "fp": fp_b, "fn": fn_b})

    if batch_times:
        per_sample_ms = []
        for dt, bsz in zip(batch_times, batch_sizes):
            per_sample_ms.extend([dt * 1000.0 / bsz] * bsz)
        batch_ms = np.asarray(batch_times, dtype=np.float32) * 1000.0
        sample_ms = np.asarray(per_sample_ms, dtype=np.float32)
        timing = {
            "batch_ms": summarize_times(batch_ms),
            "sample_ms": summarize_times(sample_ms),
            "samples_per_sec": float(sample_ms.size / (batch_ms.sum() / 1000.0)) if batch_ms.size else 0.0,
        }
    else:
        timing = {"batch_ms": {"count": 0}, "sample_ms": {"count": 0}, "samples_per_sec": 0.0}

    summary = {
        "variant": args.variant,
        "checkpoint": str(ckpt),
        "data_root": str(data_root),
        "device": str(device),
        "T": int(args.T),
        "batch_size": int(args.batch_size),
        "num_samples": int(y_np.size),
        "num_pos": int((y_np == 1).sum()),
        "num_neg": int((y_np == 0).sum()),
        "threshold": float(args.threshold),
        "metrics": metrics,
        "best_threshold": {"threshold": best_t, "metrics": metrics_best},
        "timing": timing,
    }

    out_path = Path(args.out) if args.out else (data_root / f"eval_model_{args.variant}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Wrote summary → {out_path}")


if __name__ == "__main__":
    main()
