import os, time, random
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import os, json, math, random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model.model import PoseGRUAttnClassifier
from src.model.dataset import PoseSequenceDataset



DATA_ROOT   = "./pose_run_3"     # PoseSequenceDataset root
SAVE_PATH   = "/content/drive/MyDrive/NewTrainingFolder/260102_gru_t1.pth"
T           = 24
BATCH_SIZE  = 64
EPOCHS      = 75
LR          = 1e-3
WD          = 1e-4
TRAIN_FRAC  = 0.8
SEED        = 42
DEVICE      = ("mps" if torch.backends.mps.is_available()
               else "cuda" if torch.cuda.is_available()
               else "cpu")

# -------------- Repro --------------
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ----------------- Dataset -----------------
# Assumes PoseSequenceDataset & build_sequence_features are already defined in your notebook.
ds = PoseSequenceDataset(root=DATA_ROOT, T=T, include_unsure=False, min_kps=6, ema=0.0)

# Stratified split
items = ds.items
labels_np = np.array([1 if y == 1 else 0 for _, y in items], dtype=np.int64)
pos_idx = np.where(labels_np == 1)[0].tolist()
neg_idx = np.where(labels_np == 0)[0].tolist()

rng = np.random.RandomState(SEED)
rng.shuffle(pos_idx); rng.shuffle(neg_idx)

def take_split(idxs, frac):
    n = len(idxs); n_tr = int(round(n * frac))
    return idxs[:n_tr], idxs[n_tr:]

pos_tr, pos_va = take_split(pos_idx, TRAIN_FRAC)
neg_tr, neg_va = take_split(neg_idx, TRAIN_FRAC)

train_indices = pos_tr + neg_tr
val_indices   = pos_va + neg_va
rng.shuffle(train_indices); rng.shuffle(val_indices)

train_ds = Subset(ds, train_indices)
val_ds   = Subset(ds, val_indices)

print(f"[info] Dataset: total={len(ds)} | train={len(train_ds)} | val={len(val_ds)} "
      f"(train pos={len(pos_tr)}, neg={len(neg_tr)}; val pos={len(pos_va)}, neg={len(neg_va)})")

# --------- DataLoaders ---------
pin = (DEVICE in ("cuda","mps"))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=pin)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=pin)

# --------- Infer shapes ---------
X0, _, _ = ds[0]  # (T,K,F)
K = X0.shape[1]
F_IN = X0.shape[2]
print(f"[info] Feature shape: T={T}, K={K}, F_in={F_IN}")

# --------- Model / Loss / Opt ---------
model = PoseGRUAttnClassifier(k=K, f=F_IN, hid=128, mlp=128, dropout=0.10).to(DEVICE)

# class imbalance weight from *train* split
y_train = labels_np[train_indices]
n_pos = int((y_train == 1).sum()); n_neg = int((y_train == 0).sum())
pos_weight = float(n_neg / max(1, n_pos)) if n_pos > 0 else 1.0
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

# -------------- Metrics --------------
@torch.no_grad()
def metrics_from_probs(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5):
    """
    p: (N,) torch float on CPU
    y: (N,) torch long on CPU
    """
    pred = (p >= thr).long()
    tp = ((pred == 1) & (y == 1)).sum().item()
    tn = ((pred == 0) & (y == 0)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = (2*prec*rec) / max(1e-8, (prec + rec))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1)

@torch.no_grad()
def best_threshold_from_probs(p: torch.Tensor, y: torch.Tensor):
    """
    Exhaustive sweep on probs already computed on val set.
    p: (N,) torch float CPU; y: (N,) torch long CPU
    """
    best_t, best_f1 = 0.5, -1.0
    p_np = p.numpy(); y_np = y.numpy()
    for t in np.linspace(0.05, 0.95, 19):
        pred = (p_np >= t).astype(np.int64)
        tp = ((pred == 1) & (y_np == 1)).sum()
        fp = ((pred == 1) & (y_np == 0)).sum()
        fn = ((pred == 0) & (y_np == 1)).sum()
        prec = tp / max(1, tp + fp)
        rec  = tp / max(1, tp + fn)
        f1   = (2*prec*rec) / max(1e-8, (prec + rec))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1

sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optim, mode="max", factor=0.5, patience=3, min_lr=1e-6
)

# -------------- Train loop --------------
best_f1 = -1.0
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()

    # ---- Train ----
    model.train()
    train_loss = 0.0
    for X, y, mask_t in train_loader:
        X = X.to(DEVICE).float()                 # (B,T,K,F)
        y = y.to(DEVICE).float()                 # (B,)
        mask_t = mask_t.to(DEVICE).float()       # (B,T)

        optim.zero_grad(set_to_none=True)
        logits = model(X, mask_t=mask_t)         # (B,)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        train_loss += loss.item()
    train_loss /= max(1, len(train_loader))

    # ---- Val ----
    model.eval()
    val_loss = 0.0
    all_logits, all_y = [], []
    with torch.no_grad():
        for X, y, mask_t in val_loader:
            X = X.to(DEVICE).float()
            y = y.to(DEVICE).float()
            mask_t = mask_t.to(DEVICE).float()
            logits = model(X, mask_t=mask_t)     # (B,)
            loss = criterion(logits, y)
            val_loss += loss.item()
            all_logits.append(logits)
            all_y.append(y)
    val_loss /= max(1, len(val_loader))

    if all_logits:
        logits_cat = torch.cat(all_logits, dim=0)            # (N,)
        probs_cpu  = torch.sigmoid(logits_cat).cpu()         # (N,)
        y_cpu      = torch.cat(all_y, dim=0).long().cpu()    # (N,)
        # metrics @0.50
        m_fixed = metrics_from_probs(probs_cpu, y_cpu, thr=0.50)
        # tuned threshold
        best_t, best_f1_epoch = best_threshold_from_probs(probs_cpu, y_cpu)
        m_tuned = metrics_from_probs(probs_cpu, y_cpu, thr=best_t)
    else:
        m_fixed = dict(acc=0, prec=0, rec=0, f1=0)
        m_tuned = dict(acc=0, prec=0, rec=0, f1=0)
        best_t, best_f1_epoch = 0.5, 0.0

    # LR schedule on tuned F1
    sched.step(m_tuned["f1"])

    dt = round(time.time() - t0, 1)
    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train {train_loss:.4f} | Val {val_loss:.4f} | "
          f"@0.50 acc {m_fixed['acc']:.3f} prec {m_fixed['prec']:.3f} rec {m_fixed['rec']:.3f} f1 {m_fixed['f1']:.3f} | "
          f"@{best_t:.2f} acc {m_tuned['acc']:.3f} prec {m_tuned['prec']:.3f} rec {m_tuned['rec']:.3f} f1 {m_tuned['f1']:.3f} | "
          f"{dt}s")

    if m_tuned["f1"] > best_f1:
        best_f1 = m_tuned["f1"]
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  ↳ improved; saved to {SAVE_PATH}")
        print(f"[thresh] best_t={best_t:.2f}  best_f1={best_f1:.3f}")