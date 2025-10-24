import os, sys, time, random, argparse
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader, Subset

# Make repo root importable (src/preview/example.py -> add src/)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.model import PoseGRUAttnClassifier
from model.dataset import PoseSequenceDataset

COCO17_EDGES = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4)
]

# ---------- drawing helpers ----------

def draw_pose(img_240: np.ndarray, xy_240: np.ndarray, kp_conf: np.ndarray,
              heatmap_thresh: float = 0.30, draw_lines: bool = True) -> np.ndarray:
    H, W = img_240.shape[:2]
    K = xy_240.shape[0]
    if draw_lines:
        for a, b in COCO17_EDGES:
            if a < K and b < K:
                xa, ya = xy_240[a]; xb, yb = xy_240[b]
                ca, cb = float(kp_conf[a]), float(kp_conf[b])
                if 0 <= xa < W and 0 <= ya < H and 0 <= xb < W and 0 <= yb < H:
                    if (ca + cb) * 0.5 >= heatmap_thresh:
                        cv2.line(img_240, (int(xa), int(ya)), (int(xb), int(yb)), (0,255,255), 2)
    for i in range(K):
        x, y = xy_240[i]; c = float(kp_conf[i])
        if 0 <= x < W and 0 <= y < H and c >= heatmap_thresh:
            cv2.circle(img_240, (int(x), int(y)), 4, (0,255,0), -1)
            cv2.circle(img_240, (int(x), int(y)), 6, (255,255,255), 1)
    return img_240

def draw_prob_bar(canvas: np.ndarray, prob: float, thr: float):
    """Draw a horizontal probability bar (0..1) with a vertical threshold tick."""
    H, W = canvas.shape[:2]
    bar_y1 = H - 26
    bar_y2 = H - 10
    cv2.rectangle(canvas, (10, bar_y1), (W-10, bar_y2), (80,80,80), 1)
    # filled width for prob
    maxw = (W - 20)
    pw = int(max(0, min(maxw, prob * maxw)))
    cv2.rectangle(canvas, (10, bar_y1), (10+pw, bar_y2), (60,180,60), -1)
    # threshold tick
    tx = 10 + int(max(0, min(maxw, thr * maxw)))
    cv2.line(canvas, (tx, bar_y1-4), (tx, bar_y2+4), (60,180,255), 2)

# ---------- metrics & calibration ----------

@torch.no_grad()
def metrics_at_threshold(p: np.ndarray, y: np.ndarray, t: float):
    pred = (p >= t).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc  = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = (2*prec*rec) / max(1e-8, (prec + rec))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1)

@torch.no_grad()
def find_best_threshold(loader, model, device):
    model.eval()
    all_p, all_y = [], []
    for X, y, mask_t in loader:
        X = X.to(device).float()
        mask_t = mask_t.to(device).float()
        p = torch.sigmoid(model(X, mask_t=mask_t).squeeze(-1))
        all_p.append(p.cpu()); all_y.append(y)
    all_p = torch.cat(all_p).numpy()
    all_y = torch.cat(all_y).numpy()

    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.05, 0.95, 19):
        m = metrics_at_threshold(all_p, all_y, t)
        if m["f1"] > best_f1:
            best_f1, best_t = m["f1"], float(t)
    return best_t, best_f1, all_p, all_y

def build_split(ds, train_frac=0.8, seed=2025):
    items = ds.items
    labels_np = np.array([1 if y == 1 else 0 for _, y in items], dtype=np.int64)
    pos_idx = np.where(labels_np == 1)[0].tolist()
    neg_idx = np.where(labels_np == 0)[0].tolist()
    rng = np.random.RandomState(seed)
    rng.shuffle(pos_idx); rng.shuffle(neg_idx)
    def take_split(idxs, frac):
        n = len(idxs); n_tr = int(round(n * frac))
        return idxs[:n_tr], idxs[n_tr:]
    pos_tr, pos_va = take_split(pos_idx, train_frac)
    neg_tr, neg_va = take_split(neg_idx, train_frac)
    train_indices = pos_tr + neg_tr
    val_indices   = pos_va + neg_va
    rng.shuffle(train_indices); rng.shuffle(val_indices)
    return train_indices, val_indices

@torch.no_grad()
def predict_one_clip(model, device, X, mask_t):
    p = torch.sigmoid(model(X.to(device).float(), mask_t=mask_t.to(device).float()).squeeze(-1))
    return float(p.item())

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./buildsrun_2", type=str)
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=(0 if sys.platform == "darwin" else 2))
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--heatmap-thresh", type=float, default=0.30)
    ap.add_argument("--device", choices=["auto","cpu","cuda","mps"], default="auto")
    ap.add_argument("--n-samples", type=int, default=10, help="max clips to preview from val split")
    ap.add_argument("--thresh", type=float, default=-1.0, help="-1 uses best_t; otherwise fixed threshold")
    args = ap.parse_args()

    # device
    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"[info] device={device}")

    # seeds
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    # dataset + split
    ds = PoseSequenceDataset(root=args.data, T=args.T, include_unsure=False, min_kps=6, ema=0.0)
    train_idx, val_idx = build_split(ds, train_frac=args.train_frac, seed=args.seed)
    val_ds = Subset(ds, val_idx)
    pin = True if device.type == "cuda" else False

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)

    # model
    X0, _, _ = ds[0]
    K = X0.shape[1]; F_IN = X0.shape[2]
    model = PoseGRUAttnClassifier(k=K, f=F_IN, hid=128, mlp=128).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"[info] Loaded weights from {args.ckpt}")

    # calibrate threshold
    best_t, best_f1, val_p, val_y = find_best_threshold(val_loader, model, device)
    print(f"[calib] best_t={best_t:.2f}  best_f1={best_f1:.3f}")

    # choose order of clips to show
    show_order = list(range(len(val_idx)))
    random.shuffle(show_order)
    if args.n_samples > 0:
        show_order = show_order[:min(args.n_samples, len(show_order))]

    # preview loop
    win = "Fall Preview"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    use_best_t = (args.thresh < 0)
    manual_t = 0.50 if args.thresh < 0 else max(0.0, min(1.0, args.thresh))
    fps = max(1, int(args.fps))
    delay_ms = int(1000 / fps)
    paused = False

    i_clip = 0
    while 0 <= i_clip < len(show_order):
        ds_idx = val_idx[show_order[i_clip]]
        path, y_label = ds.items[ds_idx]

        # load raw arrays for drawing
        Z = np.load(path)
        xy_240 = Z["xy_240"].astype(np.float32)      # (T,K,2)
        kp_conf = Z["kp_conf"].astype(np.float32)    # (T,K)
        T_clip = xy_240.shape[0]

        # model input (already padded/cropped by dataset)
        X, y, mask_t = ds[ds_idx]
        X = X.unsqueeze(0); mask_t = mask_t.unsqueeze(0)
        prob = predict_one_clip(model, device, X, mask_t)

        thr = best_t if use_best_t else manual_t
        pred = int(prob >= thr)

        # per-frame display
        t = 0
        while t < T_clip:
            canvas = np.full((240,240,3), 20, dtype=np.uint8)
            draw_pose(canvas, xy_240[t], kp_conf[t], heatmap_thresh=args.heatmap_thresh, draw_lines=True)

            # HUD
            txt1 = f"p={prob:.2f}  thr={'best' if use_best_t else f'{thr:.2f}'}  gt={1 if y_label==1 else 0}  pred={pred}"
            color_status = (0,170,0) if pred==0 else (0,0,255)
            cv2.putText(canvas, txt1, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv2.putText(canvas, "FALL" if pred==1 else "SAFE", (6, 40),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, color_status, 2)

            # bar
            draw_prob_bar(canvas, prob, thr)

            # scale for viewing
            if args.scale != 1:
                canvas = cv2.resize(canvas, (canvas.shape[1]*args.scale, canvas.shape[0]*args.scale),
                                    interpolation=cv2.INTER_NEAREST)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(0 if paused else delay_ms) & 0xFF

            if key in (27, ord('q')):    # ESC / q
                cv2.destroyAllWindows()
                return
            elif key == ord(' '):        # pause
                paused = not paused
            elif key == ord('n'):        # next clip
                i_clip += 1
                break
            elif key == ord('p'):        # prev clip
                i_clip = max(0, i_clip - 1)
                break
            elif key == ord('t'):        # toggle best/manual
                use_best_t = not use_best_t
            elif key == ord('s'):        # reshuffle remaining
                rest = show_order[i_clip:]
                random.shuffle(rest)
                show_order[i_clip:] = rest
            elif key == ord('=') or key == ord('+'):   # fps up
                fps = min(60, fps + 1); delay_ms = int(1000 / fps)
            elif key == ord('-') or key == ord('_'):   # fps down
                fps = max(1, fps - 1); delay_ms = int(1000 / fps)
            elif key == ord('['):        # threshold down (manual mode)
                use_best_t = False
                manual_t = max(0.0, manual_t - 0.05)
            elif key == ord(']'):        # threshold up (manual mode)
                use_best_t = False
                manual_t = min(1.0, manual_t + 0.05)
            else:
                # advance frame if running
                if not paused:
                    t += 1
                else:
                    # when paused, allow arrow keys to step
                    if key == 83:   # right arrow
                        t = min(T_clip-1, t+1)
                    elif key == 81: # left arrow
                        t = max(0, t-1)
                    # ignore other keys

        # if we exit frame loop without pressing n/p, go next
        if t >= T_clip:
            i_clip += 1

    cv2.destroyAllWindows()

if __name__ == "__main__":
    # macOS-safe multiprocessing guard
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()