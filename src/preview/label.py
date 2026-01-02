# label_clips.py
import os, json, glob, argparse, time
import numpy as np
import cv2
from datetime import datetime

def list_npz(clips_roots):
    files = []
    for r in clips_roots:
        files += glob.glob(os.path.join(r, "**", "*.npz"), recursive=True)
    files = [f for f in files if os.path.isfile(f)]
    files.sort()
    return files

def load_labels(path):
    if os.path.isfile(path):
        with open(path, "r") as f: return json.load(f)
    return {"version":1, "updated":None, "items":{}}

def save_labels(path, store):
    store["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(store, f, indent=2)
    os.replace(tmp, path)

def show_clip(npz_path, conf_thr=0, fps=8):
    with np.load(npz_path) as Z:
        depth = Z["depth"].astype(np.float32)  # (T,H,W) [0,1]
        conf  = Z["conf"].astype(np.float32)   # (T,H,W) [0,1]
        meta  = Z.get("meta_json", None)
        meta_str = ""
        if meta is not None:
            try: meta_str = str(meta.tolist())
            except: meta_str = str(meta)
    T, H, W = depth.shape
    t = 0; paused=False
    last_ts = time.time()

    while True:
        frame = (depth[t] * 255.0).astype(np.uint8)  # (H,W)
        if conf_thr > 0:
            m = conf[t] < (conf_thr/255.0)
            frame = frame.copy()
            frame[m] = 0
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        cv2.putText(vis, os.path.basename(npz_path), (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1)
        cv2.putText(vis, f"{t+1}/{T}  conf_thr={conf_thr}", (8,42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 1)
        cv2.imshow("labeler", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '): paused = not paused
        elif key == ord('q'): return "quit", None
        elif key in (ord('1'), ord('0'), ord('u'), ord('k')):
            label = {ord('1'):1, ord('0'):0, ord('u'):-1, ord('k'):None}[key]
            return "labeled", label
        elif key == 81:  # left arrow
            t = max(0, t-1)
        elif key == 83:  # right arrow
            t = min(T-1, t+1)

        if not paused:
            now = time.time()
            if now - last_ts >= 1.0/max(1,fps):
                t = (t + 1) % T
                last_ts = now

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips_roots", nargs="+", default=["./clips_raw"], help="search roots for *.npz")
    ap.add_argument("--labels_out", default="./labels.json")
    ap.add_argument("--resume_from", type=int, default=0)
    ap.add_argument("--preview_fps", type=int, default=8)
    args = ap.parse_args()

    files = list_npz(args.clips_roots)
    if not files:
        print("No NPZ clips found.")
        return
    print(f"Found {len(files)} clips.")

    store = load_labels(args.labels_out)

    # Open UI
    cv2.namedWindow("labeler", cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("conf_thr (preview)", "labeler", 0, 255, lambda v: None)

    i = args.resume_from
    print(files[i:])
    while i < len(files):
        f = files[i]
        conf_thr = cv2.getTrackbarPos("conf_thr (preview)", "labeler")
        status, label = show_clip(f, conf_thr=conf_thr, fps=args.preview_fps)

        if status == "quit":
            print("Quitting… saving labels.")
            break
        if status == "labeled":
            if label is not None:
                store["items"][f] = {"label": int(label),
                                     "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                save_labels(args.labels_out, store)
                print(f"[saved] {f} -> {label}")
                i += 1
            else:
                # skip
                print(f"[skip] {f}")
                i += 1

        # quick back with 'b' in the main window (after returning)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('b') and i > 0:
            i -= 1

    save_labels(args.labels_out, store)
    cv2.destroyAllWindows()
    print(f"Done. Labeled: {sum(1 for v in store['items'].values() if 'label' in v)} / {len(files)}")

if __name__ == "__main__":
    main()
