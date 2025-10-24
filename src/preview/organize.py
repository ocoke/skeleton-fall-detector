# materialize_labels.py
import os, json, argparse, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_json", default="./labels.json")
    ap.add_argument("--out_dir", default="./clips_labeled")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink")
    args = ap.parse_args()

    with open(args.labels_json, "r") as f:
        store = json.load(f)
    items = store.get("items", {})
    pos_dir = Path(args.out_dir) / "pos"
    neg_dir = Path(args.out_dir) / "neg"
    uns_dir = Path(args.out_dir) / "unsure"
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)
    uns_dir.mkdir(parents=True, exist_ok=True)

    npos = nneg = nuns = 0
    for src, v in items.items():
        label = v.get("label", None)
        if label is None: continue
        if "clip_" not in src: continue  # skip non-clip items
        src_p = Path(src)
        if not src_p.is_file(): 
            print(f"[missing] {src}")
            continue
        dst_name = f"{src_p.stem}__{hash(src_p.as_posix()) & 0xffffffff:08x}.npz"
        if label == 1:
            dst = pos_dir / dst_name; npos += 1
        elif label == 0:
            dst = neg_dir / dst_name; nneg += 1
        else:
            dst = uns_dir / dst_name; nuns += 1

        if dst.exists(): dst.unlink()
        if args.copy:
            shutil.copy2(src_p, dst)
        else:
            os.symlink(src_p.resolve(), dst)

    print(f"Materialized → {args.out_dir}")
    print(f"  pos: {npos} | neg: {nneg} | unsure: {nuns}")

if __name__ == "__main__":
    main()
