# materialize_labels.py
import os, json, argparse, shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def scene_name_from_path(src_p: Path) -> str:
    """
    Use the first meaningful path segment as the scene name. If the path is
    under data/<scene>/..., use <scene>; otherwise fall back to the first part.
    """
    parts = src_p.parts
    if not parts:
        return "unknown_scene"
    if parts[0] == "data" and len(parts) > 1:
        return parts[1]
    return parts[0]


def write_scene_thumbnail(scene_dir: Path, npz_path: Path) -> Optional[Path]:
    """Save a quick grayscale preview from the first frame of depth."""
    thumb_path = scene_dir / "thumbnail.png"
    try:
        with np.load(npz_path) as Z:
            if "depth" not in Z:
                print(f"[thumb skip] {npz_path} missing depth")
                return None
            depth = Z["depth"]
            if depth.ndim != 3 or depth.shape[0] == 0:
                print(f"[thumb skip] {npz_path} depth shape {depth.shape}")
                return None
            frame = depth[0].astype(np.float32)
            fmin, fmax = float(frame.min()), float(frame.max())
            if fmax - fmin < 1e-6:
                img = np.zeros_like(frame, dtype=np.uint8)
            else:
                img = np.clip((frame - fmin) * (255.0 / (fmax - fmin)), 0, 255).astype(np.uint8)
            thumb_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(thumb_path), img):
                print(f"[thumb err] failed to write {thumb_path}")
                return None
            return thumb_path
    except Exception as e:
        print(f"[thumb err] {npz_path}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_json", default="./labels.json")
    ap.add_argument("--out_dir", default="./clips_labeled")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink")
    args = ap.parse_args()

    with open(args.labels_json, "r") as f:
        store = json.load(f)
    items = store.get("items", {})

    label_names = {1: "pos", 0: "neg"}
    totals = defaultdict(int)
    per_scene = defaultdict(lambda: defaultdict(int))

    seen_thumbnail = set()

    for src, v in sorted(items.items()):
        label = v.get("label", None)
        if label is None:
            continue
        if "clip_" not in src:
            continue  # skip non-clip items
        src_p = Path(src)
        if not src_p.is_file():
            print(f"[missing] {src}")
            continue

        scene = scene_name_from_path(src_p)
        label_name = label_names.get(label, "unsure")
        dst_dir = Path(args.out_dir) / scene / label_name
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Create one thumbnail per scene from the first available clip
        if scene not in seen_thumbnail:
            if write_scene_thumbnail(dst_dir.parent, src_p):
                seen_thumbnail.add(scene)

        dst_name = f"{src_p.stem}__{hash(src_p.as_posix()) & 0xffffffff:08x}.npz"
        dst = dst_dir / dst_name

        if dst.exists():
            dst.unlink()
        if args.copy:
            shutil.copy2(src_p, dst)
        else:
            os.symlink(src_p.resolve(), dst)

        totals[label_name] += 1
        per_scene[scene][label_name] += 1

    print(f"Materialized (by scene) → {args.out_dir}")
    print(f"  pos: {totals['pos']} | neg: {totals['neg']} | unsure: {totals['unsure']}")
    for scene, counts in sorted(per_scene.items()):
        p = counts["pos"]
        n = counts["neg"]
        u = counts["unsure"]
        print(f"  {scene}: pos={p}, neg={n}, unsure={u}")


if __name__ == "__main__":
    main()
