"""
Dataset collector for depth + confidence from Arducam ToF at ~8 FPS
Saves full recording sessions and optionally slices into 3s clips.

Author: Jun Yu, 2025
"""

import argparse
import os
import json
import re
import time
import cv2
import numpy as np
try:
    import ArducamDepthCamera as ac
except ImportError:  # Allows schema/helper checks away from the Raspberry Pi.
    ac = None
from datetime import datetime, timezone

# Configs
SAVE_ROOT = "./data"             # where to save sessions and clips
SCENE_ID = "scene_unknown"       # set to your room/scene label if desired

TARGET_FPS = 8                   # target fps
CLIP_SEC = 3                     # clip length in seconds
TRAIN_STRIDE_SEC = 1             # stride for training clips
EVAL_STRIDE_SEC = CLIP_SEC       # stride for eval clips (non-overlap)

AUTO_SLICE_MODE = "train"        # "train", "eval", or "none"
PAD_TO_SQUARE = True             # pad (H=180,W=240) -> (240,240) with vertical padding
ROTATE_IMAGE = False             # 180° rotate both preview and saved arrays

CAMERA_RANGE_MM = 4000           # expected max range in millimeters
PREVIEW_CONF_THRESHOLD = 30      # collector encoding units; visualization only

# =========================
# Helpers
# =========================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def make_windows(n_frames, win, stride):
    if n_frames < win:
        return []
    return [(s, s + win) for s in range(0, n_frames - win + 1, stride)]

def pad_to_240x240(img: np.ndarray) -> np.ndarray:
    """
    Pads (H=180,W=240) -> (H=240,W=240) with 30px top/bottom zeros.
    If already 240x240, returns as-is.
    """
    H, W = img.shape[:2]
    if H == 240 and W == 240:
        return img
    if H == 180 and W == 240:
        top = 30; bottom = 30
        if img.ndim == 2:
            return np.pad(img, ((top, bottom), (0, 0)), mode='constant', constant_values=0)
        else:
            return np.pad(img, ((top, bottom), (0, 0), (0, 0)), mode='constant', constant_values=0)
    # Fallback: center pad to square max(H,W)
    S = max(H, W)
    top = (S - H) // 2; bottom = S - H - top
    left = (S - W) // 2; right = S - W - left
    if img.ndim == 2:
        return np.pad(img, ((top, bottom), (left, right)), mode='constant', constant_values=0)
    else:
        return np.pad(img, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0)

def normalize_depth_mm(depth_mm: np.ndarray, range_mm: float) -> np.ndarray:
    depth_mm = np.clip(depth_mm, 0.0, range_mm)
    out = (depth_mm / max(1.0, range_mm)).astype(np.float32)
    return out

def normalize_conf_255(conf: np.ndarray) -> np.ndarray:
    """Legacy collector encoding; this does not assert the SDK's native range."""
    conf = np.clip(conf, 0.0, 255.0)
    out = (conf / 255.0).astype(np.float32)
    return out

def estimate_fps(times: np.ndarray, fallback: float) -> float:
    """Estimate sample rate from timestamp intervals, not the sample count."""
    if len(times) < 2:
        return float(fallback)
    elapsed = float(times[-1] - times[0])
    return float((len(times) - 1) / elapsed) if elapsed > 0 else float(fallback)

def rotate_if_needed(arr):
    return cv2.rotate(arr, cv2.ROTATE_180) if ROTATE_IMAGE else arr

def now_stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def utc_created() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def validate_capture_id(value: str, field: str) -> str:
    if not value or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise ValueError(f"{field} must match [A-Za-z0-9_-]+")
    return value

def generate_session_id(scene_id: str, output_root: str, now: datetime | None = None) -> str:
    validate_capture_id(scene_id, "scene_id")
    current = now or datetime.now(timezone.utc)
    stamp = current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for counter in range(10_000):
        candidate = f"{scene_id}_{stamp}_{counter:04d}"
        if not os.path.exists(os.path.join(output_root, candidate)):
            return candidate
    raise RuntimeError("could not allocate a unique session collision counter")



class SkeletonDatasetCollector:
    def __init__(
        self, *, scene_id: str = SCENE_ID, subject_id: str | None = None,
        camera_id: str = "arducam_tof_01", protocol_id: str = "fall_v2",
        output_root: str = SAVE_ROOT, target_fps: float = TARGET_FPS,
        auto_slice: str = AUTO_SLICE_MODE, rotate_180: bool = ROTATE_IMAGE,
        pad_square: bool = PAD_TO_SQUARE, camera_index: int = 0,
    ):
        if ac is None:
            raise RuntimeError(
                "ArducamDepthCamera is not installed; run the collector in the "
                "Raspberry Pi camera environment"
            )
        self.cam = ac.ArducamCamera()
        self.range_mm = float(CAMERA_RANGE_MM)
        self.scene_id = validate_capture_id(scene_id, "scene_id")
        self.subject_id = validate_capture_id(subject_id, "subject_id") if subject_id is not None else None
        self.camera_id = validate_capture_id(camera_id, "camera_id")
        self.protocol_id = validate_capture_id(protocol_id, "protocol_id")
        self.output_root = str(output_root); self.target_fps = float(target_fps)
        self.auto_slice = str(auto_slice); self.rotate_180 = bool(rotate_180)
        self.pad_square = bool(pad_square); self.camera_index = int(camera_index)
        if self.target_fps <= 0 or self.auto_slice not in ("none", "train", "eval") or self.camera_index < 0:
            raise ValueError("invalid target_fps, auto_slice, or camera_index")

        # runtime state
        self.recording = False
        self.last_saved_ts = 0.0
        self.period = 1.0 / self.target_fps

        self.depth_bufs = []   # list of (H,W) float16 normalized (optionally padded)
        self.conf_bufs  = []   # list of (H,W) float16 normalized (optionally padded)
        self.conf_available = []  # SDK confidence existed and matched the depth shape
        self.frame_times = []  # seconds (monotonic)

        ensure_dir(self.output_root)
        self.session_dir = None
        self.session_id = None
        self.session_created_utc = None

    # ---------- Camera ----------
    def setup_camera(self):
        print("Opening camera...")
        ret_open = self.cam.open(ac.Connection.CSI, self.camera_index)
        if ret_open != 0:
            raise RuntimeError(f"Failed to open camera (CSI, err={ret_open}).")

        # info = self.cam.getCameraInfo()
        # if info:
        #     print(f"Camera: {info.name}  {info.width}x{info.height}  type={info.device_type}")
        # else:
        #     print("Warning: could not get camera info.")

        try:
            desired = int(self.range_mm)
            self.cam.setControl(ac.Control.RANGE, desired)
            current = self.cam.getControl(ac.Control.RANGE)
            if current > 0:
                self.range_mm = float(current)
            print(f"Depth range set/using: {self.range_mm:.0f} mm")
        except Exception as e:
            print(f"Warning setting RANGE: {e}. Using {self.range_mm} mm.")

        ret_start = self.cam.start(ac.FrameType.DEPTH)
        if ret_start != 0:
            self.cam.close()
            raise RuntimeError(f"Failed to start DEPTH stream (err={ret_start}).")
        print("Camera stream started.")

    def close_camera(self):
        try:
            self.cam.stop()
        except Exception:
            pass
        try:
            self.cam.close()
        except Exception:
            pass

    # ---------- Recording control ----------
    def start_session(self):
        self.session_id = generate_session_id(self.scene_id, self.output_root)
        self.session_dir = os.path.join(self.output_root, self.session_id)
        self.session_created_utc = utc_created()
        ensure_dir(self.session_dir)
        self.depth_bufs.clear()
        self.conf_bufs.clear()
        self.conf_available.clear()
        self.frame_times.clear()
        self.last_saved_ts = 0.0
        self.recording = True
        print(f"[REC] Started session: {self.session_id}")

    def stop_and_save_session(self):
        self.recording = False
        n = len(self.depth_bufs)
        if n == 0:
            print("[REC] No frames captured. Nothing to save.")
            return

        depth = np.stack(self.depth_bufs, axis=0)  # (T,H,W) float16 [0,1]
        conf  = np.stack(self.conf_bufs,  axis=0)  # (T,H,W) float16 [0,1]
        conf_available = np.asarray(self.conf_available, dtype=np.uint8)
        times = np.array(self.frame_times, dtype=np.float64)

        meta = {
            "schema_version": 2,
            "scene_id": self.scene_id,
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "camera_id": self.camera_id,
            "protocol_id": self.protocol_id,
            "range_mm": self.range_mm,
            "rotated_180": self.rotate_180,
            "padded_240x240": self.pad_square,
            "target_fps": self.target_fps,
            "saved_fps_est": estimate_fps(times, self.target_fps),
            "shape": depth.shape,  # (T,H,W)
            "depth_encoding": "normalized_mm_by_range_mm",
            "confidence_encoding": "legacy_clip_sdk_0_255_div_255",
            "confidence_sdk_range_verified": False,
            "created_utc": self.session_created_utc,
        }
        if self.subject_id is None: meta["subject_status"] = "legacy_unverified"

        session_npz = os.path.join(self.session_dir, "session.npz")
        np.savez_compressed(
            session_npz,
            depth=depth.astype(np.float16),
            conf=conf.astype(np.float16),
            conf_available=conf_available,
            times=times,
            meta_json=np.bytes_(json.dumps(meta))
        )
        print(f"[REC] Saved session to {session_npz}  (frames={n})")

        # Optional: auto-slice into 3s clips
        if self.auto_slice in ("train", "eval"):
            self.slice_to_clips(depth, conf, times, mode=self.auto_slice)

    # ---------- Slicing ----------
    def slice_to_clips(self, depth, conf, times, mode="train"):
        win = int(CLIP_SEC * self.target_fps)
        stride = int((TRAIN_STRIDE_SEC if mode == "train" else EVAL_STRIDE_SEC) * self.target_fps)
        windows = make_windows(depth.shape[0], win=win, stride=stride)
        if not windows:
            print("[SPLIT] Not enough frames to slice.")
            return

        clips_dir = os.path.join(self.session_dir, f"clips_{mode}")
        ensure_dir(clips_dir)

        for i, (s, e) in enumerate(windows):
            d = depth[s:e].astype(np.float16)
            c = conf[s:e].astype(np.float16)
            ca = np.asarray(self.conf_available[s:e], dtype=np.uint8)
            sub_times = times[s:e] - times[s]  # relative
            meta = {
                "schema_version": 2,
                "scene_id": self.scene_id,
                "session_id": self.session_id,
                "subject_id": self.subject_id,
                "camera_id": self.camera_id,
                "protocol_id": self.protocol_id,
                "clip_index": i,
                "start_frame": int(s),
                "end_frame": int(e),
                "clip_len_frames": int(e - s),
                "fps": self.target_fps,
                "saved_fps_est": estimate_fps(sub_times, self.target_fps),
                "range_mm": self.range_mm,
                "rotated_180": self.rotate_180,
                "padded_240x240": self.pad_square,
                "depth_encoding": "normalized_mm_by_range_mm",
                "confidence_encoding": "legacy_clip_sdk_0_255_div_255",
                "confidence_sdk_range_verified": False,
                "created_utc": self.session_created_utc,
                "mode": mode,
            }
            if self.subject_id is None: meta["subject_status"] = "legacy_unverified"
            fname = os.path.join(clips_dir, f"clip_{i:04d}.npz")
            np.savez_compressed(
                fname,
                depth=d,
                conf=c,
                conf_available=ca,
                times=sub_times.astype(np.float32),
                meta_json=np.bytes_(json.dumps(meta))
            )
        print(f"[SPLIT] Wrote {len(windows)} clips to {clips_dir} (mode={mode}, win={win}, stride={stride})")

    # ---------- Main loop ----------
    def run(self):
        self.setup_camera()

        win_main = "Collector (q=quit, r=rec/stop)"
        cv2.namedWindow(win_main, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("conf_thr (preview)", win_main, PREVIEW_CONF_THRESHOLD, 255, lambda v: None)

        prev_disp_time = 0.0
        fps_disp = 0.0

        try:
            while True:
                frame_data = self.cam.requestFrame(200)  # ms timeout
                if frame_data is None or not isinstance(frame_data, ac.DepthData):
                    time.sleep(0.001)
                    continue

                # The SDK owns frame buffers. Copy them before release so later
                # preview and recording work never reads an invalidated view.
                try:
                    depth_view = frame_data.depth_data
                    conf_view = frame_data.confidence_data
                    depth_mm = None if depth_view is None else np.array(depth_view, copy=True)
                    conf_raw = None if conf_view is None else np.array(conf_view, copy=True)
                finally:
                    self.cam.releaseFrame(frame_data)

                if depth_mm is None or depth_mm.size == 0:
                    continue
                if depth_mm.ndim != 2:
                    print(f"Warning: skipping unexpected depth shape {depth_mm.shape}")
                    continue

                # Rotate raw for preview and saving consistently
                depth_mm = cv2.rotate(depth_mm, cv2.ROTATE_180) if self.rotate_180 else depth_mm
                conf_ok = conf_raw is not None and conf_raw.shape == depth_mm.shape
                if conf_raw is None:
                    conf_raw = np.zeros_like(depth_mm, dtype=np.uint8)
                else:
                    conf_raw = cv2.rotate(conf_raw, cv2.ROTATE_180) if self.rotate_180 else conf_raw
                    if conf_raw.shape != depth_mm.shape:
                        print(
                            f"Warning: confidence shape {conf_raw.shape} does not match "
                            f"depth {depth_mm.shape}; recording zero confidence for this frame"
                        )
                        conf_raw = np.zeros_like(depth_mm, dtype=np.uint8)
                        conf_ok = False

                # Preview image (grayscale depth)
                depth_01 = normalize_depth_mm(depth_mm, self.range_mm)  # float32 [0,1]
                depth_255 = (depth_01 * 255.0).astype(np.uint8)
                depth_bgr = cv2.cvtColor(depth_255, cv2.COLOR_GRAY2BGR)

                # Preview-only confidence masking (does NOT affect saved data)
                conf_thr = cv2.getTrackbarPos("conf_thr (preview)", win_main)
                if conf_raw.shape[:2] == depth_bgr.shape[:2] and conf_thr > 0:
                    mask = conf_raw < conf_thr
                    depth_bgr[mask] = (0, 0, 0)

                # Pad preview if requested (to match training display)
                disp = pad_to_240x240(depth_bgr) if self.pad_square else depth_bgr

                # Simple FPS estimate for preview
                now = time.time()
                if prev_disp_time > 0:
                    fps_disp = 1.0 / max(1e-6, (now - prev_disp_time))
                prev_disp_time = now

                # Overlay text
                if self.recording:
                    cv2.putText(disp, "REC", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.putText(disp, f"FPS(prev): {fps_disp:4.1f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                cv2.putText(disp, f"Saved@ {self.target_fps:g} Hz", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                cv2.imshow(win_main, disp)
                key = cv2.waitKey(1) & 0xFF

                # Key handling
                if key == ord('q'):
                    print("Quitting...")
                    if self.recording:
                        self.stop_and_save_session()
                    break
                elif key == ord('r'):
                    if not self.recording:
                        self.start_session()
                    else:
                        self.stop_and_save_session()

                # Save frame to buffers at TARGET_FPS when recording
                if self.recording:
                    t = time.monotonic()
                    if (t - self.last_saved_ts) >= self.period or self.last_saved_ts == 0.0:
                        # Normalize for saving
                        depth_01 = normalize_depth_mm(depth_mm, self.range_mm)  # float32 [0,1]
                        conf_01  = normalize_conf_255(conf_raw)                  # float32 [0,1]

                        # Pad for saving if desired
                        if self.pad_square:
                            depth_01 = pad_to_240x240(depth_01)
                            conf_01  = pad_to_240x240(conf_01)

                        # Cast to float16 to save space
                        self.depth_bufs.append(depth_01.astype(np.float16))
                        self.conf_bufs.append(conf_01.astype(np.float16))
                        self.conf_available.append(1 if conf_ok else 0)
                        self.frame_times.append(t)
                        self.last_saved_ts = t

        finally:
            print("Cleaning up...")
            self.close_camera()
            cv2.destroyAllWindows()
            print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_scene_id", nargs="?", help="deprecated positional scene ID")
    parser.add_argument("--scene-id"); parser.add_argument("--subject-id"); parser.add_argument("--camera-id")
    parser.add_argument("--protocol-id", default="fall_v2"); parser.add_argument("--output-root", default="data")
    parser.add_argument("--target-fps", type=float, default=8); parser.add_argument("--auto-slice", choices=("none", "train", "eval"), default="none")
    parser.add_argument("--rotate-180", action="store_true")
    parser.add_argument("--pad-square", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()
    scene_id = args.scene_id or args.legacy_scene_id
    if not scene_id: parser.error("--scene-id is required (the positional scene alias is deprecated)")
    official = args.scene_id is not None
    if official and (not args.subject_id or not args.camera_id):
        parser.error("official v2 capture requires --subject-id and --camera-id")
    collector = SkeletonDatasetCollector(
        scene_id=scene_id, subject_id=args.subject_id,
        camera_id=args.camera_id or "legacy_camera", protocol_id=args.protocol_id,
        output_root=args.output_root, target_fps=args.target_fps, auto_slice=args.auto_slice,
        rotate_180=args.rotate_180, pad_square=args.pad_square, camera_index=args.camera_index,
    )
    collector.run()


if __name__ == "__main__": main()
