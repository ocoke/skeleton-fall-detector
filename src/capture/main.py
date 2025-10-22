"""
Dataset collector for depth + confidence from Arducam ToF at ~8 FPS
Saves full recording sessions and optionally slices into 3s clips.

Author: Jun Yu, 2025
"""

import os, sys
import json
import time
import cv2
import numpy as np
import ArducamDepthCamera as ac
from datetime import datetime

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
PREVIEW_CONF_THRESHOLD = 30      # 0..255, visualization only (does NOT affect saved data)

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
    conf = np.clip(conf, 0.0, 255.0)
    out = (conf / 255.0).astype(np.float32)
    return out

def rotate_if_needed(arr):
    return cv2.rotate(arr, cv2.ROTATE_180) if ROTATE_IMAGE else arr

def now_stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")



class SkeletonDatasetCollector:
    def __init__(self):
        self.cam = ac.ArducamCamera()
        self.range_mm = float(CAMERA_RANGE_MM)

        # runtime state
        self.recording = False
        self.last_saved_ts = 0.0
        self.period = 1.0 / float(TARGET_FPS)

        self.depth_bufs = []   # list of (H,W) float16 normalized (optionally padded)
        self.conf_bufs  = []   # list of (H,W) float16 normalized (optionally padded)
        self.frame_times = []  # seconds (monotonic)

        ensure_dir(SAVE_ROOT)
        self.session_dir = None
        self.session_id = None

    # ---------- Camera ----------
    def setup_camera(self):
        print("Opening camera...")
        ret_open = self.cam.open(ac.Connection.CSI, 0)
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
        self.session_id = f"{SCENE_ID}_{now_stamp()}"
        self.session_dir = os.path.join(SAVE_ROOT, self.session_id)
        ensure_dir(self.session_dir)
        self.depth_bufs.clear()
        self.conf_bufs.clear()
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
        times = np.array(self.frame_times, dtype=np.float64)

        meta = {
            "scene_id": SCENE_ID,
            "session_id": self.session_id,
            "range_mm": self.range_mm,
            "rotated_180": bool(ROTATE_IMAGE),
            "padded_240x240": bool(PAD_TO_SQUARE),
            "target_fps": TARGET_FPS,
            "saved_fps_est": float(len(times) / (times[-1] - times[0] + 1e-9)) if len(times) > 1 else TARGET_FPS,
            "shape": depth.shape,  # (T,H,W)
            "depth_norm": "[0,1] = mm / range_mm",
            "conf_norm":  "[0,1] = conf/255",
            "created": now_stamp(),
        }

        session_npz = os.path.join(self.session_dir, "session.npz")
        np.savez_compressed(
            session_npz,
            depth=depth.astype(np.float16),
            conf=conf.astype(np.float16),
            times=times,
            meta_json=np.string_(json.dumps(meta))
        )
        print(f"[REC] Saved session to {session_npz}  (frames={n})")

        # Optional: auto-slice into 3s clips
        if AUTO_SLICE_MODE in ("train", "eval"):
            self.slice_to_clips(depth, conf, times, mode=AUTO_SLICE_MODE)

    # ---------- Slicing ----------
    def slice_to_clips(self, depth, conf, times, mode="train"):
        win = int(CLIP_SEC * TARGET_FPS)
        stride = int((TRAIN_STRIDE_SEC if mode == "train" else EVAL_STRIDE_SEC) * TARGET_FPS)
        windows = make_windows(depth.shape[0], win=win, stride=stride)
        if not windows:
            print("[SPLIT] Not enough frames to slice.")
            return

        clips_dir = os.path.join(self.session_dir, f"clips_{mode}")
        ensure_dir(clips_dir)

        for i, (s, e) in enumerate(windows):
            d = depth[s:e].astype(np.float16)
            c = conf[s:e].astype(np.float16)
            sub_times = times[s:e] - times[s]  # relative
            meta = {
                "scene_id": SCENE_ID,
                "session_id": self.session_id,
                "clip_index": i,
                "start_frame": int(s),
                "end_frame": int(e),
                "clip_len_frames": int(e - s),
                "fps": TARGET_FPS,
                "range_mm": self.range_mm,
                "rotated_180": bool(ROTATE_IMAGE),
                "padded_240x240": bool(PAD_TO_SQUARE),
                "depth_norm": "[0,1] = mm / range_mm",
                "conf_norm":  "[0,1] = conf/255",
                "mode": mode,
            }
            fname = os.path.join(clips_dir, f"clip_{i:04d}.npz")
            np.savez_compressed(
                fname,
                depth=d,
                conf=c,
                times=sub_times.astype(np.float32),
                meta_json=np.string_(json.dumps(meta))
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

                depth_mm = frame_data.depth_data        # (H,W), mm
                conf_raw = frame_data.confidence_data   # (H,W), 0..255 or None
                self.cam.releaseFrame(frame_data)

                if depth_mm is None or depth_mm.size == 0:
                    continue

                # Rotate raw for preview and saving consistently
                depth_mm = rotate_if_needed(depth_mm)
                if conf_raw is None:
                    conf_raw = np.zeros_like(depth_mm, dtype=np.uint8)
                else:
                    conf_raw = rotate_if_needed(conf_raw)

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
                disp = pad_to_240x240(depth_bgr) if PAD_TO_SQUARE else depth_bgr

                # Simple FPS estimate for preview
                now = time.time()
                if prev_disp_time > 0:
                    fps_disp = 1.0 / max(1e-6, (now - prev_disp_time))
                prev_disp_time = now

                # Overlay text
                if self.recording:
                    cv2.putText(disp, "REC", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.putText(disp, f"FPS(prev): {fps_disp:4.1f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                cv2.putText(disp, f"Saved@ {TARGET_FPS} Hz", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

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
                        if PAD_TO_SQUARE:
                            depth_01 = pad_to_240x240(depth_01)
                            conf_01  = pad_to_240x240(conf_01)

                        # Cast to float16 to save space
                        self.depth_bufs.append(depth_01.astype(np.float16))
                        self.conf_bufs.append(conf_01.astype(np.float16))
                        self.frame_times.append(t)
                        self.last_saved_ts = t

        finally:
            print("Cleaning up...")
            self.close_camera()
            cv2.destroyAllWindows()
            print("Done.")


if __name__ == "__main__":
    os.makedirs(SAVE_ROOT, exist_ok=True)
    # get an argument for room/scene ID if desired
    scene_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    SCENE_ID = scene_id

    collector = SkeletonDatasetCollector()
    collector.run()
