#!/usr/bin/env python3
"""
Fall Detection Data Player - Basic Visualization Tool
Simple frame-by-frame playback of collected pose sequences.
"""

import cv2
import numpy as np
import json
import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

class FallDetectionPlayer:
    """Basic player for fall detection sequence data."""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.sequences = []
        self.current_sequence = None
        self.current_frame_idx = 0
        self.playing = False
        self.playback_speed = 1.0
        
        # Load available sequences
        self.load_sequences()
        
        print(f"[PLAYER] Initialized with {len(self.sequences)} sequences")
        if self.sequences:
            self.load_sequence(0)
    
    def load_sequences(self):
        """Find all available sequences in data directory."""
        if not self.data_dir.exists():
            print(f"[ERROR] Data directory not found: {self.data_dir}")
            return
        
        sequence_dirs = list(self.data_dir.glob("sequence_*"))
        sequence_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)  # Newest first
        
        for seq_dir in sequence_dirs:
            if (seq_dir / "metadata.json").exists():
                try:
                    with open(seq_dir / "metadata.json", 'r') as f:
                        metadata = json.load(f)
                    
                    sequence_info = {
                        "path": seq_dir,
                        "name": seq_dir.name,
                        "label": metadata.get("label", "UNKNOWN"),
                        "frame_count": metadata.get("total_frames", 0),
                        "duration": metadata.get("actual_duration", 0),
                        "fps": metadata.get("recording_performance", {}).get("actual_fps", 0),
                        "quality": metadata.get("sequence_quality", {})
                    }
                    self.sequences.append(sequence_info)
                    
                except Exception as e:
                    print(f"[WARNING] Failed to load sequence {seq_dir.name}: {e}")
    
    def load_sequence(self, sequence_idx: int) -> bool:
        """Load a specific sequence for playback."""
        if sequence_idx < 0 or sequence_idx >= len(self.sequences):
            return False
        
        seq_info = self.sequences[sequence_idx]
        seq_path = seq_info["path"]
        
        print(f"[LOADING] {seq_info['name']} - {seq_info['label']}")
        print(f"   Frames: {seq_info['frame_count']}, Duration: {seq_info['duration']:.1f}s, FPS: {seq_info['fps']:.1f}")
        
        # Load frames and pose data
        depth_frames = []
        confidence_frames = []
        pose_data = []
        
        try:
            # Load all frames
            for i in range(seq_info['frame_count']):
                # Load depth frame
                depth_path = seq_path / "depth_frames" / f"frame_{i:03d}.npy"
                if depth_path.exists():
                    depth_frames.append(np.load(depth_path))
                else:
                    print(f"[WARNING] Missing depth frame {i}")
                    continue
                
                # Load confidence frame
                conf_path = seq_path / "confidence_frames" / f"frame_{i:03d}.npy"
                if conf_path.exists():
                    confidence_frames.append(np.load(conf_path))
                else:
                    confidence_frames.append(np.zeros_like(depth_frames[-1]))
                
                # Load pose data
                pose_path = seq_path / "pose_coordinates" / f"frame_{i:03d}.json"
                if pose_path.exists():
                    with open(pose_path, 'r') as f:
                        pose_data.append(json.load(f))
                else:
                    # Create dummy pose data
                    pose_data.append({
                        "coordinates": [[-1, -1]] * 33,
                        "confidence_scores": [0.0] * 33,
                        "detected_keypoints": 0
                    })
            
            self.current_sequence = {
                "info": seq_info,
                "depth_frames": depth_frames,
                "confidence_frames": confidence_frames,
                "pose_data": pose_data,
                "frame_count": len(depth_frames)
            }
            
            self.current_frame_idx = 0
            self.playing = False
            
            print(f"[SUCCESS] Loaded {len(depth_frames)} frames")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load sequence: {e}")
            return False
    
    def get_current_frame(self) -> Optional[Tuple[np.ndarray, Dict]]:
        """Get current frame data for display."""
        if not self.current_sequence or self.current_frame_idx >= self.current_sequence["frame_count"]:
            return None
        
        depth_frame = self.current_sequence["depth_frames"][self.current_frame_idx]
        confidence_frame = self.current_sequence["confidence_frames"][self.current_frame_idx]
        pose_data = self.current_sequence["pose_data"][self.current_frame_idx]
        
        return (depth_frame, confidence_frame, pose_data)
    
    def draw_pose_landmarks(self, display_frame: np.ndarray, pose_data: Dict) -> np.ndarray:
        """Draw pose landmarks on frame."""
        coords = np.array(pose_data.get("coordinates", []))
        confidence_scores = np.array(pose_data.get("confidence_scores", []))
        
        if len(coords) == 0 or len(confidence_scores) == 0:
            return display_frame
        
        # Pose connections (simplified set)
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 7),      # Face
            (0, 4), (4, 5), (5, 6), (6, 8),      # Face
            (9, 10),                              # Ears
            (11, 12),                             # Shoulders
            (11, 13), (13, 15), (15, 17),        # Left arm
            (15, 19), (15, 21),                  # Left hand
            (12, 14), (14, 16), (16, 18),        # Right arm  
            (16, 20), (16, 22),                  # Right hand
            (11, 23), (12, 24), (23, 24),        # Torso
            (23, 25), (25, 27), (27, 29), (27, 31),  # Left leg
            (24, 26), (26, 28), (28, 30), (28, 32)   # Right leg
        ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if (start_idx < len(coords) and end_idx < len(coords) and
                coords[start_idx][0] != -1 and coords[end_idx][0] != -1):
                
                start_point = tuple(map(int, coords[start_idx]))
                end_point = tuple(map(int, coords[end_idx]))
                
                h, w = display_frame.shape[:2]
                if (0 <= start_point[0] < w and 0 <= start_point[1] < h and
                    0 <= end_point[0] < w and 0 <= end_point[1] < h):
                    
                    # Color based on confidence
                    avg_conf = (confidence_scores[start_idx] + confidence_scores[end_idx]) / 2
                    if avg_conf >= 0.3:
                        color = (0, 255, 255)  # Yellow for good confidence
                    else:
                        color = (0, 128, 255)  # Orange for lower confidence
                    
                    cv2.line(display_frame, start_point, end_point, color, 2)
        
        # Draw keypoints
        for i, ((x, y), confidence) in enumerate(zip(coords, confidence_scores)):
            if x != -1 and y != -1:
                x, y = int(x), int(y)
                if 0 <= x < display_frame.shape[1] and 0 <= y < display_frame.shape[0]:
                    
                    if confidence >= 0.3:
                        color = (0, 255, 0)  # Green for good confidence
                        radius = 4
                    else:
                        color = (128, 128, 128)  # Gray for low confidence
                        radius = 2
                    
                    cv2.circle(display_frame, (x, y), radius, color, -1)
                    cv2.circle(display_frame, (x, y), radius + 2, (255, 255, 255), 1)
        
        return display_frame
    
    def create_display_frame(self) -> Optional[np.ndarray]:
        """Create display frame with pose overlay."""
        frame_data = self.get_current_frame()
        if frame_data is None:
            return None
        
        depth_frame, confidence_frame, pose_data = frame_data
        
        # Convert depth to display format
        depth_normalized = np.clip(depth_frame / 4000.0, 0, 1)  # Assume 4m range
        depth_display = (depth_normalized * 255).astype(np.uint8)
        depth_display = cv2.cvtColor(depth_display, cv2.COLOR_GRAY2BGR)
        
        # Apply confidence mask (optional)
        if confidence_frame is not None:
            mask = confidence_frame >= 30  # Confidence threshold
            depth_display[~mask] = (0, 0, 0)
        
        # Draw pose
        display_frame = self.draw_pose_landmarks(depth_display, pose_data)
        
        # Scale up for visibility
        scale_factor = 3
        h, w = display_frame.shape[:2]
        scaled_frame = cv2.resize(display_frame, (w * scale_factor, h * scale_factor), 
                                 interpolation=cv2.INTER_NEAREST)
        
        # Add info overlay
        self.draw_info_overlay(scaled_frame, pose_data)
        
        return scaled_frame
    
    def draw_info_overlay(self, frame: np.ndarray, pose_data: Dict):
        """Draw information overlay on frame."""
        if not self.current_sequence:
            return
        
        info = self.current_sequence["info"]
        
        # Basic info
        y_pos = 30
        cv2.putText(frame, f"Sequence: {info['name']}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_pos += 25
        cv2.putText(frame, f"Label: {info['label']}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Frame info
        y_pos += 25
        frame_text = f"Frame: {self.current_frame_idx + 1}/{self.current_sequence['frame_count']}"
        cv2.putText(frame, frame_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Time info
        y_pos += 25
        if info['fps'] > 0:
            current_time = self.current_frame_idx / info['fps']
            time_text = f"Time: {current_time:.2f}s / {info['duration']:.2f}s"
        else:
            time_text = f"Time: N/A"
        cv2.putText(frame, time_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Pose info
        y_pos += 25
        detected_kp = pose_data.get("detected_keypoints", 0)
        avg_conf = pose_data.get("avg_confidence", 0)
        pose_text = f"Keypoints: {detected_kp}/33 (Conf: {avg_conf:.3f})"
        cv2.putText(frame, pose_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Controls
        y_pos = frame.shape[0] - 60
        controls_text = "SPACE: Play/Pause | LEFT/RIGHT: Step | 1-9: Speed | S: Select Sequence | Q: Quit"
        cv2.putText(frame, controls_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Status
        status_text = "PLAYING" if self.playing else "PAUSED"
        status_color = (0, 255, 0) if self.playing else (0, 0, 255)
        cv2.putText(frame, f"{status_text} (Speed: {self.playback_speed:.1f}x)", 
                   (frame.shape[1] - 200, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    
    def next_frame(self):
        """Advance to next frame."""
        if self.current_sequence and self.current_frame_idx < self.current_sequence["frame_count"] - 1:
            self.current_frame_idx += 1
        else:
            self.playing = False  # Stop at end
    
    def prev_frame(self):
        """Go to previous frame."""
        if self.current_sequence and self.current_frame_idx > 0:
            self.current_frame_idx -= 1
    
    def set_frame(self, frame_idx: int):
        """Jump to specific frame."""
        if self.current_sequence:
            self.current_frame_idx = max(0, min(frame_idx, self.current_sequence["frame_count"] - 1))
    
    def toggle_playback(self):
        """Toggle play/pause."""
        self.playing = not self.playing
    
    def select_sequence(self):
        """Show sequence selection."""
        print("\n[SEQUENCE SELECTION]")
        print("Available sequences:")
        for i, seq in enumerate(self.sequences):
            quality_score = seq['quality'].get('overall_quality_score', 0)
            print(f"  {i}: {seq['name']} - {seq['label']} "
                  f"({seq['frame_count']} frames, {seq['duration']:.1f}s, "
                  f"quality: {quality_score:.2f})")
        
        try:
            choice = input("Enter sequence number: ")
            seq_idx = int(choice)
            if 0 <= seq_idx < len(self.sequences):
                self.load_sequence(seq_idx)
            else:
                print("Invalid selection")
        except (ValueError, KeyboardInterrupt):
            print("Selection cancelled")
    
    def run(self):
        """Main player loop."""
        if not self.sequences:
            print("[ERROR] No sequences found to play")
            return
        
        print("\n[FALL DETECTION PLAYER]")
        print("Controls:")
        print("  SPACE - Play/Pause")
        print("  LEFT/RIGHT - Step frame")
        print("  1-9 - Playback speed")
        print("  S - Select sequence")
        print("  Q - Quit")
        print(f"\nLoaded: {self.current_sequence['info']['name']}")
        
        cv2.namedWindow("Fall Detection Player", cv2.WINDOW_AUTOSIZE)
        
        last_frame_time = time.time()
        
        try:
            while True:
                current_time = time.time()
                
                # Auto-advance frames when playing
                if self.playing:
                    if self.current_sequence and self.current_sequence["info"]["fps"] > 0:
                        frame_interval = (1.0 / self.current_sequence["info"]["fps"]) / self.playback_speed
                        if current_time - last_frame_time >= frame_interval:
                            self.next_frame()
                            last_frame_time = current_time
                
                # Create and show frame
                display_frame = self.create_display_frame()
                if display_frame is not None:
                    cv2.imshow("Fall Detection Player", display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord(' '):  # Space
                    self.toggle_playback()
                elif key == 83:  # Right arrow
                    self.next_frame()
                    self.playing = False
                elif key == 81:  # Left arrow
                    self.prev_frame()
                    self.playing = False
                elif key == ord('s'):
                    self.select_sequence()
                elif ord('1') <= key <= ord('9'):
                    self.playback_speed = float(key - ord('0'))
                    print(f"[INFO] Playback speed: {self.playback_speed:.1f}x")
                
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            cv2.destroyAllWindows()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Fall Detection Data Player")
    parser.add_argument("--data-dir", type=str, default="data/fall_sequences",
                       help="Directory containing sequence data")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"[ERROR] Data directory not found: {args.data_dir}")
        sys.exit(1)
    
    try:
        player = FallDetectionPlayer(args.data_dir)
        player.run()
    except Exception as e:
        print(f"[ERROR] Player failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()