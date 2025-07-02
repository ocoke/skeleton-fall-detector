#!/usr/bin/env python3
"""
Fall Detection Data Collector - Optimized with Confidence Filtering
Dynamic FPS detection, time-based recording, confidence-based pose filtering,
and comprehensive performance monitoring for fall detection training data.
"""

import cv2
import numpy as np
import argparse
import os
import sys
import json
import time
import threading
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from datetime import datetime
from collections import deque
import statistics

try:
    import tensorflow as tf
except ImportError:
    print("[ERROR] TensorFlow not available. Please install: pip install tensorflow")
    sys.exit(1)

try:
    import ArducamDepthCamera as ac
except ImportError:
    print("[ERROR] ArducamDepthCamera not available. Please install the ArducamToF SDK.")
    sys.exit(1)

class PerformanceMonitor:
    """Monitor and track system performance metrics."""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.processing_times = deque(maxlen=window_size)
        self.inference_times = deque(maxlen=window_size)
        self.last_frame_time = None
        self.last_process_start = None
        
    def mark_frame_start(self):
        """Mark the start of a new frame processing cycle."""
        current_time = time.time()
        if self.last_frame_time is not None:
            frame_interval = current_time - self.last_frame_time
            self.frame_times.append(frame_interval)
        self.last_frame_time = current_time
        self.last_process_start = current_time
        
    def mark_inference_start(self):
        """Mark the start of model inference."""
        self.inference_start = time.time()
        
    def mark_inference_end(self):
        """Mark the end of model inference."""
        if hasattr(self, 'inference_start'):
            inference_time = time.time() - self.inference_start
            self.inference_times.append(inference_time)
            
    def mark_frame_end(self):
        """Mark the end of frame processing."""
        if self.last_process_start is not None:
            processing_time = time.time() - self.last_process_start
            self.processing_times.append(processing_time)
    
    @property
    def current_fps(self) -> float:
        """Get current estimated FPS."""
        if len(self.frame_times) < 2:
            return 0.0
        avg_interval = statistics.mean(self.frame_times)
        return 1.0 / avg_interval if avg_interval > 0 else 0.0
    
    @property
    def stable_fps(self) -> float:
        """Get stable FPS estimate (excludes outliers)."""
        if len(self.frame_times) < 5:
            return self.current_fps
        
        # Remove outliers (beyond 2 standard deviations)
        intervals = list(self.frame_times)
        mean_interval = statistics.mean(intervals)
        std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0
        
        filtered_intervals = [
            interval for interval in intervals 
            if abs(interval - mean_interval) <= 2 * std_interval
        ]
        
        if not filtered_intervals:
            return self.current_fps
            
        avg_interval = statistics.mean(filtered_intervals)
        return 1.0 / avg_interval if avg_interval > 0 else 0.0
    
    @property
    def avg_inference_time(self) -> float:
        """Get average inference time in milliseconds."""
        if not self.inference_times:
            return 0.0
        return statistics.mean(self.inference_times) * 1000
    
    @property
    def fps_stability(self) -> float:
        """Get FPS stability score (0-1, higher is more stable)."""
        if len(self.frame_times) < 5:
            return 0.0
        
        intervals = list(self.frame_times)
        mean_interval = statistics.mean(intervals)
        std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0
        
        # Coefficient of variation (lower is more stable)
        cv = std_interval / mean_interval if mean_interval > 0 else 1.0
        
        # Convert to stability score (0-1)
        stability = max(0.0, 1.0 - cv * 2)  # Arbitrary scaling
        return min(1.0, stability)

class FallDetectionDataCollectorWithConfidence:
    """
    Fall detection data collector with confidence-based pose filtering.
    """
    
    def __init__(self, model_path: str, data_dir: str = "data/fall_sequences",
                 camera_range_mm: float = 4000.0, rotate_tof: bool = True, 
                 confidence_threshold: int = 30, output_res: Tuple[int, int] = (240, 240),
                 recording_duration: float = 3.0, min_fps_threshold: float = 10.0,
                 heatmap_confidence_threshold: float = 0.3):
        """
        Initialize the fall detection data collector with confidence filtering.
        
        Args:
            model_path: Path to the TensorFlow Lite pose model (.tflite file)
            data_dir: Directory to save collected sequences
            camera_range_mm: ToF camera range in millimeters
            rotate_tof: Whether to rotate ToF image 180 degrees
            confidence_threshold: ToF confidence threshold
            output_res: Model input/output resolution
            recording_duration: Duration of each sequence in seconds
            min_fps_threshold: Minimum FPS required for good quality recording
            heatmap_confidence_threshold: Minimum heatmap confidence to keep keypoints
        """
        self.model_path = model_path
        self.data_dir = Path(data_dir)
        self.camera_range_mm = camera_range_mm
        self.rotate_tof = rotate_tof
        self.confidence_threshold = confidence_threshold
        self.output_res = output_res
        self.recording_duration = recording_duration
        self.min_fps_threshold = min_fps_threshold
        self.heatmap_threshold = heatmap_confidence_threshold
        
        # Create data directory
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Performance monitoring
        self.perf_monitor = PerformanceMonitor()
        
        # Camera and model
        self.tof_cam = ac.ArducamCamera()
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        
        # Recording state
        self.recording_state = "IDLE"  # IDLE, COUNTDOWN, RECORDING
        self.recording_label = None    # "FALL" or "NOT_FALL"
        self.countdown_start = 0
        self.recording_start = 0
        self.sequence_counter = {"FALL": 0, "NOT_FALL": 0}
        
        # Dynamic recording buffers
        self.depth_buffer = []
        self.confidence_buffer = []
        self.pose_buffer = []
        self.timestamp_buffer = []
        
        # Quality thresholds
        self.min_keypoints_threshold = 15
        
        # Performance tracking
        self.total_sequences_collected = 0
        self.session_start_time = time.time()
        
        print(f"[SUCCESS] FallDetectionDataCollectorWithConfidence initialized")
        print(f"   Model path: {model_path}")
        print(f"   Data directory: {data_dir}")
        print(f"   Recording duration: {recording_duration}s")
        print(f"   Minimum FPS threshold: {min_fps_threshold}")
        print(f"   Heatmap confidence threshold: {heatmap_confidence_threshold}")
        print(f"   Dynamic FPS adaptation: ENABLED")
        print(f"   Confidence-based filtering: ENABLED")
    
    def initialize_camera(self) -> bool:
        """Initialize the ToF camera."""
        print("[LOG] Initializing ToF camera...")
        
        try:
            ret_open = self.tof_cam.open(ac.Connection.CSI, 0)
            if ret_open != 0:
                print(f"[ERROR] Failed to open ToF camera (error code: {ret_open})")
                return False
            
            desired_range_mm = int(self.camera_range_mm)
            self.tof_cam.setControl(ac.Control.RANGE, desired_range_mm)
            current_range = self.tof_cam.getControl(ac.Control.RANGE)
            print(f"[SUCCESS] ToF camera initialized with range: {current_range}mm")
            
            ret_start = self.tof_cam.start(ac.FrameType.DEPTH)
            if ret_start != 0:
                self.tof_cam.close()
                print(f"[ERROR] Failed to start ToF camera depth stream (error code: {ret_start})")
                return False
            
            print("[SUCCESS] ToF camera depth stream started")
            return True
            
        except Exception as e:
            print(f"[ERROR] ToF camera initialization failed: {e}")
            return False
    
    def load_model(self) -> bool:
        """Load the TensorFlow Lite pose estimation model."""
        print(f"[LOG] Loading TFLite model from {self.model_path}...")
        
        if not os.path.exists(self.model_path):
            print(f"[ERROR] Model file not found: {self.model_path}")
            return False
        
        try:
            self.interpreter = tf.lite.Interpreter(
                model_path=self.model_path,
                num_threads=4  # Multi-threading enabled
            )
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            print("[SUCCESS] TFLite model loaded successfully")
            print(f"   Input shape: {self.input_details[0]['shape']}")
            print(f"   Input dtype: {self.input_details[0]['dtype']}")
            print(f"   Output shape: {self.output_details[0]['shape']}")
            print(f"   Output dtype: {self.output_details[0]['dtype']}")
            print(f"   Multi-threading: 4 cores")
            
            # Check quantization status
            if self.input_details[0]['dtype'] == np.float32 and self.output_details[0]['dtype'] == np.float32:
                print("   Quantization: Hybrid (float32 I/O, int8 internal)")
            elif self.input_details[0]['dtype'] == np.int8 and self.output_details[0]['dtype'] == np.int8:
                print("   Quantization: Full int8")
            else:
                print("   Quantization: Float32")
                
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load TFLite model: {e}")
            return False
    
    def capture_tof_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Capture depth and confidence data from ToF camera."""
        try:
            frame_data = self.tof_cam.requestFrame(200)
            if frame_data is None:
                return None, None
            
            if not isinstance(frame_data, ac.DepthData):
                self.tof_cam.releaseFrame(frame_data)
                return None, None
            
            depth_buf = frame_data.depth_data
            confidence_buf = frame_data.confidence_data
            
            if depth_buf is None or depth_buf.size == 0:
                self.tof_cam.releaseFrame(frame_data)
                return None, None
            
            depth_copy = depth_buf.copy()
            confidence_copy = confidence_buf.copy() if confidence_buf is not None else None
            
            self.tof_cam.releaseFrame(frame_data)
            return depth_copy, confidence_copy
            
        except Exception as e:
            print(f"[WARNING] ToF frame capture failed: {e}")
            return None, None
    
    def preprocess_input(self, depth_buf: np.ndarray, confidence_buf: np.ndarray) -> np.ndarray:
        """Preprocess ToF data for TFLite model input."""
        if self.rotate_tof:
            depth_buf = cv2.rotate(depth_buf, cv2.ROTATE_180)
            confidence_buf = cv2.rotate(confidence_buf, cv2.ROTATE_180)
        
        depth_normalized = np.clip(depth_buf / self.camera_range_mm, 0, 1)
        confidence_normalized = np.clip(confidence_buf / 255.0, 0, 1)
        
        # Pad to square
        h, w = depth_normalized.shape
        pad_left = (self.output_res[1] - w) // 2
        pad_right = self.output_res[1] - w - pad_left
        pad_top = (self.output_res[0] - h) // 2
        pad_bottom = self.output_res[0] - h - pad_top
        
        depth_padded = np.pad(depth_normalized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
        confidence_padded = np.pad(confidence_normalized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
        
        input_array = np.stack([depth_padded, confidence_padded], axis=0)
        
        # Handle input format
        actual_input_shape = self.input_details[0]['shape']
        if len(actual_input_shape) == 4:
            if actual_input_shape[1] == 2:  # NCHW
                input_array = input_array[np.newaxis, :, :, :]
            elif actual_input_shape[3] == 2:  # NHWC
                input_array = np.transpose(input_array, (1, 2, 0))
                input_array = input_array[np.newaxis, :, :, :]
        
        input_dtype = self.input_details[0]['dtype']
        input_array = input_array.astype(input_dtype)
        
        return input_array
    
    def predict(self, input_array: np.ndarray) -> np.ndarray:
        """Run inference using TensorFlow Lite model."""
        self.perf_monitor.mark_inference_start()
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_array)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        self.perf_monitor.mark_inference_end()
        return output_data
    
    def get_coords_with_confidence_filtering(self, heatmaps: np.ndarray, 
                                           confidence_threshold: float = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract keypoint coordinates with confidence-based filtering.
        
        Args:
            heatmaps: Model output heatmaps [33, H, W] or [H, W, 33]
            confidence_threshold: Minimum confidence to keep a keypoint (uses self.heatmap_threshold if None)
            
        Returns:
            tuple: (all_coords, filtered_coords, confidence_scores)
        """
        if confidence_threshold is None:
            confidence_threshold = self.heatmap_threshold
            
        if len(heatmaps.shape) == 4:
            heatmaps = heatmaps[0]
        
        # Handle different tensor formats
        if heatmaps.shape[0] == 33:  # CHW format
            num_keypoints, height, width = heatmaps.shape
        elif heatmaps.shape[2] == 33:  # HWC format
            heatmaps = np.transpose(heatmaps, (2, 0, 1))
            num_keypoints, height, width = heatmaps.shape
        else:
            raise ValueError(f"Unexpected heatmaps shape: {heatmaps.shape}")
        
        # Extract coordinates and confidence scores
        all_coords = np.zeros((num_keypoints, 2), dtype=np.int32)
        confidence_scores = np.zeros(num_keypoints, dtype=np.float32)
        filtered_coords = []
        
        for i in range(num_keypoints):
            heatmap = heatmaps[i, :, :]
            
            # Find peak location
            max_index = np.argmax(heatmap)
            y = max_index // width
            x = max_index % width
            
            # Get confidence (peak value)
            confidence = heatmap.flat[max_index]
            
            # Store raw data
            all_coords[i] = [x, y]
            confidence_scores[i] = confidence
            
            # Apply confidence filtering
            if confidence >= confidence_threshold:
                filtered_coords.append([x, y])
            else:
                filtered_coords.append([-1, -1])  # Invalid marker
        
        filtered_coords = np.array(filtered_coords, dtype=np.int32)
        
        return all_coords, filtered_coords, confidence_scores
    
    def handle_recording_state(self, current_time: float):
        """Handle recording state machine with dynamic timing."""
        if self.recording_state == "COUNTDOWN":
            elapsed = current_time - self.countdown_start
            if elapsed >= 1.0:  # 1 second countdown finished
                self.recording_state = "RECORDING"
                self.recording_start = current_time
                print(f"[RECORDING] Starting {self.recording_label} sequence...")
                print(f"   Target FPS: {self.perf_monitor.stable_fps:.1f} (auto-detected)")
                print(f"   Confidence threshold: {self.heatmap_threshold}")
                # Clear buffers
                self.depth_buffer.clear()
                self.confidence_buffer.clear()
                self.pose_buffer.clear()
                self.timestamp_buffer.clear()
        
        elif self.recording_state == "RECORDING":
            elapsed = current_time - self.recording_start
            if elapsed >= self.recording_duration:
                # Recording finished, check quality and save
                actual_fps = len(self.depth_buffer) / self.recording_duration
                print(f"[INFO] Recording completed: {len(self.depth_buffer)} frames in {elapsed:.2f}s")
                print(f"   Actual FPS: {actual_fps:.1f}")
                
                # Quality check
                if actual_fps < self.min_fps_threshold:
                    print(f"[WARNING] Low FPS detected ({actual_fps:.1f} < {self.min_fps_threshold})")
                    print("   Sequence may be of poor quality for training")
                
                self.save_sequence()
                self.recording_state = "IDLE"
                print(f"[SUCCESS] {self.recording_label} sequence completed!")
    
    def add_frame_to_buffer(self, depth_buf: np.ndarray, confidence_buf: np.ndarray, 
                           coords: np.ndarray, confidence_scores: np.ndarray, timestamp: float):
        """Enhanced frame buffer with detailed confidence metrics."""
        if self.recording_state == "RECORDING":
            elapsed = timestamp - self.recording_start
            
            # Only record frames within the time window
            if elapsed <= self.recording_duration:
                self.depth_buffer.append(depth_buf.copy())
                self.confidence_buffer.append(confidence_buf.copy())
                
                # Enhanced pose data with confidence analysis
                valid_keypoints = coords[confidence_scores >= self.heatmap_threshold]
                invalid_keypoints = np.sum(coords[:, 0] == -1)  # Count [-1, -1] markers
                valid_confidences = confidence_scores[confidence_scores >= self.heatmap_threshold]
                
                pose_data = {
                    "coordinates": coords.tolist(),
                    "confidence_scores": confidence_scores.tolist(),
                    "detected_keypoints": int(np.sum(confidence_scores >= self.heatmap_threshold)),
                    "invalid_keypoints": int(invalid_keypoints),
                    "total_keypoints": len(confidence_scores),
                    "avg_confidence": float(np.mean(valid_confidences)) if len(valid_confidences) > 0 else 0.0,
                    "max_confidence": float(np.max(confidence_scores)),
                    "min_confidence": float(np.min(confidence_scores)),
                    "confidence_std": float(np.std(confidence_scores)),
                    "valid_confidence_std": float(np.std(valid_confidences)) if len(valid_confidences) > 1 else 0.0,
                    "timestamp_offset": elapsed,
                    "frame_quality_score": float(np.mean(valid_confidences)) if len(valid_confidences) > 0 else 0.0,
                    "keypoint_detection_rate": float(len(valid_confidences) / len(confidence_scores))
                }
                self.pose_buffer.append(pose_data)
                self.timestamp_buffer.append(timestamp)
    
    def save_sequence(self):
        """Save recorded sequence to disk with comprehensive confidence-based metadata."""
        if len(self.depth_buffer) == 0:
            print("[ERROR] No frames to save!")
            return
        
        # Generate sequence ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sequence_id = f"sequence_{self.sequence_counter[self.recording_label]:03d}_{self.recording_label}_{timestamp}"
        sequence_dir = self.data_dir / sequence_id
        
        # Create directories
        sequence_dir.mkdir(parents=True, exist_ok=True)
        (sequence_dir / "depth_frames").mkdir(exist_ok=True)
        (sequence_dir / "confidence_frames").mkdir(exist_ok=True)
        (sequence_dir / "pose_coordinates").mkdir(exist_ok=True)
        
        print(f"[LOG] Saving sequence to {sequence_dir}")
        
        try:
            # Save frames
            for i, (depth, confidence, pose, timestamp) in enumerate(zip(
                self.depth_buffer, self.confidence_buffer, self.pose_buffer, self.timestamp_buffer
            )):
                # Save depth and confidence as numpy arrays
                np.save(sequence_dir / "depth_frames" / f"frame_{i:03d}.npy", depth)
                np.save(sequence_dir / "confidence_frames" / f"frame_{i:03d}.npy", confidence)
                
                # Save pose coordinates as JSON
                pose["frame_index"] = i
                pose["absolute_timestamp"] = timestamp
                with open(sequence_dir / "pose_coordinates" / f"frame_{i:03d}.json", 'w') as f:
                    json.dump(pose, f, indent=2)
            
            # Calculate comprehensive sequence quality metrics
            all_detected_keypoints = [frame["detected_keypoints"] for frame in self.pose_buffer]
            all_avg_confidences = [frame["avg_confidence"] for frame in self.pose_buffer if frame["avg_confidence"] > 0]
            all_detection_rates = [frame["keypoint_detection_rate"] for frame in self.pose_buffer]
            
            # Sequence-level statistics
            total_keypoints = sum(all_detected_keypoints)
            avg_keypoints = total_keypoints / len(self.pose_buffer)
            min_keypoints = min(all_detected_keypoints)
            max_keypoints = max(all_detected_keypoints)
            keypoint_consistency = 1.0 - (max_keypoints - min_keypoints) / 33.0
            
            avg_confidence = np.mean(all_avg_confidences) if all_avg_confidences else 0.0
            avg_detection_rate = np.mean(all_detection_rates)
            detection_rate_std = np.std(all_detection_rates)
            
            # Performance metrics
            actual_fps = len(self.depth_buffer) / self.recording_duration
            
            # Enhanced metadata with confidence analysis
            metadata = {
                "sequence_id": sequence_id,
                "label": self.recording_label,
                "timestamp_start": datetime.fromtimestamp(self.timestamp_buffer[0]).isoformat(),
                "timestamp_end": datetime.fromtimestamp(self.timestamp_buffer[-1]).isoformat(),
                "total_frames": len(self.depth_buffer),
                "actual_duration": self.timestamp_buffer[-1] - self.timestamp_buffer[0],
                "target_duration": self.recording_duration,
                "recording_performance": {
                    "actual_fps": float(actual_fps),
                    "system_fps_during_recording": float(self.perf_monitor.stable_fps),
                    "fps_stability": float(self.perf_monitor.fps_stability),
                    "avg_inference_time_ms": float(self.perf_monitor.avg_inference_time),
                    "fps_meets_threshold": actual_fps >= self.min_fps_threshold
                },
                "camera_settings": {
                    "tof_range_mm": self.camera_range_mm,
                    "confidence_threshold": self.confidence_threshold,
                    "rotation_applied": self.rotate_tof,
                    "output_resolution": self.output_res
                },
                "pose_confidence_settings": {
                    "heatmap_confidence_threshold": self.heatmap_threshold,
                    "min_keypoints_threshold": self.min_keypoints_threshold
                },
                "sequence_quality": {
                    "avg_detected_keypoints": float(avg_keypoints),
                    "min_detected_keypoints": int(min_keypoints),
                    "max_detected_keypoints": int(max_keypoints),
                    "keypoint_consistency": float(keypoint_consistency),
                    "avg_pose_confidence": float(avg_confidence),
                    "avg_detection_rate": float(avg_detection_rate),
                    "detection_rate_std": float(detection_rate_std),
                    "frames_with_good_pose": int(sum(1 for kp in all_detected_keypoints if kp >= self.min_keypoints_threshold)),
                    "good_pose_percentage": float(sum(1 for kp in all_detected_keypoints if kp >= self.min_keypoints_threshold) / len(all_detected_keypoints) * 100),
                    "overall_quality_score": float(min(avg_keypoints / 33.0, keypoint_consistency, avg_confidence if avg_confidence > 0 else 0.5)),
                    "quality_meets_threshold": avg_keypoints >= self.min_keypoints_threshold
                },
                "confidence_analysis": {
                    "frames_analyzed": len(self.pose_buffer),
                    "per_frame_stats": {
                        "avg_confidences": all_avg_confidences,
                        "detected_keypoints": all_detected_keypoints,
                        "detection_rates": all_detection_rates
                    },
                    "sequence_confidence_distribution": {
                        "mean": float(avg_confidence),
                        "std": float(np.std(all_avg_confidences)) if len(all_avg_confidences) > 1 else 0.0,
                        "min": float(min(all_avg_confidences)) if all_avg_confidences else 0.0,
                        "max": float(max(all_avg_confidences)) if all_avg_confidences else 0.0
                    }
                },
                "temporal_analysis": {
                    "frame_intervals": [
                        self.timestamp_buffer[i+1] - self.timestamp_buffer[i] 
                        for i in range(len(self.timestamp_buffer)-1)
                    ],
                    "avg_frame_interval": float(np.mean([
                        self.timestamp_buffer[i+1] - self.timestamp_buffer[i] 
                        for i in range(len(self.timestamp_buffer)-1)
                    ])),
                    "frame_timing_consistency": float(1.0 - np.std([
                        self.timestamp_buffer[i+1] - self.timestamp_buffer[i] 
                        for i in range(len(self.timestamp_buffer)-1)
                    ]) if len(self.timestamp_buffer) > 1 else 0.0)
                }
            }
            
            with open(sequence_dir / "metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Update counters
            self.sequence_counter[self.recording_label] += 1
            self.total_sequences_collected += 1
            
            print(f"[SUCCESS] Saved {len(self.depth_buffer)} frames")
            print(f"   Quality: {avg_keypoints:.1f}/33 keypoints avg, {avg_confidence:.3f} confidence")
            print(f"   Detection: {avg_detection_rate*100:.1f}% rate, {detection_rate_std:.3f} std")
            print(f"   Performance: {actual_fps:.1f} FPS, stability: {self.perf_monitor.fps_stability:.2f}")
            print(f"   Good poses: {sum(1 for kp in all_detected_keypoints if kp >= self.min_keypoints_threshold)}/{len(all_detected_keypoints)} frames")
            
            # Quality warnings
            if avg_keypoints < self.min_keypoints_threshold:
                print(f"[WARNING] Low quality sequence: only {avg_keypoints:.1f} keypoints detected on average")
            if actual_fps < self.min_fps_threshold:
                print(f"[WARNING] Low FPS recording: {actual_fps:.1f} < {self.min_fps_threshold}")
            if keypoint_consistency < 0.7:
                print(f"[WARNING] Inconsistent pose detection across frames")
            if avg_detection_rate < 0.5:
                print(f"[WARNING] Low keypoint detection rate: {avg_detection_rate*100:.1f}%")
        
        except Exception as e:
            print(f"[ERROR] Failed to save sequence: {e}")
            import traceback
            traceback.print_exc()
    
    def delete_last_sequence(self):
        """Delete the most recently saved sequence."""
        sequence_dirs = list(self.data_dir.glob("sequence_*"))
        if not sequence_dirs:
            print("[WARNING] No sequences to delete")
            return
        
        latest_sequence = max(sequence_dirs, key=lambda p: p.stat().st_mtime)
        
        try:
            import shutil
            shutil.rmtree(latest_sequence)
            
            # Update counter
            if "FALL" in latest_sequence.name:
                self.sequence_counter["FALL"] = max(0, self.sequence_counter["FALL"] - 1)
            elif "NOT_FALL" in latest_sequence.name:
                self.sequence_counter["NOT_FALL"] = max(0, self.sequence_counter["NOT_FALL"] - 1)
            
            self.total_sequences_collected = max(0, self.total_sequences_collected - 1)
            print(f"[SUCCESS] Deleted sequence: {latest_sequence.name}")
            
        except Exception as e:
            print(f"[ERROR] Failed to delete sequence: {e}")
    
    def get_session_statistics(self) -> Dict:
        """Get comprehensive session statistics."""
        session_duration = time.time() - self.session_start_time
        return {
            "session_duration_minutes": session_duration / 60,
            "total_sequences": self.total_sequences_collected,
            "fall_sequences": self.sequence_counter["FALL"],
            "not_fall_sequences": self.sequence_counter["NOT_FALL"],
            "avg_fps": self.perf_monitor.stable_fps,
            "fps_stability": self.perf_monitor.fps_stability,
            "avg_inference_time_ms": self.perf_monitor.avg_inference_time,
            "performance_grade": self._calculate_performance_grade(),
            "confidence_threshold": self.heatmap_threshold
        }
    
    def _calculate_performance_grade(self) -> str:
        """Calculate overall system performance grade."""
        fps = self.perf_monitor.stable_fps
        stability = self.perf_monitor.fps_stability
        
        if fps >= 25 and stability >= 0.8:
            return "EXCELLENT"
        elif fps >= 20 and stability >= 0.6:
            return "GOOD"
        elif fps >= 15 and stability >= 0.4:
            return "FAIR"
        else:
            return "POOR"
    
    def draw_pose_landmarks(self, display_frame: np.ndarray, coords: np.ndarray, 
                           confidence_scores: np.ndarray) -> np.ndarray:
        """Enhanced pose drawing with confidence-based coloring."""
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27), (27, 29), (27, 31), (24, 26), (26, 28), 
            (28, 30), (28, 32)
        ]
        
        # Draw connections only between valid keypoints
        for start_idx, end_idx in connections:
            if (start_idx < len(coords) and end_idx < len(coords) and
                coords[start_idx][0] != -1 and coords[end_idx][0] != -1):  # Both valid
                
                start_point = tuple(coords[start_idx])
                end_point = tuple(coords[end_idx])
                
                h, w = display_frame.shape[:2]
                if (0 <= start_point[0] < w and 0 <= start_point[1] < h and
                    0 <= end_point[0] < w and 0 <= end_point[1] < h):
                    
                    # Color based on average confidence of the two keypoints
                    avg_conf = (confidence_scores[start_idx] + confidence_scores[end_idx]) / 2
                    if avg_conf >= self.heatmap_threshold:
                        color = (0, 255, 255)  # Yellow for high confidence
                        thickness = 2
                    else:
                        color = (0, 128, 255)  # Orange for medium confidence
                        thickness = 1
                    
                    cv2.line(display_frame, start_point, end_point, color, thickness)
        
        # Draw keypoints with confidence-based coloring
        for i, ((x, y), confidence) in enumerate(zip(coords, confidence_scores)):
            if x != -1 and y != -1:  # Valid keypoint
                if 0 <= x < display_frame.shape[1] and 0 <= y < display_frame.shape[0]:
                    # Color intensity based on confidence
                    if confidence >= self.heatmap_threshold:
                        color_intensity = int(255 * min(confidence / 1.0, 1.0))
                        color = (0, color_intensity, 255 - color_intensity)  # Green to red gradient
                        radius = 4
                        border_color = (255, 255, 255)
                    else:
                        color = (128, 128, 128)  # Gray for low confidence
                        radius = 2
                        border_color = (200, 200, 200)
                    
                    cv2.circle(display_frame, (x, y), radius, color, -1)
                    cv2.circle(display_frame, (x, y), radius + 2, border_color, 1)
                    
                    # Show confidence score for debugging (only for high confidence)
                    if confidence >= self.heatmap_threshold and confidence >= 0.5:
                        cv2.putText(display_frame, f"{confidence:.2f}", 
                                  (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return display_frame
    
    def draw_recording_overlay(self, frame: np.ndarray, current_time: float, 
                             detected_keypoints: int, avg_confidence: float) -> np.ndarray:
        """Draw enhanced recording state overlay with confidence info."""
        h, w = frame.shape[:2]
        
        if self.recording_state == "COUNTDOWN":
            elapsed = current_time - self.countdown_start
            remaining = max(0, 1.0 - elapsed)
            
            # Enhanced countdown with confidence info
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 120), (0, 100, 200), -1)
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            countdown_text = f"GET READY: {remaining:.1f}s"
            cv2.putText(frame, countdown_text, (10, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            fps_text = f"System FPS: {self.perf_monitor.stable_fps:.1f}"
            cv2.putText(frame, fps_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            conf_text = f"Confidence: {self.heatmap_threshold} | Keypoints: {detected_keypoints}/33"
            cv2.putText(frame, conf_text, (10, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        elif self.recording_state == "RECORDING":
            elapsed = current_time - self.recording_start
            remaining = max(0, self.recording_duration - elapsed)
            progress = elapsed / self.recording_duration
            
            # Enhanced recording indicator
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 200), -1)
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            # Recording text
            record_text = f"RECORDING {self.recording_label}: {remaining:.1f}s"
            cv2.putText(frame, record_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            
            # Progress bar
            bar_width = w - 20
            bar_height = 15
            bar_x, bar_y = 10, 50
            
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                         (255, 255, 255), 2)
            cv2.rectangle(frame, (bar_x, bar_y), 
                         (bar_x + int(bar_width * progress), bar_y + bar_height), 
                         (0, 255, 0), -1)
            
            # Frame count and quality info
            frame_text = f"Frames: {len(self.depth_buffer)} | FPS: {self.perf_monitor.current_fps:.1f}"
            cv2.putText(frame, frame_text, (10, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Confidence and detection info
            conf_text = f"Keypoints: {detected_keypoints}/33 | Conf: {avg_confidence:.3f}"
            cv2.putText(frame, conf_text, (10, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Quality indicator
            quality_color = (0, 255, 0) if detected_keypoints >= self.min_keypoints_threshold else (0, 0, 255)
            quality_text = "GOOD" if detected_keypoints >= self.min_keypoints_threshold else "POOR"
            
            cv2.putText(frame, f"Quality: {quality_text}", (10, 125), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, quality_color, 2)
        
        return frame
    
    def run(self):
        """Main execution loop with enhanced confidence-based monitoring."""
        print("Starting Fall Detection Data Collector - With Confidence Filtering")
        print("=" * 80)
        
        if not self.initialize_camera():
            return
        
        if not self.load_model():
            return
        
        # Setup display windows
        cv2.namedWindow("Fall Detection Data Collector [CONFIDENCE]", cv2.WINDOW_AUTOSIZE)
        
        print("\nInstructions:")
        print("   'f' - Record FALL sequence (1s countdown + 3s recording)")
        print("   'n' - Record NOT_FALL sequence (1s countdown + 3s recording)")
        print("   'd' - Delete last recorded sequence")
        print("   's' - Show session statistics")
        print("   '+' - Increase confidence threshold by 0.05")
        print("   '-' - Decrease confidence threshold by 0.05")
        print("   'q' - Quit")
        print("\nSystem Info:")
        print(f"   Recording duration: {self.recording_duration}s")
        print(f"   Minimum FPS threshold: {self.min_fps_threshold}")
        print(f"   Quality threshold: {self.min_keypoints_threshold} keypoints minimum")
        print(f"   Confidence threshold: {self.heatmap_threshold}")
        print(f"   Dynamic FPS adaptation: ENABLED")
        print(f"   Confidence filtering: ENABLED")
        print("\nMonitoring system performance and pose confidence...")
        
        # Performance monitoring initialization
        frame_count = 0
        
        try:
            while True:
                self.perf_monitor.mark_frame_start()
                current_time = time.time()
                
                # Handle recording state
                self.handle_recording_state(current_time)
                
                # Capture ToF frame
                depth_buf, confidence_buf = self.capture_tof_frame()
                if depth_buf is None or confidence_buf is None:
                    continue
                
                # Preprocess and predict
                input_array = self.preprocess_input(depth_buf, confidence_buf)
                predicted_logits = self.predict(input_array)
                predicted_heatmaps = 1.0 / (1.0 + np.exp(-predicted_logits))
                
                # Extract coordinates with confidence filtering
                all_coords, filtered_coords, confidence_scores = self.get_coords_with_confidence_filtering(
                    predicted_heatmaps, self.heatmap_threshold
                )
                
                # Calculate quality metrics
                detected_keypoints = np.sum(confidence_scores >= self.heatmap_threshold)
                valid_confidences = confidence_scores[confidence_scores >= self.heatmap_threshold]
                avg_confidence = np.mean(valid_confidences) if len(valid_confidences) > 0 else 0.0
                
                # Add frame to buffer if recording (use filtered coordinates)
                self.add_frame_to_buffer(depth_buf, confidence_buf, 
                                       filtered_coords, confidence_scores, current_time)
                
                # Create display frame
                depth_display = depth_buf.copy()
                if self.rotate_tof:
                    depth_display = cv2.rotate(depth_display, cv2.ROTATE_180)
                
                confidence_display = confidence_buf.copy()
                if self.rotate_tof:
                    confidence_display = cv2.rotate(confidence_display, cv2.ROTATE_180)
                
                # Normalize and convert depth for display
                depth_normalized = np.clip(depth_display / self.camera_range_mm, 0, 1)
                depth_display_img = (depth_normalized * 255).astype(np.uint8)
                depth_display_img = cv2.cvtColor(depth_display_img, cv2.COLOR_GRAY2BGR)
                
                # Apply confidence mask
                mask = confidence_display >= self.confidence_threshold
                depth_display_img[~mask] = (0, 0, 0)
                
                # Pad to match model output resolution for pose overlay
                h, w = depth_display_img.shape[:2]
                pad_left = (self.output_res[1] - w) // 2
                pad_right = self.output_res[1] - w - pad_left
                pad_top = (self.output_res[0] - h) // 2
                pad_bottom = self.output_res[0] - h - pad_top
                
                display_frame = cv2.copyMakeBorder(depth_display_img, pad_top, pad_bottom, 
                                                  pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                
                # Draw pose landmarks with confidence coloring
                display_frame = self.draw_pose_landmarks(display_frame, filtered_coords, confidence_scores)
                
                # Draw recording overlay with confidence info
                display_frame = self.draw_recording_overlay(display_frame, current_time, 
                                                          detected_keypoints, avg_confidence)
                
                # Enhanced status information
                cv2.putText(display_frame, f"FPS: {self.perf_monitor.current_fps:.1f} (Stable: {self.perf_monitor.stable_fps:.1f})", 
                           (10, display_frame.shape[0] - 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Inference: {self.perf_monitor.avg_inference_time:.1f}ms", 
                           (10, display_frame.shape[0] - 115),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Keypoints: {detected_keypoints}/33 (Conf: {avg_confidence:.3f})", 
                           (10, display_frame.shape[0] - 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Threshold: {self.heatmap_threshold:.2f} | FALL: {self.sequence_counter['FALL']}, NOT_FALL: {self.sequence_counter['NOT_FALL']}", 
                           (10, display_frame.shape[0] - 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Quality and performance indicators
                quality_color = (0, 255, 0) if detected_keypoints >= self.min_keypoints_threshold else (0, 0, 255)
                quality_text = "GOOD" if detected_keypoints >= self.min_keypoints_threshold else "POOR"
                
                perf_grade = self._calculate_performance_grade()
                perf_color = {
                    "EXCELLENT": (0, 255, 0),
                    "GOOD": (0, 200, 255), 
                    "FAIR": (0, 255, 255),
                    "POOR": (0, 0, 255)
                }.get(perf_grade, (255, 255, 255))
                
                cv2.putText(display_frame, f"Quality: {quality_text}", 
                           (display_frame.shape[1] - 200, display_frame.shape[0] - 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, quality_color, 2)
                cv2.putText(display_frame, f"Performance: {perf_grade}", 
                           (display_frame.shape[1] - 200, display_frame.shape[0] - 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, perf_color, 2)
                
                # Confidence threshold indicator
                cv2.putText(display_frame, f"Conf Threshold: {self.heatmap_threshold:.2f}", 
                           (display_frame.shape[1] - 200, display_frame.shape[0] - 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                # FPS warning
                if self.perf_monitor.stable_fps < self.min_fps_threshold:
                    cv2.putText(display_frame, "WARNING: LOW FPS", 
                               (display_frame.shape[1] // 2 - 100, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                display_scale = 3
                scaled_width = display_frame.shape[1] * display_scale
                scaled_height = display_frame.shape[0] * display_scale
                display_frame_scaled = cv2.resize(display_frame, (scaled_width, scaled_height), interpolation=cv2.INTER_NEAREST)
                
                cv2.imshow("Fall Detection Data Collector [CONFIDENCE]", display_frame_scaled)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quitting...")
                    break
                elif key == ord('f') and self.recording_state == "IDLE":
                    print("[LOG] Starting FALL sequence countdown...")
                    self.recording_state = "COUNTDOWN"
                    self.recording_label = "FALL"
                    self.countdown_start = current_time
                elif key == ord('n') and self.recording_state == "IDLE":
                    print("[LOG] Starting NOT_FALL sequence countdown...")
                    self.recording_state = "COUNTDOWN"
                    self.recording_label = "NOT_FALL"
                    self.countdown_start = current_time
                elif key == ord('d') and self.recording_state == "IDLE":
                    self.delete_last_sequence()
                elif key == ord('+') or key == ord('='):
                    # Increase confidence threshold
                    self.heatmap_threshold = min(1.0, self.heatmap_threshold + 0.05)
                    print(f"[INFO] Confidence threshold increased to {self.heatmap_threshold:.2f}")
                elif key == ord('-') or key == ord('_'):
                    # Decrease confidence threshold
                    self.heatmap_threshold = max(0.0, self.heatmap_threshold - 0.05)
                    print(f"[INFO] Confidence threshold decreased to {self.heatmap_threshold:.2f}")
                elif key == ord('s'):
                    # Show session statistics
                    stats = self.get_session_statistics()
                    print(f"\n[SESSION STATISTICS]")
                    print(f"   Session duration: {stats['session_duration_minutes']:.1f} minutes")
                    print(f"   Total sequences: {stats['total_sequences']}")
                    print(f"   FALL sequences: {stats['fall_sequences']}")
                    print(f"   NOT_FALL sequences: {stats['not_fall_sequences']}")
                    print(f"   Average FPS: {stats['avg_fps']:.1f}")
                    print(f"   FPS stability: {stats['fps_stability']:.2f}")
                    print(f"   Average inference time: {stats['avg_inference_time_ms']:.1f}ms")
                    print(f"   Performance grade: {stats['performance_grade']}")
                    print(f"   Current confidence threshold: {stats['confidence_threshold']:.2f}")
                    print(f"   Current keypoint detection: {detected_keypoints}/33 ({avg_confidence:.3f} avg conf)")
                
                self.perf_monitor.mark_frame_end()
                frame_count += 1
                
                # Periodic performance logging
                if frame_count % 300 == 0:  # Every ~10 seconds at 30fps
                    print(f"[PERFORMANCE] FPS: {self.perf_monitor.stable_fps:.1f}, "
                          f"Stability: {self.perf_monitor.fps_stability:.2f}, "
                          f"Grade: {self._calculate_performance_grade()}, "
                          f"Keypoints: {detected_keypoints}/33")
                
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources and show final statistics."""
        print("\n[LOG] Cleaning up...")
        
        if self.tof_cam:
            try:
                self.tof_cam.stop()
                self.tof_cam.close()
                print("[LOG] ToF camera closed")
            except:
                pass
        
        cv2.destroyAllWindows()
        
        # Final session statistics
        final_stats = self.get_session_statistics()
        print(f"\n[FINAL SESSION STATISTICS]")
        print(f"   Session duration: {final_stats['session_duration_minutes']:.1f} minutes")
        print(f"   Total sequences collected: {final_stats['total_sequences']}")
        print(f"   FALL sequences: {final_stats['fall_sequences']}")
        print(f"   NOT_FALL sequences: {final_stats['not_fall_sequences']}")
        print(f"   Average system FPS: {final_stats['avg_fps']:.1f}")
        print(f"   System performance grade: {final_stats['performance_grade']}")
        print(f"   Final confidence threshold: {final_stats['confidence_threshold']:.2f}")
        print(f"   Data saved to: {self.data_dir}")
        print("[LOG] All windows closed")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Fall Detection Data Collector - With Confidence Filtering")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to TensorFlow Lite pose model (.tflite file)")
    parser.add_argument("--data-dir", type=str, default="data/fall_sequences",
                       help="Directory to save collected sequences")
    parser.add_argument("--tof-range", type=float, default=4000.0,
                       help="ToF camera range in millimeters (default: 4000)")
    parser.add_argument("--no-rotate", action="store_true",
                       help="Don't rotate ToF image 180 degrees")
    parser.add_argument("--confidence-threshold", type=int, default=30,
                       help="ToF confidence threshold (default: 30)")
    parser.add_argument("--resolution", type=int, nargs=2, default=[240, 240],
                       help="Model input resolution (default: 240 240)")
    parser.add_argument("--duration", type=float, default=3.0,
                       help="Recording duration in seconds (default: 3.0)")
    parser.add_argument("--min-fps", type=float, default=10.0,
                       help="Minimum FPS threshold for quality warning (default: 10.0)")
    parser.add_argument("--heatmap-confidence", type=float, default=0.3,
                       help="Minimum heatmap confidence threshold for keypoints (default: 0.3)")
    
    args = parser.parse_args()
    
    try:
        collector = FallDetectionDataCollectorWithConfidence(
            model_path=args.model,
            data_dir=args.data_dir,
            camera_range_mm=args.tof_range,
            rotate_tof=not args.no_rotate,
            confidence_threshold=args.confidence_threshold,
            output_res=tuple(args.resolution),
            recording_duration=args.duration,
            min_fps_threshold=args.min_fps,
            heatmap_confidence_threshold=args.heatmap_confidence
        )
        collector.run()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()