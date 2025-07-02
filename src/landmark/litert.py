#!/usr/bin/env python3
"""
Real-time ToF Pose Prediction with TensorFlow Lite
This script captures depth and confidence data from ArducamToF camera,
feeds it through the trained pose estimation model (.tflite), and displays the
predicted pose landmarks in real-time.
"""

import cv2
import numpy as np
import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple
import time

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


class RealtimePosePredictorTFLite:
    """
    Real-time pose prediction from ToF camera using TensorFlow Lite model.
    """
    
    def __init__(self, model_path: str, camera_range_mm: float = 4000.0, 
                 rotate_tof: bool = True, confidence_threshold: int = 30,
                 output_res: Tuple[int, int] = (240, 240)):
        """
        Initialize the real-time pose predictor with TFLite.
        
        Args:
            model_path: Path to the TensorFlow Lite model (.tflite file)
            camera_range_mm: ToF camera range in millimeters
            rotate_tof: Whether to rotate ToF image 180 degrees
            confidence_threshold: ToF confidence threshold
            output_res: Model input/output resolution
        """
        self.model_path = model_path
        self.camera_range_mm = camera_range_mm
        self.rotate_tof = rotate_tof
        self.confidence_threshold = confidence_threshold
        self.output_res = output_res
        
        # Camera objects
        self.tof_cam = ac.ArducamCamera()
        
        # TensorFlow Lite interpreter
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        
        # Visualization settings
        self.heatmap_threshold = 0.3  # Threshold for displaying heatmap predictions
        
        print(f"[SUCCESS] RealtimePosePredictorTFLite initialized")
        print(f"   Model path: {model_path}")
        print(f"   ToF camera range: {camera_range_mm}mm")
        print(f"   Rotate ToF: {rotate_tof}")
        print(f"   Output resolution: {output_res}")
    
    def initialize_camera(self) -> bool:
        """
        Initialize the ToF camera.
        
        Returns:
            bool: True if camera initialized successfully
        """
        print("[LOG] Initializing ToF camera...")
        
        try:
            ret_open = self.tof_cam.open(ac.Connection.CSI, 0)
            if ret_open != 0:
                print(f"[ERROR] Failed to open ToF camera (error code: {ret_open})")
                return False
            
            # Set ToF camera range
            desired_range_mm = int(self.camera_range_mm)
            self.tof_cam.setControl(ac.Control.RANGE, desired_range_mm)
            current_range = self.tof_cam.getControl(ac.Control.RANGE)
            print(f"[SUCCESS] ToF camera initialized with range: {current_range}mm")
            
            # Start ToF camera depth stream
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
        """
        Load the TensorFlow Lite pose estimation model.
        
        Returns:
            bool: True if model loaded successfully
        """
        print(f"[LOG] Loading TFLite model from {self.model_path}...")
        
        if not os.path.exists(self.model_path):
            print(f"[ERROR] Model file not found: {self.model_path}")
            return False
        
        try:
            # Load TFLite model
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path, num_threads=4)
            self.interpreter.allocate_tensors()
            
            # Get input and output tensors
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            print("[SUCCESS] TFLite model loaded successfully")
            print(f"   Input shape: {self.input_details[0]['shape']}")
            print(f"   Input dtype: {self.input_details[0]['dtype']}")
            print(f"   Output shape: {self.output_details[0]['shape']}")
            print(f"   Output dtype: {self.output_details[0]['dtype']}")
            
            # Verify model input/output shapes match expectations
            expected_input_shape = [1, 2, self.output_res[0], self.output_res[1]]  # [batch, channels, height, width]
            actual_input_shape = self.input_details[0]['shape'].tolist()
            
            # Handle different input formats (NCHW vs NHWC)
            if actual_input_shape != expected_input_shape:
                print(f"[WARNING] Input shape mismatch!")
                print(f"   Expected: {expected_input_shape}")
                print(f"   Actual: {actual_input_shape}")
                print("   Will attempt to adapt input format...")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load TFLite model: {e}")
            return False
    
    def capture_tof_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Capture depth and confidence data from ToF camera.
        
        Returns:
            tuple: (depth_buf, confidence_buf) or (None, None) if capture fails
        """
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
            
            # Make copies since we'll release the frame
            depth_copy = depth_buf.copy()
            confidence_copy = confidence_buf.copy() if confidence_buf is not None else None
            
            self.tof_cam.releaseFrame(frame_data)
            return depth_copy, confidence_copy
            
        except Exception as e:
            print(f"[WARNING] ToF frame capture failed: {e}")
            return None, None
    
    def preprocess_input(self, depth_buf: np.ndarray, confidence_buf: np.ndarray) -> np.ndarray:
        """
        Preprocess ToF data for TFLite model input.
        
        Args:
            depth_buf: Raw depth data from ToF camera
            confidence_buf: Raw confidence data from ToF camera
            
        Returns:
            np.ndarray: Preprocessed input array for the model
        """
        # Apply rotation if specified
        if self.rotate_tof:
            depth_buf = cv2.rotate(depth_buf, cv2.ROTATE_180)
            confidence_buf = cv2.rotate(confidence_buf, cv2.ROTATE_180)
        
        # Normalize depth (0-4000mm -> 0-1)
        depth_normalized = depth_buf / self.camera_range_mm
        depth_normalized = np.clip(depth_normalized, 0, 1)
        
        # Normalize confidence (0-255 -> 0-1)
        confidence_normalized = confidence_buf / 255.0
        confidence_normalized = np.clip(confidence_normalized, 0, 1)
        
        # Pad to square (same logic as training dataset)
        h, w = depth_normalized.shape
        pad_left = (self.output_res[1] - w) // 2
        pad_right = self.output_res[1] - w - pad_left
        pad_top = (self.output_res[0] - h) // 2
        pad_bottom = self.output_res[0] - h - pad_top
        
        # Pad both channels
        depth_padded = np.pad(depth_normalized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
        confidence_padded = np.pad(confidence_normalized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
        
        # Stack channels
        input_array = np.stack([depth_padded, confidence_padded], axis=0)
        
        # Handle different input formats
        actual_input_shape = self.input_details[0]['shape']
        if len(actual_input_shape) == 4:
            if actual_input_shape[1] == 2:  # NCHW format (batch, channels, height, width)
                input_array = input_array[np.newaxis, :, :, :]  # Add batch dimension
            elif actual_input_shape[3] == 2:  # NHWC format (batch, height, width, channels)
                input_array = np.transpose(input_array, (1, 2, 0))  # HWC
                input_array = input_array[np.newaxis, :, :, :]  # Add batch dimension
            else:
                raise ValueError(f"Unexpected input shape: {actual_input_shape}")
        
        # Ensure correct dtype
        input_dtype = self.input_details[0]['dtype']
        input_array = input_array.astype(input_dtype)
        
        return input_array
    
    def predict(self, input_array: np.ndarray) -> np.ndarray:
        """
        Run inference using TensorFlow Lite model.
        
        Args:
            input_array: Preprocessed input array
            
        Returns:
            np.ndarray: Model predictions (heatmaps)
        """
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], input_array)
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output tensor
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        return output_data
    
    def get_coords_from_heatmaps(self, heatmaps: np.ndarray) -> np.ndarray:
        """
        Extract keypoint coordinates from predicted heatmaps.
        
        Args:
            heatmaps: Model output heatmaps array
            
        Returns:
            np.ndarray: Array of (x, y) coordinates for each keypoint
        """
        # Handle different output formats
        if len(heatmaps.shape) == 4:  # Remove batch dimension if present
            heatmaps = heatmaps[0]
        
        # Handle different channel formats (CHW vs HWC)
        if heatmaps.shape[0] == 33:  # CHW format
            num_keypoints, height, width = heatmaps.shape
        elif heatmaps.shape[2] == 33:  # HWC format
            heatmaps = np.transpose(heatmaps, (2, 0, 1))  # Convert to CHW
            num_keypoints, height, width = heatmaps.shape
        else:
            raise ValueError(f"Unexpected heatmaps shape: {heatmaps.shape}")
        
        coords = np.zeros((num_keypoints, 2), dtype=np.int32)
        
        for k in range(num_keypoints):
            heatmap = heatmaps[k, :, :]
            # Find the flattened index of the max value
            max_index = np.argmax(heatmap)
            # Convert the flattened index to 2D coordinates
            y = max_index // width
            x = max_index % width
            coords[k] = [x, y]
        
        return coords
    
    def draw_pose_landmarks(self, display_frame: np.ndarray, coords: np.ndarray, 
                           confidence_scores: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Draw pose landmarks on the display frame.
        
        Args:
            display_frame: Frame to draw on
            coords: Keypoint coordinates
            confidence_scores: Optional confidence scores for each keypoint
            
        Returns:
            np.ndarray: Frame with landmarks drawn
        """
        # MediaPipe pose landmark connections
        connections = [
            # Face
            (0, 1), (1, 2), (2, 3), (3, 7),  # face outline
            (0, 4), (4, 5), (5, 6), (6, 8),  # face outline
            
            # Torso
            (9, 10),  # mouth
            (11, 12),  # shoulders
            (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),  # left arm
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),  # right arm
            (11, 23), (12, 24),  # shoulder to hip
            (23, 24),  # hips
            
            # Legs
            (23, 25), (25, 27), (27, 29), (27, 31),  # left leg
            (24, 26), (26, 28), (28, 30), (28, 32),  # right leg
        ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if start_idx < len(coords) and end_idx < len(coords):
                start_point = tuple(coords[start_idx])
                end_point = tuple(coords[end_idx])
                
                # Check if points are within frame bounds
                h, w = display_frame.shape[:2]
                if (0 <= start_point[0] < w and 0 <= start_point[1] < h and
                    0 <= end_point[0] < w and 0 <= end_point[1] < h):
                    cv2.line(display_frame, start_point, end_point, (0, 255, 255), 2)
        
        # Draw keypoints
        for i, (x, y) in enumerate(coords):
            if 0 <= x < display_frame.shape[1] and 0 <= y < display_frame.shape[0]:
                # Use confidence score to determine color if available
                if confidence_scores is not None and i < len(confidence_scores):
                    confidence = confidence_scores[i]
                    color_intensity = int(255 * confidence)
                    color = (0, color_intensity, 255 - color_intensity)
                else:
                    color = (0, 255, 0)
                
                cv2.circle(display_frame, (x, y), 3, color, -1)
                cv2.circle(display_frame, (x, y), 5, (255, 255, 255), 1)
        
        return display_frame
    
    def create_heatmap_visualization(self, heatmaps: np.ndarray) -> np.ndarray:
        """
        Create a visualization of the predicted heatmaps.
        
        Args:
            heatmaps: Model output heatmaps
            
        Returns:
            np.ndarray: Visualization image
        """
        # Handle different formats
        if len(heatmaps.shape) == 4:  # Remove batch dimension if present
            heatmaps = heatmaps[0]
        
        # Handle different channel formats (CHW vs HWC)
        if heatmaps.shape[0] == 33:  # CHW format
            summed_heatmaps = np.sum(heatmaps, axis=0)
        elif heatmaps.shape[2] == 33:  # HWC format
            summed_heatmaps = np.sum(heatmaps, axis=2)
        else:
            raise ValueError(f"Unexpected heatmaps shape: {heatmaps.shape}")
        
        # Normalize to 0-255
        summed_heatmaps = (summed_heatmaps - summed_heatmaps.min()) / (summed_heatmaps.max() - summed_heatmaps.min() + 1e-8)
        summed_heatmaps = (summed_heatmaps * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(summed_heatmaps, cv2.COLORMAP_HOT)
        
        return heatmap_colored
    
    def run(self) -> None:
        """
        Main execution loop for real-time pose prediction.
        """
        print("Starting Real-time ToF Pose Prediction with TensorFlow Lite")
        print("=" * 50)
        
        # Initialize camera
        if not self.initialize_camera():
            return
        
        # Load model
        if not self.load_model():
            return
        
        # Setup display windows
        cv2.namedWindow("ToF Depth", cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow("Pose Prediction", cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow("Heatmap Visualization", cv2.WINDOW_AUTOSIZE)
        
        # Create trackbars
        cv2.createTrackbar("Confidence Thr", "ToF Depth", 
                          self.confidence_threshold, 255, 
                          lambda val: setattr(self, 'confidence_threshold', val))
        
        cv2.createTrackbar("Heatmap Thr", "Heatmap Visualization", 
                          int(self.heatmap_threshold * 100), 100, 
                          lambda val: setattr(self, 'heatmap_threshold', val / 100.0))
        
        print("\nInstructions:")
        print("   - Watch real-time pose prediction from ToF camera")
        print("   - Adjust 'Confidence Thr' to filter ToF data")
        print("   - Adjust 'Heatmap Thr' to filter prediction display")
        print("   - Press 'q' to quit")
        
        fps_time = cv2.getTickCount()
        
        try:
            while True:
                # Capture ToF frame
                depth_buf, confidence_buf = self.capture_tof_frame()
                if depth_buf is None or confidence_buf is None:
                    print("[WARNING] Failed to capture ToF frame")
                    continue
                
                # Preprocess input
                input_array = self.preprocess_input(depth_buf, confidence_buf)
                
                # Model prediction using TensorFlow Lite
                predicted_logits = self.predict(input_array)
                
                # Apply sigmoid activation (if not already applied in the model)
                predicted_heatmaps = 1.0 / (1.0 + np.exp(-predicted_logits))
                
                # Extract coordinates
                coords = self.get_coords_from_heatmaps(predicted_heatmaps)
                
                # Get confidence scores for each keypoint (max value in each heatmap)
                if len(predicted_heatmaps.shape) == 4:
                    heatmaps_single = predicted_heatmaps[0]
                else:
                    heatmaps_single = predicted_heatmaps
                
                if heatmaps_single.shape[0] == 33:  # CHW format
                    confidence_scores = np.max(heatmaps_single.reshape(33, -1), axis=1)
                elif heatmaps_single.shape[2] == 33:  # HWC format
                    confidence_scores = np.max(heatmaps_single.reshape(-1, 33), axis=0)
                else:
                    confidence_scores = np.ones(33) * 0.5  # Fallback
                
                # Create display frames (same as PyTorch version)
                # 1. Depth visualization
                depth_display = depth_buf.copy()
                if self.rotate_tof:
                    depth_display = cv2.rotate(depth_display, cv2.ROTATE_180)
                
                # Apply confidence filtering
                confidence_display = confidence_buf.copy()
                if self.rotate_tof:
                    confidence_display = cv2.rotate(confidence_display, cv2.ROTATE_180)
                
                # Normalize depth for display
                depth_normalized = np.clip(depth_display / self.camera_range_mm, 0, 1)
                depth_display_img = (depth_normalized * 255).astype(np.uint8)
                depth_display_img = cv2.cvtColor(depth_display_img, cv2.COLOR_GRAY2BGR)
                
                # Apply confidence mask
                mask = confidence_display >= self.confidence_threshold
                depth_display_img[~mask] = (0, 0, 0)
                
                # 2. Pose prediction visualization
                # Pad the depth image to match model output resolution
                h, w = depth_display_img.shape[:2]
                pad_left = (self.output_res[1] - w) // 2
                pad_right = self.output_res[1] - w - pad_left
                pad_top = (self.output_res[0] - h) // 2
                pad_bottom = self.output_res[0] - h - pad_top
                
                pose_display = cv2.copyMakeBorder(depth_display_img, pad_top, pad_bottom, 
                                                 pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                
                # Draw pose landmarks
                filtered_coords = []
                filtered_confidence = []
                for i, (coord, conf) in enumerate(zip(coords, confidence_scores)):
                    if conf >= self.heatmap_threshold:
                        filtered_coords.append(coord)
                        filtered_confidence.append(conf)
                    else:
                        filtered_coords.append([-1, -1])  # Invalid coordinate
                        filtered_confidence.append(0)
                
                filtered_coords = np.array(filtered_coords)
                filtered_confidence = np.array(filtered_confidence)
                
                pose_display = self.draw_pose_landmarks(pose_display, filtered_coords, filtered_confidence)
                
                # 3. Heatmap visualization
                heatmap_display = self.create_heatmap_visualization(predicted_heatmaps)
                
                # Calculate and display FPS
                current_time = cv2.getTickCount()
                fps = cv2.getTickFrequency() / (current_time - fps_time)
                fps_time = current_time
                
                # Add info text
                cv2.putText(depth_display_img, f"FPS: {int(fps)}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(pose_display, f"FPS: {int(fps)}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(pose_display, f"Detected landmarks: {np.sum(confidence_scores >= self.heatmap_threshold)}/33", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(pose_display, "TensorFlow Lite", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                
                # Display frames
                cv2.imshow("ToF Depth", depth_display_img)
                cv2.imshow("Pose Prediction", pose_display)
                cv2.imshow("Heatmap Visualization", heatmap_display)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quitting...")
                    break
                
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self) -> None:
        """
        Clean up resources.
        """
        print("\n[LOG] Cleaning up...")
        
        if self.tof_cam:
            try:
                self.tof_cam.stop()
                self.tof_cam.close()
                print("[LOG] ToF camera closed")
            except:
                pass
        
        cv2.destroyAllWindows()
        print("[LOG] All windows closed")


def main():
    """
    Main execution function.
    """
    parser = argparse.ArgumentParser(description="Real-time ToF Pose Prediction with TensorFlow Lite")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to TensorFlow Lite model (.tflite file)")
    parser.add_argument("--tof-range", type=float, default=4000.0,
                       help="ToF camera range in millimeters (default: 4000)")
    parser.add_argument("--no-rotate", action="store_true",
                       help="Don't rotate ToF image 180 degrees")
    parser.add_argument("--confidence-threshold", type=int, default=30,
                       help="ToF confidence threshold (default: 30)")
    parser.add_argument("--resolution", type=int, nargs=2, default=[240, 240],
                       help="Model input resolution (default: 240 240)")
    
    args = parser.parse_args()
    
    try:
        predictor = RealtimePosePredictorTFLite(
            model_path=args.model,
            camera_range_mm=args.tof_range,
            rotate_tof=not args.no_rotate,
            confidence_threshold=args.confidence_threshold,
            output_res=tuple(args.resolution)
        )
        predictor.run()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()