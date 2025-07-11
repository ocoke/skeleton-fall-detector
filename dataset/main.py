import os
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Configuration
duration = [0.0, 3.0]  # Start and end time in seconds
media = "01.mp4"
NUM_FRAMES = 9
OUTPUT_DIR = "extracted_frames"
LANDMARK_FILE = "landmarks.json"
VISUALIZATION_FILE = "pose_visualization.png"


class VideoFrameExtractor:
    """Extract frames from video at specified intervals."""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_seconds = self.total_frames / self.fps
        
        print(f"Video Info:")
        print(f"  FPS: {self.fps}")
        print(f"  Total frames: {self.total_frames}")
        print(f"  Duration: {self.duration_seconds:.2f} seconds")
    
    def extract_frames(self, start_time: float, end_time: float, num_frames: int) -> List[Tuple[np.ndarray, float]]:
        """
        Extract frames equally spaced within the specified time range.
        
        Args:
            start_time: Start time in seconds
            end_time: End time in seconds
            num_frames: Number of frames to extract
            
        Returns:
            List of (frame, timestamp) tuples
        """
        if start_time >= end_time:
            raise ValueError("Start time must be less than end time")
        
        time_interval = (end_time - start_time) / (num_frames - 1)
        frames = []
        
        for i in range(num_frames):
            timestamp = start_time + i * time_interval
            frame_number = int(timestamp * self.fps)
            
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = self.cap.read()
            
            if ret:
                frames.append((frame, timestamp))
                print(f"Extracted frame {i+1}/{num_frames} at {timestamp:.2f}s (frame #{frame_number})")
            else:
                print(f"Failed to extract frame at {timestamp:.2f}s")
        
        return frames
    
    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()


class PoseLandmarkDetector:
    """Detect pose landmarks using MediaPipe."""
    
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect_landmarks(self, frame: np.ndarray) -> Tuple[Optional[Dict], np.ndarray]:
        """
        Detect pose landmarks in a frame.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Tuple of (landmarks_dict, annotated_frame)
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        # Process the frame
        results = self.pose.process(rgb_frame)
        
        # Convert back to BGR for OpenCV
        rgb_frame.flags.writeable = True
        annotated_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        
        landmarks_dict = None
        
        if results.pose_landmarks:
            # Draw the pose landmarks
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
            
            # Extract landmark coordinates
            landmarks_dict = {}
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                landmarks_dict[f"landmark_{idx}"] = {
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z,
                    "visibility": landmark.visibility
                }
        
        return landmarks_dict, annotated_frame


class PoseVisualizer:
    """Create visualizations of pose detection results."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def create_grid_visualization(self, frames_with_landmarks: List[Tuple[np.ndarray, float, Optional[Dict]]], 
                                 output_file: str) -> None:
        """
        Create a grid visualization of all frames with pose landmarks.
        
        Args:
            frames_with_landmarks: List of (annotated_frame, timestamp, landmarks) tuples
            output_file: Output file path
        """
        num_frames = len(frames_with_landmarks)
        cols = 3
        rows = (num_frames + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        fig.suptitle(f'Pose Detection Results - {num_frames} Frames', fontsize=16)
        
        # Handle case where we have only one row
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (annotated_frame, timestamp, landmarks) in enumerate(frames_with_landmarks):
            row = i // cols
            col = i % cols
            
            # Convert BGR to RGB for matplotlib
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            axes[row, col].imshow(rgb_frame)
            axes[row, col].set_title(f'Frame {i+1}\nTime: {timestamp:.2f}s')
            axes[row, col].axis('off')
            
            # Add landmark count if available
            if landmarks:
                landmark_count = len(landmarks)
                axes[row, col].text(10, 30, f'Landmarks: {landmark_count}', 
                                  bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                                  fontsize=10, color='black')
        
        # Hide empty subplots
        for i in range(num_frames, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Grid visualization saved to: {output_file}")
    
    def save_individual_frames(self, frames_with_landmarks: List[Tuple[np.ndarray, float, Optional[Dict]]]) -> None:
        """Save individual annotated frames."""
        for i, (annotated_frame, timestamp, landmarks) in enumerate(frames_with_landmarks):
            filename = self.output_dir / f"frame_{i+1:02d}_t{timestamp:.2f}s.jpg"
            cv2.imwrite(str(filename), annotated_frame)
            print(f"Saved frame {i+1} to: {filename}")


def save_landmarks_to_json(frames_with_landmarks: List[Tuple[np.ndarray, float, Optional[Dict]]], 
                          output_file: str) -> None:
    """Save all landmarks data to JSON file."""
    landmarks_data = {
        "metadata": {
            "num_frames": len(frames_with_landmarks),
            "duration": f"{duration[0]}-{duration[1]} seconds",
            "extraction_method": "equal_spacing"
        },
        "frames": []
    }
    
    for i, (_, timestamp, landmarks) in enumerate(frames_with_landmarks):
        frame_data = {
            "frame_number": i + 1,
            "timestamp": timestamp,
            "landmarks": landmarks
        }
        landmarks_data["frames"].append(frame_data)
    
    with open(output_file, 'w') as f:
        json.dump(landmarks_data, f, indent=2)
    
    print(f"Landmarks data saved to: {output_file}")


def main():
    """Main execution function."""
    print("=== Video Frame Extraction and Pose Detection ===")
    print(f"Processing video: {media}")
    print(f"Duration: {duration[0]}-{duration[1]} seconds")
    print(f"Number of frames to extract: {NUM_FRAMES}")
    print("-" * 50)
    
    try:
        # Check if video file exists
        if not os.path.exists(media):
            raise FileNotFoundError(f"Video file not found: {media}")
        
        # Initialize components
        extractor = VideoFrameExtractor(media)
        detector = PoseLandmarkDetector()
        visualizer = PoseVisualizer(OUTPUT_DIR)
        
        # Extract frames
        print("\n1. Extracting frames...")
        frames = extractor.extract_frames(duration[0], duration[1], NUM_FRAMES)
        
        if not frames:
            raise ValueError("No frames were extracted")
        
        # Detect landmarks
        print("\n2. Detecting pose landmarks...")
        frames_with_landmarks = []
        
        for i, (frame, timestamp) in enumerate(frames):
            print(f"Processing frame {i+1}/{len(frames)}...")
            landmarks, annotated_frame = detector.detect_landmarks(frame)
            frames_with_landmarks.append((annotated_frame, timestamp, landmarks))
            
            if landmarks:
                print(f"  ✓ Found {len(landmarks)} landmarks")
            else:
                print(f"  ✗ No pose detected")
        
        # Save individual frames
        print("\n3. Saving individual frames...")
        visualizer.save_individual_frames(frames_with_landmarks)
        
        # Save landmarks data
        print("\n4. Saving landmarks data...")
        save_landmarks_to_json(frames_with_landmarks, LANDMARK_FILE)
        
        # Create visualization
        print("\n5. Creating visualization...")
        visualizer.create_grid_visualization(frames_with_landmarks, VISUALIZATION_FILE)
        
        print("\n" + "="*50)
        print("✓ Processing completed successfully!")
        print(f"📁 Check the '{OUTPUT_DIR}' directory for individual frames")
        print(f"📊 Landmarks data: {LANDMARK_FILE}")
        print(f"🖼️  Grid visualization: {VISUALIZATION_FILE}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


