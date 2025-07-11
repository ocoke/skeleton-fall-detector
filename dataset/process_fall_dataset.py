#!/usr/bin/env python3
"""
Fall Detection Dataset Processor

This script processes fall detection video datasets by:
1. Reading CSV metadata files to extract fall timing information
2. Extracting 3-second clips centered on fall events
3. Sampling 9 frames equally spaced across each clip
4. Running MediaPipe pose detection on each frame
5. Saving landmark data and visualizations for model training

Usage:
    python process_fall_dataset.py --subject "Subject 1" --input_dir dataset/
"""

import os
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
import json
import pandas as pd
import re
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, NamedTuple
from dataclasses import dataclass


@dataclass
class FallEvent:
    """Represents a fall event with timing information."""
    video_file: str
    fall_type: str
    fall_start: float
    fall_end: float
    pre_activity: str
    pre_start: float
    pre_end: float
    description: str
    length_seconds: int


@dataclass
class ProcessingConfig:
    """Configuration for dataset processing."""
    clip_duration: float = 3.0  # seconds
    num_frames: int = 9
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    output_dir: str = "dataset_output"
    visualization_dpi: int = 150


class FallCSVParser:
    """Parser for Fall.csv files containing video metadata and timing."""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        print(f"Loaded CSV with {len(self.df)} videos")
    
    def parse_time_range(self, time_str: str) -> Tuple[float, float]:
        """Parse time range string like '[3.4 to 6]' or '[0 to 3.4]'."""
        # Remove brackets and extract numbers
        match = re.search(r'\[([0-9.]+)\s+to\s+([0-9.]+)\]', time_str)
        if match:
            start = float(match.group(1))
            end = float(match.group(2))
            return start, end
        else:
            raise ValueError(f"Could not parse time range: {time_str}")
    
    def parse_classes_column(self, classes_str: str) -> Dict[str, Tuple[float, float]]:
        """Parse the Classes column to extract activity time ranges."""
        activities = {}
        
        # Split by semicolon to get different activities
        parts = classes_str.split(';')
        
        for part in parts:
            part = part.strip()
            
            # Look for patterns like "Falling (SW)[3.4 to 6]" or "Sitting[0 to 3.4]"
            activity_match = re.match(r'(\w+(?:\s*\([^)]+\))?)\s*\[([0-9.]+)\s+to\s+([0-9.]+)\]', part)
            
            if activity_match:
                activity_name = activity_match.group(1).strip()
                start_time = float(activity_match.group(2))
                end_time = float(activity_match.group(3))
                activities[activity_name] = (start_time, end_time)
        
        return activities
    
    def extract_fall_events(self) -> List[FallEvent]:
        """Extract fall events from the CSV data."""
        fall_events = []
        
        for _, row in self.df.iterrows():
            try:
                video_file = row['File Name']
                length_seconds = int(row['Length (seconds)'])
                description = row['Description']
                classes_str = row[' Classes']  # Note the space in column name
                
                # Parse all activities
                activities = self.parse_classes_column(classes_str)
                
                # Find the falling activity
                fall_activity = None
                fall_times = None
                
                for activity, times in activities.items():
                    if 'falling' in activity.lower() or 'fall' in activity.lower():
                        fall_activity = activity
                        fall_times = times
                        break
                
                if not fall_activity:
                    print(f"Warning: No fall activity found in {video_file}")
                    continue
                
                # Find pre-fall activity
                pre_activity = None
                pre_times = None
                
                for activity, times in activities.items():
                    if activity != fall_activity:
                        pre_activity = activity
                        pre_times = times
                        break
                
                # Create fall event
                fall_event = FallEvent(
                    video_file=video_file,
                    fall_type=fall_activity,
                    fall_start=fall_times[0],
                    fall_end=fall_times[1],
                    pre_activity=pre_activity or "Unknown",
                    pre_start=pre_times[0] if pre_times else 0.0,
                    pre_end=pre_times[1] if pre_times else 0.0,
                    description=description,
                    length_seconds=length_seconds
                )
                
                fall_events.append(fall_event)
                
            except Exception as e:
                print(f"Error processing row for {row.get('File Name', 'unknown')}: {e}")
                continue
        
        print(f"Successfully parsed {len(fall_events)} fall events")
        return fall_events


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
    
    def extract_frames(self, start_time: float, end_time: float, num_frames: int) -> List[Tuple[np.ndarray, float]]:
        """Extract frames equally spaced within the specified time range."""
        if start_time >= end_time:
            raise ValueError("Start time must be less than end time")
        
        time_interval = (end_time - start_time) / (num_frames - 1)
        frames = []
        
        for i in range(num_frames):
            timestamp = start_time + i * time_interval
            frame_number = int(timestamp * self.fps)
            
            # Ensure frame number is within bounds
            frame_number = max(0, min(frame_number, self.total_frames - 1))
            
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = self.cap.read()
            
            if ret:
                frames.append((frame, timestamp))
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
        """Detect pose landmarks in a frame."""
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


class FallDatasetProcessor:
    """Main processor for fall detection dataset."""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.detector = PoseLandmarkDetector(
            config.min_detection_confidence,
            config.min_tracking_confidence
        )
    
    def determine_clip_range(self, fall_event: FallEvent) -> Tuple[float, float]:
        """Determine the 3-second clip range for processing."""
        fall_duration = fall_event.fall_end - fall_event.fall_start
        
        if fall_duration >= self.config.clip_duration:
            # Use first 3 seconds of fall
            start_time = fall_event.fall_start
            end_time = fall_event.fall_start + self.config.clip_duration
        else:
            # Need to include pre-fall activity
            needed_pre_time = self.config.clip_duration - fall_duration
            
            # Try to get time from before fall start
            potential_start = fall_event.fall_start - needed_pre_time
            
            # Ensure we don't go before the pre-activity start
            if fall_event.pre_start is not None:
                start_time = max(potential_start, fall_event.pre_start)
            else:
                start_time = max(potential_start, 0.0)
            
            end_time = fall_event.fall_end
            
            # If still not enough, extend the end time
            if end_time - start_time < self.config.clip_duration:
                end_time = start_time + self.config.clip_duration
        
        return start_time, end_time
    
    def process_video(self, fall_event: FallEvent, video_path: str) -> Optional[Dict]:
        """Process a single video file."""
        try:
            print(f"Processing {fall_event.video_file}...")
            
            # Determine clip range
            start_time, end_time = self.determine_clip_range(fall_event)
            print(f"  Clip range: {start_time:.2f}s - {end_time:.2f}s")
            
            # Extract frames
            extractor = VideoFrameExtractor(video_path)
            frames = extractor.extract_frames(start_time, end_time, self.config.num_frames)
            
            if not frames:
                print(f"  No frames extracted from {fall_event.video_file}")
                return None
            
            # Process frames with MediaPipe
            frame_data = []
            annotated_frames = []
            
            for i, (frame, timestamp) in enumerate(frames):
                landmarks, annotated_frame = self.detector.detect_landmarks(frame)
                
                frame_info = {
                    "frame_index": i,
                    "timestamp": timestamp,
                    "landmarks": landmarks,
                    "has_pose": landmarks is not None
                }
                
                frame_data.append(frame_info)
                annotated_frames.append((annotated_frame, timestamp, landmarks))
            
            # Create result dictionary
            result = {
                "video_file": fall_event.video_file,
                "fall_type": fall_event.fall_type,
                "fall_range": [fall_event.fall_start, fall_event.fall_end],
                "clip_range": [start_time, end_time],
                "pre_activity": fall_event.pre_activity,
                "description": fall_event.description,
                "frames": frame_data,
                "processing_config": {
                    "clip_duration": self.config.clip_duration,
                    "num_frames": self.config.num_frames,
                    "detection_confidence": self.config.min_detection_confidence
                }
            }
            
            return result, annotated_frames
            
        except Exception as e:
            print(f"  Error processing {fall_event.video_file}: {e}")
            return None
    
    def create_visualization(self, annotated_frames: List[Tuple[np.ndarray, float, Optional[Dict]]], 
                           video_name: str, output_path: str) -> None:
        """Create grid visualization of the frame sequence."""
        num_frames = len(annotated_frames)
        cols = 3
        rows = (num_frames + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        fig.suptitle(f'{video_name} - Fall Detection Sequence', fontsize=14)
        
        # Handle single row case
        if rows == 1:
            axes = axes.reshape(1, -1) if num_frames > 1 else [axes]
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (annotated_frame, timestamp, landmarks) in enumerate(annotated_frames):
            row = i // cols
            col = i % cols
            
            # Convert BGR to RGB for matplotlib
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            if rows == 1:
                ax = axes[col] if num_frames > 1 else axes
            else:
                ax = axes[row, col]
            
            ax.imshow(rgb_frame)
            ax.set_title(f'Frame {i+1}\n{timestamp:.2f}s')
            ax.axis('off')
            
            # Add pose detection status
            status = "✓ Pose" if landmarks else "✗ No Pose"
            ax.text(10, 30, status, bbox=dict(boxstyle="round,pad=0.3", 
                   facecolor="green" if landmarks else "red", alpha=0.7),
                   fontsize=8, color='white')
        
        # Hide empty subplots
        for i in range(num_frames, rows * cols):
            row = i // cols
            col = i % cols
            if rows == 1:
                if num_frames > 1:
                    axes[col].axis('off')
            else:
                axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.config.visualization_dpi, bbox_inches='tight')
        plt.close()
    
    def process_subject(self, subject_dir: str) -> Dict:
        """Process all videos for a specific subject."""
        subject_path = Path(subject_dir)
        csv_path = subject_path / "Fall.csv"
        
        if not csv_path.exists():
            raise FileNotFoundError(f"Fall.csv not found in {subject_dir}")
        
        # Create output directories
        output_dir = Path(self.config.output_dir) / subject_path.name
        viz_dir = output_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse CSV file
        parser = FallCSVParser(str(csv_path))
        fall_events = parser.extract_fall_events()
        
        # Process each video
        processed_data = []
        successful_count = 0
        
        for fall_event in fall_events:
            # Videos are in the Fall subdirectory
            video_path = subject_path / "Fall" / fall_event.video_file
            
            if not video_path.exists():
                print(f"Video file not found: {video_path}")
                continue
            
            result = self.process_video(fall_event, str(video_path))
            
            if result:
                video_data, annotated_frames = result
                processed_data.append(video_data)
                
                # Create visualization
                viz_filename = f"{Path(fall_event.video_file).stem}_sequence.png"
                viz_path = viz_dir / viz_filename
                self.create_visualization(annotated_frames, fall_event.video_file, str(viz_path))
                
                successful_count += 1
                print(f"  ✓ Completed {fall_event.video_file}")
            else:
                print(f"  ✗ Failed {fall_event.video_file}")
        
        # Save landmarks data
        landmarks_file = output_dir / "landmarks_data.json"
        dataset_info = {
            "subject": subject_path.name,
            "total_videos": len(fall_events),
            "successful_videos": successful_count,
            "processing_config": {
                "clip_duration": self.config.clip_duration,
                "num_frames": self.config.num_frames,
                "detection_confidence": self.config.min_detection_confidence
            },
            "videos": processed_data
        }
        
        with open(landmarks_file, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"\n✓ Subject processing completed!")
        print(f"  Processed: {successful_count}/{len(fall_events)} videos")
        print(f"  Landmarks data: {landmarks_file}")
        print(f"  Visualizations: {viz_dir}")
        
        return dataset_info


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Process fall detection dataset")
    parser.add_argument("--subject", required=True, help="Subject folder name (e.g., 'Subject 1')")
    parser.add_argument("--input_dir", default=".", help="Base input directory containing subject folders")
    parser.add_argument("--output_dir", default="dataset_output", help="Output directory for processed data")
    parser.add_argument("--clip_duration", type=float, default=3.0, help="Duration of clips in seconds")
    parser.add_argument("--num_frames", type=int, default=9, help="Number of frames to extract per clip")
    
    args = parser.parse_args()
    
    # Setup configuration
    config = ProcessingConfig(
        clip_duration=args.clip_duration,
        num_frames=args.num_frames,
        output_dir=args.output_dir
    )
    
    # Setup subject directory
    subject_dir = Path(args.input_dir) / args.subject
    
    if not subject_dir.exists():
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1
    
    try:
        print("=== Fall Detection Dataset Processor ===")
        print(f"Subject: {args.subject}")
        print(f"Input directory: {subject_dir}")
        print(f"Clip duration: {config.clip_duration}s")
        print(f"Frames per clip: {config.num_frames}")
        print("-" * 50)
        
        # Process the subject
        processor = FallDatasetProcessor(config)
        dataset_info = processor.process_subject(str(subject_dir))
        
        print("\n" + "="*50)
        print("✅ Dataset processing completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
