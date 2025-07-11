#!/usr/bin/env python3
"""
ADL (Activities of Daily Living) Dataset Processor

This script processes ADL video datasets by:
1. Reading CSV metadata files to extract activity timing information
2. Extracting multiple 3-second clips from each ~10-second video
3. Sampling 9 frames equally spaced across each clip
4. Running MediaPipe pose detection on each frame
5. Saving landmark data and visualizations for non-falling activity recognition

Usage:
    python3 process_adl_dataset.py --subject "Subject 1" --input_dir . --output_dir adl_output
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
class ADLActivity:
    """Represents an ADL activity with timing information."""
    activity_name: str
    start_time: float
    end_time: float


@dataclass
class ADLVideo:
    """Represents an ADL video with all its activities."""
    video_file: str
    length_seconds: int
    description: str
    activities: List[ADLActivity]


@dataclass
class ADLClip:
    """Represents a 3-second clip extracted from an ADL video."""
    clip_id: str
    video_file: str
    clip_range: Tuple[float, float]
    dominant_activity: str
    all_activities: List[str]
    activity_weights: Dict[str, float]  # Percentage of time each activity takes in the clip


@dataclass
class ProcessingConfig:
    """Configuration for ADL dataset processing."""
    clip_duration: float = 3.0  # seconds
    num_frames: int = 9
    clips_per_video: int = 3  # Number of clips to extract per video
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    output_dir: str = "adl_output"
    visualization_dpi: int = 150


class ADLCSVParser:
    """Parser for ADL.csv files containing video metadata and timing."""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        print(f"Loaded ADL CSV with {len(self.df)} videos")
    
    def parse_time_range(self, time_str: str) -> Tuple[float, float]:
        """Parse time range string like '[3.4 to 6]' or '[0 to 3.4]'."""
        match = re.search(r'\[([0-9.]+)\s+to\s+([0-9.]+)\]', time_str)
        if match:
            start = float(match.group(1))
            end = float(match.group(2))
            return start, end
        else:
            raise ValueError(f"Could not parse time range: {time_str}")
    
    def parse_classes_column(self, classes_str: str) -> List[ADLActivity]:
        """Parse the Classes column to extract all activity time ranges."""
        activities = []
        
        # Split by semicolon to get different activities
        parts = classes_str.split(';')
        
        for part in parts:
            part = part.strip()
            
            # Look for patterns like "Reading[6 to 10]" or "Sitting[3 to 10]"
            activity_match = re.match(r'(\w+)\s*\[([0-9.]+)\s+to\s+([0-9.]+)\]', part)
            
            if activity_match:
                activity_name = activity_match.group(1).strip()
                start_time = float(activity_match.group(2))
                end_time = float(activity_match.group(3))
                
                activity = ADLActivity(
                    activity_name=activity_name,
                    start_time=start_time,
                    end_time=end_time
                )
                activities.append(activity)
        
        return activities
    
    def extract_adl_videos(self) -> List[ADLVideo]:
        """Extract ADL video information from the CSV data."""
        adl_videos = []
        
        for _, row in self.df.iterrows():
            try:
                video_file = row['File Name']
                length_seconds = int(row['Length (seconds)'])
                description = row['Description']
                classes_str = row[' Classes']  # Note the space in column name
                
                # Parse all activities
                activities = self.parse_classes_column(classes_str)
                
                if not activities:
                    print(f"Warning: No activities found in {video_file}")
                    continue
                
                # Create ADL video object
                adl_video = ADLVideo(
                    video_file=video_file,
                    length_seconds=length_seconds,
                    description=description,
                    activities=activities
                )
                
                adl_videos.append(adl_video)
                
            except Exception as e:
                print(f"Error processing row for {row.get('File Name', 'unknown')}: {e}")
                continue
        
        print(f"Successfully parsed {len(adl_videos)} ADL videos")
        return adl_videos


class ADLClipExtractor:
    """Extract multiple clips from ADL videos based on activity timing."""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
    
    def determine_clip_ranges(self, adl_video: ADLVideo) -> List[Tuple[float, float]]:
        """Determine optimal clip ranges for a video based on its length and activities."""
        duration = adl_video.length_seconds
        clip_duration = self.config.clip_duration
        clips_per_video = self.config.clips_per_video
        
        # For videos <= 6 seconds, extract one clip
        if duration <= 6:
            start_time = max(0, duration - clip_duration)
            return [(start_time, min(duration, start_time + clip_duration))]
        
        # For longer videos, extract multiple clips
        ranges = []
        
        if clips_per_video >= 3:
            # Beginning, middle, end strategy
            ranges.append((0, clip_duration))  # Beginning
            
            middle_start = (duration - clip_duration) / 2
            ranges.append((middle_start, middle_start + clip_duration))  # Middle
            
            end_start = duration - clip_duration
            ranges.append((end_start, duration))  # End
        
        elif clips_per_video == 2:
            # Beginning and end
            ranges.append((0, clip_duration))
            end_start = duration - clip_duration
            ranges.append((end_start, duration))
        
        else:
            # Single clip from middle
            middle_start = (duration - clip_duration) / 2
            ranges.append((middle_start, middle_start + clip_duration))
        
        return ranges[:clips_per_video]
    
    def get_activities_in_range(self, activities: List[ADLActivity], 
                               start_time: float, end_time: float) -> Tuple[List[str], Dict[str, float]]:
        """Get activities that overlap with the given time range and their weights."""
        overlapping_activities = []
        activity_weights = {}
        
        clip_duration = end_time - start_time
        
        for activity in activities:
            # Check if activity overlaps with clip range
            overlap_start = max(activity.start_time, start_time)
            overlap_end = min(activity.end_time, end_time)
            
            if overlap_start < overlap_end:
                # Calculate overlap duration
                overlap_duration = overlap_end - overlap_start
                weight = overlap_duration / clip_duration
                
                overlapping_activities.append(activity.activity_name)
                
                if activity.activity_name in activity_weights:
                    activity_weights[activity.activity_name] += weight
                else:
                    activity_weights[activity.activity_name] = weight
        
        return overlapping_activities, activity_weights
    
    def create_clips(self, adl_video: ADLVideo) -> List[ADLClip]:
        """Create clip objects for the video."""
        clip_ranges = self.determine_clip_ranges(adl_video)
        clips = []
        
        for i, (start_time, end_time) in enumerate(clip_ranges):
            clip_id = f"{Path(adl_video.video_file).stem}_clip{i+1}"
            
            # Get activities in this clip
            activities, weights = self.get_activities_in_range(
                adl_video.activities, start_time, end_time
            )
            
            # Determine dominant activity (highest weight)
            dominant_activity = "Unknown"
            if weights:
                dominant_activity = max(weights.keys(), key=weights.get)
            
            clip = ADLClip(
                clip_id=clip_id,
                video_file=adl_video.video_file,
                clip_range=(start_time, end_time),
                dominant_activity=dominant_activity,
                all_activities=list(set(activities)),
                activity_weights=weights
            )
            
            clips.append(clip)
        
        return clips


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


class ADLDatasetProcessor:
    """Main processor for ADL dataset."""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.detector = PoseLandmarkDetector(
            config.min_detection_confidence,
            config.min_tracking_confidence
        )
        self.clip_extractor = ADLClipExtractor(config)
    
    def process_video_clip(self, clip: ADLClip, video_path: str) -> Optional[Dict]:
        """Process a single video clip."""
        try:
            start_time, end_time = clip.clip_range
            
            # Extract frames
            extractor = VideoFrameExtractor(video_path)
            frames = extractor.extract_frames(start_time, end_time, self.config.num_frames)
            
            if not frames:
                print(f"  No frames extracted from {clip.clip_id}")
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
                "clip_id": clip.clip_id,
                "video_file": clip.video_file,
                "clip_range": list(clip.clip_range),
                "dominant_activity": clip.dominant_activity,
                "all_activities": clip.all_activities,
                "activity_weights": clip.activity_weights,
                "frames": frame_data,
                "processing_config": {
                    "clip_duration": self.config.clip_duration,
                    "num_frames": self.config.num_frames,
                    "detection_confidence": self.config.min_detection_confidence
                }
            }
            
            return result, annotated_frames
            
        except Exception as e:
            print(f"  Error processing {clip.clip_id}: {e}")
            return None
    
    def create_visualization(self, annotated_frames: List[Tuple[np.ndarray, float, Optional[Dict]]], 
                           clip_id: str, output_path: str) -> None:
        """Create grid visualization of the frame sequence."""
        num_frames = len(annotated_frames)
        cols = 3
        rows = (num_frames + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        fig.suptitle(f'{clip_id} - ADL Activity Sequence', fontsize=14)
        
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
        """Process all ADL videos for a specific subject."""
        subject_path = Path(subject_dir)
        csv_path = subject_path / "ADL.csv"
        
        if not csv_path.exists():
            raise FileNotFoundError(f"ADL.csv not found in {subject_dir}")
        
        # Create output directories
        output_dir = Path(self.config.output_dir) / subject_path.name
        viz_dir = output_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse CSV file
        parser = ADLCSVParser(str(csv_path))
        adl_videos = parser.extract_adl_videos()
        
        # Process each video
        processed_data = []
        successful_clips = 0
        total_clips = 0
        
        for adl_video in adl_videos:
            video_path = subject_path / "ADL" / adl_video.video_file
            
            if not video_path.exists():
                print(f"Video file not found: {video_path}")
                continue
            
            print(f"Processing {adl_video.video_file}...")
            
            # Create clips for this video
            clips = self.clip_extractor.create_clips(adl_video)
            
            video_data = {
                "video_file": adl_video.video_file,
                "video_duration": adl_video.length_seconds,
                "description": adl_video.description,
                "activities": [
                    {
                        "name": act.activity_name,
                        "start": act.start_time,
                        "end": act.end_time
                    } for act in adl_video.activities
                ],
                "clips": []
            }
            
            for clip in clips:
                print(f"  Processing {clip.clip_id} ({clip.clip_range[0]:.1f}s-{clip.clip_range[1]:.1f}s, {clip.dominant_activity})")
                total_clips += 1
                
                result = self.process_video_clip(clip, str(video_path))
                
                if result:
                    clip_data, annotated_frames = result
                    video_data["clips"].append(clip_data)
                    
                    # Create visualization
                    viz_filename = f"{clip.clip_id}_sequence.png"
                    viz_path = viz_dir / viz_filename
                    self.create_visualization(annotated_frames, clip.clip_id, str(viz_path))
                    
                    successful_clips += 1
                    print(f"    ✓ Completed {clip.clip_id}")
                else:
                    print(f"    ✗ Failed {clip.clip_id}")
            
            processed_data.append(video_data)
            print(f"  ✓ Completed {adl_video.video_file}")
        
        # Save landmarks data
        landmarks_file = output_dir / "adl_landmarks_data.json"
        dataset_info = {
            "subject": subject_path.name,
            "total_videos": len(adl_videos),
            "total_clips": total_clips,
            "successful_clips": successful_clips,
            "processing_config": {
                "clip_duration": self.config.clip_duration,
                "num_frames": self.config.num_frames,
                "clips_per_video": self.config.clips_per_video,
                "detection_confidence": self.config.min_detection_confidence
            },
            "videos": processed_data
        }
        
        with open(landmarks_file, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"\n✓ ADL processing completed!")
        print(f"  Videos: {len(adl_videos)}")
        print(f"  Clips processed: {successful_clips}/{total_clips}")
        print(f"  Landmarks data: {landmarks_file}")
        print(f"  Visualizations: {viz_dir}")
        
        return dataset_info


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Process ADL dataset")
    parser.add_argument("--subject", required=True, help="Subject folder name (e.g., 'Subject 1')")
    parser.add_argument("--input_dir", default=".", help="Base input directory containing subject folders")
    parser.add_argument("--output_dir", default="adl_output", help="Output directory for processed data")
    parser.add_argument("--clip_duration", type=float, default=3.0, help="Duration of clips in seconds")
    parser.add_argument("--num_frames", type=int, default=9, help="Number of frames to extract per clip")
    parser.add_argument("--clips_per_video", type=int, default=3, help="Number of clips to extract per video")
    
    args = parser.parse_args()
    
    # Setup configuration
    config = ProcessingConfig(
        clip_duration=args.clip_duration,
        num_frames=args.num_frames,
        clips_per_video=args.clips_per_video,
        output_dir=args.output_dir
    )
    
    # Setup subject directory
    subject_dir = Path(args.input_dir) / args.subject
    
    if not subject_dir.exists():
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1
    
    try:
        print("=== ADL Dataset Processor ===")
        print(f"Subject: {args.subject}")
        print(f"Input directory: {subject_dir}")
        print(f"Clip duration: {config.clip_duration}s")
        print(f"Frames per clip: {config.num_frames}")
        print(f"Clips per video: {config.clips_per_video}")
        print("-" * 50)
        
        # Process the subject
        processor = ADLDatasetProcessor(config)
        dataset_info = processor.process_subject(str(subject_dir))
        
        print("\n" + "="*50)
        print("✅ ADL dataset processing completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
