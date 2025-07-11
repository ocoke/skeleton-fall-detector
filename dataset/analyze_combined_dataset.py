#!/usr/bin/env python3
"""
Combined Dataset Analysis Script

This script analyzes both Fall and ADL processed datasets and provides
comprehensive statistics and comparisons.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List
from collections import Counter


def analyze_fall_data(landmarks_file: str) -> Dict[str, Any]:
    """Analyze fall detection landmarks data."""
    
    with open(landmarks_file, 'r') as f:
        data = json.load(f)
    
    analysis = {
        "dataset_type": "Fall",
        "subject": data["subject"],
        "total_videos": data["total_videos"],
        "successful_videos": data["successful_videos"],
        "total_clips": data["successful_videos"],  # Fall videos have 1 clip each
        "processing_config": data["processing_config"],
        "landmark_statistics": {
            "total_frames": 0,
            "frames_with_pose": 0,
            "pose_detection_rate": 0.0
        },
        "activity_distribution": {},
        "fall_type_distribution": {}
    }
    
    total_frames = 0
    frames_with_pose = 0
    fall_types = Counter()
    pre_activities = Counter()
    
    for video in data["videos"]:
        # Count fall types
        fall_type = video["fall_type"]
        fall_types[fall_type] += 1
        
        # Count pre-activities
        pre_activity = video["pre_activity"]
        pre_activities[pre_activity] += 1
        
        # Count frames and poses
        for frame in video["frames"]:
            total_frames += 1
            if frame["has_pose"]:
                frames_with_pose += 1
    
    analysis["landmark_statistics"]["total_frames"] = total_frames
    analysis["landmark_statistics"]["frames_with_pose"] = frames_with_pose
    analysis["landmark_statistics"]["pose_detection_rate"] = frames_with_pose / total_frames if total_frames > 0 else 0
    analysis["fall_type_distribution"] = dict(fall_types)
    analysis["activity_distribution"] = dict(pre_activities)
    
    return analysis


def analyze_adl_data(landmarks_file: str) -> Dict[str, Any]:
    """Analyze ADL landmarks data."""
    
    with open(landmarks_file, 'r') as f:
        data = json.load(f)
    
    analysis = {
        "dataset_type": "ADL",
        "subject": data["subject"],
        "total_videos": data["total_videos"],
        "total_clips": data["total_clips"],
        "successful_clips": data["successful_clips"],
        "processing_config": data["processing_config"],
        "landmark_statistics": {
            "total_frames": 0,
            "frames_with_pose": 0,
            "pose_detection_rate": 0.0
        },
        "activity_distribution": {},
        "clip_distribution": {}
    }
    
    total_frames = 0
    frames_with_pose = 0
    activities = Counter()
    clips_per_video = Counter()
    
    for video in data["videos"]:
        # Count clips per video
        num_clips = len(video["clips"])
        clips_per_video[num_clips] += 1
        
        for clip in video["clips"]:
            # Count dominant activities
            dominant_activity = clip["dominant_activity"]
            activities[dominant_activity] += 1
            
            # Count frames and poses
            for frame in clip["frames"]:
                total_frames += 1
                if frame["has_pose"]:
                    frames_with_pose += 1
    
    analysis["landmark_statistics"]["total_frames"] = total_frames
    analysis["landmark_statistics"]["frames_with_pose"] = frames_with_pose
    analysis["landmark_statistics"]["pose_detection_rate"] = frames_with_pose / total_frames if total_frames > 0 else 0
    analysis["activity_distribution"] = dict(activities)
    analysis["clip_distribution"] = dict(clips_per_video)
    
    return analysis


def print_combined_summary(fall_analysis: Dict[str, Any], adl_analysis: Dict[str, Any]) -> None:
    """Print a comprehensive summary comparing Fall and ADL datasets."""
    
    print("=" * 70)
    print("COMBINED FALL DETECTION & ADL DATASET SUMMARY")
    print("=" * 70)
    
    subject = fall_analysis.get("subject", adl_analysis.get("subject", "Unknown"))
    print(f"\n📁 Subject: {subject}")
    
    # Dataset overview
    print(f"\n📊 Dataset Overview:")
    print(f"   Fall Videos: {fall_analysis.get('successful_videos', 0)}")
    print(f"   ADL Videos: {adl_analysis.get('total_videos', 0)}")
    print(f"   Total Fall Clips: {fall_analysis.get('total_clips', 0)}")
    print(f"   Total ADL Clips: {adl_analysis.get('successful_clips', 0)}")
    
    # Pose detection comparison
    print(f"\n🎯 Pose Detection Comparison:")
    fall_stats = fall_analysis.get("landmark_statistics", {})
    adl_stats = adl_analysis.get("landmark_statistics", {})
    
    fall_rate = fall_stats.get("pose_detection_rate", 0) * 100
    adl_rate = adl_stats.get("pose_detection_rate", 0) * 100
    
    print(f"   Fall Detection Rate: {fall_rate:.1f}% ({fall_stats.get('frames_with_pose', 0)}/{fall_stats.get('total_frames', 0)})")
    print(f"   ADL Detection Rate:  {adl_rate:.1f}% ({adl_stats.get('frames_with_pose', 0)}/{adl_stats.get('total_frames', 0)})")
    
    total_frames = fall_stats.get('total_frames', 0) + adl_stats.get('total_frames', 0)
    total_poses = fall_stats.get('frames_with_pose', 0) + adl_stats.get('frames_with_pose', 0)
    overall_rate = (total_poses / total_frames * 100) if total_frames > 0 else 0
    print(f"   Overall Rate:        {overall_rate:.1f}% ({total_poses}/{total_frames})")
    
    # Activity distributions
    print(f"\n📈 Fall Type Distribution:")
    fall_types = fall_analysis.get("fall_type_distribution", {})
    for fall_type, count in fall_types.items():
        print(f"   • {fall_type}: {count} videos")
    
    print(f"\n🏃 Pre-Fall Activity Distribution:")
    pre_activities = fall_analysis.get("activity_distribution", {})
    for activity, count in pre_activities.items():
        print(f"   • {activity}: {count} videos")
    
    print(f"\n🎭 ADL Activity Distribution:")
    adl_activities = adl_analysis.get("activity_distribution", {})
    for activity, count in sorted(adl_activities.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {activity}: {count} clips")
    
    # Dataset balance analysis
    print(f"\n⚖️ Dataset Balance Analysis:")
    total_fall_clips = fall_analysis.get('total_clips', 0)
    total_adl_clips = adl_analysis.get('successful_clips', 0)
    total_clips = total_fall_clips + total_adl_clips
    
    if total_clips > 0:
        fall_percentage = (total_fall_clips / total_clips) * 100
        adl_percentage = (total_adl_clips / total_clips) * 100
        
        print(f"   Fall clips: {total_fall_clips} ({fall_percentage:.1f}%)")
        print(f"   ADL clips:  {total_adl_clips} ({adl_percentage:.1f}%)")
        
        if abs(fall_percentage - 50) > 20:
            print(f"   ⚠️  Warning: Dataset is imbalanced (should be close to 50/50)")
        else:
            print(f"   ✅ Dataset balance is good")
    
    # Processing configuration
    print(f"\n⚙️ Processing Configuration:")
    fall_config = fall_analysis.get("processing_config", {})
    adl_config = adl_analysis.get("processing_config", {})
    
    print(f"   Clip duration: {fall_config.get('clip_duration', 'N/A')}s")
    print(f"   Frames per clip: {fall_config.get('num_frames', 'N/A')}")
    print(f"   Detection confidence: {fall_config.get('detection_confidence', 'N/A')}")
    print(f"   ADL clips per video: {adl_config.get('clips_per_video', 'N/A')}")
    
    print("\n" + "=" * 70)


def create_combined_dataset(fall_analysis: Dict[str, Any], adl_analysis: Dict[str, Any], 
                          output_file: str) -> None:
    """Create a combined dataset summary file."""
    
    combined_data = {
        "dataset_summary": {
            "subject": fall_analysis.get("subject", adl_analysis.get("subject")),
            "creation_date": "2025-01-10",
            "total_videos": fall_analysis.get("successful_videos", 0) + adl_analysis.get("total_videos", 0),
            "total_clips": fall_analysis.get("total_clips", 0) + adl_analysis.get("successful_clips", 0),
            "fall_clips": fall_analysis.get("total_clips", 0),
            "adl_clips": adl_analysis.get("successful_clips", 0)
        },
        "fall_analysis": fall_analysis,
        "adl_analysis": adl_analysis,
        "recommendations": {
            "model_architecture": "LSTM or Transformer-based sequence model",
            "input_features": "33 MediaPipe landmarks × 9 frames = 297 features per sequence",
            "output_classes": ["Fall", "ADL"],
            "data_split_suggestion": "70% train, 15% validation, 15% test",
            "augmentation_suggestions": [
                "Temporal shift augmentation",
                "Landmark noise injection", 
                "Frame dropout",
                "Speed variation"
            ]
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(combined_data, f, indent=2)
    
    print(f"💾 Combined dataset summary saved to: {output_file}")


def main():
    """Main function to analyze both Fall and ADL datasets."""
    
    # Look for dataset outputs
    fall_output_dir = Path("dataset_output")
    adl_output_dir = Path("adl_output")
    
    if not fall_output_dir.exists() and not adl_output_dir.exists():
        print("❌ Error: Neither dataset_output nor adl_output directories found")
        print("   Please run the processors first")
        return 1
    
    # Find subjects
    fall_subjects = [d for d in fall_output_dir.iterdir() if d.is_dir()] if fall_output_dir.exists() else []
    adl_subjects = [d for d in adl_output_dir.iterdir() if d.is_dir()] if adl_output_dir.exists() else []
    
    # Get common subjects
    fall_subject_names = {s.name for s in fall_subjects}
    adl_subject_names = {s.name for s in adl_subjects}
    common_subjects = fall_subject_names.intersection(adl_subject_names)
    
    if not common_subjects:
        print("❌ Error: No common subjects found between Fall and ADL datasets")
        print(f"   Fall subjects: {list(fall_subject_names)}")
        print(f"   ADL subjects: {list(adl_subject_names)}")
        return 1
    
    print("🔍 Found common subjects:", list(common_subjects))
    
    for subject_name in common_subjects:
        print(f"\n{'='*20} Analyzing {subject_name} {'='*20}")
        
        # Analyze Fall data
        fall_landmarks_file = fall_output_dir / subject_name / "landmarks_data.json"
        adl_landmarks_file = adl_output_dir / subject_name / "adl_landmarks_data.json"
        
        fall_analysis = None
        adl_analysis = None
        
        if fall_landmarks_file.exists():
            try:
                fall_analysis = analyze_fall_data(str(fall_landmarks_file))
            except Exception as e:
                print(f"❌ Error analyzing Fall data for {subject_name}: {e}")
        else:
            print(f"⚠️ Warning: No Fall landmarks file found for {subject_name}")
        
        if adl_landmarks_file.exists():
            try:
                adl_analysis = analyze_adl_data(str(adl_landmarks_file))
            except Exception as e:
                print(f"❌ Error analyzing ADL data for {subject_name}: {e}")
        else:
            print(f"⚠️ Warning: No ADL landmarks file found for {subject_name}")
        
        if fall_analysis and adl_analysis:
            print_combined_summary(fall_analysis, adl_analysis)
            
            # Create combined dataset file
            combined_output_dir = Path("combined_dataset_output") / subject_name
            combined_output_dir.mkdir(parents=True, exist_ok=True)
            
            combined_file = combined_output_dir / "combined_dataset_summary.json"
            create_combined_dataset(fall_analysis, adl_analysis, str(combined_file))
            
        elif fall_analysis:
            print("⚠️ Only Fall data available - skipping combined analysis")
        elif adl_analysis:
            print("⚠️ Only ADL data available - skipping combined analysis")
    
    return 0


if __name__ == "__main__":
    exit(main())
