#!/usr/bin/env python3
"""
Dataset Summary and Verification Script

This script analyzes the processed fall detection dataset and provides
a summary of the extracted landmarks data.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any


def analyze_landmarks_data(landmarks_file: str) -> Dict[str, Any]:
    """Analyze the landmarks data and provide statistics."""
    
    with open(landmarks_file, 'r') as f:
        data = json.load(f)
    
    analysis = {
        "subject": data["subject"],
        "total_videos": data["total_videos"],
        "successful_videos": data["successful_videos"],
        "success_rate": data["successful_videos"] / data["total_videos"],
        "processing_config": data["processing_config"],
        "video_analysis": [],
        "landmark_statistics": {
            "total_frames": 0,
            "frames_with_pose": 0,
            "frames_without_pose": 0,
            "pose_detection_rate": 0.0
        }
    }
    
    total_frames = 0
    frames_with_pose = 0
    
    for video in data["videos"]:
        video_stats = {
            "video_file": video["video_file"],
            "fall_type": video["fall_type"],
            "pre_activity": video["pre_activity"],
            "fall_duration": video["fall_range"][1] - video["fall_range"][0],
            "clip_range": video["clip_range"],
            "frames_with_pose": 0,
            "total_frames": len(video["frames"])
        }
        
        for frame in video["frames"]:
            total_frames += 1
            if frame["has_pose"]:
                frames_with_pose += 1
                video_stats["frames_with_pose"] += 1
        
        video_stats["pose_detection_rate"] = video_stats["frames_with_pose"] / video_stats["total_frames"]
        analysis["video_analysis"].append(video_stats)
    
    analysis["landmark_statistics"]["total_frames"] = total_frames
    analysis["landmark_statistics"]["frames_with_pose"] = frames_with_pose
    analysis["landmark_statistics"]["frames_without_pose"] = total_frames - frames_with_pose
    analysis["landmark_statistics"]["pose_detection_rate"] = frames_with_pose / total_frames if total_frames > 0 else 0
    
    return analysis


def print_dataset_summary(analysis: Dict[str, Any]) -> None:
    """Print a formatted summary of the dataset analysis."""
    
    print("=" * 60)
    print("FALL DETECTION DATASET SUMMARY")
    print("=" * 60)
    
    print(f"\n📁 Subject: {analysis['subject']}")
    print(f"📊 Videos processed: {analysis['successful_videos']}/{analysis['total_videos']} ({analysis['success_rate']:.1%})")
    
    print(f"\n⚙️  Processing Configuration:")
    config = analysis['processing_config']
    print(f"   • Clip duration: {config['clip_duration']}s")
    print(f"   • Frames per clip: {config['num_frames']}")
    print(f"   • Detection confidence: {config['detection_confidence']}")
    
    print(f"\n🎯 Landmark Detection Statistics:")
    stats = analysis['landmark_statistics']
    print(f"   • Total frames: {stats['total_frames']}")
    print(f"   • Frames with pose: {stats['frames_with_pose']}")
    print(f"   • Frames without pose: {stats['frames_without_pose']}")
    print(f"   • Overall pose detection rate: {stats['pose_detection_rate']:.1%}")
    
    print(f"\n📹 Video Analysis:")
    print(f"{'Video':<8} {'Fall Type':<12} {'Pre-Activity':<10} {'Duration':<8} {'Pose Rate':<10}")
    print("-" * 60)
    
    for video in analysis['video_analysis']:
        fall_type_short = video['fall_type'].split('(')[1].rstrip(')') if '(' in video['fall_type'] else video['fall_type'][:8]
        pre_activity_short = video['pre_activity'][:10]
        duration = f"{video['fall_duration']:.1f}s"
        pose_rate = f"{video['pose_detection_rate']:.1%}"
        
        print(f"{video['video_file']:<8} {fall_type_short:<12} {pre_activity_short:<10} {duration:<8} {pose_rate:<10}")
    
    print(f"\n📈 Fall Type Distribution:")
    fall_types = {}
    for video in analysis['video_analysis']:
        fall_type = video['fall_type']
        if fall_type not in fall_types:
            fall_types[fall_type] = 0
        fall_types[fall_type] += 1
    
    for fall_type, count in fall_types.items():
        print(f"   • {fall_type}: {count} videos")
    
    print(f"\n🏃 Pre-Activity Distribution:")
    pre_activities = {}
    for video in analysis['video_analysis']:
        pre_activity = video['pre_activity']
        if pre_activity not in pre_activities:
            pre_activities[pre_activity] = 0
        pre_activities[pre_activity] += 1
    
    for pre_activity, count in pre_activities.items():
        print(f"   • {pre_activity}: {count} videos")
    
    print("\n" + "=" * 60)


def main():
    """Main function to analyze and summarize the dataset."""
    
    # Look for dataset output
    output_dir = Path("dataset_output")
    
    if not output_dir.exists():
        print("❌ Error: dataset_output directory not found")
        print("   Please run the fall dataset processor first")
        return 1
    
    subjects = [d for d in output_dir.iterdir() if d.is_dir()]
    
    if not subjects:
        print("❌ Error: No subject directories found in dataset_output")
        return 1
    
    print("🔍 Found subjects:", [s.name for s in subjects])
    
    for subject_dir in subjects:
        landmarks_file = subject_dir / "landmarks_data.json"
        
        if not landmarks_file.exists():
            print(f"⚠️  Warning: No landmarks_data.json found for {subject_dir.name}")
            continue
        
        try:
            analysis = analyze_landmarks_data(str(landmarks_file))
            print_dataset_summary(analysis)
            
            # Save analysis to file
            analysis_file = subject_dir / "dataset_analysis.json"
            with open(analysis_file, 'w') as f:
                json.dump(analysis, f, indent=2)
            
            print(f"💾 Analysis saved to: {analysis_file}")
            
        except Exception as e:
            print(f"❌ Error analyzing {subject_dir.name}: {e}")
    
    return 0


if __name__ == "__main__":
    exit(main())
