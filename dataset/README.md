# Fall Detection & ADL Dataset Processor

This project provides comprehensive tools for processing both fall detection and ADL (Activities of Daily Living) video datasets using MediaPipe pose detection to create training data for fall detection models.

## Overview

The system processes fall detection videos by:
1. Reading CSV metadata files to extract fall timing information
2. Extracting 3-second clips centered on fall events
3. Sampling 9 frames equally spaced across each clip
4. Running MediaPipe pose detection on each frame
5. Saving landmark data and visualizations for model training

## Files

- `process_fall_dataset.py` - Fall detection video processing script
- `process_adl_dataset.py` - ADL (non-falling) video processing script
- `analyze_dataset.py` - Individual dataset analysis tool
- `analyze_combined_dataset.py` - Combined dataset analysis and comparison tool
- `main.py` - Original single video processing example

## Usage

### Process Fall Detection Videos

```bash
python3 process_fall_dataset.py --subject "Subject 1" --input_dir . --output_dir dataset_output
```

### Process ADL Videos

```bash
python3 process_adl_dataset.py --subject "Subject 1" --input_dir . --output_dir adl_output --clips_per_video 2
```

**ADL-Specific Parameters:**
- `--clips_per_video`: Number of clips to extract per video (default: 3)
  - For 10-second videos: extracts beginning, middle, and end clips
  - For shorter videos: adapts automatically

### Analyze Combined Dataset

```bash
python3 analyze_combined_dataset.py
```

This generates comprehensive statistics comparing fall and ADL datasets:
- Pose detection rates comparison
- Activity distribution analysis
- Dataset balance assessment
- Model training recommendations

## Dataset Structure

### Fall Detection Input Structure
```
dataset/
├── Subject 1/
│   ├── Fall.csv          # Metadata file with timing information
│   └── Fall/             # Video files directory
│       ├── 01.mp4
│       ├── 02.mp4
│       └── ...
└── Subject 2/
    ├── Fall.csv
    └── Fall/
        └── ...
```

### Fall Detection Output Structure
```
dataset_output/
├── Subject 1/
│   ├── landmarks_data.json     # Complete landmark dataset
│   ├── dataset_analysis.json   # Analysis summary
│   └── visualizations/         # Frame sequence visualizations
│       ├── 01_sequence.png
│       ├── 02_sequence.png
│       └── ...
└── Subject 2/
    └── ...
```

### ADL Dataset Structure

#### Input Structure
```
dataset/
├── Subject 1/
│   ├── ADL.csv          # Metadata file with activity timing
│   └── ADL/             # Video files directory
│       ├── 04.mp4
│       ├── 05.mp4
│       └── ...
└── Subject 2/
    └── ...
```

#### ADL Output Structure
```
adl_output/
├── Subject 1/
│   ├── adl_landmarks_data.json    # Complete ADL landmark dataset
│   └── visualizations/            # Clip sequence visualizations
│       ├── 05_clip1_sequence.png  # First clip from video 05
│       ├── 05_clip2_sequence.png  # Second clip from video 05
│       └── ...
└── Subject 2/
    └── ...
```

#### Combined Analysis Output
```
combined_dataset_output/
├── Subject 1/
│   └── combined_dataset_summary.json  # Comprehensive analysis
└── Subject 2/
    └── ...
```

## Data Format

### Landmarks Data JSON Structure

```json
{
  "subject": "Subject 1",
  "total_videos": 15,
  "successful_videos": 15,
  "processing_config": {
    "clip_duration": 3.0,
    "num_frames": 9,
    "detection_confidence": 0.5
  },
  "videos": [
    {
      "video_file": "01.mp4",
      "fall_type": "Falling (SW)",
      "fall_range": [3.4, 6.0],
      "clip_range": [3.0, 6.0],
      "pre_activity": "Sitting",
      "description": "Falling from sitting on chair...",
      "frames": [
        {
          "frame_index": 0,
          "timestamp": 3.0,
          "landmarks": {
            "landmark_0": {
              "x": 0.473,
              "y": 0.514,
              "z": -0.452,
              "visibility": 0.998
            },
            // ... 32 more landmarks (33 total)
          },
          "has_pose": true
        },
        // ... 8 more frames
      ]
    },
    // ... more videos
  ]
}
```

### MediaPipe Landmarks

Each frame contains 33 pose landmarks with:
- `x`, `y`: Normalized coordinates (0-1)
- `z`: Relative depth
- `visibility`: Detection confidence (0-1)

Landmark indices follow MediaPipe's pose model:
- 0: Nose
- 1-10: Face landmarks
- 11-16: Torso landmarks
- 17-22: Left arm landmarks
- 23-28: Right arm landmarks
- 29-32: Hip landmarks

## Time Range Processing Logic

1. **Fall duration ≥ 3 seconds**: Use first 3 seconds of fall
2. **Fall duration < 3 seconds**: Extend backwards to include pre-fall activity
3. **Ensure exactly 3-second clips** for consistent model input

## Fall Types

- **SW**: Side-wise fall
- **FW**: Forward fall  
- **BW**: Backward fall

## Pre-Activities

- **Sitting**: Person was sitting before fall
- **Standing**: Person was standing before fall
- **Walking**: Person was walking before fall

## Requirements

- Python 3.7+
- OpenCV (`cv2`)
- MediaPipe (`mediapipe`)
- Matplotlib (`matplotlib`)
- NumPy (`numpy`)
- Pandas (`pandas`)

## Example Results

### Subject 1 Combined Dataset Summary:
- **Fall Videos**: 15 videos → 15 clips (46.9%)
- **ADL Videos**: 16 videos → 17 clips (53.1%) 
- **Total Clips**: 32 clips with balanced fall/non-fall distribution
- **Overall Pose Detection**: 85.8% (247/288 frames)
- **Fall Detection Rate**: 77.8%
- **ADL Detection Rate**: 92.8%

### Activity Distribution:
- **Fall Types**: 8 Sideways, 3 Forward, 4 Backward
- **Pre-Fall Activities**: 5 Sitting, 4 Walking, 6 Standing
- **ADL Activities**: 7 Walking, 6 Sitting, 4 Reading clips

## Model Training Recommendations

Based on the processed dataset:

1. **Architecture**: LSTM or Transformer-based sequence model
2. **Input Features**: 33 MediaPipe landmarks × 9 frames = 297 features per sequence
3. **Output Classes**: Binary classification (Fall vs ADL)
4. **Data Split**: 70% train, 15% validation, 15% test
5. **Augmentation Techniques**:
   - Temporal shift augmentation
   - Landmark noise injection
   - Frame dropout simulation
   - Speed variation

## Data Quality Notes

- **Pose Detection Variance**: ADL videos show higher pose detection rates (92.8%) compared to fall videos (77.8%)
- **Activity Labeling**: Each clip includes detailed activity timing and overlap information
- **Balanced Dataset**: Good balance between fall and non-fall samples for training
- **Temporal Consistency**: All clips are exactly 3 seconds with 9 equally-spaced frames
