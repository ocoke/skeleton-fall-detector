# V9 GRU v2 Live-Prototype Handoff

## 1. Purpose and handoff status

This document is the decision-complete implementation handoff for the next
iteration of the v9 skeleton fall detector. It begins after the v9 pose
migration described in [the v9 migration handoff](v9-migration.md) and after
the first GRU search and frozen-test evaluation completed successfully.

The goal is a **single-person Raspberry Pi 5 CPU-only live prototype** with:

- timely fall-event recall of at least 90%;
- no more than two false-alarm episodes per hour;
- P95 alarm latency no greater than four seconds;
- explicit `INSUFFICIENT_POSE` behavior instead of treating missing skeletons
  as proof that no fall occurred; and
- one final evaluation on newly recorded, untouched data.

This is a research prototype. It is not a safety-certified, medical, or
life-critical alarm system.

### 1.1 What is already complete

- V9 is the default offline pose estimator.
- V9 means project release 9 using YOLO26 Nano Pose; it does not mean YOLOv9.
- The fixed v1 pose corpus contains 1,320 clips.
- The two-stage GRU search completed and selected `stage2_10`.
- The validation-selected threshold was evaluated once on the v1 test split.
- The raw capture and legacy clip-label paths have been audited.
- Small compatibility fixes described in Section 4 are present in the
  repository.

### 1.2 What this handoff asks the next engineer to implement

- session-level fall-event annotation;
- development-only grouped cross-validation over all existing sessions;
- event-balanced training and missing-pose robustness;
- validation-only alarm-policy selection;
- flexible model provenance without hard-coded checkpoint hashes;
- streaming replay and event-level evaluation;
- Raspberry Pi 5 export, parity, and soak testing; and
- collection and one-time evaluation of the new frozen holdout.

Do not overwrite the v1 outputs. Do not open the new holdout during model,
feature, threshold, debounce, export, or runtime selection.

---

## 2. V1 baseline and interpretation

Preserve these existing files as the immutable v1 baseline:

```text
builds/gru_v9/
├── best.pt
├── search_results.csv
├── validation_metrics.json
├── test_metrics.json
└── test_predictions.csv
```

The selected v1 configuration is:

| Setting | Value |
|---|---:|
| Trial | `stage2_10` |
| Seed | `42` |
| Best epoch | `21` |
| Sequence length | `24` frames |
| Keypoint threshold | `0.30` |
| Minimum keypoints | `6` |
| Hidden size | `128` |
| Frame MLP | `64` |
| Dropout | `0.1` |
| Learning rate | `0.001` |
| Frozen threshold | `0.7727575898170471` |

The frozen test result was 17 true positives, 137 true negatives, 31 false
positives, and 13 false negatives over 198 clips from nine sessions. Fall
recall was `0.5667`, precision `0.3542`, F1 `0.4359`, PR-AUC `0.4434`, ROC-AUC
`0.7063`, and MCC `0.3197`.

This is not a failed experiment: PR-AUC is materially above the 30/198 fall
prevalence. It is also not ready for live alarms. The operating point misses
13 of 30 fall clips and false positives cluster heavily in a few sessions.
The session-bootstrap ranges are wide.

The corpus audit also found a pose-quality shortcut:

- positive clips are generally more likely to contain a detected skeleton;
- many negative clips contain little or no pose information;
- all-zero pose sequences produce nearly identical low probabilities; and
- high-visibility negative sessions account for many false positives.

The GRU can therefore partially distinguish labels using visibility and
confidence patterns instead of fall motion. V2 must measure and reduce this
shortcut.

Because the test predictions and session errors have now been inspected, the
old test split becomes development data for v2. Keep its v1 report unchanged,
but do not describe any further use of those sessions as a frozen test.

---

## 3. Locked product and evaluation decisions

| Decision | Locked value |
|---|---|
| Milestone | Live research prototype |
| Pose estimator | V9 is the default |
| Runtime target | Raspberry Pi 5, CPU-only |
| Sensor | Existing Arducam ToF CSI path |
| Nominal capture rate | 8 FPS |
| Initial inference rate | Pose at 8 FPS; GRU score at 1 Hz |
| Alarm priority | Recall first |
| Timely-alarm limit | Four seconds after event onset |
| False-alarm limit | Two episodes/hour |
| Holdout subject scope | One consistently identified person |
| Holdout environment scope | Multiple scenes |
| Annotation | Session-level fall start/end frames with stable event IDs |
| V6 role | Informational comparison only |

The new holdout must contain at least 12 independent sessions, four scenes,
30 approved fall events, and 60 minutes of non-fall activity. Section 15 gives
the exact release protocol.

---

## 4. Capture and labeling audit

### 4.1 Current raw collector

[`src/capture/main.py`](../../src/capture/main.py) still implements the
Arducam API used by the existing corpus:

1. Open the CSI camera.
2. Request depth frames.
3. Sample frames at approximately 8 Hz.
4. Normalize depth by the configured physical range.
5. Optionally pad 180 x 240 frames to 240 x 240.
6. Save a complete `session.npz`.
7. Optionally generate overlapping three-second clips.

The audit made these compatibility fixes:

- SDK-backed depth and confidence arrays are copied before `releaseFrame`.
- Missing or shape-mismatched confidence is recorded as zero with a
  per-frame `conf_available` flag.
- Saved FPS uses `(frame_count - 1) / elapsed_time`, not
  `frame_count / elapsed_time`.
- Session and clip metadata state that confidence normalization is a legacy
  collector encoding, not a verified SDK-native range.
- Importing capture helpers away from a Raspberry Pi no longer requires the
  camera package; constructing the collector still fails clearly if the SDK
  is absent.

The stored `conf` channel remains backward compatible:

```text
clip(SDK confidence_data, 0, 255) / 255
```

This formula does **not** establish that raw SDK confidence is intrinsically
bounded by 255. New code must not make that claim. V9 uses depth rather than
this channel. `conf_available` allows later audits to distinguish a real
zero-confidence frame from missing SDK confidence.

The official Arducam installation and hardware smoke steps remain external to
this repository; use the [Arducam ToF quick-start guide](https://docs.arducam.com/Raspberry-Pi-Camera/Tof-camera/Quick-Start-Guide/)
and [Arducam ToF repository](https://github.com/ArduCAM/Arducam_tof_camera) for
the Pi camera environment.

### 4.2 Legacy clip labeler

[`src/preview/label.py`](../../src/preview/label.py) remains a **clip-level
legacy labeler**. The audit fixed the following concrete issues:

- `session.npz` and `.pose.npz` files no longer enter the clip queue;
- duplicate roots no longer duplicate work;
- existing labels are skipped unless `--relabel` is supplied;
- the confidence-preview trackbar updates during playback;
- `b` goes back while the clip is open;
- label-output parent directories are created; and
- raw arrays are structurally validated before display.

The legacy keys remain:

| Key | Action |
|---|---|
| `1` | Fall clip |
| `0` | Non-fall clip |
| `u` | Unsure clip |
| `k` | Skip without changing a label |
| `b` | Previous queued clip |
| Space | Pause/resume |
| Left/Right | Step while paused |
| `q` | Save and quit |

It is safe for reviewing or extending old clip labels, but it cannot create
the event intervals required by v2.

### 4.3 What has and has not been verified

The repository checks completed successfully:

```text
29 passed, 1 skipped
```

These tests cover the capture helpers, label-file filtering and atomic save,
manifest behavior, pose serialization, dataset loading, and a fake-predictor
integration path. The skipped test requires the local full label corpus.

The current development machine does not have the Arducam CSI hardware or its
Pi-only driver. Before recording official data, run this on the Pi:

```bash
python -c "import ArducamDepthCamera as ac; print(ac.__file__)"
python -m src.capture.main smoke_scene
```

Record for at least 30 seconds, stop with `r`, and inspect the resulting
session before continuing:

```bash
python -c "import json, numpy as np, pathlib; p=next(pathlib.Path('data').glob('smoke_scene_*/session.npz')); z=np.load(p,allow_pickle=False); m=json.loads(bytes(z['meta_json']).decode()); print(z['depth'].shape,z['conf'].shape,z['times'].shape,z['conf_available'].shape,m['saved_fps_est'])"
```

Required smoke result:

- all temporal lengths match and are greater than zero;
- depth and confidence spatial shapes match;
- timestamps are finite and strictly increasing;
- `saved_fps_est` is reported rather than assumed;
- stopping and starting a second session succeeds; and
- the saved depth preview is visually plausible.

Raw development sessions may be recorded after this smoke test. Do not record
or designate the final holdout until the v2 metadata CLI and event labeler in
Phase 1 are implemented.

---

## 5. Target data flow

```mermaid
flowchart LR
    A["Arducam session NPZ"] --> B["Session and event annotation"]
    B --> C["Validated v2 manifests"]
    C --> D["Flexible v9 model load and contract probe"]
    D --> E["Tracked COCO-17 pose sequences"]
    E --> F["Grouped development folds"]
    F --> G["Event-balanced GRU search"]
    G --> H["OOF threshold and alarm-policy selection"]
    H --> I["Frozen v2 bundle"]
    I --> J["Pi 5 export and streaming replay"]
    J --> K["Untouched holdout evaluation"]
```

The implementation must preserve source session timelines. Do not evaluate
event behavior by treating overlapping clips as independent falls.

---

## 6. Flexible provenance and integrity policy

This section supersedes the strict checkpoint-hash behavior in the original
v9 migration guide for the v2/live workflow. The v1 workflow and its frozen
artifacts remain unchanged.

### 6.1 Default policy

The default workflow must **not**:

- compare a model with a hard-coded SHA-256 constant;
- require one exact checkpoint byte sequence;
- require a SHA field in every source-manifest row;
- hash every NPZ before each extraction run;
- fail solely because the Ultralytics patch version differs; or
- require manifest/config hashes to load a GRU bundle.

The default workflow must always enforce:

- readable model and NPZ files;
- supported pose task;
- exactly 17 COCO keypoints or an explicit tested mapping to COCO-17;
- aligned box/keypoint result counts;
- expected array keys, dimensions, dtypes, finite/range rules, and coordinate
  systems;
- unique `(session_id, start_frame, end_frame)` clip identity;
- session-isolated folds;
- estimator, pose-schema, feature-schema, and alarm-policy compatibility; and
- explicit overwrite/resume behavior.

### 6.2 Model identity

Replace `--model-sha256` with:

| Argument | Required | Meaning |
|---|---:|---|
| `--model` | Yes | Local Ultralytics checkpoint or exported model path |
| `--model-id` | Yes | Human-controlled version, for example `tof-pose-v9-2026-08` |
| `--model-notes` | No | Short origin or experiment note |
| `--strict-integrity` | No | Opt-in checksum verification for a frozen release |

Record, but do not hard-code, the model filename, model ID, byte size,
modification time, Ultralytics version, Torch version, task, keypoint count,
and model metadata exposed by Ultralytics.

Before corpus extraction, load the model and run one synthetic and one real
development frame. Fail on an incompatible result contract, not on unfamiliar
model bytes.

When resuming extraction, reuse an existing pose artifact only when its
`model_id`, recorded file size/mtime, pose schema, preprocessing settings, and
source identity all match. Otherwise require `--overwrite` or a new output
directory. The operator must issue a new `model_id` when changing model
weights, even if the filename remains the same.

### 6.3 Data identity

Use readable deterministic IDs instead of hashed IDs:

```text
clip_<session_id>_<start_frame:08d>_<end_frame:08d>
```

Restrict `session_id` to `[A-Za-z0-9_-]+`. Detect duplicates with the identity
tuple. Record source-relative path, file size, and modification time in the
manifest. Structural validation remains mandatory.

An optional `--strict-integrity` mode may calculate source/model SHA-256 values
for final archival or transfer verification. These values are informational
run metadata unless a release manifest explicitly supplies an expected value.
There must be no checksum constant in Python source.

### 6.4 Library versions

Keep a supported range in normal installation metadata rather than enforcing
one patch at runtime. Record the actual version and run the model-contract
probe. Recommended starting range:

```text
ultralytics>=8.4.103,<9
```

If a newer model requires a newer Ultralytics release, update the supported
range and contract tests together. Never patch or monkey-patch checkpoint
pickle classes to force loading.

### 6.5 Final freeze

The final prototype directory is immutable by convention and carries a unique
release ID. `--strict-integrity` may generate checksums once for that directory,
but normal training, extraction, and replay must not depend on a previously
known hash.

---

## 7. V2 capture contract

### 7.1 Capture CLI

Extend the collector while retaining the legacy positional scene argument:

```text
python -m src.capture.main \
  --scene-id scene_a \
  --subject-id subject_001 \
  --camera-id arducam_tof_01 \
  --protocol-id fall_v2 \
  --output-root data_v2 \
  --target-fps 8 \
  --auto-slice none
```

| Argument | Default | Rule |
|---|---|---|
| `--scene-id` | none | Required for official v2 data |
| `--subject-id` | none | Required for official v2 data |
| `--camera-id` | none | Required for official v2 data |
| `--protocol-id` | `fall_v2` | Capture-protocol version |
| `--output-root` | `data` | Raw data root |
| `--target-fps` | `8` | Sampling target |
| `--auto-slice` | `none` | `none`, `train`, or `eval`; official holdout uses `none` |
| `--rotate-180` | false | Must be recorded in metadata |
| `--pad-square` | true | Must be recorded in metadata |
| `--camera-index` | `0` | CSI camera index |

Reject empty IDs and IDs outside `[A-Za-z0-9_-]+`. Generate session IDs as:

```text
<scene_id>_<UTC YYYYMMDDTHHMMSS>_<four-digit collision counter>
```

Use UTC in metadata. The collision counter prevents two sessions started in
the same second from sharing a directory.

### 7.2 Session NPZ schema

| Key | Shape/type | Contract |
|---|---|---|
| `depth` | `(T,H,W)` `float16` | Stored normalized depth in `[0,1]` |
| `conf` | `(T,H,W)` `float16` | Legacy confidence encoding in `[0,1]` |
| `conf_available` | `(T,)` `uint8` | One only when SDK confidence existed and matched depth |
| `times` | `(T,)` `float64` | Monotonic seconds from the capture clock |
| `meta_json` | scalar bytes | Metadata below |

Required `meta_json` fields:

```json
{
  "schema_version": 2,
  "session_id": "scene_a_20260810T120000_0000",
  "scene_id": "scene_a",
  "subject_id": "subject_001",
  "camera_id": "arducam_tof_01",
  "protocol_id": "fall_v2",
  "target_fps": 8,
  "saved_fps_est": 7.9,
  "range_mm": 4000.0,
  "rotated_180": false,
  "padded_240x240": true,
  "depth_encoding": "normalized_mm_by_range_mm",
  "confidence_encoding": "legacy_clip_sdk_0_255_div_255",
  "confidence_sdk_range_verified": false,
  "created_utc": "2026-08-10T12:00:00Z"
}
```

The numeric examples illustrate types and formatting; runtime values come
from the actual capture. Store the complete session before creating derived
clips. Event timing and replay use `times`, not nominal FPS.

---

## 8. Event annotation tool

Implement `src/preview/label_events.py`. It operates on `session.npz`, not
three-second clips.

### 8.1 CLI

```text
python -m src.preview.label_events \
  --sessions-root data_v2 \
  --sessions-out builds/annotations_v2/sessions.jsonl \
  --events-out builds/annotations_v2/events.jsonl \
  --annotator-id reviewer_001
```

The tool must autosave atomically after every event edit. `annotator_id` is a
pseudonymous audit label, not a personal name.

### 8.2 UI behavior

| Key | Action |
|---|---|
| Space | Pause/resume |
| Left/Right | Step one frame |
| Shift+Left/Right | Step eight frames |
| `[` | Set candidate fall start |
| `]` | Set candidate fall end |
| `a` | Add interval after validation |
| `d` | Delete selected interval after confirmation |
| `n` / `p` | Next/previous session |
| `s` | Save |
| `q` | Save and quit |

Display the current frame, frame index, monotonic time relative to session
start, measured FPS, session/scene IDs, and all event intervals on a timeline.
Confidence masking defaults to off.

### 8.3 Session-manifest row

```json
{
  "schema_version": 2,
  "session_id": "scene_a_20260810T120000_0000",
  "source_path": "scene_a_20260810T120000_0000/session.npz",
  "source_size": 123456,
  "source_mtime_ns": 123456789,
  "scene_id": "scene_a",
  "subject_id": "subject_001",
  "camera_id": "arducam_tof_01",
  "protocol_id": "fall_v2",
  "frame_count": 4800,
  "duration_seconds": 600.0,
  "saved_fps_est": 8.0,
  "partition": "development"
}
```

### 8.4 Event row

```json
{
  "schema_version": 2,
  "session_id": "scene_a_20260810T120000_0000",
  "event_id": "scene_a_20260810T120000_0000_fall_001",
  "event_type": "fall",
  "start_frame": 100,
  "end_frame": 132,
  "annotation_status": "approved",
  "annotator_id": "reviewer_001",
  "updated_utc": "2026-08-10T12:30:00Z"
}
```

`start_frame` is inclusive and `end_frame` is exclusive. Enforce
`0 <= start_frame < end_frame <= frame_count`. Approved fall events may not
overlap. Stable event IDs survive boundary corrections.

Legacy sessions without subject metadata use `subject_id: null` and
`subject_status: legacy_unverified`; do not infer identity from filenames.

---

## 9. Development manifests and folds

Implement `src/process/build_event_dataset.py`.

```text
python -m src.process.build_event_dataset \
  --legacy-manifest builds/manifests/fall_v1.jsonl \
  --sessions builds/annotations_v2/sessions.jsonl \
  --events builds/annotations_v2/events.jsonl \
  --output-dir builds/event_dataset_v2 \
  --folds 5 \
  --seed 42
```

Outputs:

| Artifact | Purpose |
|---|---|
| `clips.jsonl` | Validated clip identity, label, event association, and fold |
| `sessions.jsonl` | Canonical development session table |
| `events.jsonl` | Canonical approved event table |
| `folds.json` | Session-to-fold assignment |
| `validation_report.json` | Counts, conflicts, durations, and assertions |

### 9.1 Clip-to-event mapping

- Keep the current legacy clip label.
- For each positive clip, find approved events in the same session with a
  non-zero frame overlap.
- Assign the event with the largest overlap.
- Reject no-overlap and equal-overlap ties for manual correction.
- Reject a negative clip that overlaps an approved event.
- `unsure` clips are retained in audit counts but excluded from training and
  selection.

### 9.2 Fold construction

All 55 existing sessions are v2 development sessions. Build five folds grouped
strictly by `session_id`. Use a deterministic greedy assignment seeded by 42
that minimizes imbalance in:

1. approved fall-event count;
2. positive clip count;
3. non-fall duration; and
4. total session count.

Never split one session across folds. Emit the fold table once and reuse it
across all features, architectures, seeds, thresholds, and alarm policies.

---

## 10. Pose extraction with replaceable models

Update [`src/process/pose.py`](../../src/process/pose.py) according to Section
6, while preserving canonical depth conversion, temporal person association,
and the `.pose.npz` coordinate contract.

Target command:

```text
python -m src.process.pose \
  --manifest builds/event_dataset_v2/clips.jsonl \
  --model models/v9_current.pt \
  --model-id tof-pose-v9-2026-08 \
  --out-dir builds/pose_v9_v2 \
  --batch-size 32 \
  --save-video-sample-rate 0.02
```

Remove the default hard-coded checkpoint SHA/size gate and exact patch-version
failure. Retain an opt-in `--strict-integrity` path for archived releases.

The extraction run manifest must record:

- run ID and timestamps;
- model ID, path, size, mtime, task, and keypoint count;
- actual Python, NumPy, Torch, Ultralytics, and OpenCV versions;
- input size, depth conversion, detection/keypoint thresholds, tracker settings,
  and device;
- pose schema version;
- source-manifest path and structural row counts;
- completed, skipped, and failed clip IDs; and
- output pose-quality summaries by session and label.

No hash field is required to train. A changed model ID or incompatible schema
must prevent stale-pose reuse.

---

## 11. Dataset and event-balanced training

Extend [`src/model/dataset.py`](../../src/model/dataset.py) without breaking
the existing return tuple:

```python
PoseSequenceDataset(
    root,
    split=None,
    fold=None,
    T=24,
    feature_variant="f6",
    pose_dropout_probability=0.0,
    return_metadata=False,
)
```

With `return_metadata=True`, return a dictionary containing `clip_id`,
`session_id`, `event_id`, start/end frames, FPS, scene ID, and fold.

### 11.1 Feature variants

| Variant | Per-joint features | Frame mask |
|---|---|---|
| `f6` | Confidence-weighted normalized `x,y`, velocity `vx,vy`, confidence, valid flag | Current confidence-weighted mask |
| `f4_geometry` | Unweighted normalized `x,y,vx,vy`; invalid joints zero | Binary valid-frame mask |

Training-only pose dropout has candidate probabilities `{0.0, 0.2}`. When
enabled, select one contiguous block of one to four frames uniformly and zero
its pose features and frame mask. Derive the augmentation from the training
seed, epoch, and clip ID so reruns are deterministic. Never augment validation,
OOF, replay, or holdout inputs.

### 11.2 Weighted BCE

Replace clip-count `pos_weight` with unreduced BCE and sample weights:

1. Positive clips belonging to one event sum to weight one.
2. Negative clips belonging to one session sum to weight one.
3. Normalize all positive weights to contribute half of the batch-independent
   corpus weight.
4. Normalize all negative weights to contribute the other half.
5. Normalize the final weighted loss by the sum of weights in the batch.

This prevents overlapping clips and long sessions from dominating learning.

---

## 12. Search, OOF selection, and checkpoint format

Create `configs/gru_v9_v2.yaml` with the following fixed search.

### 12.1 Stage 1: features

Use GRU hidden size 64, MLP 64, dropout `0.1`, learning rate `0.001`, seed 42,
and all five folds.

| Parameter | Values |
|---|---|
| Keypoint threshold | `0.20`, `0.30`, `0.40` |
| Minimum keypoints/frame | `4`, `6`, `8` |
| Feature variant | `f6`, `f4_geometry` |
| Pose-dropout probability | `0.0`, `0.2` |

Retain the two best configurations using the alarm selector in Section 13.

### 12.2 Stage 2: architecture

For each retained feature configuration, search:

| Parameter | Values |
|---|---|
| Hidden size | `64`, `128` |
| Frame MLP | `64`, `128` |
| Dropout | `0.1`, `0.3` |
| Learning rate | `0.0003`, `0.001` |

Retain the three best complete configurations, then rerun each across seeds
`42`, `314`, and `2026`. Select using pooled OOF predictions; the test/holdout
loader must not be constructible from the training command.

### 12.3 Final training

Retrain the selected configuration on all development sessions. Use the median
best epoch across selected folds/seeds and do not perform early stopping on the
holdout.

Checkpoint bundle format version 2:

```text
format_version: 2
model_state
model_config: {k, f, hidden_size, mlp_size, dropout}
feature_config: {variant, sequence_length, cadence_fps, kp_conf_threshold,
                 min_kps, ema, pose_dropout_probability}
quality_policy: {minimum_valid_frames}
alarm_policy: {threshold, score_stride_frames, hits_required, history_size,
               latch_seconds, cooldown_seconds}
training: {folds, seeds, optimizer, learning_rate, weight_decay, epoch}
estimator: {model_id, pose_schema_version}
data: {dataset_id, event_schema_version, fold_table_id}
development_metrics
```

Hashes are optional archival fields, not loader requirements.

---

## 13. Streaming alarm semantics

Implement `src/process/eval_stream.py` and share its state machine with the Pi
runtime. Offline replay and live behavior must be identical.

At 8 FPS:

- maintain the latest 24 pose frames;
- score once per eight new frames;
- evaluate quality before invoking the GRU;
- emit `INSUFFICIENT_POSE` if fewer than the selected 6 or 12 frames are valid;
- otherwise emit a probability and update alarm history;
- latch `FALL_ALARM` for five seconds after triggering; and
- enforce a 30-second cooldown for episode counting.

Jointly search:

- quality minimum `{6,12}` frames;
- all unique pooled OOF probability thresholds plus `0.0`, `0.5`, and `1.0`;
- debounce `1-of-1`, `2-of-2`, and `2-of-3` one-second scores.

Definitions:

- **Timely detection:** first alarm onset from the annotated event start through
  four seconds after start.
- **Late detection:** an alarm inside the event but later than four seconds.
- **Miss:** no timely alarm; insufficient pose does not exclude the event.
- **False alarm:** alarm onset outside all approved fall intervals.
- **False-alarm episode:** alarm onsets separated by less than cooldown are one
  episode.
- **Availability:** score-producing windows divided by all eligible windows.

A candidate is eligible only if pooled OOF timely event recall is at least
90%, P95 timely latency is no greater than four seconds, and availability is
at least 90%.

Select among eligible candidates by this exact tuple:

1. lowest false-alarm episodes/hour;
2. highest worst-fold timely event recall;
3. highest pooled event-level PR-AUC;
4. smallest parameter count; and
5. highest decision threshold.

If none qualify, save diagnostics with `release_candidate: false`; do not
silently relax the gates.

---

## 14. Raspberry Pi 5 runtime

The pinned v9 upstream revision does not publish a Pi 5 v9 benchmark. Export
and measure the actual custom model. Start with NCNN, OpenVINO, and ONNX; the
[Ultralytics Raspberry Pi guide](https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/raspberry-pi.md)
provides the general export/runtime background.

### 14.1 Export and parity

Implement `src/runtime/export_pose.py` and `src/runtime/live.py`.

```text
python -m src.runtime.export_pose \
  --model models/v9_current.pt \
  --model-id tof-pose-v9-2026-08 \
  --formats ncnn openvino onnx \
  --imgsz 256 \
  --output-dir builds/pi5_v2/exports

python -m src.runtime.benchmark_pose \
  --exports-dir builds/pi5_v2/exports \
  --calibration-manifest builds/event_dataset_v2/clips.jsonl \
  --output builds/pi5_v2/benchmark.json
```

Use at least 1,000 stratified development frames. A backend passes only if:

- selected-person detection agreement is at least 99%;
- mutually valid joint displacement median is at most one pixel and P95 at
  most three pixels;
- keypoint-confidence absolute error P95 is at most `0.02`;
- thresholded window decisions agree at least 99.5%;
- no timely event detection is lost; and
- no false-alarm episode is added during full development replay.

Choose the fastest passing backend. Record backend/library versions and export
settings; do not require an export checksum in normal runtime.

### 14.2 Live pipeline

Use separate bounded capture and inference queues. Never allow inference lag to
grow without bound. The UI/status output must distinguish:

```text
STARTING
NORMAL
WATCH
FALL_ALARM
COOLDOWN
INSUFFICIENT_POSE
CAMERA_ERROR
MODEL_ERROR
```

Run a 30-minute soak. Pass conditions:

- at least 99% of captured frames are processed;
- pose P95 is at most 110 ms;
- total frame-pipeline P95 is at most 125 ms;
- GRU plus state machine P95 is at most 20 ms;
- no crash or unbounded queue/memory growth occurs; and
- camera disconnect produces `CAMERA_ERROR` and an attempted controlled
  restart, not `NORMAL`.

If no export sustains 8 FPS, make one explicit fallback:

1. capture at 8 FPS;
2. process every second frame at 4 FPS;
3. regenerate development sequences at 4 FPS;
4. change the GRU window to 12 frames and score every four frames; and
5. repeat cross-validation, alarm selection, freeze, parity, and holdout.

Do not use the 8 FPS checkpoint with silently dropped/interpolated frames.

---

## 15. New holdout protocol

### 15.1 Collection minimum

After the complete model, feature, threshold, alarm policy, export, and runtime
are frozen, collect:

- four meaningfully different scenes;
- at least three independent sessions per scene;
- at least 12 sessions total;
- one stable pseudonymous subject;
- at least seven approved falls per scene and at least 30 overall;
- at least 15 non-fall minutes per scene and at least 60 minutes overall; and
- multiple capture days.

Use only the existing safely approved staged-fall protocol. Include challenging
non-fall activities already permitted by that protocol, such as sitting,
lying down, bending, and floor transitions. Do not change camera placement,
model, thresholds, or code selectively after seeing holdout labels.

Set `partition: holdout` when registering these sessions. Training and search
commands must reject holdout rows.

### 15.2 Freeze record

Before the first labeled holdout replay, write:

```text
builds/releases/v9-gru-v2-<release-id>/release.json
```

It contains the release ID, bundle path, model ID, export backend, config,
alarm policy, package versions, capture protocol, and creation time. Optional
checksums may be emitted by `--strict-integrity`; no code constant is involved.

### 15.3 One-time evaluation

```text
python -m src.process.eval_stream \
  --checkpoint builds/releases/v9-gru-v2-<release-id>/best.pt \
  --pose-root builds/pose_v9_v2_holdout \
  --sessions builds/holdout_v2/sessions.jsonl \
  --events builds/holdout_v2/events.jsonl \
  --partition holdout \
  --output-dir builds/releases/v9-gru-v2-<release-id>/holdout
```

Release only if:

| Criterion | Gate |
|---|---:|
| Timely event recall | At least 90%; at least 27/30 |
| False-alarm episodes | At most 2/hour |
| P95 timely latency | At most 4 seconds |
| Pose availability | At least 90% |
| Development/holdout session overlap | Zero |
| Post-holdout threshold/policy changes | Zero |
| Export parity and Pi soak | Pass |

Report per-session and per-scene metrics, Wilson intervals for timely recall,
an exact Poisson interval for false alarms/hour, and session-bootstrap intervals
for secondary metrics.

If any gate fails, mark `prototype_no_go`. Do not tune on that holdout. Move it
into the next development corpus, correct the system, freeze a new release,
and collect another untouched holdout.

---

## 16. Ordered implementation phases

### Phase 0 — Preserve and audit

- [ ] Copy or rename the current v1 outputs so v2 cannot overwrite them.
- [ ] Record that the old test was opened and is development-only for v2.
- [ ] Run the Pi camera smoke procedure in Section 4.3.
- [ ] Confirm legacy clip labeling works with a temporary label file.

### Phase 1 — Capture metadata and event labels

- [ ] Add the v2 capture CLI and metadata fields in Section 7.
- [ ] Keep the current positional scene argument as a deprecated alias.
- [ ] Implement the session event labeler in Section 8.
- [ ] Annotate and review all existing development fall intervals.
- [ ] Validate event and session manifests atomically.

### Phase 2 — Flexible model/data provenance

- [ ] Remove hard-coded model hash and size gates from the default extractor.
- [ ] Replace them with model ID, size/mtime, and contract probes.
- [ ] Make strict checksums opt-in.
- [ ] Remove required hash fields from training/evaluation compatibility gates.
- [ ] Retain schema, model ID, feature, split, and structural compatibility.

### Phase 3 — Event-aware training

- [ ] Build the five immutable development folds.
- [ ] Add metadata returns, feature variants, augmentation, and sample weights.
- [ ] Generate pooled OOF predictions for every candidate.
- [ ] Select the model and alarm policy exactly as Sections 12 and 13 specify.
- [ ] Retrain on all development sessions and emit a v2 bundle.

### Phase 4 — Pi export and runtime

- [ ] Export NCNN, OpenVINO, and ONNX candidates.
- [ ] Run frame-, probability-, event-, and alarm-parity checks.
- [ ] Implement the bounded streaming runtime and visible quality/error states.
- [ ] Pass the 30-minute Pi soak or execute the complete 4 FPS fallback.

### Phase 5 — Freeze and holdout

- [ ] Create the immutable release directory and release record.
- [ ] Capture and annotate the required untouched holdout.
- [ ] Run evaluation once.
- [ ] Publish a pass/no-go report without post-hoc tuning.

---

## 17. Expected artifact tree

```text
builds/
├── annotations_v2/
│   ├── sessions.jsonl
│   └── events.jsonl
├── event_dataset_v2/
│   ├── clips.jsonl
│   ├── sessions.jsonl
│   ├── events.jsonl
│   ├── folds.json
│   └── validation_report.json
├── pose_v9_v2/
│   ├── fold_0/ ... fold_4/
│   ├── vis/
│   └── run_manifest.json
├── gru_v9_v2/
│   ├── stage1_results.csv
│   ├── stage2_results.csv
│   ├── seed_results.csv
│   ├── oof_predictions.csv
│   ├── alarm_search.csv
│   ├── development_metrics.json
│   └── best.pt
├── pi5_v2/
│   ├── exports/
│   ├── benchmark.json
│   ├── parity.json
│   └── soak.json
├── holdout_v2/
│   ├── sessions.jsonl
│   └── events.jsonl
└── releases/
    └── v9-gru-v2-<release-id>/
        ├── release.json
        ├── best.pt
        ├── runtime-config.yaml
        ├── holdout/
        │   ├── event_metrics.json
        │   ├── session_metrics.csv
        │   ├── alarm_episodes.csv
        │   └── score_timeline.csv
        └── optional-checksums.txt
```

Raw sensor data, pose archives, weights, exports, and evaluation outputs remain
untracked generated artifacts.

---

## 18. Required tests

### Unit

- Session/event schema validation and interval bounds.
- Capture FPS interval calculation and missing-confidence flags.
- Atomic label/event save and recovery after interruption.
- Clip-to-event association and conflict rejection.
- Deterministic five-fold assignment.
- Event/session sample weights and loss normalization.
- F6 and F4 feature contracts.
- Deterministic training-only pose dropout.
- Quality state, debounce, latch, cooldown, and alarm-episode counting.
- Flexible model identity and strict-integrity opt-in behavior.

### Integration

- Synthetic session through event annotation, manifest, pose extraction,
  dataset features, GRU forward pass, and streaming evaluation.
- Training cannot construct a holdout loader.
- Every session occurs in exactly one development fold.
- Every OOF score comes from a model that did not train on that session.
- Offline and streaming replay produce identical window scores and alarm states.
- Changing `model_id` prevents stale artifact reuse without requiring a hash.

### Hardware and real-model

- Arducam start, stop, save, second-start, and disconnect recovery on Pi 5.
- Current and replacement pose checkpoints pass the result-contract probe.
- Export parity on the stratified frame set.
- Full development event replay for each runtime backend.
- Thirty-minute Pi soak.

### Final evaluation

- Exact holdout counts and durations.
- Zero session overlap and zero duplicate IDs.
- Frozen release configuration loaded unchanged.
- Event, latency, availability, and false-alarm gates evaluated once.

---

## 19. Troubleshooting and risks

| Symptom | Likely cause | Required response |
|---|---|---|
| Camera package imports on Pi but collector cannot open CSI | Driver/camera index mismatch | Run the official Arducam demo, verify CSI index, then rerun the smoke test |
| Second recording cannot start | SDK/driver lifecycle issue | Verify `stop()` and `close()`, restart the process, and record the SDK version |
| Depth/confidence shapes differ | Missing or incompatible confidence buffer | Preserve depth, set `conf_available=0`, store zeros for legacy confidence, and report the rate |
| New confidence values exceed 255 | SDK output is not intrinsically 8-bit | Preserve the legacy encoded channel only for compatibility; do not reinterpret it as raw confidence |
| Event labeler shows wrong timing | Nominal FPS used instead of `times` | Derive display time from captured timestamps |
| Model loads but yields a different keypoint layout | Incompatible replacement checkpoint | Require an explicit tested COCO-17 mapping or reject it |
| Ultralytics patch version differs | Model/environment update | Warn, record the version, and run the contract smoke; do not fail on version alone |
| Existing poses are reused after a model change | Operator reused the model ID | Require a new model ID or `--overwrite`; compare recorded size/mtime and settings |
| OOF result looks good but one fold fails badly | Session/scene instability | Apply the worst-fold recall tie-break and collect more development sessions |
| Low false alarms come from many unknown windows | Quality gate gaming availability | Enforce the 90% availability gate and count unknown fall intervals as misses |
| Pi cannot sustain 8 FPS | Export/runtime too slow | Execute the complete 4 FPS retraining path; never silently drop frames |
| Holdout fails | Generalization or operating-policy failure | Mark no-go, add it to future development, and collect a new untouched holdout after refreezing |

---

## 20. Non-goals

- No v9 pose-model retraining in this milestone.
- No multi-person identity product support.
- No medical or safety certification claim.
- No automatic emergency-service notification.
- No raw data, model weight, export, or generated-build commits.
- No v6 performance gate.
- No post-hoc threshold adjustment using the new holdout.
- No mandatory SHA-256 verification in ordinary development runs.

---

## 21. Completion checklist

- [ ] Capture and legacy label smoke tests pass on the Raspberry Pi 5.
- [ ] All existing sessions have reviewed event annotations.
- [ ] Five session-isolated development folds are frozen.
- [ ] Default extraction accepts compatible updated model weights without a
      source-code checksum change.
- [ ] Structural model and data validation remains strict.
- [ ] OOF selection meets recall, latency, availability, and false-alarm rules.
- [ ] Pi export parity and 30-minute soak pass.
- [ ] At least 12 new holdout sessions, 30 falls, and 60 non-fall minutes exist.
- [ ] Holdout has never been used for selection.
- [ ] One-time holdout evaluation passes every release gate, or the release is
      explicitly marked `prototype_no_go`.
- [ ] The final report includes per-session/per-scene metrics and uncertainty.

At completion, another engineer should be able to reproduce the development
selection from the recorded fold table and identifiers, replace a compatible
pose checkpoint without editing Python constants, and run the frozen live
prototype on a Raspberry Pi 5 without consulting additional design notes.
