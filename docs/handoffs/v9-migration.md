# V9 Pose Migration Engineering Handoff

| Handoff field | Value |
| --- | --- |
| Status | Approved implementation design; implementation not yet started |
| Primary objective | Replace the default v6 skeleton-extraction path with the v9 pose estimator while preserving the GRU's COCO-17 input contract |
| Default estimator after migration | v9 |
| Legacy status | v6 remains available for reference measurements only |

## 1. Executive summary

This repository currently trains a GRU fall classifier from COCO-17 skeleton sequences produced by an EdgePoseUNetV2 v6 estimator. The migration replaces the default pose-preparation path with project version **v9**, whose implementation uses a fine-tuned **YOLO26 Nano Pose** model. "V9" is the upstream project's release number; it does **not** mean the YOLOv9 architecture.

The v9 model accepts depth-only Arducam frames. The current fall dataset stores normalized depth and confidence frames in 240 x 240 NPZ clips, usually with the physical 240 x 180 sensor frame padded by 30 rows at the top and bottom. The new adapter must reverse that storage transform, reproduce v9's exact depth preprocessing, run YOLO pose inference, select one temporally consistent person, and serialize a backward-compatible `.pose.npz` file.

The migration must also repair the current data split before any new GRU is trained. The existing materialized dataset contains duplicates, and the current random clip split leaks identical and overlapping samples between training and evaluation. The approved replacement is a fixed, session-isolated 70/15/15 split over 1,320 unique labeled clips.

The v9 estimator decision is already made. V9 becomes the default once its implementation and data-contract checks pass. V6 comparisons are diagnostic and are not a release gate.

## 2. Immutable upstream inputs

Do not implement against upstream `main`; at handoff time it still points to the v6-era implementation. Pin every upstream reference below.

| Item | Required value |
| --- | --- |
| Repository | [`ocoke/tof-pose-landmarker`](https://github.com/ocoke/tof-pose-landmarker) |
| Release tag | [`v9.0.0`](https://github.com/ocoke/tof-pose-landmarker/tree/v9.0.0) |
| Commit | [`b4310dec801ea442b8609909dce4ebd3eff03185`](https://github.com/ocoke/tof-pose-landmarker/commit/b4310dec801ea442b8609909dce4ebd3eff03185) |
| Model asset | [`v9_fp32.pt`](https://github.com/ocoke/tof-pose-landmarker/releases/download/v9.0.0/v9_fp32.pt) |
| Model size | 7,771,630 bytes |
| Model SHA-256 | `fc85d9d618ecd9b052a509ff56d982f1e93721950a7163b9f83b47790ec84231` |
| Ultralytics | `ultralytics==8.4.103` |
| Task/head | pose / Pose26 |
| Keypoint shape | `[17, 3]` |
| Class map | `{0: "person"}` |
| Inference size | `imgsz=256` |

The exact Ultralytics pin is operationally required. The released checkpoint depends on classes introduced after 8.3.90 and was produced with 8.4.103. A version mismatch can fail during deserialization before inference starts.

Relevant immutable upstream source:

- [V9 README and evaluation claims](https://github.com/ocoke/tof-pose-landmarker/blob/b4310dec801ea442b8609909dce4ebd3eff03185/README.md)
- [Pinned Python dependencies](https://github.com/ocoke/tof-pose-landmarker/blob/b4310dec801ea442b8609909dce4ebd3eff03185/pyproject.toml)
- [Arducam conversion and COCO-17 ordering](https://github.com/ocoke/tof-pose-landmarker/blob/b4310dec801ea442b8609909dce4ebd3eff03185/src/macchiato/adapters/arducam_adapter.py)
- [Upstream YOLO evaluation adapter](https://github.com/ocoke/tof-pose-landmarker/blob/b4310dec801ea442b8609909dce4ebd3eff03185/src/macchiato/evaluation/evaluate_generalization.py)
- [Ultralytics pose result fields](https://docs.ultralytics.com/modes/predict/#keypoints)

## 3. Current repository inventory

### 3.1 Capture and labeling path

The current pipeline is:

1. [`src/capture/main.py`](../../src/capture/main.py) captures Arducam depth and confidence at approximately 8 FPS.
2. It stores 3-second clips, normally 24 frames, with a 1-second training stride.
3. [`src/preview/label.py`](../../src/preview/label.py) assigns a whole-clip label: fall (`1`), non-fall (`0`), or unsure (`-1`).
4. [`src/preview/organize.py`](../../src/preview/organize.py) materializes labeled files into scene/label directories.
5. [`src/process/pose_v6.py`](../../src/process/pose_v6.py) creates pose archives.
6. [`src/model/dataset.py`](../../src/model/dataset.py) converts pose archives into `(T, 17, 6)` GRU features.

The label is clip-level. There is no frame-level fall onset or end annotation.

### 3.2 Raw clip contract

A representative current clip has this contract:

| Key | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `depth` | `(24, 240, 240)` | `float16` | Depth normalized to `[0, 1]` as millimetres divided by `range_mm` |
| `conf` | `(24, 240, 240)` | `float16` | Capture-processed confidence in `[0, 1]`, stored as `clip(SDK confidence_data, 0, 255) / 255` |
| `times` | `(24,)` | `float32` | Relative frame timestamps |
| `meta_json` | scalar bytes | bytes | Capture metadata, including session, frame range, FPS, range, rotation, and padding |

`conf` is not an untouched raw-sensor channel. The collector reads the SDK's `confidence_data`, clips it to `[0, 255]`, divides by 255, pads it, and casts it to `float16`; see [`normalize_conf_255`](../../src/capture/main.py#L72) and the [capture path](../../src/capture/main.py#L252). Consequently, `[0, 255]` is a collector encoding assumption, not a verified intrinsic sensor range. The pre-clipped values and the capture-time Arducam SDK/firmware version were not recorded, so the original range cannot be recovered from these archives. All 1,320 readable clips declare `conf_norm: "[0,1] = conf/255"`; validators must enforce the stored `[0, 1]` contract without claiming that the incoming SDK signal was bounded by 255.

The physical sensor frame is normally 240 x 180. Capture pads it to 240 x 240 with 30 zero rows at the top and 30 at the bottom and records `padded_240x240: true`.

### 3.3 Current v6 pose contract

The authoritative writer is `process_clip` in [`src/process/pose_v6.py`](../../src/process/pose_v6.py#L637). It writes the following payload near [`out_payload`](../../src/process/pose_v6.py#L924):

| Key | Shape | Dtype | Current meaning |
| --- | --- | --- | --- |
| `xy_240` | `(T, 17, 2)` | `float32` | COCO-17 coordinates in padded 240 x 240 space |
| `xy_raw` | `(T, 17, 2)` | `float32` | Coordinates intended for raw sensor space |
| `kp_conf` | `(T, 17)` | `float32` | Per-joint score in `[0, 1]` |
| `frame_conf` | `(T,)` | `float32` | Mean of the top six joint scores when present |
| `valid_kps` | `(T,)` | `uint8` | Number of joints passing the confidence gate |
| `present` | `(T,)` | `uint8` | Whether at least `min_kps` joints pass the gate |
| `pad` | `(4,)` | `int16` | `[left, top, right, bottom]` |
| `label` | scalar | `int8` | `1` fall, `0` non-fall, `-1` unsure |
| `model_json` | scalar bytes | bytes | Estimator and preprocessing provenance |
| `times` | `(T,)` | source dtype | Copied when present |
| `meta_json` | scalar bytes | bytes | Copied source metadata when present |

V6 uses a three-channel input `[depth, normalized_confidence, depth * normalized_confidence]`, optional background and ROI masks, heatmap decoding, legality checks, teleport rejection, and OneEuro filtering. Those v6-specific transforms must not be copied into the v9 inference path.

### 3.4 GRU feature contract

[`src/model/helpers.py`](../../src/model/helpers.py) fixes the joint count to 17 and the per-joint feature count to six:

```text
[centered/scaled x, centered/scaled y, vx, vy, confidence, valid]
```

`build_sequence_features` therefore emits `(T, 17, 6)`. [`PoseSequenceDataset`](../../src/model/dataset.py#L12) consumes `xy_240`, `kp_conf`, and `present`; it optionally consumes `frame_conf` and `valid_kps`.

Compatibility constraints:

- Preserve exact COCO-17 order.
- Preserve `xy_240`, `kp_conf`, and frame-presence semantics.
- Keep joint confidences in `[0, 1]`.
- Retrain the GRU because v9 coordinate noise and confidence distributions differ from v6.
- Do not reuse the v6-trained GRU checkpoint merely because array shapes match.

### 3.5 Known repository and data issues

These findings are inputs to the migration, not optional cleanup:

| Finding | Evidence / impact |
| --- | --- |
| No tracked dependency definition, CI, or automated tests | A clean environment cannot reproduce pose generation or training. |
| Non-idempotent materialization | [`organize.py`](../../src/preview/organize.py#L90) uses process-randomized Python `hash()`, so reruns create new filenames. |
| Duplicate dataset | 2,554 materialized files represent only 1,320 logical clips; 1,234 logical identities occur twice. |
| Class totals after deduplication | 1,123 non-fall and 197 fall clips. |
| Corrupt raw inputs | The raw tree includes 67 zero-byte NPZ files and one all-zero clip; invalid inputs must be reported and excluded before splitting. |
| Test leakage | All 86 files in the current `clips_test` selection also occur in `clips_labeled`. |
| Train/validation leakage | Simulating the current split places 400 exact logical identities on both sides and shares 53 of 55 recording sessions. |
| Overlapping windows | Training clips use a 1-second stride for 3-second windows, so clip-level random splitting leaks adjacent content even without exact duplicates. |
| Length helper unused | [`PoseSequenceDataset._fix_length`](../../src/model/dataset.py#L51) exists but is not applied in `__getitem__`. |
| Training script is not portable | [`src/model/train.py`](../../src/model/train.py) has hardcoded data/output paths and performs a random clip split. |
| Threshold leakage | [`eval_gru_classifier.py`](../../src/process/eval_gru_classifier.py#L217) finds a best threshold on the evaluated data; the replacement must tune on validation and freeze before test. |
| NumPy compatibility | `np.string_` is removed in NumPy 2.x but is used by capture/v6 serialization; new and touched serialization must use `np.bytes_`. |

### 3.6 Current versus target entrypoints

The target runbook adds interfaces that are not available yet. Use this table when diagnosing a command failure during implementation.

| Entrypoint | Available now | Target migration state |
| --- | --- | --- |
| `src/preview/organize.py` | Accepts `--labels_json`, `--out_dir`, and `--copy`; materializes nondeterministic names without validation or splitting | Manifest-first validation, stable IDs, deduplication, fixed split, and reports |
| `src/process/pose.py` | Runs the older two-channel EdgePose v5 path | Default manifest-driven v9 extractor |
| `src/process/pose_v6.py` | Runs v6 against the legacy folder layout | Legacy estimator with manifest input and split output support |
| `src/process/eval_pose_run.py` | Computes pose quality/stability but is v6-branded | Model-neutral evaluator with provenance validation |
| `src/model/train.py` | Has no CLI, references `sys` without importing it, hardcodes paths, and randomly splits clips | Config-driven train/validation-only v9 search |
| `src/process/eval_gru_classifier.py` | Assumes fixed architecture variants and reports a threshold fit on evaluated data | Bundle-driven split evaluation; frozen test threshold only |

Use hyphenated target argument names in new code and documentation. Where an existing option uses an underscore, retain it as a deprecated alias so current automation does not break unnecessarily.

## 4. Target architecture

```mermaid
flowchart LR
    A["Labeled raw NPZ paths"] --> B["Validate and deduplicate"]
    B --> C["Versioned session split manifest"]
    C --> D["Recover 240 x 180 depth in millimetres"]
    D --> E["V9 uint8 depth conversion"]
    E --> F["YOLO26 Nano Pose inference"]
    F --> G["Single-person temporal association"]
    G --> H["Compatible COCO-17 pose NPZ"]
    H --> I["Split-aware feature loader"]
    I --> J["V9 GRU tuning on train and validation"]
    J --> K["One frozen-test evaluation"]
```

Target generated layout:

```text
configs/
  fall_split_v1.yaml
  gru_v9.yaml
builds/
  manifests/
    fall_v1.jsonl
    fall_v1.report.json
  pose_v9/
    run_manifest.json
    train/{pos,neg}/*.pose.npz
    val/{pos,neg}/*.pose.npz
    test/{pos,neg}/*.pose.npz
  pose_v6_clean/
    run_manifest.json
    train/{pos,neg}/*.pose.npz
    val/{pos,neg}/*.pose.npz
    test/{pos,neg}/*.pose.npz
  gru_v9/
    search_results.csv
    best.pt
    validation_metrics.json
    test_metrics.json
    test_predictions.csv
models/
  v9_fp32.pt
```

`builds/`, raw data, pose artifacts, checkpoints, and downloaded weights remain ignored. The split and training configuration are tracked.

## 5. Fixed split contract

### 5.1 Required totals

| Split | Sessions | Non-fall | Fall | Total | Fall prevalence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 36 | 787 | 137 | 924 | 14.8% |
| Validation | 10 | 168 | 30 | 198 | 15.2% |
| Test | 9 | 168 | 30 | 198 | 15.2% |
| Total | 55 | 1,123 | 197 | 1,320 | 14.9% |

### 5.2 Validation sessions

The validation set is exactly:

```text
default_20251021_233938
default_20251021_234423
default_20251021_234730
default_20251021_235016
default_20251021_235203
default_20251021_235342
default_20251127_124516
default_20251127_124955
default_20251127_125433
default_20251127_130744
```

### 5.3 Test sessions

The frozen test set is exactly:

```text
default_20251021_233639
default_20251021_233856
default_20251021_235851
default_20251127_125017
default_20251127_125529
default_20260101_190038
default_20260101_190148
default_20260101_190457
default_20260101_190550
```

All remaining approved sessions belong to training. `fall_split_v1.yaml` must serialize all 55 assignments explicitly. Unknown sessions must fail manifest generation rather than silently entering training. The fixed test set is never used for preprocessing choices, hyperparameter selection, early stopping, or threshold selection.

No subject/person identifier exists in the current metadata, so session grouping is the strongest available leakage boundary. Future capture schemas should add a stable `subject_id`; that future enhancement must not retroactively alter this frozen v1 split.

## 6. Implementation phases

### Phase 0 - Reproducible environment and repository scaffolding

- [ ] Add a dependency definition containing the existing NumPy/OpenCV/Torch needs plus `ultralytics==8.4.103`, PyYAML, and pytest.
- [ ] Keep Torch and torchvision within the upstream-supported ranges (`torch>=2.6,<3`, `torchvision>=0.21,<1`).
- [ ] Add `configs/fall_split_v1.yaml` with the fixed session assignment.
- [ ] Add `configs/gru_v9.yaml` with the approved tuning space.
- [ ] Add `tests/`; do not use the ignored `test_src/` directory.
- [ ] Ignore `.venv/` and other generated environment metadata.
- [ ] Add a third-party notice documenting upstream source and checkpoint licensing.
- [ ] Do not commit model weights, pose outputs, raw clips, generated manifests, or evaluation outputs.

Completion gate: a fresh supported Python environment installs successfully, reports Ultralytics 8.4.103, and collects the test suite.

### Phase 1 - Deterministic validation, deduplication, and manifest generation

- [ ] Refactor `src/preview/organize.py` into an idempotent, manifest-first preparation entrypoint.
- [ ] Retain optional copy/symlink materialization only as a convenience; extraction must consume the manifest directly.
- [ ] Validate every candidate before assignment.
- [ ] Derive a stable logical identity and clip ID.
- [ ] Collapse identical duplicates and fail on content or label conflicts.
- [ ] Apply the fixed session split and write a report with counts and rejection reasons.
- [ ] Make a rerun byte-for-byte deterministic for unchanged inputs.

Completion gate: the manifest contains exactly 1,320 unique rows with the totals in Section 5 and no session or clip overlap.

### Phase 2 - V9 extraction and compatibility serialization

- [ ] Replace `src/process/pose.py` with the default v9 manifest-driven extractor.
- [ ] Require an explicit checkpoint path and expected checksum.
- [ ] Implement canonical unpadding, depth-unit recovery, and v9 uint8 conversion.
- [ ] Batch frames for model prediction while preserving source order.
- [ ] Select one person per clip with the temporal policy in Section 8.
- [ ] Serialize the compatible pose payload plus v9 diagnostics.
- [ ] Write a run manifest before/after processing and make partial runs resumable.
- [ ] Keep optional overlay video generation, showing selected box, selected joints, confidence, present state, and missing/reacquired state.

Completion gate: contract tests pass and a real-checkpoint smoke test produces a valid pose archive without network access.

### Phase 3 - Manifest-aware v6 reference support

- [ ] Add manifest and split-output support to `src/process/pose_v6.py` without changing v6 model behavior.
- [ ] Replace touched `np.string_` calls with `np.bytes_`.
- [ ] Record the same manifest checksum and source clip ID in the v6 run manifest.
- [ ] Write v6 and v9 to different roots; never mix estimators in one run directory.

Completion gate: manifest/split support and compatibility tests pass. Full v6 regeneration is optional; if a v6 comparison is published, all 1,320 clean manifest rows must have a reference artifact. These artifacts are used for pose-quality context, not for deciding whether to adopt v9.

### Phase 4 - Split-aware GRU data and training

- [ ] Update `PoseSequenceDataset` to take an explicit split and support `root/<split>/<label>`.
- [ ] Apply `_fix_length` consistently to coordinates, scores, presence, and frame-quality arrays.
- [ ] Make confidence threshold and minimum-keypoint count configurable.
- [ ] For v9, recompute `valid_kps`, `present`, and derived top-six `frame_conf` from `detected`, raw `kp_conf`, and the selected feature thresholds; do not reuse compatibility-gated frame quality or rerun pose inference during tuning.
- [ ] Replace hardcoded training paths and random splits with CLI/config inputs.
- [ ] Save a self-describing checkpoint bundle instead of a bare state dict.
- [ ] Keep backward-compatible loading for old bare state dictionaries.
- [ ] Ensure training code cannot open the frozen test split.

Completion gate: the search reads train/validation only, produces deterministic trial metadata, and saves the best validation-selected bundle.

### Phase 5 - Evaluation and handoff

- [ ] Generalize `eval_pose_run.py` wording and provenance checks so it can compare v6 and v9.
- [ ] Update `eval_gru_classifier.py` to read the checkpoint's feature settings and frozen threshold.
- [ ] Remove best-threshold fitting from the test path.
- [ ] Record raw confusion counts and session-cluster bootstrap intervals.
- [ ] Run pose comparisons on frozen test artifacts.
- [ ] Run the selected v9 GRU exactly once on the frozen test set.
- [ ] Document commands, environment versions, checksums, timings, and generated artifact paths.

Completion gate: the acceptance checklist in Section 15 is complete. V9 is then the documented default regardless of whether every reported metric exceeds v6.

## 7. Manifest contract

### 7.1 Validation rules

A source clip is eligible only when all of these hold:

1. The NPZ opens successfully and contains `depth`, `conf`, and `meta_json`.
2. `depth` and `conf` are numeric 3D arrays with equal shapes.
3. Version 1 of the clean manifest requires exactly 24 frames.
4. Spatial shape is either 240 x 240 with metadata declaring saved padding or 180 x 240 without saved padding.
5. `meta_json` is valid JSON and supplies `session_id`, `clip_index`, `start_frame`, `end_frame`, `range_mm`, and `padded_240x240`.
6. `range_mm` is finite and positive.
7. Stored `conf` values are finite and within `[0, 1]`. This validates the saved encoding only; it does not infer the pre-clipped SDK range.
8. At least one depth sample is finite and positive; an all-zero/all-invalid clip is rejected.
9. If present, `times` has length 24, is finite, and is nondecreasing.
10. The label is exactly `0` or `1`; unsure clips are excluded from v1 training/evaluation.
11. The source session exists in `fall_split_v1.yaml`.

Non-finite individual depth samples are allowed because canonical v9 preprocessing maps them to zero. The validation report must still count them.

### 7.2 Stable identity and duplicate policy

Construct the canonical identity string exactly as:

```text
<session_id>|<clip_index>|<start_frame>|<end_frame>
```

Then derive:

```text
clip_id = "clip_" + sha256(identity_utf8).hexdigest()[:16]
```

Also compute SHA-256 over the source NPZ bytes.

- Same identity, same label, same source hash: retain one row and report the rest as duplicates.
- Same identity, different label: fail with a label-conflict error.
- Same identity, same label, different source hash: fail with a content-conflict error.
- Same generated `clip_id`, different identity: fail as a hash collision.

### 7.3 JSONL row

The versioned manifest is UTF-8 JSON Lines with keys in this canonical order:

```json
{
  "schema_version": 1,
  "clip_id": "clip_<stable-id>",
  "source_path": "<repository-relative-or-declared-data-root-relative-path>",
  "source_sha256": "<64 lowercase hex characters>",
  "session_id": "<capture session>",
  "clip_index": 0,
  "start_frame": 0,
  "end_frame": 24,
  "label": 0,
  "label_name": "neg",
  "split": "train"
}
```

Use relative paths. Do not write workstation-specific absolute paths into tracked configuration or documentation.

### 7.4 Manifest report

`fall_v1.report.json` must contain:

- source label file checksum;
- split-config checksum;
- manifest checksum;
- candidate, valid, rejected, duplicate, and conflict counts;
- per-split and per-label counts;
- session lists per split;
- rejection details keyed by path and stable reason code;
- assertions for unique identities, unique clip IDs, full split coverage, and zero session overlap.

## 8. V9 preprocessing and tracking contract

### 8.1 Depth conversion

For each frame:

1. Parse `range_mm` and padding metadata once per clip.
2. If stored shape is 240 x 240 and `padded_240x240` is true, remove rows `0:30` and `210:240`, retaining the central 180 x 240 frame.
3. If stored shape is 180 x 240 and `padded_240x240` is false, use it directly.
4. Reject all other shape/metadata combinations; do not guess.
5. Recover physical depth: `depth_mm = stored_depth * range_mm`.
6. Convert NaN, positive infinity, and negative infinity to zero.
7. Clip to `[0, 4000]` millimetres.
8. Compute `gray = rint(depth_mm / 4000 * 255).astype(uint8)`.
9. Repeat the grayscale plane into an HWC array with three identical channels.

The capture-processed confidence frame is validated and retained in the source archive but is not passed to the v9 model. Do not attempt to reconstruct an unclipped SDK confidence value. Do not apply v6 background subtraction, ROI masks, confidence multiplication, heatmap decoding, legality checks, or OneEuro smoothing.

### 8.2 YOLO inference

Target call shape:

```python
results = model.predict(
    source=frames_hwc_uint8,
    imgsz=256,
    conf=0.25,
    device=resolved_device,
    verbose=False,
)
```

Chunk the 24 frames according to `--batch-size`, concatenate results in original order, and assert one result per source frame. Read:

- `result.boxes.xyxy` for person boxes;
- `result.boxes.conf` for detection confidence;
- `result.keypoints.xy` for `(N, 17, 2)` original-frame coordinates;
- `result.keypoints.conf` for `(N, 17)` joint confidence.

### 8.3 Single-person temporal association

The dataset is treated as single-subject, but the detector may return multiple people.

1. On the first detected frame or after track reset, select the highest box-confidence candidate. Break an exact tie by the candidate's source order.
2. For each candidate on the next frame, calculate box IoU against the prior selected box.
3. Find joints whose confidence is at least `0.30` in both the prior and candidate poses.
4. With at least three common joints, compute median joint displacement divided by the 240 x 180 frame diagonal.
5. With fewer than three common joints, use box-center displacement divided by the frame diagonal.
6. Define association cost as `0.5 * (1 - IoU) + 0.5 * normalized_displacement`.
7. A candidate is eligible only when IoU is at least `0.05` or normalized displacement is at most `0.25`.
8. Choose the eligible candidate with minimum cost; break ties by higher box confidence and then source order.
9. If no candidate is eligible, emit a missing frame but retain the last association state for at most two consecutive missed frames.
10. After more than two missed frames, reset. The next detection reacquires by highest box confidence.

Never fill a missed frame with stale coordinates. Association state is only for choosing the person after a short gap.

## 9. V9 pose archive contract

### 9.1 Preserved fields

| Key | Shape | Dtype | Required v9 behavior |
| --- | --- | --- | --- |
| `xy_raw` | `(T, 17, 2)` | `float32` | Coordinates in physical 240 x 180 frame space |
| `xy_240` | `(T, 17, 2)` | `float32` | `xy_raw` with 30 added to Y for canonical padded space |
| `kp_conf` | `(T, 17)` | `float32` | Raw v9 per-joint confidence clipped to `[0, 1]` |
| `frame_conf` | `(T,)` | `float32` | Mean of top six joint confidences when `present=1`, otherwise zero |
| `valid_kps` | `(T,)` | `uint8` | Finite joints with confidence at least `0.30` |
| `present` | `(T,)` | `uint8` | `detected=1` and at least six valid joints |
| `pad` | `(4,)` | `int16` | Exactly `[0, 30, 0, 30]` for the approved sensor shape |
| `label` | scalar | `int8` | Copied from manifest |
| `model_json` | scalar bytes | bytes | Schema and estimator provenance encoded with `np.bytes_` |
| `times` | `(T,)` | source-compatible | Copied when present |
| `meta_json` | scalar bytes | bytes | Copied unchanged |

Keep predicted finite coordinates even when their joint confidence is below the feature threshold; confidence controls validity. When an individual coordinate is non-finite, set that joint's coordinates to NaN and confidence to zero.

### 9.2 New non-breaking fields

| Key | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `detected` | `(T,)` | `uint8` | Whether a person was selected before the minimum-joint gate |
| `det_conf` | `(T,)` | `float32` | Selected box confidence, zero when missing |
| `bbox_xyxy_raw` | `(T, 4)` | `float32` | Selected box in physical frame coordinates, NaN when missing |

### 9.3 Missing-frame behavior

When no person is selected:

- `xy_raw` and `xy_240`: all NaN for that frame;
- `kp_conf`: all zero;
- `detected`, `present`, `valid_kps`: zero;
- `det_conf` and `frame_conf`: zero;
- `bbox_xyxy_raw`: all NaN.

### 9.4 Provenance

`model_json` and the run manifest must record:

- pose schema version;
- estimator name `macchiato-v9-yolo26n-pose`;
- upstream tag and commit;
- checkpoint filename, size, and SHA-256;
- Ultralytics and Torch versions;
- `imgsz`, detection threshold, joint threshold, and minimum joints;
- depth maximum and exact conversion description;
- tracking thresholds and maximum gap;
- source-manifest path and checksum;
- split-config checksum;
- device, batch size, and relevant CLI arguments;
- repository commit when available.

Store portable relative paths in persisted metadata. Before resuming or skipping an existing output, verify that its clip ID, source hash, model hash, manifest hash, and schema match the requested run.

## 10. CLI contracts to implement

The commands in Sections 10-11 describe the **target interface**. They are copy-ready after the listed implementation phases; several flags do not exist in the current repository yet.

### 10.1 Manifest preparation

| Argument | Required/default | Meaning |
| --- | --- | --- |
| `--labels-json` | required | Existing clip-label store |
| `--split-config` | required | Fixed session assignment |
| `--manifest-out` | required | JSONL output |
| `--report-out` | required | Validation/deduplication report |
| `--data-root` | repository root | Base for resolving source paths |
| `--validate-only` | false | Validate and report without replacing manifest |
| `--force` | false | Atomically replace an existing generated manifest/report |

### 10.2 V9 extraction

| Argument | Required/default | Meaning |
| --- | --- | --- |
| `--manifest` | required | Clean split manifest |
| `--model` | required | Local `v9_fp32.pt` path |
| `--model-sha256` | canonical v9 hash | Expected model checksum; mismatch is fatal |
| `--out-dir` | required | Separate v9 output root |
| `--device` | `auto` | Resolve CUDA, then MPS, then CPU |
| `--batch-size` | `16` | Frames per model call; lower on memory pressure |
| `--imgsz` | `256` | Must match v9 training/evaluation |
| `--det-conf` | `0.25` | YOLO person-detection threshold |
| `--kp-conf-thresh` | `0.30` | Compatibility valid-joint threshold |
| `--min-kps` | `6` | Compatibility presence threshold |
| `--track-max-gap` | `2` | Missed frames retained for association only |
| `--save-video` | false | Write diagnostic overlays outside label directories |
| `--overwrite` | false | Replace only explicitly selected compatible artifacts |
| `--limit` | `0` | Development-only clip limit; zero means all |

### 10.3 Training

| Argument | Required/default | Meaning |
| --- | --- | --- |
| `--data-root` | required | V9 pose root containing fixed splits |
| `--config` | `configs/gru_v9.yaml` | Search and training configuration |
| `--output-dir` | required | Trial metadata and checkpoint output |
| `--search` | false | Run approved two-stage search |
| `--seed` | `42` | Deterministic split-independent training seed |
| `--device` | `auto` | CUDA, MPS, or CPU |

### 10.4 Evaluation

Evaluation must require an explicit `--split`. Threshold fitting is allowed only with `--split val`; `--split test` must load the frozen threshold from the checkpoint and reject any threshold-search option.

## 11. Copy-ready runbook

Run these commands from the repository root after the corresponding interfaces are implemented.

### 11.1 Create the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch, ultralytics; print('torch', torch.__version__); print('ultralytics', ultralytics.__version__)"
```

Expected result: Ultralytics prints exactly `8.4.103`; Torch imports successfully.

### 11.2 Download and verify the checkpoint explicitly

```bash
mkdir -p models
curl --fail --location https://github.com/ocoke/tof-pose-landmarker/releases/download/v9.0.0/v9_fp32.pt --output models/v9_fp32.pt
python -c "import hashlib, pathlib; p=pathlib.Path('models/v9_fp32.pt'); print(p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())"
```

Expected output:

```text
7771630 fc85d9d618ecd9b052a509ff56d982f1e93721950a7163b9f83b47790ec84231
```

Do not continue if either value differs.

### 11.3 Run tests before touching the full corpus

```bash
python -m pytest -q
V9_MODEL_PATH=models/v9_fp32.pt python -m pytest -q -m model
```

Expected artifacts: none outside test temporary directories.

### 11.4 Build and validate the clean manifest

```bash
python -m src.preview.organize \
  --labels-json labels.json \
  --split-config configs/fall_split_v1.yaml \
  --manifest-out builds/manifests/fall_v1.jsonl \
  --report-out builds/manifests/fall_v1.report.json
```

Expected artifacts:

```text
builds/manifests/fall_v1.jsonl
builds/manifests/fall_v1.report.json
```

Gate: 1,320 rows; train/validation/test totals 924/198/198; 1,123 non-fall and 197 fall; no conflicts or overlap.

### 11.5 Generate v9 poses

```bash
python -m src.process.pose \
  --manifest builds/manifests/fall_v1.jsonl \
  --model models/v9_fp32.pt \
  --model-sha256 fc85d9d618ecd9b052a509ff56d982f1e93721950a7163b9f83b47790ec84231 \
  --out-dir builds/pose_v9 \
  --device auto \
  --batch-size 16 \
  --imgsz 256 \
  --det-conf 0.25 \
  --kp-conf-thresh 0.30 \
  --min-kps 6 \
  --track-max-gap 2
```

Expected artifacts: `builds/pose_v9/run_manifest.json` plus exactly 1,320 pose archives across the fixed split/label tree.

For a visual smoke run before the full run:

```bash
python -m src.process.pose \
  --manifest builds/manifests/fall_v1.jsonl \
  --model models/v9_fp32.pt \
  --model-sha256 fc85d9d618ecd9b052a509ff56d982f1e93721950a7163b9f83b47790ec84231 \
  --out-dir builds/pose_v9_smoke \
  --device auto \
  --limit 4 \
  --save-video
```

Inspect all generated overlays before launching the full corpus.

### 11.6 Optionally regenerate the clean v6 reference

```bash
python -m src.process.pose_v6 \
  --manifest builds/manifests/fall_v1.jsonl \
  --model models/edge_6.0.0.beta.pth \
  --out-dir builds/pose_v6_clean \
  --device auto \
  --batch-size 8 \
  --heatmap-thresh 0.30 \
  --min-kps 6 \
  --no-roi-mask
```

Expected artifacts: a separate 1,320-file tree under `builds/pose_v6_clean`. Do not point v9 training at this directory.

### 11.7 Evaluate train/validation pose quality before tuning

```bash
python -m src.process.eval_pose_run \
  --run-dir builds/pose_v9/train \
  --out builds/pose_v9/train_pose_metrics.json

python -m src.process.eval_pose_run \
  --run-dir builds/pose_v9/val \
  --out builds/pose_v9/val_pose_metrics.json
```

Expected artifacts: model-neutral train/validation pose summaries containing presence, frame validity, confidence, motion, jump, teleport, and dropout metrics. Do not evaluate either estimator on the frozen test split at this stage.

### 11.8 Tune and select the v9 GRU

```bash
python -m src.model.train \
  --data-root builds/pose_v9 \
  --config configs/gru_v9.yaml \
  --output-dir builds/gru_v9 \
  --search \
  --seed 42 \
  --device auto
```

Expected artifacts:

```text
builds/gru_v9/search_results.csv
builds/gru_v9/best.pt
builds/gru_v9/validation_metrics.json
```

No file under `builds/pose_v9/test` may be opened by this command.

### 11.9 Run the frozen test evaluation once

```bash
python -m src.process.eval_pose_run \
  --run-dir builds/pose_v9/test \
  --out builds/pose_v9/test_pose_metrics.json

python -m src.process.eval_pose_run \
  --run-dir builds/pose_v6_clean/test \
  --out builds/pose_v6_clean/test_pose_metrics.json

python -m src.process.eval_gru_classifier \
  --checkpoint builds/gru_v9/best.pt \
  --data-root builds/pose_v9 \
  --split test \
  --out builds/gru_v9/test_metrics.json \
  --predictions-out builds/gru_v9/test_predictions.csv \
  --bootstrap-sessions 10000 \
  --seed 42
```

The v6 pose command is conditional on generating the optional reference run. Expected artifacts are frozen-test pose summaries, frozen-threshold GRU metrics, and per-clip predictions. Do not rerun preprocessing selection, hyperparameter selection, or threshold selection in response to any test result.

## 12. GRU tuning contract

### 12.1 Stage 1 - Feature-mask selection

Using the baseline GRU (`hidden=128`, `mlp=128`, `dropout=0.10`, `lr=1e-3`), run the Cartesian product:

- joint confidence threshold: `{0.20, 0.30, 0.40, 0.50}`;
- minimum keypoints: `{4, 6, 8}`.

This produces 12 trials. Select by validation PR-AUC, then validation F1, then fall recall.

### 12.2 Stage 2 - Model/optimizer selection

Fix the Stage 1 feature settings and run the Cartesian product:

- GRU hidden size: `{64, 128}`;
- frame MLP size: `{64, 128}`;
- dropout: `{0.10, 0.30}`;
- learning rate: `{3e-4, 1e-3}`.

This produces 16 trials. Hold these constant:

| Setting | Value |
| --- | ---: |
| Sequence length | 24 |
| Batch size | 64 |
| Maximum epochs | 75 |
| Early-stopping patience | 7 |
| Weight decay | `1e-4` |
| Gradient norm | `1.0` |
| Seed | 42 |

Select the best checkpoint by validation PR-AUC, breaking ties with validation F1 and then fall recall. On that checkpoint only, choose the validation decision threshold that maximizes F1. Save that threshold in the checkpoint. The test evaluator must use it unchanged.

### 12.3 Checkpoint bundle

`best.pt` must contain at least:

```text
format_version
model_state
model_config: {k, f, hidden_size, mlp_size, dropout}
feature_config: {sequence_length, kp_conf_threshold, min_kps, ema}
decision_threshold
estimator: {name, checkpoint_sha256, pose_schema_version}
data: {manifest_sha256, split_config_sha256}
training: {seed, optimizer, learning_rate, weight_decay, epoch}
validation_metrics
```

Evaluation and preview code must instantiate the model and feature loader from this bundle rather than inferring configuration from hardcoded constants.

## 13. Test plan

### 13.1 Unit tests

- Manifest validation accepts a valid 24 x 240 x 240 padded clip.
- Manifest validation accepts a valid 24 x 180 x 240 unpadded clip.
- Zero-byte, unreadable, missing-key, all-zero, invalid-metadata, wrong-shape, wrong-length, and unknown-session inputs receive stable rejection codes.
- Stable clip IDs are independent of process hash randomization and input ordering.
- Identical duplicates collapse; label and content conflicts fail.
- Fixed split totals, exact session lists, zero session overlap, and full coverage are asserted.
- Depth conversion covers zero, mid-range, maximum, above-range, negative, NaN, and infinity behavior.
- Padded-to-raw and raw-to-`xy_240` coordinate round trips are exact.
- COCO-17 ordering matches upstream and `model.helpers`.
- Checkpoint size/hash and Ultralytics-version mismatches fail before inference.
- No-person, one-person, partial-pose, multi-person, missed-frame, two-frame gap, and reset/reacquisition paths are deterministic.
- Pose serialization asserts every key, shape, dtype, NaN rule, and provenance field.
- `_fix_length` crops long sequences and pads short sequences consistently across all temporal arrays.
- The split-aware loader never enumerates another split.
- Legacy v6 pose archives and bare GRU state dictionaries remain readable where promised.

### 13.2 Integration tests without the real model

Use an injected fake predictor returning Ultralytics-shaped boxes and keypoints. Run complete synthetic clips through manifest loading, frame preprocessing, association, serialization, dataset feature building, and a GRU forward pass.

These tests run in normal CI and must not download weights.

### 13.3 Real-checkpoint smoke test

Mark the real-model test, for example with `@pytest.mark.model`, and skip unless `V9_MODEL_PATH` is set. It must:

1. verify the canonical checksum;
2. load with Ultralytics 8.4.103;
3. run a synthetic 180 x 240 frame on CPU;
4. assert one `Results` object and valid empty-or-COCO-shaped pose tensors;
5. write no persistent artifacts.

### 13.4 Full-corpus acceptance

- Manifest rows: 1,320.
- Unique logical identities: 1,320.
- Unique clip IDs: 1,320.
- V9 pose archives: 1,320.
- V6 reference pose archives, if generated: 1,320.
- Exact split and label counts match Section 5.
- No source clip is present in more than one split.
- No session is present in more than one split.
- Every artifact maps to exactly one manifest row and matching source hash.
- Every output run contains one estimator and one checkpoint hash only.

### 13.5 Final evaluation

Report raw TP, TN, FP, and FN in addition to:

- fall recall;
- false-positive rate and specificity;
- precision and F1;
- PR AUC and ROC AUC;
- MCC;
- Brier score and log loss;
- per-clip and per-batch latency;
- v9 pose presence/dropout and stability metrics.

Because the 30 positive test clips are clustered in a small number of sessions, compute 95% intervals by resampling test sessions with replacement 10,000 times using seed 42. Do not present percentages without raw counts.

## 14. Troubleshooting and risk register

| Symptom | Likely cause | Required response |
| --- | --- | --- |
| Checkpoint fails with a missing Pose26/class attribute | Wrong Ultralytics version | Recreate the environment with exactly 8.4.103; do not patch the pickle. |
| Model size or SHA differs | Partial, changed, or unofficial asset | Delete the local file and repeat the explicit release download; never bypass verification. |
| Metadata cannot be parsed | Corrupt or legacy source archive | Reject with a stable reason and keep it out of the manifest. Do not infer missing session/split identity. |
| 240 x 240 data lacks padding metadata | Ambiguous storage layout | Reject rather than assuming the center crop. |
| Input uses an unsupported resolution or depth units | Domain/preprocessing mismatch | Add a separately tested adapter/schema revision; do not silently resize or reinterpret units. |
| Many frames have no detection | Detection threshold or domain shift | Inspect depth-conversion golden tests and overlays first; report coverage before changing thresholds on validation. |
| Selected person changes mid-clip | Association gate too permissive or multiple subjects cross | Inspect track overlays and synthetic association tests; tune only with validation data and record any change. |
| Fall motion causes false track reset | Association gate too strict | Inspect normalized displacement and IoU traces; do not fill missing frames with stale joints. |
| CUDA/MPS out-of-memory | Batch size too high | Lower `--batch-size`; output must remain numerically and structurally equivalent. |
| MPS operation is unsupported | Backend limitation | Retry that run on CPU or CUDA and record the resolved device. |
| `np.string_` raises an attribute error | NumPy 2.x removal | Use `np.bytes_` for scalar serialized JSON. |
| Training metrics look unexpectedly high | Leakage or duplicate manifest | Re-run manifest invariants and ensure the training command never opened test paths. |
| Test score prompts another search | Test-set overfitting risk | Do not tune. Record the result and collect a future independently held-out dataset. |

## 15. Acceptance checklist

### Data and splits

- [ ] Exactly 1,320 validated, unique logical clips.
- [ ] Exactly 1,123 non-fall and 197 fall clips.
- [ ] Train is exactly 787 non-fall plus 137 fall.
- [ ] Validation is exactly 168 non-fall plus 30 fall.
- [ ] Test is exactly 168 non-fall plus 30 fall.
- [ ] All 55 sessions have an explicit assignment.
- [ ] No session or logical clip crosses splits.
- [ ] Invalid and duplicate inputs are fully accounted for in the report.

### Estimator and artifacts

- [ ] Model size and SHA-256 match Section 2.
- [ ] Runtime reports Ultralytics 8.4.103.
- [ ] V9 preprocessing matches Section 8 exactly.
- [ ] Tracking tests cover multi-person, gaps, and reacquisition.
- [ ] Every v9 pose archive satisfies Section 9.
- [ ] Every archive and run manifest records portable provenance.
- [ ] V6 and v9 outputs are stored separately.
- [ ] No generated data or weight is tracked by Git.

### GRU and evaluation

- [ ] Feature-mask and model grids match Section 12.
- [ ] Training and selection read only train/validation.
- [ ] The decision threshold is selected on validation and stored in the checkpoint.
- [ ] The frozen test evaluator disables threshold fitting.
- [ ] Final output includes raw confusion counts and session-bootstrap intervals.
- [ ] V9 is documented as the default; v6 metrics are informational.

### Engineering quality

- [ ] Unit and fake-predictor integration tests pass.
- [ ] The opt-in canonical-checkpoint smoke test passes.
- [ ] A clean environment can execute the documented runbook.
- [ ] Commands and artifacts are documented without absolute workstation paths or secrets.
- [ ] Licensing and third-party provenance are documented.

## 16. Non-goals

This migration does not include:

- fine-tuning or retraining the v9 pose estimator;
- changing the GRU to a different classifier family;
- Raspberry Pi 5 benchmarking, ONNX/TFLite/NCNN export, or quantization;
- live Arducam inference or alarm delivery;
- multi-person fall classification;
- frame-level fall-onset relabeling;
- committing raw sensor data, generated pose data, reports, or model weights;
- using the frozen test set for any model or threshold decision.

## 17. Licensing and distribution

The `v9_fp32.pt` checkpoint embeds Ultralytics AGPL-3.0 metadata, and Ultralytics documents AGPL or enterprise licensing paths. The upstream `tof-pose-landmarker` v9 tree does not include a repository `LICENSE` file at the pinned commit.

For this research/open-source migration:

- use the public Ultralytics API rather than copying upstream source into this repository;
- retain upstream model/release attribution and the exact checkpoint hash;
- add a third-party notice linking the [Ultralytics licensing guidance](https://docs.ultralytics.com/help/contributing/#what-does-the-agpl-30-license-mean-if-i-use-ultralytics-yolo-in-my-own-project);
- do not silently declare or change this repository's overall license as part of the technical migration;
- require a separate licensing review before proprietary, embedded, or closed-source distribution.

This section records implementation constraints and is not legal advice.

## 18. Handoff completion sequence

The implementing engineer should complete the work in this order:

1. Environment/dependencies and test scaffolding.
2. Fixed split configuration and deterministic manifest generator.
3. Unit tests for manifest and depth/coordinate conversion.
4. V9 extractor behind fake predictor tests.
5. Real-checkpoint smoke and overlay review.
6. Full v9 pose regeneration.
7. Manifest-aware v6 reference regeneration, if desired.
8. Split-aware dataset and self-describing checkpoint support.
9. V9 GRU feature-mask and model search.
10. Validation threshold freeze.
11. One frozen-test evaluation and session-bootstrap report.
12. Default-command/documentation switch from v6 to v9.

Do not start a later data-dependent phase until the preceding completion gate passes. If a gate fails, preserve its report and fix the earliest violated contract rather than compensating downstream.
