# Skeleton fall detector

The default offline pose pipeline uses project release **v9**, a fine-tuned
YOLO26 Nano Pose model, and preserves the classifier's COCO-17 `(T, 17, 6)`
feature contract. V9 is the upstream project release number; it does not refer
to the YOLOv9 architecture. The older EdgePose v6 path remains available only
for reference measurements.

The complete engineering contract and acceptance criteria are in
[`docs/handoffs/v9-migration.md`](docs/handoffs/v9-migration.md).

## Reproducible workflow

Create an environment and build the fixed, session-isolated manifest:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q

python -m src.preview.organize \
  --labels-json labels.json \
  --split-config configs/fall_split_v1.yaml \
  --manifest-out builds/manifests/fall_v1.jsonl \
  --report-out builds/manifests/fall_v1.report.json
```

After downloading and verifying the pinned `v9_fp32.pt` checkpoint, extract
poses and train only on the fixed train/validation splits:

```bash
python -m src.process.pose \
  --manifest builds/manifests/fall_v1.jsonl \
  --model models/v9_fp32.pt \
  --model-id tof-pose-v9-v1 \
  --out-dir builds/pose_v9

python -m src.model.train \
  --data-root builds/pose_v9 \
  --config configs/gru_v9.yaml \
  --output-dir builds/gru_v9 \
  --search
```

The selected checkpoint bundle contains the validation-frozen decision
threshold. Test evaluation will reject threshold fitting and bare legacy state
dictionaries:

```bash
python -m src.process.eval_gru_classifier \
  --checkpoint builds/gru_v9/best.pt \
  --data-root builds/pose_v9 \
  --split test \
  --out builds/gru_v9/test_metrics.json \
  --predictions-out builds/gru_v9/test_predictions.csv
```

Raw clips, manifests, pose archives, checkpoints, and evaluation outputs are
generated artifacts and are intentionally not tracked.

## GRU v2 live-prototype workflow

The event-aware v2 implementation follows
[`docs/handoffs/v9-gru-v2-live-prototype.md`](docs/handoffs/v9-gru-v2-live-prototype.md).
It intentionally writes to new `*_v2` artifact roots, so the opened v1 test
report and checkpoint remain unchanged and are development-only inputs for v2.

The main entry points are:

```bash
python -m src.capture.main \
  --scene-id scene_a --subject-id subject_001 --camera-id arducam_tof_01 \
  --output-root data_v2 --auto-slice none

python -m src.preview.label_events \
  --sessions-root data_v2 \
  --sessions-out builds/annotations_v2/sessions.jsonl \
  --events-out builds/annotations_v2/events.jsonl \
  --annotator-id reviewer_001

python -m src.process.build_event_dataset \
  --legacy-manifest builds/manifests/fall_v1.jsonl \
  --sessions builds/annotations_v2/sessions.jsonl \
  --events builds/annotations_v2/events.jsonl \
  --output-dir builds/event_dataset_v2

python -m src.process.pose \
  --manifest builds/event_dataset_v2/clips.jsonl \
  --model models/v9_current.pt --model-id tof-pose-v9-2026-08 \
  --out-dir builds/pose_v9_v2

python -m src.model.train_v2 \
  --pose-root builds/pose_v9_v2 \
  --clips-manifest builds/event_dataset_v2/clips.jsonl \
  --sessions builds/event_dataset_v2/sessions.jsonl \
  --events builds/event_dataset_v2/events.jsonl \
  --folds builds/event_dataset_v2/folds.json \
  --output-dir builds/gru_v9_v2
```

Export qualification, the Pi soak, release freezing, and one-time holdout
evaluation live under `src/runtime` and `src/process/eval_stream.py`. Release
freezing refuses incomplete replay parity or a failing/short soak. This is a
research prototype, not a safety-certified fall-detection device.

Run `src.runtime.parity_pose` across the complete development corpus before
passing its report to `src.runtime.benchmark_pose --replay-parity`. The
benchmark only names a `fastest_passing` backend after both frame-level and
full streaming parity pass. A live run writes a release-eligible report with
`src.runtime.live --duration 1800 --soak-output builds/pi5_v2/soak.json`.
