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
