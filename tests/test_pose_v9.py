import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.process.pose import (
    Candidate, TemporalAssociator, candidates_from_result,
    _write_overlay, depth_to_v9_image, padded_to_raw_xy, process_row, raw_to_padded_xy,
    model_file_identity, selections_to_arrays, verify_checkpoint, verify_ultralytics_version,
)
from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier


class TensorLike:
    def __init__(self, value): self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value


def result(candidates=()):
    boxes = np.asarray([c[0] for c in candidates], dtype=np.float32).reshape(-1, 4)
    box_conf = np.asarray([c[1] for c in candidates], dtype=np.float32)
    xy = np.asarray([c[2] for c in candidates], dtype=np.float32).reshape(-1, 17, 2)
    conf = np.asarray([c[3] for c in candidates], dtype=np.float32).reshape(-1, 17)
    return SimpleNamespace(
        boxes=SimpleNamespace(xyxy=TensorLike(boxes), conf=TensorLike(box_conf)),
        keypoints=SimpleNamespace(xy=TensorLike(xy), conf=TensorLike(conf)),
    )


def person(x=20.0, score=0.9, kp_score=0.8):
    xy = np.stack((np.arange(17, dtype=np.float32) + x, np.arange(17, dtype=np.float32) + 20), axis=1)
    return (np.array([x, 10, x + 80, 170], np.float32), score, xy, np.full(17, kp_score, np.float32))


@pytest.mark.parametrize(
    ("stored", "expected"),
    [(-1.0, 0), (0.0, 0), (2000 / 4000, 128), (1.0, 255), (2.0, 255), (np.nan, 0), (np.inf, 0)],
)
def test_depth_conversion_values(stored, expected):
    image = depth_to_v9_image(np.full((180, 240), stored, dtype=np.float32), 4000.0, False)
    assert image.shape == (180, 240, 3) and image.dtype == np.uint8
    assert int(image[0, 0, 0]) == expected
    assert np.array_equal(image[..., 0], image[..., 2])


def test_padding_and_coordinate_round_trip():
    padded = np.zeros((240, 240), np.float32); padded[30:210] = 0.5
    assert np.all(depth_to_v9_image(padded, 4000, True)[..., 0] == 128)
    xy = np.array([[[1.0, 2.0], [3.0, np.nan]]], np.float32)
    assert np.allclose(padded_to_raw_xy(raw_to_padded_xy(xy)), xy, equal_nan=True)


def test_temporal_selection_gaps_and_reacquisition():
    a = Candidate(*person(10), 0); b = Candidate(*person(140, score=0.8), 1)
    tracker = TemporalAssociator(max_gap=2)
    assert tracker.select([b, a]).box_conf == a.box_conf
    assert tracker.select([]) is None
    assert tracker.select([]) is None
    assert tracker.select([b]) is None  # third miss resets; stale coordinates are not emitted
    assert tracker.select([b]) is b


def test_archive_contract_with_fake_predictor(tmp_path):
    source = tmp_path / "source.npz"
    meta = {"session_id": "s", "range_mm": 4000.0, "padded_240x240": True, "fps": 8}
    depth = np.ones((3, 240, 240), np.float16) * 0.5
    np.savez_compressed(source, depth=depth, conf=np.ones_like(depth), times=np.arange(3, dtype=np.float32), meta_json=np.bytes_(json.dumps(meta)))
    import hashlib
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    row = {"clip_id": "clip_abc", "source_path": "source.npz", "source_sha256": source_hash, "label": 1}

    class Fake:
        def __init__(self):
            self.offset = 0

        def predict(self, **kwargs):
            sequence = [result([person()]), result([]), result([person(22)])]
            count = len(kwargs["source"])
            selected = sequence[self.offset:self.offset + count]
            self.offset += count
            return selected

    output = tmp_path / "run" / "train" / "pos" / "clip_abc.pose.npz"
    model_info = {"pose_schema_version": 9, "model_id": "test-model", "model_file_size": 1, "model_file_mtime_ns": 1, "preprocessing_id": "test", "joint_threshold": .30, "minimum_joints": 6}
    process_row(row, Fake(), tmp_path, output, model_info, batch_size=2, imgsz=256, det_conf=0.25, kp_conf_threshold=0.30, min_kps=6, track_max_gap=2, device="cpu")
    with np.load(output, allow_pickle=False) as archive:
        assert archive["xy_240"].shape == (3, 17, 2)
        assert archive["detected"].tolist() == [1, 0, 1]
        assert np.isnan(archive["xy_raw"][1]).all()
        assert archive["kp_conf"].dtype == np.float32
        assert archive["present"].dtype == np.uint8
        assert archive["pad"].tolist() == [0, 30, 0, 30]
        assert archive["model_json"].dtype.kind == "S"
    features, label, frame_mask = PoseSequenceDataset(tmp_path / "run", split="train")[0]
    logits = PoseGRUAttnClassifier(17, 6)(features[None], frame_mask[None])
    assert label.item() == 1 and logits.shape == (1,)


def test_overlay_uses_h264_and_writes_padded_frame(tmp_path, monkeypatch):
    import cv2

    requested_codecs = []
    written_frames = []

    class FakeWriter:
        def isOpened(self): return True
        def write(self, frame): written_frames.append(frame.copy())
        def release(self): pass

    def fake_fourcc(*letters):
        requested_codecs.append("".join(letters))
        return 1234

    monkeypatch.setattr(cv2, "VideoWriter_fourcc", fake_fourcc)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args, **kwargs: FakeWriter())

    frame = np.full((180, 240, 3), 127, dtype=np.uint8)
    arrays = {
        "detected": np.zeros(1, dtype=np.uint8),
        "bbox_xyxy_raw": np.full((1, 4), np.nan, dtype=np.float32),
        "xy_240": np.full((1, 17, 2), np.nan, dtype=np.float32),
        "kp_conf": np.zeros((1, 17), dtype=np.float32),
        "present": np.zeros(1, dtype=np.uint8),
        "det_conf": np.zeros(1, dtype=np.float32),
        "frame_conf": np.zeros(1, dtype=np.float32),
    }
    _write_overlay(tmp_path / "overlay.mp4", [frame], arrays, fps=8)

    assert requested_codecs == ["avc1"]
    assert len(written_frames) == 1
    assert written_frames[0].shape == (240, 240, 3)
    assert np.all(written_frames[0][30:210, :, :] == 127)


def test_checkpoint_mismatch_fails_before_loading(tmp_path):
    path = tmp_path / "bad.pt"; path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_checkpoint(path, expected_size=4)


def test_flexible_model_identity_hash_is_opt_in(tmp_path):
    path = tmp_path / "model.pt"; path.write_bytes(b"replaceable-model")
    normal = model_file_identity(path, "tof-pose-v9-dev", "test", False)
    strict = model_file_identity(path, "tof-pose-v9-release", None, True)
    assert "sha256" not in normal and len(strict["sha256"]) == 64


def test_coco_order_matches_gru_indices():
    from src.process.pose import COCO17_NAMES
    assert len(COCO17_NAMES) == 17
    assert COCO17_NAMES[0] == "nose" and COCO17_NAMES[11:13] == ("left_hip", "right_hip")


@pytest.mark.model
def test_real_checkpoint_smoke():
    model_path = os.environ.get("V9_MODEL_PATH")
    if not model_path:
        pytest.skip("V9_MODEL_PATH is not set")
    path = Path(model_path); verify_checkpoint(path); verify_ultralytics_version()
    from ultralytics import YOLO
    results = YOLO(str(path), task="pose").predict(source=[np.zeros((180, 240, 3), np.uint8)], imgsz=256, conf=0.25, device="cpu", verbose=False)
    assert len(results) == 1
    candidates_from_result(results[0])
