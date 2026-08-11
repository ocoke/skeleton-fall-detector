from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier


def write_pose(path: Path, length: int, detected=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.ones((length, 17, 2), np.float32) * 120
    conf = np.ones((length, 17), np.float32) * 0.4
    np.savez_compressed(path, xy_240=xy, kp_conf=conf, present=np.ones(length, np.uint8), detected=np.full(length, detected, np.uint8))


@pytest.mark.parametrize("length", [20, 24, 30])
def test_fix_length_and_forward(tmp_path, length):
    write_pose(tmp_path / "train" / "pos" / "a.pose.npz", length)
    write_pose(tmp_path / "test" / "neg" / "must_not_load.pose.npz", 24)
    dataset = PoseSequenceDataset(tmp_path, split="train", T=24, conf_thresh=0.3, min_kps=6)
    assert len(dataset) == 1
    assert all(Path(path).is_relative_to(tmp_path / "train") for path, _ in dataset.items)
    features, label, mask = dataset[0]
    assert features.shape == (24, 17, 6) and mask.shape == (24,)
    assert label.item() == 1
    logits = PoseGRUAttnClassifier(17, 6)(features.unsqueeze(0), mask.unsqueeze(0))
    assert logits.shape == (1,) and torch.isfinite(logits).all()
    if length < 24:
        assert torch.all(mask[length:] == 0)


def test_v9_feature_threshold_is_recomputed(tmp_path):
    write_pose(tmp_path / "val" / "neg" / "a.pose.npz", 24)
    loose = PoseSequenceDataset(tmp_path, split="val", conf_thresh=0.3, min_kps=6)[0][2]
    strict = PoseSequenceDataset(tmp_path, split="val", conf_thresh=0.5, min_kps=6)[0][2]
    assert torch.all(loose > 0) and torch.all(strict == 0)


def test_invalid_or_missing_split_fails(tmp_path):
    with pytest.raises(ValueError):
        PoseSequenceDataset(tmp_path, split="other")
    with pytest.raises(RuntimeError):
        PoseSequenceDataset(tmp_path, split="train")
