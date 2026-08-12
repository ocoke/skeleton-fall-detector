import json

import numpy as np

from src.capture.main import estimate_fps, normalize_conf_255
from src.preview.label import list_npz, save_labels


def test_capture_compatibility_helpers_do_not_claim_native_confidence_range():
    encoded = normalize_conf_255(np.asarray([-1.0, 128.0, 300.0], dtype=np.float32))
    assert np.allclose(encoded, [0.0, 128.0 / 255.0, 1.0])
    assert estimate_fps(np.asarray([10.0, 10.125, 10.250]), fallback=8.0) == 8.0


def test_legacy_labeler_queues_only_raw_clip_archives(tmp_path):
    clips = tmp_path / "session" / "clips_train"
    clips.mkdir(parents=True)
    (clips / "clip_0000.npz").touch()
    (clips / "clip_0000.pose.npz").touch()
    (clips.parent / "session.npz").touch()

    assert list_npz([str(tmp_path), str(tmp_path)]) == [str(clips / "clip_0000.npz")]


def test_label_store_creates_parent_and_replaces_atomically(tmp_path):
    path = tmp_path / "nested" / "labels.json"
    store = {"version": 1, "updated": None, "items": {}}
    save_labels(str(path), store)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 1
    assert saved["updated"]
    assert not path.with_suffix(".json.tmp").exists()
