import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.preview.organize import ManifestConflict, build_manifest, manifest_bytes


def split_config(path: Path, sessions: list[str]) -> Path:
    # The production loader deliberately requires all 55 explicit assignments.
    all_sessions = sessions + [f"unused_{index:02d}" for index in range(55 - len(sessions))]
    config = {"schema_version": 1, "splits": {"train": all_sessions, "val": [], "test": []}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def clip(path: Path, session: str = "session_a", padded: bool = True, value: float = 0.5, **meta_updates) -> Path:
    shape = (24, 240, 240) if padded else (24, 180, 240)
    meta = {
        "session_id": session, "clip_index": 2, "start_frame": 16, "end_frame": 40,
        "range_mm": 4000.0, "padded_240x240": padded,
    }
    meta.update(meta_updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, depth=np.full(shape, value, dtype=np.float16), conf=np.ones(shape, dtype=np.float16),
        times=np.arange(24, dtype=np.float32), meta_json=np.bytes_(json.dumps(meta)),
    )
    return path


def labels(path: Path, entries: dict[str, int]) -> Path:
    path.write_text(json.dumps({"items": {key: {"label": value} for key, value in entries.items()}}), encoding="utf-8")
    return path


@pytest.mark.parametrize("padded", [True, False])
def test_manifest_accepts_canonical_shapes(tmp_path, padded):
    source = clip(tmp_path / "data" / "session_a" / "clips_train" / "clip_0002.npz", padded=padded)
    rows, report = build_manifest(labels(tmp_path / "labels.json", {source.relative_to(tmp_path).as_posix(): 1}), split_config(tmp_path / "split.yaml", ["session_a"]), tmp_path)
    assert len(rows) == 1
    assert rows[0]["split"] == "train"
    assert rows[0]["label_name"] == "pos"
    assert report["assertions"]["unique_clip_ids"]


@pytest.mark.parametrize(
    ("mutator", "reason"),
    [
        (lambda p: p.write_bytes(b""), "zero_byte_file"),
        (lambda p: clip(p, value=0.0), "all_zero_or_invalid_depth"),
        (lambda p: clip(p, padded=False, padded_240x240=True), "shape_padding_mismatch"),
        (lambda p: clip(p, session="unknown"), "unknown_session"),
    ],
)
def test_stable_rejection_codes(tmp_path, mutator, reason):
    source = tmp_path / "data" / "session_a" / "clips_train" / "clip_0002.npz"
    source.parent.mkdir(parents=True); mutator(source)
    relative = source.relative_to(tmp_path).as_posix()
    rows, report = build_manifest(labels(tmp_path / "labels.json", {relative: 0}), split_config(tmp_path / "split.yaml", ["session_a"]), tmp_path)
    assert rows == []
    assert report["rejections"][relative] == reason


def test_duplicate_is_deterministic_and_conflicts_fail(tmp_path):
    first = clip(tmp_path / "data" / "session_a" / "clips_train" / "clip_a.npz")
    second = tmp_path / "data" / "session_a" / "clips_train" / "clip_b.npz"
    shutil.copy2(first, second)
    entries = {second.relative_to(tmp_path).as_posix(): 0, first.relative_to(tmp_path).as_posix(): 0}
    rows, report = build_manifest(labels(tmp_path / "labels.json", entries), split_config(tmp_path / "split.yaml", ["session_a"]), tmp_path)
    assert len(rows) == 1 and report["counts"]["duplicate"] == 1
    assert manifest_bytes(rows) == manifest_bytes(list(reversed(rows)))

    conflict_labels = labels(tmp_path / "conflict.json", {first.relative_to(tmp_path).as_posix(): 0, second.relative_to(tmp_path).as_posix(): 1})
    with pytest.raises(ManifestConflict, match="label_conflict"):
        build_manifest(conflict_labels, tmp_path / "split.yaml", tmp_path)


def test_fixed_production_split_matches_handoff():
    root = Path(__file__).resolve().parents[1]
    if not (root / "labels.json").is_file():
        pytest.skip("local raw-corpus label store is not present")
    rows, report = build_manifest(root / "labels.json", root / "configs/fall_split_v1.yaml", root)
    assert report["counts"]["by_split_label"] == {
        "train": {"neg": 787, "pos": 137, "total": 924},
        "val": {"neg": 168, "pos": 30, "total": 198},
        "test": {"neg": 168, "pos": 30, "total": 198},
        "all": {"neg": 1123, "pos": 197, "total": 1320},
    }
    assert len(rows) == len({row["clip_id"] for row in rows}) == 1320
