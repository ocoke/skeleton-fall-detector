import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from src.capture.main import generate_session_id, validate_capture_id
from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier
from src.model.train_v2 import compute_sample_weights, pool_seed_predictions, weighted_bce_loss
from src.preview.label_events import add_event, inspect_session
from src.process.build_event_dataset import assign_folds, associate_event, build_dataset, readable_clip_id
from src.process.event_schema import read_jsonl, save_tables, validate_tables
from src.process.pose import _existing_is_compatible, load_manifest, process_row
from src.runtime.alarm import AlarmPolicy, AlarmStateMachine, COOLDOWN, FALL_ALARM, INSUFFICIENT_POSE, NORMAL, WATCH
from src.runtime.parity_pose import parity_metrics


def session_row(session_id="scene_a_20260810T120000_0000", partition="development", frame_count=100):
    return {"schema_version":2,"session_id":session_id,"source_path":f"{session_id}/session.npz","source_size":10,"source_mtime_ns":1,"scene_id":"scene_a","subject_id":"subject_001","camera_id":"camera_01","protocol_id":"fall_v2","frame_count":frame_count,"duration_seconds":12.5,"saved_fps_est":8.0,"partition":partition}


def event_row(session_id="scene_a_20260810T120000_0000", event_id=None, start=20, end=30):
    return {"schema_version":2,"session_id":session_id,"event_id":event_id or f"{session_id}_fall_001","event_type":"fall","start_frame":start,"end_frame":end,"annotation_status":"approved","annotator_id":"reviewer_001","updated_utc":"2026-08-10T12:30:00Z"}


def write_session(path: Path, session_id: str, frames=40):
    path.parent.mkdir(parents=True,exist_ok=True);times=np.arange(frames,dtype=np.float64)/8
    meta={"schema_version":2,"session_id":session_id,"scene_id":"scene_a","subject_id":"subject_001","camera_id":"camera_01","protocol_id":"fall_v2","saved_fps_est":8.0,"range_mm":4000.0,"padded_240x240":True}
    depth=np.ones((frames,240,240),np.float16)*.5
    np.savez_compressed(path,depth=depth,conf=np.ones_like(depth),conf_available=np.ones(frames,np.uint8),times=times,meta_json=np.bytes_(json.dumps(meta)))


def write_pose(path: Path, model_info: dict, length=24):
    path.parent.mkdir(parents=True,exist_ok=True);xy=np.ones((length,17,2),np.float32)*100;conf=np.ones((length,17),np.float32)*.8
    np.savez_compressed(path,xy_240=xy,kp_conf=conf,present=np.ones(length,np.uint8),detected=np.ones(length,np.uint8),model_json=np.bytes_(json.dumps(model_info)),meta_json=np.bytes_(json.dumps({"session_id":"session_a"})))


def test_capture_v2_ids_use_utc_collision_counter(tmp_path):
    now=datetime(2026,8,10,12,0,0,tzinfo=timezone.utc);first=generate_session_id("scene_a",str(tmp_path),now);assert first.endswith("_0000")
    (tmp_path/first).mkdir();second=generate_session_id("scene_a",str(tmp_path),now);assert second[:-4]==first[:-4] and second.endswith("0001")
    with pytest.raises(ValueError):validate_capture_id("bad id","scene_id")


def test_session_event_schema_bounds_overlap_and_atomic_save(tmp_path):
    session=session_row();events=[];added=add_event(events,[session],session["session_id"],20,30,"reviewer_001")
    add_event(events,[session],session["session_id"],21,31,"reviewer_001",event_id=added["event_id"])
    assert len(events)==1 and events[0]["event_id"]==added["event_id"] and events[0]["start_frame"]==21
    with pytest.raises(ValueError,match="overlap"):
        validate_tables([session],[events[0],event_row(event_id=f"{session['session_id']}_fall_002",start=29,end=35)])
    sessions_path=tmp_path/"nested/sessions.jsonl";events_path=tmp_path/"nested/events.jsonl";save_tables(sessions_path,events_path,[session],events)
    assert read_jsonl(events_path)[0]["event_id"]==added["event_id"] and not list((tmp_path/"nested").glob("*.tmp"))


def test_inspect_session_uses_timestamps_and_legacy_subject(tmp_path):
    path=tmp_path/"root/s/session.npz";write_session(path,"session_a")
    row,depth,times=inspect_session(path,tmp_path/"root")
    assert row["frame_count"]==40 and row["duration_seconds"]==times[-1]-times[0] and depth.shape[0]==40


def test_event_association_and_folds_are_deterministic():
    event=event_row(session_id="s",event_id="s_fall_001",start=10,end=20);table={"s":[event]}
    assert associate_event("s",8,15,1,table)=="s_fall_001"
    with pytest.raises(ValueError,match="negative clip"):
        associate_event("s",8,15,0,table)
    stats={f"s{i}":{"event_count":float(i%2),"positive_clips":float(i),"nonfall_duration":float(10-i)} for i in range(10)}
    first=assign_folds(stats,5,42);second=assign_folds(stats,5,42)
    assert first==second and set(first.values())==set(range(5))


def test_build_dataset_rejects_holdout_and_uses_readable_ids(tmp_path):
    sessions=[];events=[];legacy=[]
    for index in range(5):
        sid=f"scene_{index}_20260810T120000_0000";path=tmp_path/f"{sid}.npz";path.write_bytes(b"npz-placeholder")
        row=session_row(sid);row.update(source_path=path.name,source_size=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns);sessions.append(row)
        event=event_row(sid,event_id=f"{sid}_fall_001");events.append(event)
        legacy.extend([{"schema_version":1,"clip_id":f"old{index}p","source_path":path.name,"session_id":sid,"start_frame":16,"end_frame":40,"label":1,"label_name":"pos"},{"schema_version":1,"clip_id":f"old{index}n","source_path":path.name,"session_id":sid,"start_frame":40,"end_frame":64,"label":0,"label_name":"neg"}])
    clips,folds,report=build_dataset(legacy,sessions,events,tmp_path,5,42)
    assert clips[0]["clip_id"].startswith("clip_") and len(folds)==5 and report["assertions"]["session_isolated"]
    assert clips[0]["source_frame_start"] in (16,40) and clips[0]["source_path"].endswith(".npz")
    holdout=[{**sessions[0],"partition":"holdout"},*sessions[1:]]
    with pytest.raises(ValueError,match="holdout"):
        build_dataset(legacy,holdout,events,tmp_path,5,42)


def test_event_session_weights_and_loss_normalization():
    metadata=[{"clip_id":"p1","label":1,"event_id":"e1","session_id":"s1"},{"clip_id":"p2","label":1,"event_id":"e1","session_id":"s1"},{"clip_id":"p3","label":1,"event_id":"e2","session_id":"s2"},{"clip_id":"n1","label":0,"event_id":"","session_id":"s1"},{"clip_id":"n2","label":0,"event_id":"","session_id":"s1"},{"clip_id":"n3","label":0,"event_id":"","session_id":"s2"}]
    weights=compute_sample_weights(metadata)
    assert sum(weights[row["clip_id"]] for row in metadata if row["label"]==1)==pytest.approx(.5)
    assert sum(weights[row["clip_id"]] for row in metadata if row["label"]==0)==pytest.approx(.5)
    logits=torch.tensor([0.,0.]);targets=torch.tensor([0.,1.]);w=torch.tensor([.25,.75])
    assert weighted_bce_loss(logits,targets,w).item()==pytest.approx(np.log(2))


def test_seed_pool_averages_each_oof_timestamp_once():
    base={"clip_id":"c1","session_id":"s1","event_id":"e1","label":1,"valid_frames":24,"start_frame":0,"end_frame":24,"timestamp":2.875,"fps":8.0,"fold":0,"scene_id":"scene_a"}
    pooled=pool_seed_predictions([{**base,"probability":.2},{**base,"probability":.8}])
    assert len(pooled)==1 and pooled[0]["probability"]==pytest.approx(.5) and pooled[0]["seed_count"]==2


def test_f4_features_and_pose_dropout_are_deterministic(tmp_path):
    model={"clip_id":"clip_s_00000000_00000024","source_identity":{"session_id":"s","start_frame":0,"end_frame":24},"event_id":"e","fold":0,"start_frame":0,"end_frame":24,"saved_fps_est":8}
    write_pose(tmp_path/"fold_0/pos/a.pose.npz",model)
    dataset=PoseSequenceDataset(tmp_path,fold=0,feature_variant="f4_geometry",pose_dropout_probability=1.0,training=True,return_metadata=True)
    dataset.set_epoch(3);first=dataset[0];second=dataset[0]
    assert first[0].shape==(24,17,4) and torch.equal(first[0],second[0]) and torch.equal(first[2],second[2])
    assert 1<=int((first[2]==0).sum())<=4
    logits=PoseGRUAttnClassifier(17,4)(first[0][None],first[2][None]);assert logits.shape==(1,)


def test_alarm_quality_debounce_latch_and_cooldown():
    machine=AlarmStateMachine(AlarmPolicy(.7,8,2,3,5,30,2))
    assert machine.update(0,None,1)["status"]==INSUFFICIENT_POSE
    assert machine.update(1,.8,2)["status"]==WATCH
    assert machine.update(2,.1,2)["status"]==WATCH
    assert machine.update(3,.9,2)["status"]==FALL_ALARM
    assert machine.update(6,.1,2)["status"]==FALL_ALARM
    assert machine.update(9,.1,2)["status"]==COOLDOWN
    assert machine.update(34,.1,2)["status"]==NORMAL and len(machine.episodes)==1


def test_offline_backend_parity_uses_shared_alarm_replay():
    session=session_row(frame_count=80);session["duration_seconds"]=10;event=event_row(start=24,end=48)
    scores=[{"clip_id":f"c{index}","session_id":session["session_id"],"timestamp":timestamp,"probability":probability,"valid_frames":24,"fold":0} for index,(timestamp,probability) in enumerate(((2.0,.1),(3.0,.9),(4.0,.1)))]
    policy=AlarmPolicy(.7,8,1,1,5,30,6);metrics=parity_metrics(scores,scores,[session],[event],policy,None)
    assert metrics["window_decision_agreement"]==1 and metrics["timely_event_detections_lost"]==0 and metrics["false_alarm_episodes_added"]==0


def test_v2_manifest_needs_no_hash_and_model_id_blocks_stale_reuse(tmp_path):
    manifest=tmp_path/"clips.jsonl";row={"schema_version":2,"clip_id":readable_clip_id("s",0,24),"source_path":"s.npz","source_size":10,"source_mtime_ns":1,"session_id":"s","start_frame":0,"end_frame":24,"label":1,"label_name":"pos","fold":0}
    manifest.write_text(json.dumps(row)+"\n");rows,info=load_manifest(manifest)
    assert rows==[row] and info["row_count"]==1 and "sha256" not in info
    model={"pose_schema_version":9,"model_id":"model_a","model_file_size":10,"model_file_mtime_ns":1,"preprocessing_id":"p","joint_threshold":.3,"minimum_joints":6,"clip_id":row["clip_id"],"source_identity":{"session_id":"s","start_frame":0,"end_frame":24,"source_size":10,"source_mtime_ns":1}}
    path=tmp_path/"fold_0/pos/a.pose.npz";path.parent.mkdir(parents=True)
    xy=np.ones((24,17,2),np.float32);conf=np.ones((24,17),np.float32);det=np.ones(24,np.uint8);valid=np.full(24,17,np.uint8);present=np.ones(24,np.uint8)
    np.savez_compressed(path,xy_raw=xy,xy_240=np.stack((xy[...,0],xy[...,1]+30),-1),kp_conf=conf,frame_conf=np.ones(24,np.float32),valid_kps=valid,present=present,detected=det,det_conf=np.ones(24,np.float32),bbox_xyxy_raw=np.ones((24,4),np.float32),pad=np.array([0,30,0,30],np.int16),label=np.int8(1),model_json=np.bytes_(json.dumps(model)),meta_json=np.bytes_("{}"))
    assert _existing_is_compatible(path,row,model)
    assert not _existing_is_compatible(path,row,{**model,"model_id":"model_b"})
