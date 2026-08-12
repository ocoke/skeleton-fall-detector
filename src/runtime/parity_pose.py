#!/usr/bin/env python3
"""Run full-development probability, event, and alarm parity per export."""

from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model.helpers import build_sequence_features, build_sequence_features_geometry
from src.model.model import PoseGRUAttnClassifier
from src.process.event_schema import atomic_write_bytes, read_jsonl, validate_tables
from src.process.eval_stream import event_metrics, frame_seconds, load_session_times
from src.process.pose import decode_meta, depth_to_v9_image, predict_frames, selections_to_arrays
from src.runtime.alarm import AlarmPolicy, replay_scores


def _load_bundle(path: Path, device: torch.device) -> tuple[dict[str, Any], PoseGRUAttnClassifier]:
    bundle=torch.load(path,map_location=device,weights_only=False)
    if bundle.get("format_version")!=2:raise ValueError("parity requires a v2 GRU bundle")
    config=bundle["model_config"];model=PoseGRUAttnClassifier(config["k"],config["f"],config["hidden_size"],config["mlp_size"],config["dropout"]).to(device)
    model.load_state_dict(bundle["model_state"]);model.eval();return bundle,model


def _fix_length(array:np.ndarray,length:int,pad_value:float|int)->np.ndarray:
    if len(array)>length:
        start=(len(array)-length)//2;return array[start:start+length]
    if len(array)<length:return np.concatenate((array,np.full((length-len(array),)+array.shape[1:],pad_value,dtype=array.dtype)))
    return array


def score_backend(predictor,gru,bundle,rows,data_root:Path,device:torch.device,batch_size:int)->list[dict[str,Any]]:
    feature=bundle["feature_config"];length=int(feature["sequence_length"]);scores=[]
    for row in rows:
        path=data_root/row["source_path"]
        with np.load(path,allow_pickle=False) as archive:
            depth=archive["depth"];times=archive["times"].astype(np.float64);meta=decode_meta(archive["meta_json"])
        start=int(row.get("source_frame_start",0));end=int(row.get("source_frame_end",len(depth)))
        frames=[depth_to_v9_image(value,float(meta["range_mm"]),bool(meta["padded_240x240"])) for value in depth[start:end]]
        results=predict_frames(predictor,frames,batch_size,256,.25,str(device));arrays=selections_to_arrays(results,float(feature["kp_conf_threshold"]),int(feature["min_kps"]),2)
        xy=_fix_length(arrays["xy_240"],length,np.nan);confidence=_fix_length(arrays["kp_conf"],length,0);present=_fix_length(arrays["present"],length,0)
        if feature["variant"]=="f6":
            X,_=build_sequence_features(xy,confidence,present,ema=float(feature.get("ema",0)),conf_thresh=float(feature["kp_conf_threshold"]));top=np.partition(confidence,-6,axis=1)[:,-6:];mask=top.mean(1)*present
        else:X,_=build_sequence_features_geometry(xy,confidence,present,ema=float(feature.get("ema",0)),conf_thresh=float(feature["kp_conf_threshold"]));mask=present.astype(np.float32)
        valid_frames=int((mask>0).sum());probability=None
        if valid_frames>=int(bundle["quality_policy"]["minimum_valid_frames"]):
            with torch.no_grad():probability=float(torch.sigmoid(gru(torch.from_numpy(X)[None].to(device),mask_t=torch.from_numpy(mask)[None].to(device))).item())
        timestamp=float(times[end-1]-times[0]) if len(times) else float(row["end_frame"])/float(row["saved_fps_est"])
        scores.append({"clip_id":row["clip_id"],"session_id":row["session_id"],"timestamp":timestamp,"probability":probability,"valid_frames":valid_frames,"fold":int(row["fold"])})
    return scores


def timely_event_ids(scores,sessions,events,policy,session_times)->set[str]:
    by_session=defaultdict(list)
    for row in scores:by_session[row["session_id"]].append(row)
    session_map={row["session_id"]:row for row in sessions};result=set()
    for event in events:
        if event["annotation_status"]!="approved":continue
        session=session_map[event["session_id"]];start=frame_seconds(event["session_id"],int(event["start_frame"]),float(session["saved_fps_est"]),session_times)
        _,episodes=replay_scores(by_session[event["session_id"]],policy)
        if any(start<=onset<=start+4 for onset in episodes):result.add(event["event_id"])
    return result


def parity_metrics(reference,candidate,sessions,events,policy,session_times)->dict[str,Any]:
    left={row["clip_id"]:row for row in reference};right={row["clip_id"]:row for row in candidate}
    if set(left)!=set(right):raise ValueError("backend and reference clip sets differ")
    threshold=policy.threshold;agreements=[];errors=[]
    for clip_id in sorted(left):
        a=left[clip_id]["probability"];b=right[clip_id]["probability"]
        agreements.append((a is None and b is None) or (a is not None and b is not None and (a>=threshold)==(b>=threshold)))
        if a is not None and b is not None:errors.append(abs(a-b))
    reference_summary,*_=event_metrics(reference,sessions,events,policy,session_times);candidate_summary,*_=event_metrics(candidate,sessions,events,policy,session_times)
    reference_timely=timely_event_ids(reference,sessions,events,policy,session_times);candidate_timely=timely_event_ids(candidate,sessions,events,policy,session_times)
    return {"windows":len(left),"window_decision_agreement":float(np.mean(agreements)),"probability_error_p95":float(np.percentile(errors,95)) if errors else None,"timely_event_detections_lost":len(reference_timely-candidate_timely),"false_alarm_episodes_added":max(0,int(candidate_summary["false_alarm_episodes"])-int(reference_summary["false_alarm_episodes"])),"reference_metrics":reference_summary,"backend_metrics":candidate_summary}


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--exports-dir",required=True);parser.add_argument("--checkpoint",required=True);parser.add_argument("--clips-manifest",required=True);parser.add_argument("--sessions",required=True);parser.add_argument("--events",required=True);parser.add_argument("--output",required=True);parser.add_argument("--data-root",default=".");parser.add_argument("--reference-model");parser.add_argument("--device",default="cpu");parser.add_argument("--batch-size",type=int,default=32);args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise SystemExit("parity output already exists")
    exports_dir=Path(args.exports_dir);exports=json.loads((exports_dir/"exports.json").read_text());device=torch.device(args.device);bundle,gru=_load_bundle(Path(args.checkpoint),device)
    if bundle["estimator"]["model_id"]!=exports["model_id"]:raise ValueError("export and bundle model IDs differ")
    sessions,events=validate_tables(read_jsonl(args.sessions),read_jsonl(args.events));rows=[row for row in read_jsonl(args.clips_manifest) if int(row["label"]) in (0,1)]
    if any(row.get("partition")!="development" for row in rows) or set(bundle["data"].get("development_session_ids",[]))!={row["session_id"] for row in sessions}:raise ValueError("parity requires the frozen complete development corpus")
    session_times=load_session_times(sessions,Path(args.data_root));policy=AlarmPolicy(**{**bundle["alarm_policy"],"minimum_valid_frames":bundle["quality_policy"]["minimum_valid_frames"]})
    from ultralytics import YOLO
    reference_model=YOLO(str(args.reference_model or exports["source_model"]),task="pose");reference=score_backend(reference_model,gru,bundle,rows,Path(args.data_root),device,args.batch_size);reports=[]
    for record in exports["exports"]:
        backend=YOLO(str(exports_dir/record["path"]),task="pose");metrics=parity_metrics(reference,score_backend(backend,gru,bundle,rows,Path(args.data_root),device,args.batch_size),sessions,events,policy,session_times);reports.append({"format":record["format"],**metrics})
    import ultralytics
    document={"schema_version":2,"model_id":exports["model_id"],"python_version":platform.python_version(),"torch_version":torch.__version__,"ultralytics_version":ultralytics.__version__,"reports":reports}
    atomic_write_bytes(output,(json.dumps(document,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":main()
