#!/usr/bin/env python3
"""Benchmark exported pose backends on stratified development frames."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.process.event_schema import atomic_write_bytes, read_jsonl
from src.process.pose import candidates_from_result, decode_meta, depth_to_v9_image


def compare_result(reference, candidate) -> dict[str, float | bool]:
    left = candidates_from_result(reference); right = candidates_from_result(candidate)
    if bool(left) != bool(right): return {"detection_agreement": False, "joint_median_px": float("inf"), "joint_p95_px": float("inf"), "confidence_p95_error": float("inf")}
    if not left: return {"detection_agreement": True, "joint_median_px": 0.0, "joint_p95_px": 0.0, "confidence_p95_error": 0.0}
    a=max(left,key=lambda value:value.box_conf); b=max(right,key=lambda value:value.box_conf); valid=(a.kp_conf>=.3)&(b.kp_conf>=.3)&np.isfinite(a.xy).all(1)&np.isfinite(b.xy).all(1)
    displacement=np.linalg.norm(a.xy[valid]-b.xy[valid],axis=1) if valid.any() else np.asarray([float("inf")]); confidence=np.abs(a.kp_conf-b.kp_conf)
    return {"detection_agreement":True,"joint_median_px":float(np.median(displacement)),"joint_p95_px":float(np.percentile(displacement,95)),"confidence_p95_error":float(np.percentile(confidence,95))}


def load_replay_parity(path: str | None, model_id: str) -> dict[str, dict]:
    if path is None: return {}
    document=json.loads(Path(path).read_text())
    if document.get("schema_version")!=2 or document.get("model_id")!=model_id: raise ValueError("replay parity report has incompatible schema/model_id")
    rows=document.get("reports",[])
    if len(rows)!=len({row.get("format") for row in rows}): raise ValueError("duplicate replay parity backend")
    return {str(row["format"]):row for row in rows}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--exports-dir",required=True); parser.add_argument("--calibration-manifest",required=True); parser.add_argument("--output",required=True); parser.add_argument("--data-root",default="."); parser.add_argument("--frames",type=int,default=1000); parser.add_argument("--reference-model"); parser.add_argument("--replay-parity",help="full-development backend replay parity JSON")
    args=parser.parse_args(); exports_dir=Path(args.exports_dir); manifest=json.loads((exports_dir/"exports.json").read_text()); reference_path=Path(args.reference_model or manifest["source_model"])
    from ultralytics import YOLO
    if args.frames < 1000: raise ValueError("backend qualification requires at least 1,000 stratified frames")
    reference=YOLO(str(reference_path),task="pose"); rows=[row for row in read_jsonl(args.calibration_manifest) if row.get("label") in (0,1)]
    if not rows: raise ValueError("calibration manifest has no labeled development rows")
    replay=load_replay_parity(args.replay_parity,manifest["model_id"])
    rng=np.random.default_rng(42); by_label={label:[row for row in rows if row["label"]==label] for label in (0,1)}; frames=[]
    for index in range(args.frames):
        pool=by_label[index%2] or rows; row=pool[int(rng.integers(0,len(pool)))]; path=Path(args.data_root)/row["source_path"]
        with np.load(path,allow_pickle=False) as archive:
            meta=decode_meta(archive["meta_json"]); depth=archive["depth"]; start=int(row.get("source_frame_start",0)); end=int(row.get("source_frame_end",len(depth))); frame=depth[int(rng.integers(start,end))]
        frames.append(depth_to_v9_image(frame,float(meta["range_mm"]),bool(meta["padded_240x240"])))
    reference_results=reference.predict(source=frames,imgsz=manifest["imgsz"],conf=.25,device="cpu",verbose=False); reports=[]
    for record in manifest["exports"]:
        model=YOLO(str(exports_dir/record["path"]),task="pose"); started=time.perf_counter(); results=model.predict(source=frames,imgsz=manifest["imgsz"],conf=.25,device="cpu",verbose=False); elapsed=time.perf_counter()-started
        comparisons=[compare_result(a,b) for a,b in zip(reference_results,results)]; agreement=np.mean([row["detection_agreement"] for row in comparisons]); med=np.median([row["joint_median_px"] for row in comparisons]); p95=np.percentile([row["joint_p95_px"] for row in comparisons],95); conf=np.percentile([row["confidence_p95_error"] for row in comparisons],95)
        replay_row=replay.get(str(record["format"])); frame_pass=bool(agreement>=.99 and med<=1 and p95<=3 and conf<=.02)
        replay_pass=bool(replay_row and float(replay_row.get("window_decision_agreement",0))>=.995 and int(replay_row.get("timely_event_detections_lost",-1))==0 and int(replay_row.get("false_alarm_episodes_added",-1))==0)
        reports.append({"format":record["format"],"frames":len(frames),"frames_per_second":len(frames)/elapsed,"detection_agreement":float(agreement),"joint_displacement_median_px":float(med),"joint_displacement_p95_px":float(p95),"confidence_error_p95":float(conf),"frame_parity_pass":frame_pass,"replay_parity":replay_row,"replay_parity_pass":replay_pass,"backend_pass":frame_pass and replay_pass})
    fastest=max((row for row in reports if row["backend_pass"]),key=lambda row:row["frames_per_second"],default=None)
    import ultralytics
    atomic_write_bytes(args.output,(json.dumps({"schema_version":2,"model_id":manifest["model_id"],"export_settings":manifest.get("export_settings"),"versions":{"ultralytics":ultralytics.__version__,"torch":torch.__version__,"numpy":np.__version__},"reports":reports,"fastest_passing":fastest,"qualification_complete":bool(replay)},indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__": main()
