#!/usr/bin/env python3
"""Bounded-queue Raspberry Pi 5 live research prototype."""

from __future__ import annotations

import argparse
import json
import queue
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from src.model.helpers import build_sequence_features, build_sequence_features_geometry
from src.model.model import PoseGRUAttnClassifier
from src.process.event_schema import atomic_write_bytes
from src.process.pose import TemporalAssociator, candidates_from_result, depth_to_v9_image, model_file_identity,predictor_contract
from src.runtime.alarm import AlarmPolicy, AlarmStateMachine, CAMERA_ERROR, MODEL_ERROR, STARTING


class DropOldestQueue(queue.Queue):
    def put_latest(self, value):
        try: self.put_nowait(value)
        except queue.Full:
            try: self.get_nowait()
            except queue.Empty: pass
            self.put_nowait(value)


class LivePipeline:
    """Testable bounded producer/consumer pipeline."""
    def __init__(self, capture: Callable[[], tuple[float,np.ndarray] | None], process: Callable[[float,np.ndarray],dict[str,Any]], queue_size: int=2):
        self.capture=capture; self.process=process; self.queue=DropOldestQueue(maxsize=queue_size); self.stop_event=threading.Event(); self.outputs=deque(maxlen=20_000); self.captured=0; self.processed=0; self.errors=0; self.reconnect_attempts=0
    def _capture_loop(self):
        while not self.stop_event.is_set():
            try:
                value=self.capture()
                if value is not None: self.captured+=1; self.queue.put_latest(value)
            except Exception as exc:
                self.errors+=1; self.reconnect_attempts+=1
                self.outputs.append({"status":CAMERA_ERROR,"error":str(exc)})
                if hasattr(self.capture,"close"):
                    try:self.capture.close()
                    except Exception:pass
                time.sleep(1)
    def _inference_loop(self):
        while not self.stop_event.is_set() or not self.queue.empty():
            try: timestamp,frame=self.queue.get(timeout=.1)
            except queue.Empty: continue
            try:
                output=self.process(timestamp,frame); output["frame_pipeline_ms"]=(time.monotonic()-timestamp)*1000.0
                self.outputs.append(output); self.processed+=1
            except Exception as exc: self.errors+=1; self.outputs.append({"status":MODEL_ERROR,"error":str(exc)})
    def run(self,duration:float|None=None):
        threads=[threading.Thread(target=self._capture_loop,daemon=True),threading.Thread(target=self._inference_loop,daemon=True)]
        for thread in threads: thread.start()
        started=time.monotonic()
        while not self.stop_event.is_set() and (duration is None or time.monotonic()-started<duration): time.sleep(.1)
        self.stop_event.set()
        for thread in threads: thread.join(timeout=5)
        elapsed=time.monotonic()-started
        def p95(key):
            values=[float(row[key]) for row in self.outputs if row.get(key) is not None]
            return float(np.percentile(values,95)) if values else None
        processed_fraction=self.processed/max(1,self.captured); pose_p95=p95("pose_ms"); pipeline_p95=p95("frame_pipeline_ms"); gru_p95=p95("gru_state_ms")
        eligible=elapsed>=1800
        passed=bool(eligible and processed_fraction>=.99 and pose_p95 is not None and pose_p95<=110 and pipeline_p95 is not None and pipeline_p95<=125 and gru_p95 is not None and gru_p95<=20 and self.errors==0 and self.queue.maxsize<=2)
        self.outputs.append({"schema_version":2,"status":"SOAK_SUMMARY","duration_seconds":elapsed,"soak_eligible":eligible,"soak_pass":passed,"captured":self.captured,"processed":self.processed,"processed_fraction":processed_fraction,"pose_p95_ms":pose_p95,"frame_pipeline_p95_ms":pipeline_p95,"gru_state_p95_ms":gru_p95,"errors":self.errors,"reconnect_attempts":self.reconnect_attempts,"queue_maxsize":self.queue.maxsize})
        return list(self.outputs)


class ArducamSource:
    def __init__(self,camera_index:int=0):
        import ArducamDepthCamera as ac
        self.ac=ac; self.camera=ac.ArducamCamera(); self.index=camera_index; self.opened=False
    def open(self):
        if self.camera.open(self.ac.Connection.CSI,self.index)!=0 or self.camera.start(self.ac.FrameType.DEPTH)!=0: raise RuntimeError("camera open/start failed")
        self.opened=True
    def __call__(self):
        if not self.opened: self.open()
        frame=self.camera.requestFrame(200)
        if frame is None: return None
        try: depth=np.array(frame.depth_data,copy=True)
        finally: self.camera.releaseFrame(frame)
        return time.monotonic(),depth
    def close(self):
        try:self.camera.stop()
        finally:self.camera.close();self.opened=False


class LiveInference:
    def __init__(self,pose_model,gru,bundle,model_id,device,range_mm=4000):
        if bundle["estimator"]["model_id"]!=model_id: raise ValueError("pose model_id does not match GRU bundle")
        self.pose_model=pose_model;self.gru=gru;self.bundle=bundle;self.device=device;self.range_mm=range_mm;self.frames=deque(maxlen=bundle["feature_config"]["sequence_length"]);self.new_frames=0;self.associator=TemporalAssociator(.30,2)
        alarm={**bundle["alarm_policy"],"minimum_valid_frames":bundle["quality_policy"]["minimum_valid_frames"]};self.machine=AlarmStateMachine(AlarmPolicy(**alarm))
    def __call__(self,timestamp,depth_mm):
        pose_started=time.perf_counter(); normalized=np.asarray(depth_mm,dtype=np.float32)/self.range_mm; image=depth_to_v9_image(normalized,self.range_mm,False); result=self.pose_model.predict(source=[image],imgsz=256,conf=.25,device=str(self.device),verbose=False)
        selected=self.associator.select(candidates_from_result(result[0]));xy=np.full((17,2),np.nan,np.float32);conf=np.zeros(17,np.float32);detected=0
        if selected is not None:
            xy=selected.xy.astype(np.float32);finite=np.isfinite(xy).all(1);xy[~finite]=np.nan;conf=np.clip(selected.kp_conf.astype(np.float32),0,1);conf[~finite]=0;xy[:,1]+=30;detected=1
        pose_ms=(time.perf_counter()-pose_started)*1000.0; self.frames.append((xy,conf,detected));self.new_frames+=1
        if len(self.frames)<self.frames.maxlen:return {"timestamp":timestamp,"status":STARTING,"pose_ms":pose_ms,"gru_state_ms":0.0}
        stride=int(self.bundle["alarm_policy"]["score_stride_frames"])
        if self.new_frames<stride:return {"timestamp":timestamp,"status":self.machine.status,"pose_ms":pose_ms,"gru_state_ms":0.0}
        gru_started=time.perf_counter()
        self.new_frames=0;xy=np.stack([row[0] for row in self.frames]);conf=np.stack([row[1] for row in self.frames]);det=np.asarray([row[2] for row in self.frames]);feature=self.bundle["feature_config"];valid=(np.isfinite(xy).all(2)&(conf>=feature["kp_conf_threshold"])).sum(1);present=((det>0)&(valid>=feature["min_kps"])).astype(np.uint8)
        if feature["variant"]=="f6":X,_=build_sequence_features(xy,conf,present,ema=feature.get("ema",0),conf_thresh=feature["kp_conf_threshold"]);top=np.partition(conf,-6,axis=1)[:,-6:];mask=top.mean(1)*present
        else:X,_=build_sequence_features_geometry(xy,conf,present,ema=feature.get("ema",0),conf_thresh=feature["kp_conf_threshold"]);mask=present.astype(np.float32)
        valid_frames=int((mask>0).sum());probability=None
        if valid_frames>=self.bundle["quality_policy"]["minimum_valid_frames"]:
            with torch.no_grad(): probability=float(torch.sigmoid(self.gru(torch.from_numpy(X)[None].to(self.device),mask_t=torch.from_numpy(mask)[None].to(self.device))).item())
        output=self.machine.update(timestamp,probability,valid_frames);output.update(pose_ms=pose_ms,gru_state_ms=(time.perf_counter()-gru_started)*1000.0);return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--model",required=True);parser.add_argument("--model-id",required=True);parser.add_argument("--export-backend",required=True,choices=("ncnn","openvino","onnx"));parser.add_argument("--checkpoint",required=True);parser.add_argument("--camera-index",type=int,default=0);parser.add_argument("--device",default="cpu");parser.add_argument("--queue-size",type=int,default=2);parser.add_argument("--duration",type=float);parser.add_argument("--soak-output");args=parser.parse_args();model_file_identity(Path(args.model),args.model_id,None,False)
    if args.queue_size<1 or args.queue_size>2:raise ValueError("live queue size must be one or two frames")
    from ultralytics import YOLO
    device=torch.device(args.device);bundle=torch.load(args.checkpoint,map_location=device,weights_only=False)
    if bundle.get("format_version")!=2:raise ValueError("live runtime requires bundle v2")
    config=bundle["model_config"];gru=PoseGRUAttnClassifier(config["k"],config["f"],config["hidden_size"],config["mlp_size"],config["dropout"]).to(device);gru.load_state_dict(bundle["model_state"]);gru.eval();pose_model=YOLO(args.model,task="pose");predictor_contract(pose_model);source=ArducamSource(args.camera_index);inference=LiveInference(pose_model,gru,bundle,args.model_id,device);pipeline=LivePipeline(source,inference,args.queue_size)
    signal.signal(signal.SIGINT,lambda *_:pipeline.stop_event.set())
    try:
        outputs=pipeline.run(args.duration);outputs[-1].update(model_id=args.model_id,export_backend=args.export_backend,checkpoint=Path(args.checkpoint).name)
        for output in outputs:print(json.dumps(output,sort_keys=True))
        if args.soak_output:atomic_write_bytes(args.soak_output,(json.dumps(outputs[-1],indent=2,sort_keys=True)+"\n").encode())
    finally:source.close()


if __name__=="__main__":main()
