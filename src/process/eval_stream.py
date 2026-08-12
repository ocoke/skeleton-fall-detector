#!/usr/bin/env python3
"""Replay pose windows through the exact live alarm state machine."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier
from src.process.event_schema import atomic_write_bytes, read_jsonl, validate_tables
from src.process.eval_gru_classifier import validate_bundle_provenance
from src.runtime.alarm import AlarmPolicy, replay_scores


def _load_bundle(path: Path, device: torch.device) -> dict[str, Any]:
    try: bundle = torch.load(path, map_location=device, weights_only=False)
    except TypeError: bundle = torch.load(path, map_location=device)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 2:
        raise ValueError("streaming evaluation requires checkpoint format_version 2")
    for key in ("model_state", "model_config", "feature_config", "quality_policy", "alarm_policy", "estimator", "data"):
        if key not in bundle: raise ValueError(f"v2 bundle missing {key}")
    return bundle


def load_session_times(sessions:list[dict[str,Any]],data_root:Path)->dict[str,np.ndarray]:
    result={}
    for session in sessions:
        path=data_root/session["source_path"]
        with np.load(path,allow_pickle=False) as archive:times=archive["times"].astype(np.float64)
        if times.shape!=(int(session["frame_count"]),) or not np.isfinite(times).all() or (len(times)>1 and np.any(np.diff(times)<=0)):raise ValueError(f"invalid measured timestamps for {session['session_id']}")
        result[session["session_id"]]=times-times[0]
    return result


def frame_seconds(session_id:str,frame:int,fps:float,session_times:dict[str,np.ndarray]|None)->float:
    if not session_times or session_id not in session_times:return frame/fps
    times=session_times[session_id]
    if frame<len(times):return float(times[frame])
    interval=float(np.median(np.diff(times))) if len(times)>1 else 1/fps
    return float(times[-1]+interval*(frame-len(times)+1))


def event_metrics(
    score_rows: list[dict[str, Any]], sessions: list[dict[str, Any]], events: list[dict[str, Any]], policy: AlarmPolicy,session_times:dict[str,np.ndarray]|None=None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    session_map = {row["session_id"]: row for row in sessions}; events_by_session = defaultdict(list)
    for event in events:
        if event["annotation_status"] == "approved": events_by_session[event["session_id"]].append(event)
    scores_by_session = defaultdict(list)
    for row in score_rows: scores_by_session[row["session_id"]].append(row)
    timeline_all = []; episodes_all = []; event_results = []; session_results = []
    total_eligible = total_scored = 0
    for session_id, session in session_map.items():
        timeline, episodes = replay_scores(scores_by_session.get(session_id, []), policy)
        timeline_all.extend({**row, "session_id": session_id} for row in timeline)
        fps = float(session["saved_fps_est"]); session_events = events_by_session.get(session_id, [])
        for onset in episodes:
            false = not any(frame_seconds(session_id,int(event["start_frame"]),fps,session_times)<=onset<frame_seconds(session_id,int(event["end_frame"]),fps,session_times) for event in session_events)
            episodes_all.append({"session_id": session_id, "scene_id": session["scene_id"], "onset_seconds": onset, "false_alarm": false})
        for event in session_events:
            start_seconds=frame_seconds(session_id,int(event["start_frame"]),fps,session_times);end_seconds=frame_seconds(session_id,int(event["end_frame"]),fps,session_times)
            timely = [onset for onset in episodes if start_seconds <= onset <= start_seconds + 4.0]
            inside = [onset for onset in episodes if start_seconds <= onset < end_seconds]
            first = min(timely) if timely else None
            event_results.append({"session_id": session_id, "scene_id": session["scene_id"], "event_id": event["event_id"], "timely": bool(timely), "late": not timely and bool(inside), "latency_seconds": first - start_seconds if first is not None else None})
        eligible = len(scores_by_session.get(session_id, [])); scored = sum(row.get("probability") is not None and int(row.get("valid_frames", 0)) >= policy.minimum_valid_frames for row in scores_by_session.get(session_id, []))
        total_eligible += eligible; total_scored += scored
        session_results.append({"session_id": session_id, "scene_id": session["scene_id"], "events": len(session_events), "timely_events": sum(row["timely"] for row in event_results if row["session_id"] == session_id), "false_alarm_episodes": sum(row["false_alarm"] for row in episodes_all if row["session_id"] == session_id), "duration_hours": float(session["duration_seconds"]) / 3600, "eligible_windows":eligible,"scored_windows":scored,"availability": scored / max(1, eligible)})
    timely_count = sum(row["timely"] for row in event_results); event_count = len(event_results)
    false_count = sum(row["false_alarm"] for row in episodes_all); hours = sum(float(row["duration_seconds"]) for row in sessions) / 3600
    latencies = [row["latency_seconds"] for row in event_results if row["latency_seconds"] is not None]
    summary = {"event_count": event_count, "timely_events": timely_count, "timely_event_recall": timely_count / max(1, event_count), "late_events": sum(row["late"] for row in event_results), "missed_events": event_count - timely_count, "false_alarm_episodes": false_count, "hours": hours, "false_alarm_episodes_per_hour": false_count / max(hours, 1e-12), "p95_timely_latency_seconds": float(np.percentile(latencies, 95)) if latencies else None, "availability": total_scored / max(1, total_eligible)}
    return summary, session_results, episodes_all, timeline_all


def _pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int((labels == 1).sum())
    if positives == 0: return float("nan")
    ranked = labels[np.argsort(-scores, kind="stable")]; tp = np.cumsum(ranked == 1); fp = np.cumsum(ranked == 0)
    precision = tp / np.maximum(1, tp + fp); recall = tp / positives
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def alarm_search(
    score_rows: list[dict[str, Any]], sessions: list[dict[str, Any]], events: list[dict[str, Any]], parameter_count: int,session_times:dict[str,np.ndarray]|None=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    thresholds = sorted({0.0, 0.5, 1.0, *(float(row["probability"]) for row in score_rows if row.get("probability") is not None)})
    event_windows = []
    session_map = {row["session_id"]: row for row in sessions}
    approved = [row for row in events if row["annotation_status"] == "approved"]
    for score in score_rows:
        fps=float(session_map[score["session_id"]]["saved_fps_est"]);timestamp=float(score["timestamp"])
        label=any(event["session_id"]==score["session_id"] and frame_seconds(score["session_id"],int(event["start_frame"]),fps,session_times)<=timestamp<=frame_seconds(score["session_id"],int(event["start_frame"]),fps,session_times)+4 for event in approved)
        event_windows.append((int(label), float(score["probability"])))
    event_pr = _pr_auc(np.asarray([row[0] for row in event_windows]), np.asarray([row[1] for row in event_windows])) if event_windows else float("nan")
    session_fold = {row["session_id"]: int(row.get("fold", -1)) for row in score_rows}
    results = []
    for minimum in (6, 12):
        for hits, history in ((1, 1), (2, 2), (2, 3)):
            for threshold in thresholds:
                policy = AlarmPolicy(threshold, 8, hits, history, 5.0, 30.0, minimum)
                summary, per_session, _, _ = event_metrics(score_rows, sessions, events, policy,session_times)
                folds = defaultdict(lambda: [0, 0])
                for row in per_session:
                    fold = session_fold.get(row["session_id"], -1); folds[fold][0] += int(row["timely_events"]); folds[fold][1] += int(row["events"])
                worst = min((value[0] / max(1, value[1]) for value in folds.values()), default=0.0)
                eligible = summary["timely_event_recall"] >= .90 and summary["p95_timely_latency_seconds"] is not None and summary["p95_timely_latency_seconds"] <= 4 and summary["availability"] >= .90
                results.append({**policy.to_dict(), **summary, "worst_fold_timely_recall": worst, "event_pr_auc": event_pr, "parameter_count": parameter_count, "eligible": eligible})
    eligible_rows = [row for row in results if row["eligible"]]
    pool = eligible_rows or results
    selected = min(pool, key=lambda row: (row["false_alarm_episodes_per_hour"], -row["worst_fold_timely_recall"], -row["event_pr_auc"] if np.isfinite(row["event_pr_auc"]) else float("inf"), row["parameter_count"], -row["threshold"]))
    selected = dict(selected); selected["release_candidate"] = bool(eligible_rows)
    return results, selected


def wilson_interval(successes: int, total: int, z: float = 1.95996398454) -> dict[str, float]:
    if total == 0: return {"low": 0.0, "high": 1.0}
    p = successes / total; denominator = 1 + z*z/total; center = (p + z*z/(2*total))/denominator
    margin = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total))/denominator
    return {"low": max(0.0, center-margin), "high": min(1.0, center+margin)}


def poisson_rate_interval(count: int, exposure_hours: float) -> dict[str, float]:
    if exposure_hours <= 0: return {"low": 0.0, "high": float("inf")}
    try:
        from scipy.stats import chi2
        low = 0.0 if count == 0 else 0.5 * chi2.ppf(0.025, 2*count) / exposure_hours
        high = 0.5 * chi2.ppf(0.975, 2*(count+1)) / exposure_hours
    except ImportError:
        low = max(0.0, count - 1.96*math.sqrt(count)) / exposure_hours; high = (count + 1.96*math.sqrt(count+1)) / exposure_hours
    return {"low": float(low), "high": float(high)}


def session_bootstrap_intervals(rows: list[dict[str, Any]], iterations: int = 2000, seed: int = 42) -> dict[str, dict[str, float]]:
    if len(rows)<2:return {}
    rng=np.random.default_rng(seed); values=defaultdict(list)
    for _ in range(iterations):
        sample=[rows[index] for index in rng.integers(0,len(rows),len(rows))]
        events=sum(int(row["events"]) for row in sample);timely=sum(int(row["timely_events"]) for row in sample);hours=sum(float(row["duration_hours"]) for row in sample)
        eligible=sum(int(row["eligible_windows"]) for row in sample);scored=sum(int(row["scored_windows"]) for row in sample);false=sum(int(row["false_alarm_episodes"]) for row in sample)
        values["timely_event_recall"].append(timely/max(1,events));values["false_alarm_episodes_per_hour"].append(false/max(hours,1e-12));values["availability"].append(scored/max(1,eligible))
    return {key:{"low":float(np.percentile(value,2.5)),"high":float(np.percentile(value,97.5))} for key,value in values.items()}


def aggregate_scenes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result=[]
    for scene in sorted({row["scene_id"] for row in rows}):
        group=[row for row in rows if row["scene_id"]==scene];events=sum(row["events"] for row in group);timely=sum(row["timely_events"] for row in group);false=sum(row["false_alarm_episodes"] for row in group);hours=sum(row["duration_hours"] for row in group);eligible=sum(row["eligible_windows"] for row in group);scored=sum(row["scored_windows"] for row in group)
        result.append({"scene_id":scene,"sessions":len(group),"events":events,"timely_events":timely,"timely_event_recall":timely/max(1,events),"false_alarm_episodes":false,"duration_hours":hours,"false_alarm_episodes_per_hour":false/max(hours,1e-12),"availability":scored/max(1,eligible)})
    return result


def holdout_protocol_summary(sessions: list[dict[str, Any]],events: list[dict[str,Any]])->dict[str,Any]:
    approved=[row for row in events if row["annotation_status"]=="approved"];by_scene=defaultdict(lambda:{"sessions":0,"events":0,"seconds":0.0})
    for session in sessions:by_scene[session["scene_id"]]["sessions"]+=1;by_scene[session["scene_id"]]["seconds"]+=float(session["duration_seconds"])
    session_map={row["session_id"]:row for row in sessions}
    for event in approved:
        session=session_map[event["session_id"]];by_scene[session["scene_id"]]["events"]+=1;by_scene[session["scene_id"]]["seconds"]-=(int(event["end_frame"])-int(event["start_frame"]))/float(session["saved_fps_est"])
    subjects={row["subject_id"] for row in sessions if row.get("subject_id")};days=set()
    for row in sessions:
        created=str(row.get("created_utc", ""));match=re.search(r"_(\d{8})T\d{6}_",row["session_id"])
        if len(created)>=10:days.add(created[:10])
        elif match:days.add(f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:]}")
    result={"scenes":len(by_scene),"sessions":len(sessions),"events":len(approved),"nonfall_minutes":sum(max(0,row["seconds"]) for row in by_scene.values())/60,"subjects":len(subjects),"capture_days":len(days),"per_scene":dict(by_scene)}
    result["pass"]=bool(result["scenes"]>=4 and result["sessions"]>=12 and result["events"]>=30 and result["nonfall_minutes"]>=60 and len(subjects)==1 and len(days)>=2 and all(row["sessions"]>=3 and row["events"]>=7 and row["seconds"]>=900 for row in by_scene.values()))
    return result


def validate_frozen_release(checkpoint: Path,bundle:dict[str,Any])->dict[str,Any]:
    release_path=checkpoint.parent/"release.json"
    if not release_path.is_file():return {"pass":False,"reason":"release.json is missing"}
    release=json.loads(release_path.read_text());benchmark_path=checkpoint.parent/str(release.get("parity_report","benchmark.json"));soak_path=checkpoint.parent/str(release.get("soak_report","soak.json"))
    benchmark=json.loads(benchmark_path.read_text()) if benchmark_path.is_file() else {};soak=json.loads(soak_path.read_text()) if soak_path.is_file() else {}
    fastest=benchmark.get("fastest_passing") or {};passed=bool(release.get("model_id")==bundle["estimator"]["model_id"] and release.get("alarm_policy")==bundle["alarm_policy"] and release.get("quality_policy")==bundle["quality_policy"] and fastest.get("format")==release.get("export_backend") and fastest.get("backend_pass") and soak.get("soak_pass"))
    return {"pass":passed,"release_id":release.get("release_id"),"backend":release.get("export_backend"),"parity_pass":bool(fastest.get("backend_pass")),"soak_pass":bool(soak.get("soak_pass"))}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: path.write_text("", encoding="utf-8"); return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def score_pose_dataset(bundle: dict[str, Any], pose_root: Path, device: torch.device) -> list[dict[str, Any]]:
    feature = bundle["feature_config"]; model_config = bundle["model_config"]
    dataset = PoseSequenceDataset(pose_root, fold=None, T=int(feature["sequence_length"]), feature_variant=feature["variant"], min_kps=int(feature["min_kps"]), conf_thresh=float(feature["kp_conf_threshold"]), ema=float(feature.get("ema", 0.0)), return_metadata=True)
    model = PoseGRUAttnClassifier(k=int(model_config["k"]), f=int(model_config["f"]), hid=int(model_config["hidden_size"]), mlp=int(model_config["mlp_size"]), dropout=float(model_config["dropout"])).to(device)
    model.load_state_dict(bundle["model_state"]); model.eval(); rows = []
    with torch.no_grad():
        for features, _, mask, metadata in torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False):
            probabilities = torch.sigmoid(model(features.to(device).float(), mask_t=mask.to(device).float())).cpu().numpy()
            for index, probability in enumerate(probabilities):
                measured=float(metadata["timestamp"][index]);timestamp=measured if measured>=0 else float(metadata["end_frame"][index])/float(metadata["fps"][index])
                rows.append({"clip_id": metadata["clip_id"][index], "session_id": metadata["session_id"][index], "timestamp":timestamp, "probability": float(probability), "valid_frames": int((mask[index] > 0).sum()), "fold": int(metadata["fold"][index])})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pose-root", required=True); parser.add_argument("--sessions", required=True); parser.add_argument("--events", required=True)
    parser.add_argument("--partition", choices=("development", "holdout"), required=True); parser.add_argument("--output-dir", required=True);parser.add_argument("--data-root",default=".")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args(); output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()): raise SystemExit("evaluation output already exists; one-time replay will not overwrite it")
    output.mkdir(parents=True, exist_ok=True); sessions, events = validate_tables(read_jsonl(args.sessions), read_jsonl(args.events))
    if any(row["partition"] != args.partition for row in sessions): raise ValueError("session partition does not match requested evaluation partition")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "mps" if args.device == "auto" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available() else "cpu" if args.device == "auto" else args.device)
    checkpoint=Path(args.checkpoint);bundle = _load_bundle(checkpoint, device);validate_bundle_provenance(bundle,Path(args.pose_root)); scores = score_pose_dataset(bundle, Path(args.pose_root), device);session_times=load_session_times(sessions,Path(args.data_root))
    policy = AlarmPolicy(**{**bundle["alarm_policy"], "minimum_valid_frames": int(bundle["quality_policy"]["minimum_valid_frames"])})
    summary, per_session, episodes, timeline = event_metrics(scores, sessions, events, policy,session_times)
    summary["timely_recall_95"] = wilson_interval(summary["timely_events"], summary["event_count"]); summary["false_alarm_rate_95"] = poisson_rate_interval(summary["false_alarm_episodes"], summary["hours"]);summary["session_bootstrap_95"]=session_bootstrap_intervals(per_session)
    development=set(bundle["data"].get("development_session_ids",[]));overlap=sorted(development&{row["session_id"] for row in sessions});summary["development_session_overlap"]=overlap
    protocol=holdout_protocol_summary(sessions,events) if args.partition=="holdout" else {"pass":True};frozen=validate_frozen_release(checkpoint,bundle) if args.partition=="holdout" else {"pass":True};summary["holdout_protocol"]=protocol;summary["frozen_release"]=frozen
    metric_pass=summary["timely_event_recall"] >= .90 and summary["timely_events"]>=27 and summary["false_alarm_episodes_per_hour"] <= 2 and summary["p95_timely_latency_seconds"] is not None and summary["p95_timely_latency_seconds"] <= 4 and summary["availability"] >= .90
    summary["release_gate_pass"] = bool(metric_pass and not overlap and protocol["pass"] and frozen["pass"]);summary["disposition"]="prototype_go" if summary["release_gate_pass"] else "prototype_no_go"
    atomic_write_bytes(output / "event_metrics.json", (json.dumps(summary, indent=2, sort_keys=True)+"\n").encode()); _write_csv(output/"session_metrics.csv", per_session);_write_csv(output/"scene_metrics.csv",aggregate_scenes(per_session)); _write_csv(output/"alarm_episodes.csv", episodes); _write_csv(output/"score_timeline.csv", timeline)


if __name__ == "__main__": main()
