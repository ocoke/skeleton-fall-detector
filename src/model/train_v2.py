#!/usr/bin/env python3
"""Event-balanced grouped-CV training and alarm selection for GRU v2."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.model.dataset import PoseSequenceDataset
from src.model.model import PoseGRUAttnClassifier
from src.model.train import pr_auc, resolve_device, seed_everything
from src.process.eval_stream import alarm_search,load_session_times
from src.process.event_schema import atomic_write_bytes, read_jsonl, validate_tables


@dataclass(frozen=True)
class Candidate:
    candidate_id: str; kp_conf_threshold: float; min_kps: int; feature_variant: str
    pose_dropout_probability: float; hidden_size: int; mlp_size: int; dropout: float; learning_rate: float

    @property
    def feature_count(self) -> int: return 6 if self.feature_variant == "f6" else 4


def compute_sample_weights(metadata: list[dict[str, Any]]) -> dict[str, float]:
    positive = [row for row in metadata if int(row["label"]) == 1]; negative = [row for row in metadata if int(row["label"]) == 0]
    if not positive or not negative: raise ValueError("weighted training requires positive and negative clips")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in positive:
        if not row.get("event_id"): raise ValueError(f"positive clip lacks event_id: {row['clip_id']}")
        groups.setdefault(("event", str(row["event_id"])), []).append(row)
    for row in negative: groups.setdefault(("session", str(row["session_id"])), []).append(row)
    raw = {row["clip_id"]: 1.0 / len(group) for (kind, _), group in groups.items() for row in group}
    positive_total = sum(raw[row["clip_id"]] for row in positive); negative_total = sum(raw[row["clip_id"]] for row in negative)
    return {row["clip_id"]: raw[row["clip_id"]] * (0.5 / (positive_total if row["label"] == 1 else negative_total)) for row in metadata}


def weighted_bce_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)


def parameter_count(candidate: Candidate) -> int:
    model = PoseGRUAttnClassifier(17, candidate.feature_count, candidate.hidden_size, candidate.mlp_size, candidate.dropout)
    return sum(parameter.numel() for parameter in model.parameters())


def _metadata_map(dataset: PoseSequenceDataset) -> dict[str, dict[str, Any]]: return {row["clip_id"]: row for row in dataset.metadata}


@torch.no_grad()
def _predict(model, loader, device) -> list[dict[str, Any]]:
    model.eval(); rows = []
    for features, labels, mask, metadata in loader:
        probabilities = torch.sigmoid(model(features.to(device).float(), mask_t=mask.to(device).float())).cpu().numpy()
        for index, probability in enumerate(probabilities):
            measured=metadata["timestamp"][index] if "timestamp" in metadata else None
            timestamp=float(measured) if measured is not None and float(measured)>=0 else float(metadata["end_frame"][index]) / float(metadata["fps"][index])
            rows.append({"clip_id": metadata["clip_id"][index], "session_id": metadata["session_id"][index], "event_id": metadata["event_id"][index], "label": int(labels[index]), "probability": float(probability), "valid_frames": int((mask[index] > 0).sum()), "start_frame": int(metadata["start_frame"][index]), "end_frame": int(metadata["end_frame"][index]), "timestamp":timestamp, "fps": float(metadata["fps"][index]), "fold": int(metadata["fold"][index]), "scene_id": metadata["scene_id"][index]})
    return rows


def run_fold(candidate: Candidate, pose_root: Path, train_folds: list[int], validation_fold: int, config: dict[str, Any], seed: int, device: torch.device):
    seed_everything(seed)
    common = dict(T=int(config["sequence_length"]), feature_variant=candidate.feature_variant, min_kps=candidate.min_kps, conf_thresh=candidate.kp_conf_threshold, return_metadata=True)
    train_set = PoseSequenceDataset(pose_root, fold=train_folds, pose_dropout_probability=candidate.pose_dropout_probability, training=True, augmentation_seed=seed, **common)
    validation_set = PoseSequenceDataset(pose_root, fold=validation_fold, pose_dropout_probability=0.0, training=False, **common)
    weights = compute_sample_weights(train_set.metadata); generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=int(config["batch_size"]), shuffle=True, generator=generator, num_workers=int(config.get("num_workers", 0)))
    validation_loader = torch.utils.data.DataLoader(validation_set, batch_size=int(config["batch_size"]), shuffle=False, num_workers=int(config.get("num_workers", 0)))
    model = PoseGRUAttnClassifier(17, candidate.feature_count, candidate.hidden_size, candidate.mlp_size, candidate.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=candidate.learning_rate, weight_decay=float(config["weight_decay"]))
    best_auc = -1.0; best_state = None; best_rows = []; best_epoch = 0; stale = 0
    for epoch in range(1, int(config["max_epochs"]) + 1):
        train_set.set_epoch(epoch); model.train()
        for features, labels, mask, metadata in train_loader:
            batch_weights = torch.tensor([weights[value] for value in metadata["clip_id"]], device=device)
            optimizer.zero_grad(set_to_none=True); logits = model(features.to(device).float(), mask_t=mask.to(device).float())
            loss = weighted_bce_loss(logits, labels.to(device), batch_weights); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_norm"])); optimizer.step()
        rows = _predict(model, validation_loader, device); auc = pr_auc(np.asarray([row["label"] for row in rows]), np.asarray([row["probability"] for row in rows]))
        if auc > best_auc:
            best_auc = auc; best_epoch = epoch; stale = 0; best_rows = rows
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]): break
    return {"best_epoch": best_epoch, "clip_pr_auc": best_auc, "epochs_ran": epoch}, best_state, best_rows


def cross_validate(candidate: Candidate, pose_root: Path, fold_count: int, config: dict[str, Any], seed: int, device: torch.device):
    oof = []; fold_results = []
    for validation_fold in range(fold_count):
        result, _, rows = run_fold(candidate, pose_root, [fold for fold in range(fold_count) if fold != validation_fold], validation_fold, config, seed, device)
        oof.extend(rows); fold_results.append({"fold": validation_fold, **result})
    sessions = {row["session_id"]: row["fold"] for row in oof}
    if len(oof) != len({row["clip_id"] for row in oof}) or any(row["fold"] != sessions[row["session_id"]] for row in oof):
        raise RuntimeError("OOF session isolation invariant failed")
    return fold_results, oof


def pool_seed_predictions(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average seed probabilities without duplicating streaming timestamps."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in seed_rows: grouped.setdefault(str(row["clip_id"]), []).append(row)
    pooled = []
    for clip_id in sorted(grouped):
        rows = grouped[clip_id]; reference = rows[0]
        invariant = ("session_id", "event_id", "label", "valid_frames", "start_frame", "end_frame", "timestamp", "fps", "fold", "scene_id")
        if any(any(row[key] != reference[key] for key in invariant) for row in rows[1:]):
            raise RuntimeError(f"seed OOF metadata differs for {clip_id}")
        pooled.append({**reference, "probability": float(np.mean([row["probability"] for row in rows])), "seed_count": len(rows)})
    return pooled


def _stage1(config) -> list[Candidate]:
    stage = config["stage1"]
    values = itertools.product(stage["kp_conf_threshold"], stage["min_kps"], stage["feature_variant"], stage["pose_dropout_probability"])
    return [Candidate(f"stage1_{index:02d}", float(conf), int(kps), variant, float(pose_drop), int(stage["hidden_size"]), int(stage["mlp_size"]), float(stage["dropout"]), float(stage["learning_rate"])) for index, (conf,kps,variant,pose_drop) in enumerate(values,1)]


def _stage2(config, retained: list[Candidate]) -> list[Candidate]:
    values = list(itertools.product(config["stage2"]["hidden_size"], config["stage2"]["mlp_size"], config["stage2"]["dropout"], config["stage2"]["learning_rate"]))
    return [replace(base, candidate_id=f"stage2_{base_index+1}_{index:02d}", hidden_size=int(hidden), mlp_size=int(mlp), dropout=float(dropout), learning_rate=float(lr)) for base_index, base in enumerate(retained) for index,(hidden,mlp,dropout,lr) in enumerate(values,1)]


def _rank(selection: dict[str, Any]):
    return (0 if selection["release_candidate"] else 1, selection["false_alarm_episodes_per_hour"], -selection["worst_fold_timely_recall"], -selection["event_pr_auc"] if np.isfinite(selection["event_pr_auc"]) else float("inf"), selection["parameter_count"], -selection["threshold"])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: path.write_text("", encoding="utf-8"); return
    fields = sorted({key for row in rows for key in row});
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def final_train(candidate: Candidate, pose_root: Path, folds: int, config: dict[str, Any], seed: int, epochs: int, device: torch.device):
    seed_everything(seed); dataset = PoseSequenceDataset(pose_root, fold=list(range(folds)), T=int(config["sequence_length"]), feature_variant=candidate.feature_variant, min_kps=candidate.min_kps, conf_thresh=candidate.kp_conf_threshold, pose_dropout_probability=candidate.pose_dropout_probability, training=True, augmentation_seed=seed, return_metadata=True)
    weights=compute_sample_weights(dataset.metadata); loader=torch.utils.data.DataLoader(dataset,batch_size=int(config["batch_size"]),shuffle=True,generator=torch.Generator().manual_seed(seed))
    model=PoseGRUAttnClassifier(17,candidate.feature_count,candidate.hidden_size,candidate.mlp_size,candidate.dropout).to(device); optimizer=torch.optim.Adam(model.parameters(),lr=candidate.learning_rate,weight_decay=float(config["weight_decay"]))
    for epoch in range(1,epochs+1):
        dataset.set_epoch(epoch); model.train()
        for features,labels,mask,metadata in loader:
            batch_weights=torch.tensor([weights[value] for value in metadata["clip_id"]],device=device); optimizer.zero_grad(set_to_none=True)
            logits=model(features.to(device).float(),mask_t=mask.to(device).float()); loss=weighted_bce_loss(logits,labels.to(device),batch_weights); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),float(config["gradient_norm"])); optimizer.step()
    return {key:value.detach().cpu() for key,value in model.state_dict().items()}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--pose-root",required=True); parser.add_argument("--clips-manifest",required=True); parser.add_argument("--sessions",required=True); parser.add_argument("--events",required=True); parser.add_argument("--folds",required=True); parser.add_argument("--config",default="configs/gru_v9_v2.yaml"); parser.add_argument("--output-dir",required=True); parser.add_argument("--data-root",default=".");parser.add_argument("--device",default="auto",choices=("auto","cpu","cuda","mps"))
    args=parser.parse_args(); output=Path(args.output_dir)
    if output.exists() and any(output.iterdir()):raise SystemExit("training output directory is not empty")
    output.mkdir(parents=True,exist_ok=True); config=yaml.safe_load(Path(args.config).read_text()); device=resolve_device(args.device)
    clip_rows=read_jsonl(args.clips_manifest)
    if any(row.get("partition") != "development" for row in clip_rows): raise ValueError("training refuses non-development/holdout clips")
    sessions,events=validate_tables(read_jsonl(args.sessions),read_jsonl(args.events));session_times=load_session_times(sessions,Path(args.data_root)); fold_table=json.loads(Path(args.folds).read_text()); fold_count=int(config["folds"])
    if fold_table.get("schema_version")!=2 or int(fold_table.get("seed",-1))!=42 or set(fold_table["assignments"])!={row["session_id"] for row in sessions}:raise ValueError("fold table does not cover the immutable development sessions exactly")
    if {row["session_id"] for row in clip_rows}!={row["session_id"] for row in sessions} or any(int(row["fold"])!=int(fold_table["assignments"][row["session_id"]]) for row in clip_rows):raise ValueError("clip manifest and frozen fold table disagree")
    stage_outputs=[]; all_alarm=[]; oof_by_candidate={}; epochs_by_candidate={}
    for candidate in _stage1(config):
        fold_results,oof=cross_validate(candidate,Path(args.pose_root),fold_count,config,42,device); search,selected=alarm_search(oof,sessions,events,parameter_count(candidate),session_times); selected.update(asdict(candidate)); stage_outputs.append(selected); all_alarm.extend({**row,"candidate_id":candidate.candidate_id} for row in search); oof_by_candidate[candidate.candidate_id]=oof; epochs_by_candidate[candidate.candidate_id]=[row["best_epoch"] for row in fold_results]
    retained=[next(candidate for candidate in _stage1(config) if candidate.candidate_id==row["candidate_id"]) for row in sorted(stage_outputs,key=_rank)[:2]]; _write_csv(output/"stage1_results.csv",stage_outputs)
    stage2_outputs=[]
    stage2_candidates=_stage2(config,retained)
    for candidate in stage2_candidates:
        fold_results,oof=cross_validate(candidate,Path(args.pose_root),fold_count,config,42,device); search,selected=alarm_search(oof,sessions,events,parameter_count(candidate),session_times); selected.update(asdict(candidate)); stage2_outputs.append(selected); all_alarm.extend({**row,"candidate_id":candidate.candidate_id} for row in search); oof_by_candidate[candidate.candidate_id]=oof; epochs_by_candidate[candidate.candidate_id]=[row["best_epoch"] for row in fold_results]
    _write_csv(output/"stage2_results.csv",stage2_outputs); top_ids=[row["candidate_id"] for row in sorted(stage2_outputs,key=_rank)[:3]]; top=[next(c for c in stage2_candidates if c.candidate_id==cid) for cid in top_ids]
    seed_outputs=[]; pooled={}
    for candidate in top:
        combined=[]; combined_epochs=[]
        for seed in config["seeds"]:
            fold_results,oof=cross_validate(candidate,Path(args.pose_root),fold_count,config,int(seed),device); combined.extend(oof); combined_epochs.extend(row["best_epoch"] for row in fold_results); seed_outputs.extend({**row,"candidate_id":candidate.candidate_id,"seed":seed} for row in fold_results)
        pooled_oof=pool_seed_predictions(combined)
        search,selected=alarm_search(pooled_oof,sessions,events,parameter_count(candidate),session_times); selected.update(asdict(candidate)); pooled[candidate.candidate_id]=(selected,pooled_oof,combined_epochs); all_alarm.extend({**row,"candidate_id":candidate.candidate_id,"phase":"seed_pool"} for row in search)
    selected_candidate=min((value[0] for value in pooled.values()),key=_rank); candidate=next(c for c in top if c.candidate_id==selected_candidate["candidate_id"]); oof=pooled[candidate.candidate_id][1]; median_epoch=max(1,round(float(np.median(pooled[candidate.candidate_id][2])))); state=final_train(candidate,Path(args.pose_root),fold_count,config,42,median_epoch,device)
    pose_run=json.loads((Path(args.pose_root)/"run_manifest.json").read_text()); estimator=pose_run["model"]
    bundle={"format_version":2,"model_state":state,"model_config":{"k":17,"f":candidate.feature_count,"hidden_size":candidate.hidden_size,"mlp_size":candidate.mlp_size,"dropout":candidate.dropout},"feature_config":{"variant":candidate.feature_variant,"sequence_length":int(config["sequence_length"]),"cadence_fps":int(config["cadence_fps"]),"kp_conf_threshold":candidate.kp_conf_threshold,"min_kps":candidate.min_kps,"ema":0.0,"pose_dropout_probability":candidate.pose_dropout_probability},"quality_policy":{"minimum_valid_frames":selected_candidate["minimum_valid_frames"]},"alarm_policy":{key:selected_candidate[key] for key in ("threshold","score_stride_frames","hits_required","history_size","latch_seconds","cooldown_seconds")},"training":{"folds":fold_count,"seeds":config["seeds"],"optimizer":"Adam","learning_rate":candidate.learning_rate,"weight_decay":config["weight_decay"],"epoch":median_epoch},"estimator":{"model_id":estimator["model_id"],"pose_schema_version":estimator["pose_schema_version"]},"data":{"dataset_id":config["dataset_id"],"event_schema_version":2,"fold_table_id":fold_table["fold_table_id"],"development_session_ids":sorted(row["session_id"] for row in sessions)},"development_metrics":selected_candidate}
    torch.save(bundle,output/"best.pt"); _write_csv(output/"seed_results.csv",seed_outputs); _write_csv(output/"oof_predictions.csv",oof); _write_csv(output/"alarm_search.csv",all_alarm); atomic_write_bytes(output/"development_metrics.json",(json.dumps(selected_candidate,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__": main()
