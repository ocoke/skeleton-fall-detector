#!/usr/bin/env python3
"""Create an immutable-by-convention v2 prototype release record."""
from __future__ import annotations
import argparse, hashlib, json, platform, shutil
from datetime import datetime, timezone
from pathlib import Path
import torch
from src.process.event_schema import atomic_write_bytes

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--release-id",required=True);parser.add_argument("--checkpoint",required=True);parser.add_argument("--model-id",required=True);parser.add_argument("--export-backend",required=True);parser.add_argument("--runtime-config",required=True);parser.add_argument("--benchmark-report",required=True);parser.add_argument("--soak-report",required=True);parser.add_argument("--capture-protocol",default="fall_v2");parser.add_argument("--output-root",default="builds/releases");parser.add_argument("--strict-integrity",action="store_true");args=parser.parse_args()
    destination=Path(args.output_root)/f"v9-gru-v2-{args.release_id}"
    if destination.exists():raise SystemExit(f"release already exists: {destination}")
    checkpoint=Path(args.checkpoint);config=Path(args.runtime_config)
    bundle=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if bundle.get("format_version")!=2 or bundle["estimator"]["model_id"]!=args.model_id:raise ValueError("release inputs are not a matching v2 bundle/model ID")
    if not bundle.get("development_metrics",{}).get("release_candidate"):raise ValueError("development OOF gates did not produce a release candidate")
    benchmark=json.loads(Path(args.benchmark_report).read_text());soak=json.loads(Path(args.soak_report).read_text());fastest=benchmark.get("fastest_passing")
    if benchmark.get("schema_version")!=2 or benchmark.get("model_id")!=args.model_id or not fastest or fastest.get("format")!=args.export_backend or not fastest.get("backend_pass"):raise ValueError("selected export backend has not passed complete parity")
    if soak.get("schema_version")!=2 or not soak.get("soak_pass") or soak.get("model_id")!=args.model_id or soak.get("export_backend")!=args.export_backend:raise ValueError("Pi soak report has not passed all gates for the selected model/backend")
    destination.mkdir(parents=True);shutil.copy2(checkpoint,destination/"best.pt");shutil.copy2(config,destination/"runtime-config.yaml");shutil.copy2(args.benchmark_report,destination/"benchmark.json");shutil.copy2(args.soak_report,destination/"soak.json")
    record={"schema_version":2,"release_id":args.release_id,"bundle_path":"best.pt","model_id":args.model_id,"export_backend":args.export_backend,"runtime_config":"runtime-config.yaml","alarm_policy":bundle["alarm_policy"],"quality_policy":bundle["quality_policy"],"capture_protocol":args.capture_protocol,"parity_report":"benchmark.json","soak_report":"soak.json","created_utc":datetime.now(timezone.utc).isoformat(),"python_version":platform.python_version(),"torch_version":torch.__version__}
    atomic_write_bytes(destination/"release.json",(json.dumps(record,indent=2,sort_keys=True)+"\n").encode())
    if args.strict_integrity:
        lines=[]
        for path in sorted(destination.iterdir()):
            if path.is_file():lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
        atomic_write_bytes(destination/"optional-checksums.txt",("\n".join(lines)+"\n").encode())

if __name__=="__main__":main()
