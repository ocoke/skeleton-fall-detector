#!/usr/bin/env python3
"""Export a replaceable pose model for Raspberry Pi runtime candidates."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.process.event_schema import atomic_write_bytes
from src.process.pose import model_file_identity, portable_path, predictor_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--model", required=True); parser.add_argument("--model-id", required=True)
    parser.add_argument("--formats", nargs="+", choices=("ncnn", "openvino", "onnx"), required=True); parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--output-dir", required=True); parser.add_argument("--strict-integrity", action="store_true")
    args = parser.parse_args(); output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()): raise SystemExit("export directory is not empty")
    output.mkdir(parents=True, exist_ok=True); source = Path(args.model); identity = model_file_identity(source, args.model_id, "Pi export source", args.strict_integrity)
    from ultralytics import YOLO
    records = []
    with tempfile.TemporaryDirectory(prefix="pose-export-") as temporary:
        temporary_path = Path(temporary); copied = temporary_path / source.name; shutil.copy2(source, copied)
        model = YOLO(str(copied), task="pose"); contract = predictor_contract(model)
        probe = model.predict(source=[np.zeros((180,240,3), np.uint8)], imgsz=args.imgsz, conf=.25, device="cpu", verbose=False)
        if len(probe) != 1: raise ValueError("export source failed synthetic contract probe")
        for format_name in args.formats:
            exported = Path(model.export(format=format_name, imgsz=args.imgsz, device="cpu"))
            destination = output / exported.name
            if exported.is_dir(): shutil.copytree(exported, destination)
            else: shutil.copy2(exported, destination)
            records.append({"format": format_name, "path": destination.name, "size": sum(path.stat().st_size for path in destination.rglob("*") if path.is_file()) if destination.is_dir() else destination.stat().st_size})
    import ultralytics
    manifest = {"schema_version":2,"model_id":args.model_id,"source_model":portable_path(source),"source_identity":identity,"contract":contract,"imgsz":args.imgsz,"export_settings":{"device":"cpu","formats":args.formats},"versions":{"ultralytics":ultralytics.__version__,"torch":torch.__version__,"numpy":np.__version__},"created_utc":datetime.now(timezone.utc).isoformat(),"exports":records}
    atomic_write_bytes(output/"exports.json",(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())


if __name__ == "__main__": main()
