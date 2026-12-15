#!/usr/bin/env python3
"""
train_detect.py
===============
Train YOLO11n-OBB with EXACTLY the hyper-parameters of the existing Pipeline A run
(read from its args.yaml), changing only data / epochs / run name.
HSV augmentation stays OFF (as in A), so differences come from the input transform only.

Usage:
  python3 train_detect.py --data /workspace/scripts/o3/yolo_data/dataset.yaml      --name A_ep50   --epochs 50
  python3 train_detect.py --data /workspace/scripts/o3/yolo_data_M07/dataset.yaml  --name M07_ep50 --epochs 50
  python3 train_detect.py --data /workspace/scripts/o3/yolo_data_M37/dataset.yaml  --name M37_ep50 --epochs 50
"""
import argparse, json
from pathlib import Path
import yaml
from ultralytics import YOLO

A_ARGS = Path("/workspace/scripts/o3/pipeline_results/pipeline_A_ep150_s42/train/args.yaml")
OUT = Path("/workspace/scripts/o3/pipeline_results/real_transform")

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--workers", type=int, default=None,
                help="dataloader workers (speed only; default = value from A's args.yaml, i.e. 0)")
ap.add_argument("--fraction", type=float, default=1.0,
                help="fraction of the TRAIN split used (pilot runs; same seed => same subset for every transform)")
ap.add_argument("--imgsz", type=int, default=None, help="override image size (pilot: 512 = native chip size)")
ap.add_argument("--mosaic", type=float, default=None, help="override mosaic prob (pilot: 0 removes the 4-JPEG-decode CPU cost)")
ap.add_argument("--noval", action="store_true",
                help="skip per-epoch validation (much faster); only the final model is validated")
a = ap.parse_args()

cfg = yaml.safe_load(A_ARGS.read_text())
if a.workers is not None:
    cfg["workers"] = a.workers
cfg["fraction"] = a.fraction
if a.imgsz is not None:
    cfg["imgsz"] = a.imgsz
if a.mosaic is not None:
    cfg["mosaic"] = a.mosaic
if a.noval:
    cfg["val"] = False
for k in ["model", "task", "mode", "save_dir", "resume", "name", "project", "data", "epochs"]:
    cfg.pop(k, None)
assert cfg["hsv_h"] == 0 and cfg["hsv_s"] == 0 and cfg["hsv_v"] == 0, "HSV must be off"

model = YOLO("yolo11n-obb.pt")
cfg["exist_ok"] = True   # args.yaml already carries this key; set it here instead of passing twice
model.train(data=a.data, epochs=a.epochs, project=str(OUT / a.name), name="train", **cfg)
m = model.val(data=a.data, split="val")
res = {"name": a.name, "data": a.data, "epochs": a.epochs, "fraction": a.fraction,
       "imgsz": cfg.get("imgsz"), "mosaic": cfg.get("mosaic"),
       "map50": float(m.box.map50), "map50_95": float(m.box.map)}
(OUT / a.name / "summary.json").write_text(json.dumps(res, indent=2))
print("RESULT", res, flush=True)
