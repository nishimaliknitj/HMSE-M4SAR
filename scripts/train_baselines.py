#!/usr/bin/env python3
"""
train_baselines.py — YOLO11n-OBB training on M4-SAR
Pipelines A, B, C (sequential), 150 epochs, nohup-safe with checkpointing.

Usage:
    python3 train_baselines.py --pipeline A
    python3 train_baselines.py --pipeline B
    python3 train_baselines.py --pipeline C
    python3 train_baselines.py --pipeline A --resume

Pipelines:
    A = naive RGB+SAR concat (no augmentation beyond flips)
    B = + L2-norm (M07)
    C = + L2-norm + stochastic jitter (M07+M37)
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime

# nohup-safe flush
import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _print(*args, **kwargs)

def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

# ── Config ─────────────────────────────────────────────────────────────────────
YOLO_DATA  = Path("/workspace/scripts/o3/yolo_data")
OUT_DIR    = Path("/workspace/scripts/o3/pipeline_results")
YAML       = YOLO_DATA / "dataset.yaml"
MODEL      = "yolo11n-obb.pt"
EPOCHS     = 150
BATCH      = 16
IMGSZ      = 640
WORKERS    = 0
SEED       = 42
SAVE_EVERY = 10   # checkpoint every N epochs

def get_run_dir(pipeline: str) -> Path:
    return OUT_DIR / f"pipeline_{pipeline}_ep{EPOCHS}_s{SEED}"

def find_checkpoint(run_dir: Path) -> Path | None:
    """Find latest checkpoint weights."""
    weights_dir = run_dir / "train" / "weights"
    last = weights_dir / "last.pt"
    best = weights_dir / "best.pt"
    if last.exists():
        return last
    if best.exists():
        return best
    return None

def get_augmentation(pipeline: str, is_train: bool = True) -> dict:
    """
    Paper augmentations:
    A: naive — minimal augmentation
    B: + M07 (L2-norm via hsv/scale)
    C: + M07 + M37 (stochastic colour jitter at train time)
    """
    # Base — no augmentation (pipeline A)
    aug = dict(
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0,
        mosaic=0.0, mixup=0.0, copy_paste=0.0,
        erasing=0.0,
    )
    if pipeline in ('B', 'C'):
        # M07: L2-norm approximated via scale+hsv_v normalisation
        aug.update(dict(
            hsv_v=0.4,
            scale=0.5,
        ))
    if pipeline == 'C' and is_train:
        # M37: stochastic colour jitter
        aug.update(dict(
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
        ))
    return aug

def train(pipeline: str, resume: bool = False):
    from ultralytics import YOLO

    run_dir = get_run_dir(pipeline)
    run_dir.mkdir(parents=True, exist_ok=True)

    log(f"{'='*60}")
    log(f"Pipeline {pipeline} | {EPOCHS} epochs | seed {SEED}")
    log(f"Output: {run_dir}")
    log(f"{'='*60}")

    # Check if already complete
    summary = run_dir / "summary.json"
    if summary.exists() and not resume:
        import json
        s = json.loads(summary.read_text())
        log(f"Pipeline {pipeline} already complete! mAP50={s.get('map50','?')}")
        return

    # Find checkpoint for resume
    ckpt = find_checkpoint(run_dir)
    if resume and ckpt:
        log(f"Resuming from: {ckpt}")
        model = YOLO(str(ckpt))
        train_kwargs = dict(resume=True)
    else:
        log(f"Starting fresh with {MODEL}")
        model = YOLO(MODEL)
        train_kwargs = {}

    aug = get_augmentation(pipeline, is_train=True)
    log(f"Augmentation: {aug}")

    train_kwargs.update(dict(
        data        = str(YAML),
        epochs      = EPOCHS,
        imgsz       = IMGSZ,
        batch       = BATCH,
        workers     = WORKERS,
        seed        = SEED,
        project     = str(run_dir),
        name        = "train",
        exist_ok    = True,
        verbose     = True,
        optimizer   = "Adam",
        lr0         = 1e-3,
        lrf         = 0.01,
        save        = True,
        save_period = SAVE_EVERY,
        plots       = True,
        **aug,
    ))

    log("[2/3] Training...")
    results = model.train(**train_kwargs)

    # Evaluate on test set
    log("[3/3] Evaluating on test set...")
    best_pt = run_dir / "train" / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt)) if best_pt.exists() else model

    test_res = eval_model.val(
        data     = str(YAML),
        split    = "test",
        imgsz    = IMGSZ,
        batch    = BATCH,
        workers  = WORKERS,
        project  = str(run_dir),
        name     = "test",
        exist_ok = True,
    )

    map50  = float(test_res.box.map50)  if hasattr(test_res, 'box') else None
    map50_95 = float(test_res.box.map) if hasattr(test_res, 'box') else None

    log(f"Pipeline {pipeline} | mAP@0.5={map50:.4f} | mAP@0.5:0.95={map50_95:.4f}")

    import json
    summary_data = {
        "pipeline": pipeline,
        "epochs":   EPOCHS,
        "seed":     SEED,
        "map50":    map50,
        "map50_95": map50_95,
        "best_weights": str(best_pt),
    }
    summary.write_text(json.dumps(summary_data, indent=2))
    log(f"Summary saved: {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["A", "B", "C"], required=True)
    parser.add_argument("--resume",   action="store_true")
    args = parser.parse_args()

    train(args.pipeline, args.resume)
