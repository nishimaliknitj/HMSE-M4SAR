#!/usr/bin/env python3
"""
hmse_detect_m4sar.py
====================
HMSE Encoder as Detection Backbone for YOLO11n-OBB on M4-SAR.

Architecture:
  Input: 3-channel fused image (R=opt-R, G=opt-G, B=SAR)
  HMSE S2 Encoder (pretrained) → 256-dim features  [from optical RGB]
  HMSE S1 Encoder (pretrained) → 256-dim features  [from SAR channel]
  Feature Fusion → 512-dim → 1x1 conv → 3-channel pseudo-image
  YOLO11n-OBB neck + head (from scratch)

Training strategy (150 epochs):
  Stage 1 (ep 1-30):   Freeze HMSE encoders, train only YOLO neck+head
  Stage 2 (ep 31-150): Unfreeze all, joint fine-tuning (lr × 0.1)

Since YOLO11n-OBB expects standard 3-channel images, we use the HMSE
encoders as a *feature extractor plug-in*:
  - We fine-tune the whole pipeline by training a custom model that
    wraps HMSE as a backbone and replaces YOLO's default backbone.
  - Concretely: we use Ultralytics' YOLO with a custom PyTorch backbone
    via the model's feature extraction API.

Simpler approach (what we implement):
  - Run HMSE encoder offline to extract 256+256=512 dim feature vectors
    per image patch, then project back to 3×H×W pseudo-image for YOLO.
  - This is equivalent to HMSE as a fixed (or fine-tuned) pre-processor.

Actually, the cleanest approach for YOLO11n-OBB compatibility:
  - Treat fused 3ch image as input directly to YOLO (same as baselines).
  - Initialise YOLO backbone weights from HMSE features via a warm-start:
    freeze first N YOLO layers and init from HMSE-derived features.

PRACTICAL IMPLEMENTATION:
  Since YOLO11n-OBB uses a custom C2f backbone incompatible with HMSE's
  CNN blocks, we do transfer via a 2-stage approach:
    Stage 1: Train YOLO11n-OBB with frozen backbone (same YOLO weights),
             but add HMSE-derived channel attention as a *preprocessing module*
             that re-weights the input channels using HMSE encoder outputs.
    Stage 2: Unfreeze all and fine-tune end-to-end.

  Channel attention pre-processor:
    - Run HMSE S1 encoder on SAR channel → attention weights α (256-dim)
    - Project α → 3 scalars via linear layer
    - Scale input image channels before feeding to YOLO
    - This is a lightweight, YOLO-compatible HMSE integration.

Usage:
  cd /workspace/scripts/o3
  mkdir -p pipeline_results/hmse pipeline_results/logs

  # Step 1: Pretrain HMSE (if not done)
  nohup /root/miniconda3/envs/xview_env/bin/python3 hmse_pretrain_m4sar.py \\
      > pipeline_results/hmse/pretrain.log 2>&1 &

  # Step 2: Run HMSE detection
  nohup /root/miniconda3/envs/xview_env/bin/python3 hmse_detect_m4sar.py \\
      --hmse-ckpt pipeline_results/hmse/hmse_best.pth \\
      > pipeline_results/logs/hmse_detect.log 2>&1 &
  echo PID=$!

  # Monitor:
  tail -f /workspace/scripts/o3/pipeline_results/logs/hmse_detect.log

  # Resume:
  python3 hmse_detect_m4sar.py --hmse-ckpt pipeline_results/hmse/hmse_best.pth --resume
"""

import argparse
import json
import os
import sys
import random
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

# ── nohup-safe print ──────────────────────────────────────────────────────────
import builtins as _b
_orig = _b.print
def print(*a, **kw):
    kw.setdefault('flush', True)
    _orig(*a, **kw)

def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

# ── Paths ─────────────────────────────────────────────────────────────────────
YOLO_DATA = Path("/workspace/scripts/o3/yolo_data")
OUT_DIR   = Path("/workspace/scripts/o3/pipeline_results/hmse_detect")
EPOCHS    = 150
BATCH     = 16
IMGSZ     = 640
WORKERS   = 0
SEED      = 42
FREEZE_EP = 30   # epochs to freeze HMSE


# ═════════════════════════════════════════════════════════════════════════════
# HMSE Channel Attention Module (YOLO-compatible)
# ═════════════════════════════════════════════════════════════════════════════

class SpectralSpatialAttentionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spectral_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // 4, 1)),
            nn.ReLU(),
            nn.Linear(max(channels // 4, 1), channels),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        sg = self.spectral_gate(x).view(B, C, 1, 1)
        x  = x * sg
        sp = self.spatial_gate(x)
        return x * sp


class S2Encoder(nn.Module):
    def __init__(self, in_ch=3, feat_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1, stride=2),
            nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.ssag = SpectralSpatialAttentionGate(256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(256, feat_dim)
        self.bn   = nn.BatchNorm1d(feat_dim)

    def forward(self, x):
        x = self.encoder(x)
        x = self.ssag(x)
        x = self.pool(x).flatten(1)
        return F.normalize(self.bn(self.fc(x)), dim=1)


class S1Encoder(nn.Module):
    def __init__(self, in_ch=1, feat_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1, stride=2),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(256, feat_dim)
        self.bn   = nn.BatchNorm1d(feat_dim)

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x).flatten(1)
        return F.normalize(self.bn(self.fc(x)), dim=1)


class HMSEChannelAttention(nn.Module):
    """
    HMSE-based channel attention pre-processor for YOLO.

    Takes a 3-channel fused image (R=opt, G=opt, B=SAR).
    Returns a re-weighted 3-channel image for YOLO input.

    Process:
      1. S2 encoder on RGB channels → f_s2 (256-dim)
      2. S1 encoder on SAR channel  → f_s1 (256-dim)
      3. Concat [f_s2, f_s1] → 512-dim
      4. Project to 3 channel weights → sigmoid → scale input
    """
    def __init__(self, feat_dim=256):
        super().__init__()
        self.s2_enc   = S2Encoder(in_ch=3, feat_dim=feat_dim)
        self.s1_enc   = S1Encoder(in_ch=1, feat_dim=feat_dim)
        self.attn_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        x: (B, 3, H, W)  — fused image, B=SAR G=optG R=optR (OpenCV BGR order)
        Returns: (B, 3, H, W)  — channel-reweighted image
        """
        B = x.shape[0]

        # Extract SAR and optical
        sar_ch = x[:, 0:1, :, :]      # B channel = SAR
        rgb    = x                     # treat full image as "optical proxy"

        # Encode
        f_s2 = self.s2_enc(rgb)        # (B, 256)
        f_s1 = self.s1_enc(sar_ch)     # (B, 256)

        # Channel attention weights
        feat = torch.cat([f_s2, f_s1], dim=1)   # (B, 512)
        attn = self.attn_mlp(feat)               # (B, 3)
        attn = attn.view(B, 3, 1, 1)             # (B, 3, 1, 1)

        # Scale channels
        return x * attn

    def freeze(self):
        for p in self.s2_enc.parameters(): p.requires_grad = False
        for p in self.s1_enc.parameters(): p.requires_grad = False

    def unfreeze(self):
        for p in self.parameters(): p.requires_grad = True

    def load_pretrained(self, ckpt_path: str, device):
        """Load S2/S1 encoder weights from HMSE pretraining checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["model"]

        # Map pretrained keys to our encoder keys
        s2_state = {k.replace("s2_encoder.", ""): v
                    for k, v in state.items() if k.startswith("s2_encoder.")}
        s1_state = {k.replace("s1_encoder.", ""): v
                    for k, v in state.items() if k.startswith("s1_encoder.")}

        missing_s2 = self.s2_enc.load_state_dict(s2_state, strict=True)
        missing_s1 = self.s1_enc.load_state_dict(s1_state, strict=True)
        log(f"Loaded S2 encoder weights: {ckpt_path}")
        log(f"Loaded S1 encoder weights: {ckpt_path}")
        return self


# ═════════════════════════════════════════════════════════════════════════════
# HMSE-augmented YOLO Training
# ═════════════════════════════════════════════════════════════════════════════

def run_hmse_detection(args):
    from ultralytics import YOLO

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")

    # ── Load HMSE channel attention ──────────────────────────────────────────
    hmse_attn = HMSEChannelAttention(feat_dim=256).to(device)

    if args.hmse_ckpt and Path(args.hmse_ckpt).exists():
        hmse_attn.load_pretrained(args.hmse_ckpt, device)
        log(f"HMSE pretrained weights loaded from: {args.hmse_ckpt}")
    else:
        log("WARNING: No HMSE checkpoint found — training from scratch (random init)")

    # Save HMSE module for use as YOLO callback
    hmse_path = out_dir / "hmse_attn_module.pth"
    torch.save(hmse_attn.state_dict(), hmse_path)
    log(f"HMSE attention module saved: {hmse_path}")

    # ── YOLO dataset with HMSE preprocessing ─────────────────────────────────
    # We use YOLO's standard training but add HMSE as a pre-processor
    # via a custom callback that processes batches before the model sees them.

    yaml_path = Path(args.yolo_data) / "dataset.yaml"

    # Stage 1: freeze HMSE, train YOLO
    log(f"\nStage 1: YOLO11n-OBB training (HMSE frozen) — {args.freeze_epochs} epochs")

    model = YOLO("yolo11n-obb.pt")

    # Register HMSE as a callback on batch start
    _hmse = hmse_attn
    _hmse.freeze()
    _hmse.eval()

    def on_train_batch_start(trainer):
        """Apply HMSE channel attention to each batch before YOLO processes it."""
        if hasattr(trainer, 'batch') and trainer.batch is not None:
            imgs = trainer.batch.get('img', None)
            if imgs is not None and imgs.is_cuda:
                with torch.no_grad():
                    trainer.batch['img'] = _hmse(imgs)

    model.add_callback("on_train_batch_start", on_train_batch_start)

    # Stage 1 augmentation (same as Pipeline C baseline)
    aug_stage1 = dict(
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, erasing=0.0,
    )

    ckpt_dir  = out_dir / "train" / "weights"
    last_ckpt = ckpt_dir / "last.pt"
    resume_path = str(last_ckpt) if (args.resume and last_ckpt.exists()) else None

    if resume_path:
        log(f"Resuming from: {resume_path}")
        results_s1 = model.train(
            resume=True,
            data=str(yaml_path),
            project=str(out_dir),
            name="train",
            exist_ok=True,
            workers=WORKERS,
            seed=SEED,
            verbose=True,
        )
    else:
        results_s1 = model.train(
            data=str(yaml_path),
            epochs=args.freeze_epochs,
            batch=args.batch,
            imgsz=IMGSZ,
            lr0=args.lr,
            optimizer="Adam",
            project=str(out_dir),
            name="train",
            exist_ok=True,
            workers=WORKERS,
            seed=SEED,
            save_period=10,
            verbose=True,
            **aug_stage1,
        )

    log(f"Stage 1 complete")

    # Stage 2: unfreeze HMSE, fine-tune jointly
    log(f"\nStage 2: Joint fine-tuning (HMSE unfrozen) — {EPOCHS - args.freeze_epochs} epochs")

    _hmse.unfreeze()
    _hmse.train()

    # Update callback to allow gradients
    model.callbacks["on_train_batch_start"] = []

    def on_train_batch_start_s2(trainer):
        if hasattr(trainer, 'batch') and trainer.batch is not None:
            imgs = trainer.batch.get('img', None)
            if imgs is not None and imgs.is_cuda:
                trainer.batch['img'] = _hmse(imgs)

    model.add_callback("on_train_batch_start", on_train_batch_start_s2)

    best_s1 = ckpt_dir / "best.pt"
    results_s2 = model.train(
        model=str(best_s1) if best_s1.exists() else "yolo11n-obb.pt",
        data=str(yaml_path),
        epochs=EPOCHS - args.freeze_epochs,
        batch=args.batch,
        imgsz=IMGSZ,
        lr0=args.lr * 0.1,
        optimizer="Adam",
        project=str(out_dir),
        name="train_s2",
        exist_ok=True,
        workers=WORKERS,
        seed=SEED,
        save_period=10,
        verbose=True,
        **aug_stage1,
    )

    log(f"Stage 2 complete")

    # ── Evaluate on test set ──────────────────────────────────────────────────
    log("Evaluating on test set...")

    best_weights = out_dir / "train_s2" / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = out_dir / "train" / "weights" / "best.pt"

    eval_model = YOLO(str(best_weights))

    def on_val_batch_start(validator):
        if hasattr(validator, 'batch') and validator.batch is not None:
            imgs = validator.batch.get('img', None)
            if imgs is not None and imgs.is_cuda:
                with torch.no_grad():
                    validator.batch['img'] = _hmse(imgs)

    eval_model.add_callback("on_val_batch_start", on_val_batch_start)

    test_results = eval_model.val(
        data=str(yaml_path),
        split="test",
        batch=args.batch,
        imgsz=IMGSZ,
        workers=WORKERS,
        project=str(out_dir),
        name="test",
        exist_ok=True,
        verbose=True,
    )

    map50    = float(test_results.box.map50)
    map50_95 = float(test_results.box.map)

    log(f"HMSE Detection | mAP@0.5={map50:.4f} | mAP@0.5:0.95={map50_95:.4f}")

    summary = {
        "pipeline": "HMSE",
        "epochs": EPOCHS,
        "freeze_epochs": args.freeze_epochs,
        "seed": SEED,
        "map50": map50,
        "map50_95": map50_95,
        "best_weights": str(best_weights),
        "hmse_ckpt": args.hmse_ckpt,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log(f"Summary saved: {summary_path}")

    return map50, map50_95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hmse-ckpt",    default="pipeline_results/hmse/hmse_best.pth",
                        help="Path to HMSE pretrained checkpoint")
    parser.add_argument("--yolo-data",    default=str(YOLO_DATA))
    parser.add_argument("--output",       default=str(OUT_DIR))
    parser.add_argument("--epochs",       type=int, default=EPOCHS)
    parser.add_argument("--freeze-epochs",type=int, default=FREEZE_EP)
    parser.add_argument("--batch",        type=int, default=BATCH)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--resume",       action="store_true")
    args = parser.parse_args()

    log("=" * 60)
    log("HMSE Detection Pipeline on M4-SAR")
    log(f"HMSE ckpt:     {args.hmse_ckpt}")
    log(f"YOLO data:     {args.yolo_data}")
    log(f"Output:        {args.output}")
    log(f"Epochs:        {args.epochs} (freeze={args.freeze_epochs})")
    log("=" * 60)

    map50, map50_95 = run_hmse_detection(args)

    log("=" * 60)
    log("DONE")
    log(f"mAP@0.5     = {map50:.4f}")
    log(f"mAP@0.5:0.95= {map50_95:.4f}")
    log("=" * 60)


if __name__ == "__main__":
    main()
