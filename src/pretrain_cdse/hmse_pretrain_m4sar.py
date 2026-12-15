#!/usr/bin/env python3
"""
hmse_pretrain_m4sar.py
======================
HMSE Self-Supervised Pretraining on M4-SAR fused images.

Since CDSE satellite HDF5 data is unavailable, we use the already-fused
M4-SAR images to pretrain HMSE via cross-modal NT-Xent SSL.

Data layout (from prep_data.py output):
  /workspace/scripts/o3/yolo_data/images/train/*.jpg
  Each JPG is a 512x512 3-channel image:
    ch0 (B) = SAR grayscale
    ch1 (G) = optical G
    ch2 (R) = optical R

Modality split:
  "S2" proxy  →  3-channel optical RGB  (ch2, ch1, ch0_optical)
                 We use original optical by reading from M4-SAR directly;
                 fallback: ch1+ch2+mean(ch1,ch2) from fused
  "S1" proxy  →  1-channel SAR         (ch0 of fused)

SSL objective: Cross-modal NT-Xent
  Positive pair: (S2_view, S1_view) from same spatial location
  Negatives: all other pairs in batch

Output: /workspace/scripts/o3/pipeline_results/hmse/hmse_best.pth

Usage:
  cd /workspace/scripts/o3
  nohup /root/miniconda3/envs/xview_env/bin/python3 hmse_pretrain_m4sar.py \\
      > pipeline_results/hmse/pretrain.log 2>&1 &
  echo PID=$!

  # Monitor:
  tail -f /workspace/scripts/o3/pipeline_results/hmse/pretrain.log

  # Resume:
  python3 hmse_pretrain_m4sar.py --resume pipeline_results/hmse/hmse_last.pth
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2

# ── nohup-safe print ──────────────────────────────────────────────────────────
import builtins as _b
_orig = _b.print
def print(*a, **kw):
    kw.setdefault('flush', True)
    _orig(*a, **kw)

def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

# ── Paths & Config ────────────────────────────────────────────────────────────
YOLO_DATA  = Path("/workspace/scripts/o3/yolo_data")
M4SAR_ROOT = Path("/workspace/datasets/m4sar/M4-SAR/M4-SAR")
OUT_DIR    = Path("/workspace/scripts/o3/pipeline_results/hmse")

FEAT_DIM    = 256
PROJ_DIM    = 128
TEMPERATURE = 0.07
PHASE1_EP   = 20   # S1 frozen
PHASE2_EP   = 30   # joint
LR          = 3e-4
WEIGHT_DECAY= 1e-4
PATCH_SIZE  = 256
BATCH       = 32
WORKERS     = 0
SEED        = 42


# ═════════════════════════════════════════════════════════════════════════════
# Dataset
# ═════════════════════════════════════════════════════════════════════════════

class M4SARModalDataset(Dataset):
    """
    Reads fused JPG images. Each image encodes:
        ch0 (B in BGR) = SAR grayscale
        ch1 (G in BGR) = optical G
        ch2 (R in BGR) = optical R

    Returns:
        s2_view : (3, PATCH, PATCH) float32 — optical RGB, normalised
        s1_view : (1, PATCH, PATCH) float32 — SAR,         normalised
    """

    def __init__(self, img_dir: Path, patch_size: int = PATCH_SIZE,
                 augment: bool = True, max_samples: int = None):
        self.paths = sorted(img_dir.glob("*.jpg"))
        if max_samples:
            self.paths = self.paths[:max_samples]
        self.patch_size = patch_size
        self.augment    = augment
        log(f"Dataset: {img_dir.name} — {len(self.paths)} images")

    def __len__(self):
        return len(self.paths)

    def _random_crop(self, img, rng):
        H, W = img.shape[:2]
        ps = self.patch_size
        if H <= ps and W <= ps:
            img = cv2.resize(img, (ps, ps)) if H < ps else img
            return img
        r = rng.integers(0, H - ps + 1)
        c = rng.integers(0, W - ps + 1)
        return img[r:r+ps, c:c+ps]

    def _augment_s2(self, x, rng):
        """Geometric + spectral jitter for optical."""
        # Flip
        if rng.random() < 0.5:
            x = np.flip(x, axis=1).copy()   # H flip
        if rng.random() < 0.5:
            x = np.flip(x, axis=2).copy()   # W flip
        # Rotate 90
        k = int(rng.integers(0, 4))
        if k:
            x = np.rot90(x, k=k, axes=(1, 2)).copy()
        # Colour jitter per channel
        scale = rng.uniform(0.9, 1.1, size=(3, 1, 1)).astype(np.float32)
        x = np.clip(x * scale, 0, 1)
        return x

    def _augment_s1(self, x, rng):
        """Geometric + speckle noise for SAR."""
        if rng.random() < 0.5:
            x = np.flip(x, axis=1).copy()
        if rng.random() < 0.5:
            x = np.flip(x, axis=2).copy()
        k = int(rng.integers(0, 4))
        if k:
            x = np.rot90(x, k=k, axes=(1, 2)).copy()
        # Multiplicative Rayleigh speckle
        if rng.random() < 0.5:
            speckle = rng.rayleigh(0.08, size=x.shape).astype(np.float32)
            x = np.clip(x * (1 + speckle), 0, 1)
        return x

    def __getitem__(self, idx):
        path = self.paths[idx]
        bgr  = cv2.imread(str(path))   # (H, W, 3) uint8
        if bgr is None:
            # Return zeros if image is corrupt
            ps = self.patch_size
            return torch.zeros(3, ps, ps), torch.zeros(1, ps, ps)

        rng = np.random.default_rng(seed=None)
        patch = self._random_crop(bgr, rng)   # (ps, ps, 3) uint8 BGR

        # Split modalities
        sar_ch  = patch[:, :, 0].astype(np.float32) / 255.0   # B channel = SAR
        opt_b   = patch[:, :, 0].astype(np.float32) / 255.0   # For optical B we reuse (approximation)
        opt_g   = patch[:, :, 1].astype(np.float32) / 255.0
        opt_r   = patch[:, :, 2].astype(np.float32) / 255.0

        # S2 proxy: RGB (R,G,B) — shape (3, ps, ps)
        s2 = np.stack([opt_r, opt_g, opt_b], axis=0)
        # S1 proxy: SAR — shape (1, ps, ps)
        s1 = sar_ch[np.newaxis, :, :]

        if self.augment:
            s2 = self._augment_s2(s2, rng)
            s1 = self._augment_s1(s1, rng)

        return torch.from_numpy(s2.copy()), torch.from_numpy(s1.copy())


# ═════════════════════════════════════════════════════════════════════════════
# HMSE Architecture (adapted for 3-ch S2, 1-ch S1)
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
        x  = x * sp
        return x


class S2Encoder(nn.Module):
    """Optical RGB encoder (3-channel)."""
    def __init__(self, in_ch=3, feat_dim=FEAT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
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
    """SAR encoder (1-channel)."""
    def __init__(self, in_ch=1, feat_dim=FEAT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(256, feat_dim)
        self.bn   = nn.BatchNorm1d(feat_dim)

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x).flatten(1)
        return F.normalize(self.bn(self.fc(x)), dim=1)


class ProjectionHead(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, proj_dim),
        )

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=1)


class HMSE(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.s2_encoder = S2Encoder(in_ch=3, feat_dim=feat_dim)
        self.s1_encoder = S1Encoder(in_ch=1, feat_dim=feat_dim)
        self.s2_proj    = ProjectionHead(feat_dim, proj_dim)
        self.s1_proj    = ProjectionHead(feat_dim, proj_dim)

    def forward(self, s2, s1):
        z_s2 = self.s2_proj(self.s2_encoder(s2))
        z_s1 = self.s1_proj(self.s1_encoder(s1))
        return z_s2, z_s1

    def encode(self, s2, s1):
        """For detection: returns concatenated features (512-dim)."""
        f_s2 = self.s2_encoder(s2)
        f_s1 = self.s1_encoder(s1)
        return torch.cat([f_s2, f_s1], dim=1)   # (B, 512)


# ═════════════════════════════════════════════════════════════════════════════
# NT-Xent Loss
# ═════════════════════════════════════════════════════════════════════════════

def nt_xent_loss(z1, z2, temperature=TEMPERATURE):
    B  = z1.shape[0]
    z  = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.T) / temperature
    mask = torch.eye(2*B, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, float('-inf'))
    labels = torch.cat([
        torch.arange(B, 2*B, device=z.device),
        torch.arange(0, B,   device=z.device),
    ])
    return F.cross_entropy(sim, labels)


# ═════════════════════════════════════════════════════════════════════════════
# Training helpers
# ═════════════════════════════════════════════════════════════════════════════

def freeze_s1(model):
    for p in model.s1_encoder.parameters(): p.requires_grad = False
    for p in model.s1_proj.parameters():    p.requires_grad = False

def unfreeze_all(model):
    for p in model.parameters(): p.requires_grad = True

def train_epoch(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for s2, s1 in loader:
        s2, s1 = s2.to(device), s1.to(device)
        optimizer.zero_grad()
        z_s2, z_s1 = model(s2, s1)
        loss = nt_xent_loss(z_s2, z_s1)
        loss.backward()
        optimizer.step()
        total += loss.item(); n += 1
    return total / max(1, n)

@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for s2, s1 in loader:
        s2, s1 = s2.to(device), s1.to(device)
        z_s2, z_s1 = model(s2, s1)
        total += nt_xent_loss(z_s2, z_s1).item(); n += 1
    return total / max(1, n)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-data",  default=str(YOLO_DATA))
    parser.add_argument("--output",     default=str(OUT_DIR))
    parser.add_argument("--batch",      type=int, default=BATCH)
    parser.add_argument("--phase1",     type=int, default=PHASE1_EP)
    parser.add_argument("--phase2",     type=int, default=PHASE2_EP)
    parser.add_argument("--lr",         type=float, default=LR)
    parser.add_argument("--workers",    type=int, default=WORKERS)
    parser.add_argument("--patch",      type=int, default=PATCH_SIZE)
    parser.add_argument("--feat-dim",   type=int, default=FEAT_DIM)
    parser.add_argument("--proj-dim",   type=int, default=PROJ_DIM)
    parser.add_argument("--max-train",  type=int, default=None,
                        help="Max train images (debug)")
    parser.add_argument("--resume",     default=None)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 60)
    log("HMSE Pretraining on M4-SAR")
    log(f"Device:  {device}")
    log(f"Batch:   {args.batch}")
    log(f"Phase 1: {args.phase1} epochs (S1 frozen)")
    log(f"Phase 2: {args.phase2} epochs (joint)")
    log(f"Output:  {out_dir}")
    log("=" * 60)

    # ── Datasets ──────────────────────────────────────────────────────────────
    yolo = Path(args.yolo_data)
    train_ds = M4SARModalDataset(
        yolo / "images" / "train",
        patch_size=args.patch, augment=True,
        max_samples=args.max_train)
    val_ds = M4SARModalDataset(
        yolo / "images" / "val",
        patch_size=args.patch, augment=False,
        max_samples=5000)   # cap val for speed

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=(device.type=="cuda"), drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=(device.type=="cuda"))

    log(f"Train: {len(train_ds)} images  ({len(train_loader)} batches)")
    log(f"Val:   {len(val_ds)} images  ({len(val_loader)} batches)")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = HMSE(feat_dim=args.feat_dim, proj_dim=args.proj_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"HMSE params: {n_params:.2f}M")

    start_epoch = 1
    best_val    = float("inf")
    history     = {"train_loss": [], "val_loss": [], "phase": []}

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_val    = ckpt.get("best_val", float("inf"))
        history     = ckpt.get("history", history)
        log(f"Resumed from {args.resume} (epoch {start_epoch})")

    total_epochs = args.phase1 + args.phase2

    # ── Training loop ─────────────────────────────────────────────────────────
    optimizer  = None
    scheduler  = None

    for epoch in range(start_epoch, total_epochs + 1):
        phase = 1 if epoch <= args.phase1 else 2

        # Phase setup (run once per phase transition)
        if epoch == start_epoch or \
           (epoch == 1) or \
           (epoch == args.phase1 + 1):

            if phase == 1:
                log("Phase 1: S1 encoder frozen — training S2 stream only")
                freeze_s1(model)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=args.lr, weight_decay=WEIGHT_DECAY)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.phase1)
            else:
                log("Phase 2: All streams unfrozen — joint SSL training")
                unfreeze_all(model)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=args.lr * 0.5,
                    weight_decay=WEIGHT_DECAY)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.phase2)

        t0 = time.time()
        tr_loss = train_epoch(model, train_loader, optimizer, device)
        vl_loss = val_epoch(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        history["phase"].append(phase)

        log(f"Ep {epoch:3d}/{total_epochs} | Ph{phase} | "
            f"Train {tr_loss:.4f} | Val {vl_loss:.4f} | "
            f"LR {scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")

        # Save last checkpoint (for resume)
        last_ckpt = out_dir / "hmse_last.pth"
        torch.save({
            "epoch":    epoch,
            "model":    model.state_dict(),
            "val_loss": vl_loss,
            "best_val": best_val,
            "history":  history,
            "config": {
                "feat_dim": args.feat_dim,
                "proj_dim": args.proj_dim,
                "s2_in_ch": 3,
                "s1_in_ch": 1,
                "patch":    args.patch,
                "phase1":   args.phase1,
                "phase2":   args.phase2,
            }
        }, last_ckpt)

        # Save best
        if vl_loss < best_val:
            best_val = vl_loss
            best_ckpt = out_dir / "hmse_best.pth"
            torch.save({
                "epoch":    epoch,
                "model":    model.state_dict(),
                "val_loss": vl_loss,
                "best_val": best_val,
                "history":  history,
                "config": {
                    "feat_dim": args.feat_dim,
                    "proj_dim": args.proj_dim,
                    "s2_in_ch": 3,
                    "s1_in_ch": 1,
                    "patch":    args.patch,
                    "phase1":   args.phase1,
                    "phase2":   args.phase2,
                }
            }, best_ckpt)
            log(f"[BEST] Saved → {best_ckpt}  (val={best_val:.4f})")

        # Periodic checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "val_loss": vl_loss},
                       out_dir / f"hmse_ep{epoch:03d}.pth")

    # ── Save history ──────────────────────────────────────────────────────────
    hist_path = out_dir / "hmse_history.json"
    hist_path.write_text(json.dumps(history, indent=2))

    log("=" * 60)
    log("HMSE PRETRAINING COMPLETE")
    log(f"Best val loss : {best_val:.4f}")
    log(f"Best ckpt     : {out_dir}/hmse_best.pth")
    log(f"History       : {hist_path}")
    log("Next step:")
    log(f"  python3 hmse_detect_m4sar.py --hmse-ckpt {out_dir}/hmse_best.pth")
    log("=" * 60)


if __name__ == "__main__":
    main()
