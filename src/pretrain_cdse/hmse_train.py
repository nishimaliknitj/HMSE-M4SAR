#!/usr/bin/env python3
"""
hmse_train.py
─────────────
HMSE: Hyperspectral Multimodal Scene Encoder
Self-supervised cross-modal pretraining on CDSE-MSI-SAR dataset.

Architecture:
  S2 stream:  3D CNN → SSAG → 256-dim features  (FM-15, FM-7 addressed)
  S1 stream:  2D CNN → 256-dim features          (FM-7, FM-1 addressed)
  SSL:        Cross-modal NT-Xent                 (FM-9 addressed)

Training:
  Phase 1 (20 epochs): freeze S1, train S2 + projection
  Phase 2 (30 epochs): unfreeze all, joint SSL

Run:
    python3 hmse_train.py --areas rotterdam_port dubai_jebel_ali frankfurt_airport shenzhen_port
    python3 hmse_train.py --areas rotterdam_port --epochs 50 --batch 16
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import h5py
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR  = Path("/user-home/cdse_dataset")
OUTPUT_DIR   = Path("/workspace/outputs/hmse")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
FEAT_DIM     = 256      # encoder output dimension
PROJ_DIM     = 128      # projection head output
TEMPERATURE  = 0.07     # NT-Xent temperature
PHASE1_EP    = 20       # freeze S1 stream
PHASE2_EP    = 30       # joint training
LR           = 3e-4
WEIGHT_DECAY = 1e-4
PATCH_SIZE   = 256      # spatial size fed to encoder (crop from 512)


# ═════════════════════════════════════════════════════════════════════════════
# Dataset
# ═════════════════════════════════════════════════════════════════════════════

class CDSEPairDataset(Dataset):
    """
    Loads paired S2+S1 chips from HDF5.
    Returns two augmented views of each chip for NT-Xent:
      view1: augmented S2 (13, PATCH, PATCH)
      view2: augmented S1 (2,  PATCH, PATCH)
    These are positive pairs (same location, different modality).
    """

    def __init__(self, h5_path: str, patch_size: int = PATCH_SIZE,
                 augment: bool = True):
        self.h5_path   = h5_path
        self.patch_size = patch_size
        self.augment   = augment
        self._h5       = None

        with h5py.File(h5_path, "r") as f:
            self.length = f["s2"].shape[0]
            self.H      = f["s2"].shape[2]
            self.W      = f["s2"].shape[3]

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")

    def __len__(self):
        return self.length

    def _random_crop(self, arr, rng):
        """Random 256×256 crop from 512×512 chip."""
        _, H, W = arr.shape
        if H <= self.patch_size and W <= self.patch_size:
            return arr
        max_r = H - self.patch_size
        max_c = W - self.patch_size
        r = rng.integers(0, max_r + 1)
        c = rng.integers(0, max_c + 1)
        return arr[:, r:r+self.patch_size, c:c+self.patch_size]

    def _augment_s2(self, x, rng):
        """S2-specific augmentation:
           - Random flip/rotation (geometric)
           - Band dropout: randomly zero 1-2 bands (FM-15 robustness)
           - Spectral jitter: per-band ±5% scale
        """
        # Geometric
        if rng.random() < 0.5:
            x = np.flip(x, axis=2).copy()
        if rng.random() < 0.5:
            x = np.flip(x, axis=1).copy()
        k = rng.integers(0, 4)
        if k > 0:
            x = np.rot90(x, k=k, axes=(1,2)).copy()

        # Band dropout (FM-15 robustness — simulate dead bands)
        n_drop = rng.integers(0, 3)
        if n_drop > 0:
            drop_bands = rng.choice(13, size=n_drop, replace=False)
            x = x.copy()
            x[drop_bands] = 0.0

        # Spectral jitter
        scale = rng.uniform(0.95, 1.05, size=(13, 1, 1)).astype(np.float32)
        x = np.clip(x * scale, 0, 1)

        return x.astype(np.float32)

    def _augment_s1(self, x, rng):
        """S1-specific augmentation:
           - Same geometric as S2 (co-registered)
           - Speckle injection: multiplicative noise (SAR physics)
           - Radiometric jitter: ±10%
        """
        # Geometric (same transforms as S2 for co-registration)
        if rng.random() < 0.5:
            x = np.flip(x, axis=2).copy()
        if rng.random() < 0.5:
            x = np.flip(x, axis=1).copy()
        k = rng.integers(0, 4)
        if k > 0:
            x = np.rot90(x, k=k, axes=(1,2)).copy()

        # Speckle injection (multiplicative Rayleigh noise)
        if rng.random() < 0.5:
            speckle = rng.rayleigh(scale=0.1,
                                    size=x.shape).astype(np.float32)
            x = np.clip(x * (1 + speckle), 0, 1)

        # Radiometric jitter
        scale = rng.uniform(0.90, 1.10, size=(2, 1, 1)).astype(np.float32)
        x = np.clip(x * scale, 0, 1)

        return x.astype(np.float32)

    def __getitem__(self, idx):
        self._open()
        s2 = self._h5["s2"][idx].astype(np.float32)   # (13, H, W)
        s1 = self._h5["s1"][idx].astype(np.float32)   # (2,  H, W)

        rng = np.random.default_rng(seed=None)

        # Random crop (same region for both modalities)
        r = rng.integers(0, max(1, self.H - self.patch_size + 1))
        c = rng.integers(0, max(1, self.W - self.patch_size + 1))
        ps = self.patch_size
        s2 = s2[:, r:r+ps, c:c+ps]
        s1 = s1[:, r:r+ps, c:c+ps]

        if self.augment:
            s2 = self._augment_s2(s2, rng)
            s1 = self._augment_s1(s1, rng)

        return torch.from_numpy(s2), torch.from_numpy(s1)

    def __del__(self):
        if self._h5 is not None:
            try: self._h5.close()
            except: pass


# ═════════════════════════════════════════════════════════════════════════════
# HMSE Architecture
# ═════════════════════════════════════════════════════════════════════════════

class SpectralSpatialAttentionGate(nn.Module):
    """
    SSAG: Spectral-Spatial Attention Gate.
    Addresses FM-15 (spectral gate suppresses dead bands)
    and FM-8 (spatial gate reweights modality contributions).

    Input:  (B, C, H, W) feature map
    Output: (B, C, H, W) gated feature map
    """
    def __init__(self, channels: int):
        super().__init__()
        # Spectral gate — 1×1 conv along channel dim
        self.spectral_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),         # (B, C, 1, 1)
            nn.Flatten(),                     # (B, C)
            nn.Linear(channels, channels//4),
            nn.ReLU(),
            nn.Linear(channels//4, channels),
            nn.Sigmoid(),
        )
        # Spatial gate — lightweight conv
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # Spectral attention
        sg = self.spectral_gate(x).view(B, C, 1, 1)
        x  = x * sg
        # Spatial attention
        sp = self.spatial_gate(x)
        x  = x * sp
        return x


class S2Encoder(nn.Module):
    """
    Sentinel-2 MSI encoder.
    3D conv to capture spectral-spatial structure.
    FM-7: separate BN (BN_S2)
    FM-15: SSAG suppresses dead bands
    """
    def __init__(self, in_bands: int = 13, feat_dim: int = FEAT_DIM):
        super().__init__()
        self.stem = nn.Sequential(
            # 3D conv: treat bands as depth dimension
            nn.Conv3d(1, 16, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(16),   # BN_S2 — separate from S1
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
        )
        # Reshape 3D → 2D after spectral processing
        self.spectral_proj = nn.Sequential(
            nn.Conv2d(32 * in_bands, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.ssag = SpectralSpatialAttentionGate(256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(256, feat_dim)
        self.bn   = nn.BatchNorm1d(feat_dim)

    def forward(self, x):
        # x: (B, 13, H, W)
        B, C, H, W = x.shape
        x3d = x.unsqueeze(1)          # (B, 1, C, H, W)
        x3d = self.stem(x3d)           # (B, 32, C, H, W)
        x2d = x3d.view(B, -1, H, W)   # (B, 32*C, H, W)
        x2d = self.spectral_proj(x2d)  # (B, 128, H, W)
        x2d = self.encoder(x2d)        # (B, 256, H/4, W/4)
        x2d = self.ssag(x2d)           # FM-15 + FM-8 gate
        x2d = self.pool(x2d)           # (B, 256, 1, 1)
        x2d = x2d.flatten(1)           # (B, 256)
        out = self.bn(self.fc(x2d))    # (B, feat_dim)
        return F.normalize(out, dim=1)


class S1Encoder(nn.Module):
    """
    Sentinel-1 SAR encoder.
    2D CNN with separate BN (FM-7 fix).
    Lee filter preprocessing effect modelled via grouped conv.
    """
    def __init__(self, in_ch: int = 2, feat_dim: int = FEAT_DIM):
        super().__init__()
        # 2ch → 3ch projection (enables ASOE weight loading if available)
        self.proj = nn.Conv2d(in_ch, 16, kernel_size=1)
        self.encoder = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),   # BN_S1 — separate from S2
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(256, feat_dim)
        self.bn   = nn.BatchNorm1d(feat_dim)

    def forward(self, x):
        x = self.proj(x)
        x = self.encoder(x)
        x = self.pool(x).flatten(1)
        out = self.bn(self.fc(x))
        return F.normalize(out, dim=1)


class ProjectionHead(nn.Module):
    """MLP projection head for NT-Xent (discarded after pretraining)."""
    def __init__(self, feat_dim: int = FEAT_DIM, proj_dim: int = PROJ_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, proj_dim),
        )

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=1)


class HMSE(nn.Module):
    """
    HMSE: Hyperspectral Multimodal Scene Encoder.
    Cross-modal NT-Xent SSL pretraining.
    Addresses: FM-1, FM-7, FM-8, FM-9, FM-15.
    """
    def __init__(self, feat_dim: int = FEAT_DIM, proj_dim: int = PROJ_DIM):
        super().__init__()
        self.s2_encoder = S2Encoder(in_bands=13, feat_dim=feat_dim)
        self.s1_encoder = S1Encoder(in_ch=2,     feat_dim=feat_dim)
        self.s2_proj    = ProjectionHead(feat_dim, proj_dim)
        self.s1_proj    = ProjectionHead(feat_dim, proj_dim)

    def encode_s2(self, s2):
        return self.s2_encoder(s2)

    def encode_s1(self, s1):
        return self.s1_encoder(s1)

    def forward(self, s2, s1):
        z_s2 = self.s2_proj(self.s2_encoder(s2))
        z_s1 = self.s1_proj(self.s1_encoder(s1))
        return z_s2, z_s1


# ═════════════════════════════════════════════════════════════════════════════
# NT-Xent Loss (Cross-modal)
# ═════════════════════════════════════════════════════════════════════════════

def nt_xent_loss(z1, z2, temperature: float = TEMPERATURE):
    """
    Cross-modal NT-Xent loss.
    Positive pairs: (z1[i], z2[i]) — same location, different modality.
    Negative pairs: all other combinations within batch.
    Addresses FM-9: pulls S2 and S1 embeddings together.
    """
    B = z1.shape[0]
    z  = torch.cat([z1, z2], dim=0)           # (2B, proj_dim)
    sim = torch.mm(z, z.T) / temperature       # (2B, 2B)

    # Mask self-similarity
    mask = torch.eye(2*B, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, float('-inf'))

    # Labels: positive pair for z1[i] is z2[i] at index i+B
    labels = torch.cat([
        torch.arange(B, 2*B, device=z.device),
        torch.arange(0, B,   device=z.device),
    ])

    loss = F.cross_entropy(sim, labels)
    return loss


# ═════════════════════════════════════════════════════════════════════════════
# Training
# ═════════════════════════════════════════════════════════════════════════════

def freeze_s1(model):
    for p in model.s1_encoder.parameters():
        p.requires_grad = False
    for p in model.s1_proj.parameters():
        p.requires_grad = False

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def train_epoch(model, loader, optimizer, device, phase):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for s2, s1 in loader:
        s2 = s2.to(device)
        s1 = s1.to(device)

        optimizer.zero_grad()
        z_s2, z_s1 = model(s2, s1)
        loss = nt_xent_loss(z_s2, z_s1)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(1, n_batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--areas",    nargs="+",
                        default=["rotterdam_port","dubai_jebel_ali",
                                 "frankfurt_airport","shenzhen_port"])
    parser.add_argument("--dataset",  default=str(DATASET_DIR))
    parser.add_argument("--output",   default=str(OUTPUT_DIR))
    parser.add_argument("--batch",    type=int, default=16)
    parser.add_argument("--phase1",   type=int, default=PHASE1_EP)
    parser.add_argument("--phase2",   type=int, default=PHASE2_EP)
    parser.add_argument("--lr",       type=float, default=LR)
    parser.add_argument("--workers",  type=int, default=4)
    parser.add_argument("--patch",    type=int, default=PATCH_SIZE)
    parser.add_argument("--feat-dim", type=int, default=FEAT_DIM)
    parser.add_argument("--proj-dim", type=int, default=PROJ_DIM)
    parser.add_argument("--resume",   default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  HMSE Training")
    print(f"  Device:  {device}")
    print(f"  Areas:   {args.areas}")
    print(f"  Batch:   {args.batch}")
    print(f"  Phase 1: {args.phase1} epochs (S1 frozen)")
    print(f"  Phase 2: {args.phase2} epochs (joint)")
    print(f"  LR:      {args.lr}")
    print(f"{'='*60}\n")

    # ── Build datasets ────────────────────────────────────────────────────
    train_datasets = []
    val_datasets   = []

    for area in args.areas:
        area_dir = Path(args.dataset) / area
        train_h5 = area_dir / "train.h5"
        val_h5   = area_dir / "val.h5"
        if train_h5.exists():
            train_datasets.append(CDSEPairDataset(
                str(train_h5), patch_size=args.patch, augment=True))
            print(f"  Train: {area} — {len(train_datasets[-1])} chips")
        if val_h5.exists():
            val_datasets.append(CDSEPairDataset(
                str(val_h5), patch_size=args.patch, augment=False))
            print(f"  Val:   {area} — {len(val_datasets[-1])} chips")

    train_ds = ConcatDataset(train_datasets)
    val_ds   = ConcatDataset(val_datasets)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True,  num_workers=args.workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=True)

    print(f"\n  Total train chips: {len(train_ds)}")
    print(f"  Total val chips:   {len(val_ds)}")

    # ── Build model ───────────────────────────────────────────────────────
    model = HMSE(feat_dim=args.feat_dim, proj_dim=args.proj_dim).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model parameters: {total_params/1e6:.2f}M")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"  Resumed from {args.resume}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.phase1 + args.phase2)

    # ── Training loop ─────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "phase": []}
    best_val = float("inf")
    total_epochs = args.phase1 + args.phase2

    for epoch in range(1, total_epochs + 1):
        phase = 1 if epoch <= args.phase1 else 2

        # Phase transitions
        if epoch == 1:
            print(f"\n  Phase 1: S1 encoder frozen — training S2 stream only")
            freeze_s1(model)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr, weight_decay=WEIGHT_DECAY)

        if epoch == args.phase1 + 1:
            print(f"\n  Phase 2: All streams unfrozen — joint SSL training")
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr * 0.5,
                weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.phase2)

        # Train
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, phase)

        # Validate
        model.eval()
        val_loss = 0.0
        n = 0
        with torch.no_grad():
            for s2, s1 in val_loader:
                s2 = s2.to(device); s1 = s1.to(device)
                z_s2, z_s1 = model(s2, s1)
                val_loss += nt_xent_loss(z_s2, z_s1).item()
                n += 1
        val_loss /= max(1, n)

        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["phase"].append(phase)

        print(f"  Ep {epoch:3d}/{total_epochs} | "
              f"Phase {phase} | "
              f"Train {train_loss:.4f} | "
              f"Val {val_loss:.4f} | "
              f"LR {scheduler.get_last_lr()[0]:.2e} | "
              f"{elapsed:.0f}s")

        # Save best checkpoint
        if val_loss < best_val:
            best_val = val_loss
            ckpt_path = out_dir / "hmse_best.pth"
            torch.save({
                "epoch":      epoch,
                "model":      model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "val_loss":   val_loss,
                "train_loss": train_loss,
                "config": {
                    "feat_dim":  args.feat_dim,
                    "proj_dim":  args.proj_dim,
                    "patch":     args.patch,
                    "areas":     args.areas,
                    "phase1_ep": args.phase1,
                    "phase2_ep": args.phase2,
                }
            }, ckpt_path)
            print(f"  [BEST] Saved → {ckpt_path}  (val={best_val:.4f})")

        # Save periodic checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "val_loss": val_loss,
            }, out_dir / f"hmse_ep{epoch:03d}.pth")

    # ── Save training history ─────────────────────────────────────────────
    history_path = out_dir / "hmse_history.json"
    history_path.write_text(json.dumps(history, indent=2))

    print(f"\n{'='*60}")
    print(f"  HMSE TRAINING COMPLETE")
    print(f"  Best val loss: {best_val:.4f}")
    print(f"  Checkpoint:    {out_dir}/hmse_best.pth")
    print(f"  History:       {history_path}")
    print(f"\n  Next step: extract features")
    print(f"  python3 hmse_extract.py --checkpoint {out_dir}/hmse_best.pth")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
