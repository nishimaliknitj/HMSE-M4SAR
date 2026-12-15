#!/usr/bin/env python3
"""
hmse_extract.py
───────────────
Extract HMSE features from all CDSE chips after pretraining.
Saves per-chip 256-dim features for use in O2 metaheuristic labeling.

Run:
    python3 hmse_extract.py --checkpoint /workspace/outputs/hmse/hmse_best.pth
"""

import argparse
import csv
import numpy as np
import torch
from pathlib import Path
import h5py
from tqdm import tqdm

from hmse_train import HMSE, CDSEPairDataset, FEAT_DIM, PROJ_DIM

DATASET_DIR = Path("/user-home/cdse_dataset")
OUTPUT_DIR  = Path("/workspace/outputs/hmse")
AREAS       = ["rotterdam_port","dubai_jebel_ali",
               "frankfurt_airport","shenzhen_port"]


def extract_features(model, h5_path, device, batch_size=32):
    """Extract S2 and S1 features for all chips in an HDF5 file."""
    model.eval()
    s2_feats = []
    s1_feats = []
    chip_ids = []

    with h5py.File(h5_path, "r") as f:
        N    = f["s2"].shape[0]
        ids  = [f["ids"][i].decode() if isinstance(f["ids"][i], bytes)
                else str(f["ids"][i]) for i in range(N)]

        for start in tqdm(range(0, N, batch_size),
                          desc=f"  Extracting {Path(h5_path).stem}"):
            end = min(start + batch_size, N)
            s2  = torch.from_numpy(
                f["s2"][start:end].astype(np.float32)).to(device)
            s1  = torch.from_numpy(
                f["s1"][start:end].astype(np.float32)).to(device)

            with torch.no_grad():
                f_s2 = model.encode_s2(s2).cpu().numpy()
                f_s1 = model.encode_s1(s1).cpu().numpy()

            s2_feats.append(f_s2)
            s1_feats.append(f_s1)
            chip_ids.extend(ids[start:end])

    return (np.vstack(s2_feats),
            np.vstack(s1_feats),
            chip_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset",    default=str(DATASET_DIR))
    parser.add_argument("--output",     default=str(OUTPUT_DIR))
    parser.add_argument("--areas",      nargs="+", default=AREAS)
    parser.add_argument("--batch",      type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.output)
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Loading HMSE from {args.checkpoint}")

    ckpt   = torch.load(args.checkpoint, map_location=device)
    config = ckpt.get("config", {})
    model  = HMSE(
        feat_dim=config.get("feat_dim", FEAT_DIM),
        proj_dim=config.get("proj_dim", PROJ_DIM)
    ).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"  Loaded epoch {ckpt.get('epoch','?')} "
          f"val_loss={ckpt.get('val_loss',0):.4f}")

    for area in args.areas:
        area_dir = Path(args.dataset) / area
        print(f"\n  Area: {area}")

        for split in ["train","val","test"]:
            h5_path = area_dir / f"{split}.h5"
            if not h5_path.exists():
                continue

            f_s2, f_s1, ids = extract_features(
                model, str(h5_path), device, args.batch)

            # Save as .npy
            np.save(feat_dir/f"{area}_{split}_s2_feats.npy", f_s2)
            np.save(feat_dir/f"{area}_{split}_s1_feats.npy", f_s1)

            # Save chip ID mapping
            with open(feat_dir/f"{area}_{split}_ids.txt","w") as f:
                f.write("\n".join(ids))

            print(f"    {split}: S2 feats {f_s2.shape}  "
                  f"S1 feats {f_s1.shape}")

    print(f"\n  Features saved → {feat_dir}")
    print(f"  Next: use features for O2 metaheuristic labeling")


if __name__ == "__main__":
    main()
