#!/usr/bin/env python3
"""
prep_data.py — Clean M4-SAR → YOLO-OBB dataset prep
Fuses optical (RGB) + SAR (grayscale) into 3-channel JPG for YOLO11n-OBB.
Copies labels as-is (already OBB format).

Usage:
    python3 prep_data.py

Output:
    /workspace/scripts/o3/yolo_data/
        images/train/  images/val/  images/test/
        labels/train/  labels/val/  labels/test/
        dataset.yaml
"""

import os
import cv2
import numpy as np
import shutil
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
M4SAR   = Path("/workspace/datasets/m4sar/M4-SAR/M4-SAR")
OUT     = Path("/workspace/scripts/o3/yolo_data")
SPLITS  = ["train", "val", "test"]

# ── Fuse optical RGB + SAR gray → 3-channel image ─────────────────────────────
def fuse(opt_path: Path) -> np.ndarray:
    """
    Load optical (RGB) and matching SAR image.
    Return 3-channel uint8:  R=optical-R, G=optical-G, B=SAR-gray
    (simple channel substitution — baseline A from paper)
    """
    opt = cv2.imread(str(opt_path))          # BGR uint8 512x512
    if opt is None:
        raise FileNotFoundError(f"Cannot read: {opt_path}")

    sar_path = Path(str(opt_path).replace("/optical/", "/sar/"))
    if not sar_path.exists():
        # fallback: use optical blue channel as SAR proxy
        sar_gray = opt[:, :, 0]
    else:
        sar = cv2.imread(str(sar_path), cv2.IMREAD_GRAYSCALE)
        if sar is None:
            sar_gray = opt[:, :, 0]
        else:
            sar_gray = sar

    # fused: keep R,G from optical; replace B with SAR
    fused = opt.copy()
    fused[:, :, 0] = sar_gray   # B channel → SAR
    return fused                 # BGR uint8, YOLO reads fine


def prep_split(split: str):
    src_img = M4SAR / "optical" / "images" / split
    src_lbl = M4SAR / "optical" / "labels" / split
    dst_img = OUT / "images" / split
    dst_lbl = OUT / "labels" / split

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(list(src_img.glob("*.jpg")) +
                  list(src_img.glob("*.png")) +
                  list(src_img.glob("*.tif")))

    print(f"[{split}] {len(imgs)} images → {dst_img}", flush=True)

    ok, skip = 0, 0
    for i, img_path in enumerate(imgs):
        try:
            fused = fuse(img_path)
            out_path = dst_img / (img_path.stem + ".jpg")
            cv2.imwrite(str(out_path), fused, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # copy label
            lbl_src = src_lbl / (img_path.stem + ".txt")
            lbl_dst = dst_lbl / (img_path.stem + ".txt")
            if lbl_src.exists():
                shutil.copy2(lbl_src, lbl_dst)
            else:
                lbl_dst.touch()   # empty label for background images

            ok += 1
        except Exception as e:
            print(f"  [WARN] skip {img_path.name}: {e}", flush=True)
            skip += 1

        if (i + 1) % 5000 == 0:
            print(f"  [{split}] {i+1}/{len(imgs)} done...", flush=True)

    print(f"[{split}] Done: {ok} saved, {skip} skipped", flush=True)


def write_yaml():
    # Count classes from first label file found
    classes = set()
    for lbl in (M4SAR / "optical" / "labels" / "train").glob("*.txt"):
        for line in lbl.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                classes.add(int(parts[0]))
        if len(classes) >= 1:
            break

    nc = max(classes) + 1 if classes else 4
    # M4-SAR categories (6): bridge, harbor, oil tank, playground, airport, wind turbine
    names = {0: "bridge", 1: "harbor", 2: "oil tank", 3: "playground", 4: "airport", 5: "wind turbine"}
    name_list = [names.get(i, f"class{i}") for i in range(nc)]

    yaml_content = f"""# M4-SAR YOLO-OBB dataset
path: {OUT}
train: images/train
val:   images/val
test:  images/test

nc: {nc}
names: {name_list}
"""
    yaml_path = OUT / "dataset.yaml"
    yaml_path.write_text(yaml_content)
    print(f"[YAML] Written: {yaml_path}", flush=True)
    print(yaml_content, flush=True)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("M4-SAR Data Prep", flush=True)
    print("=" * 60, flush=True)

    for split in SPLITS:
        prep_split(split)

    write_yaml()

    print("\nAll done!", flush=True)
    print(f"Dataset at: {OUT}", flush=True)
