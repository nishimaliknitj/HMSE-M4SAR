# HMSE: Hyperspectral Multimodal Scene Encoder

Code and results for HMSE, a self-supervised optical-SAR encoder that is pre-trained with a cross-modal contrastive objective and used as the backbone of an oriented-box detector on M4-SAR.

Nishi Madaan, Renu Dhir (Dr B R Ambedkar National Institute of Technology, Jalandhar) and Nonita Sharma (Indira Gandhi Delhi Technical University for Women).

## Contents

- Encoder: a 3D CNN stream for the multispectral input with spectral-spatial attention, a 2D CNN stream for SAR, and a cross-modal NT-Xent objective.
- Pre-training on CDSE-MSI-SAR (`src/pretrain_cdse/hmse_train.py`) and on M4-SAR fused images (`src/pretrain_cdse/hmse_pretrain_m4sar.py`).
- Detection: YOLO11n-OBB with the HMSE encoder as backbone (`src/detect`), and the supervised naive-fusion reference runs (`scripts`).

## Installation

```bash
pip install -r requirements.txt
```

A CUDA GPU is needed for training.

## Dataset

Detection uses M4-SAR (112,174 optical-SAR pairs, six categories: bridge, harbor, oil tank, playground, airport, wind turbine); see `docs/dataset.md`. Set the dataset path in `scripts/prep_data.py` (variable `M4SAR`) and run

```bash
python scripts/prep_data.py        # writes yolo_data/{images,labels}/{train,val,test} and dataset.yaml
```

The detector input is a 3-channel image: optical R and G, and the SAR chip in the third channel.

## Pre-training the encoder

```bash
python src/pretrain_cdse/hmse_train.py --dataset <CDSE-MSI-SAR folder> --output <output folder>
python src/pretrain_cdse/hmse_extract.py --checkpoint <output folder>/hmse_best.pth
python src/pretrain_cdse/hmse_pretrain_m4sar.py      # pre-training on M4-SAR fused images
```

`hmse_train.py` trains in two phases (the SAR stream is frozen in the first phase); the epochs, batch size, learning rate and feature sizes are arguments of the script (`--help`).

## Detection with the HMSE backbone

```bash
python src/detect/hmse_detect_m4sar.py
```

## Reference detectors without HMSE

```bash
python scripts/train_baselines.py --pipeline A    # naive fusion
python scripts/train_baselines.py --pipeline B    # A + per-band L2 normalisation
python scripts/train_baselines.py --pipeline C    # B + spectral jitter
```

Each run trains YOLO11n-OBB for 150 epochs with seed 42 and supports `--resume`. `scripts/run_all.sh` runs the full sequence.

## Results (M4-SAR test split, 33,938 chips, 300,816 instances)

| Detector | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Naive fusion (A) | 0.789 | 0.723 | 0.771 | 0.485 |
| A + per-band L2 norm (B) | 0.787 | 0.717 | 0.766 | 0.480 |
| B + spectral jitter (C) | 0.778 | 0.706 | 0.756 | 0.466 |
| HMSE backbone | 0.767 | 0.697 | 0.741 | 0.452 |

Per-class mAP@0.5: see `results/m4sar_detection_per_class_test.csv`.

## Repository layout

```
configs/    dataset configuration
docs/       dataset notes
figures/    qualitative figure script
results/    result tables
scripts/    data preparation and reference detectors
src/        HMSE pre-training and detection
```

## License

MIT, see `LICENSE`.

## Citation

See `CITATION.cff`.
