"""
Train YOLO26m-seg on RipDetSeg v1.1.6 dataset.

  - Model:   yolo26m-seg (pretrained on COCO)
  - GPUs:    2x RTX 3090 Ti (DDP)
  - Augmentations: heavy (mosaic, mixup, copy_paste, color jitter, flips, etc.)

Usage:
  python train_yolo26_seg.py
"""

from ultralytics import YOLO

# ── Paths ──────────────────────────────────────────────────────────
DATA_YAML = "/media/knru/DataLake/ResAir/datasets/RipDetSeg/data.yaml"
MODEL     = "yolo26m-seg.pt"
PROJECT   = "/media/knru/DataLake/ResAir/runs/segment"
NAME      = "yolo26m-seg-ripdetseg"

# ── Training ───────────────────────────────────────────────────────
model = YOLO(MODEL)

model.train(
    data=DATA_YAML,
    project=PROJECT,
    name=NAME,

    # ── Hardware ───────────────────────────────────────────────
    device=[0, 1],          # 2x RTX 3090 Ti
    batch=32,               # 16 per GPU (auto-split by DDP)
    workers=12,             # dataloader workers per GPU
    amp=True,               # mixed precision

    # ── Schedule ───────────────────────────────────────────────
    epochs=150,
    patience=30,            # early stopping
    optimizer="auto",       # YOLO26 uses MuSGD by default
    lr0=0.01,
    lrf=0.01,
    cos_lr=True,
    warmup_epochs=5,
    warmup_momentum=0.5,

    # ── Image ──────────────────────────────────────────────────
    imgsz=640,

    # ── Augmentation ───────────────────────────────────────────
    # Color
    hsv_h=0.02,            # hue ±
    hsv_s=0.75,            # saturation ±
    hsv_v=0.5,             # brightness ±

    # Geometric
    degrees=15.0,           # rotation ±15°
    translate=0.15,         # translation ±15%
    scale=0.5,              # scale ±50%
    shear=5.0,              # shear ±5°
    perspective=0.0005,     # perspective distortion
    fliplr=0.5,             # horizontal flip
    flipud=0.3,             # vertical flip (aerial/drone images)

    # Mosaic & Mix
    mosaic=1.0,             # mosaic augmentation
    mixup=0.15,             # mixup blending
    copy_paste=0.2,         # instance copy-paste
    close_mosaic=15,        # disable mosaic last 15 epochs
    erasing=0.4,            # random erasing

    # ── Misc ───────────────────────────────────────────────────
    val=True,
    plots=True,
    save=True,
    save_period=10,         # checkpoint every 10 epochs
    verbose=True,
)
