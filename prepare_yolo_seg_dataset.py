"""
Prepare RipDetSeg v1.1.6 in YOLO-seg directory layout for Ultralytics training.

Splits the original train set into train (90%) and val (10%)
with stratified sampling (preserving positive/negative ratio).

Uses hardlinks (no data duplication, look like normal files).

    datasets/RipDetSeg/
    ├── data.yaml
    ├── images/
    │   ├── train/   (hardlinks to *.jpg)
    │   └── val/     (hardlinks to *.jpg)
    └── labels/
        ├── train/   (hardlinks to *.txt + empty .txt for negatives)
        └── val/     (hardlinks to *.txt + empty .txt for negatives)
"""

import os
import random
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────
SEED      = 42
VAL_RATIO = 0.10

# ── Source paths ───────────────────────────────────────────────────
SRC_ROOT   = Path("/media/knru/DataLake/ResAir/RipDetSeg_v1.1.6_train")
SRC_IMAGES = SRC_ROOT / "train_images"
SRC_LABELS = SRC_ROOT / "train_labels_segmentation"

# ── Output ─────────────────────────────────────────────────────────
DATASET_DIR = Path("/media/knru/DataLake/ResAir/datasets/RipDetSeg")


def hardlink(src: Path, dst: Path):
    """Create a hardlink. Falls back to copy if cross-device."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def main():
    random.seed(SEED)

    print("=" * 60)
    print("  Preparing YOLO-seg dataset (90/10 split, hardlinks)")
    print("=" * 60)

    # Collect all image stems
    all_stems = sorted(p.stem for p in SRC_IMAGES.glob("*.jpg"))
    label_stems = {p.stem for p in SRC_LABELS.glob("*.txt")}

    positive = [s for s in all_stems if s in label_stems]
    negative = [s for s in all_stems if s not in label_stems]

    print(f"  Source images:  {len(all_stems)}")
    print(f"  Positive:       {len(positive)}")
    print(f"  Negative:       {len(negative)}")

    # Stratified split
    random.shuffle(positive)
    random.shuffle(negative)

    n_val_pos = int(len(positive) * VAL_RATIO)
    n_val_neg = int(len(negative) * VAL_RATIO)

    val_stems = set(positive[:n_val_pos] + negative[:n_val_neg])
    train_stems = set(positive[n_val_pos:] + negative[n_val_neg:])

    print(f"\n  Train: {len(train_stems)}  (pos={len(train_stems & set(positive[n_val_pos:]))}, "
          f"neg={len(train_stems & set(negative[n_val_neg:]))})")
    print(f"  Val:   {len(val_stems)}  (pos={n_val_pos}, neg={n_val_neg})")

    # Create directories
    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Link files
    for split, stems in [("train", train_stems), ("val", val_stems)]:
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split

        n_img, n_lbl, n_empty = 0, 0, 0
        for stem in stems:
            # Image hardlink
            src_img = SRC_IMAGES / f"{stem}.jpg"
            hardlink(src_img, img_dir / f"{stem}.jpg")
            n_img += 1

            # Label: hardlink if exists, else empty file
            src_lbl = SRC_LABELS / f"{stem}.txt"
            dst_lbl = lbl_dir / f"{stem}.txt"
            if src_lbl.exists():
                hardlink(src_lbl, dst_lbl)
                n_lbl += 1
            else:
                dst_lbl.touch()
                n_empty += 1

        print(f"  {split}: {n_img} images, {n_lbl} labels, {n_empty} empty (neg)")

    # data.yaml
    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(f"""\
# RipDetSeg v1.1.6 — YOLO Segmentation dataset config
# 90/10 stratified split, seed={SEED}

path: {DATASET_DIR.resolve()}
train: images/train
val: images/val

nc: 1
names:
  0: rip_current
""")
    print(f"\n  data.yaml → {yaml_path}")
    print("=" * 60)
    print(f"\n  yolo segment train data={yaml_path} model=yolo11n-seg.pt epochs=100 imgsz=640")


if __name__ == "__main__":
    main()
