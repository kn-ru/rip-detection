"""
Visualize YOLO-seg annotations to verify the dataset split.

Reads images and .txt labels from both train and val splits,
draws polygons and bounding boxes derived from them, and saves a grid.
"""

import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────
DATASET_DIR = Path("/media/knru/DataLake/ResAir/datasets/RipDetSeg")
OUTPUT_DIR  = Path(__file__).parent

CLASS_NAMES = {0: "rip_current"}
POLY_COLOR  = "#ff2020"
BBOX_COLOR  = "#00ff00"


def parse_yolo_seg_label(label_path: Path):
    """Parse a YOLO-seg .txt file.

    Each line: class_id x1 y1 x2 y2 ... xn yn  (normalised 0-1)
    Returns list of (class_id, np.array of shape (N,2) with normalised coords).
    """
    objects = []
    if not label_path.exists():
        return objects
    text = label_path.read_text().strip()
    if not text:
        return objects
    for line in text.splitlines():
        parts = line.split()
        cls_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        if len(coords) < 4:
            continue
        pts = np.array(coords).reshape(-1, 2)
        objects.append((cls_id, pts))
    return objects


def draw_yolo_seg(ax, img_w: int, img_h: int, objects: list):
    """Draw polygons and their bounding boxes on axes."""
    for cls_id, pts_norm in objects:
        pts = pts_norm.copy()
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h

        poly = patches.Polygon(
            pts, closed=True,
            linewidth=1.5, edgecolor=POLY_COLOR,
            facecolor=POLY_COLOR, alpha=0.25,
        )
        ax.add_patch(poly)

        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=2, edgecolor=BBOX_COLOR, facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)

        label = CLASS_NAMES.get(cls_id, str(cls_id))
        ax.text(
            x_min, y_min - 4, label,
            fontsize=7, color=BBOX_COLOR, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"),
        )


def collect_split(split: str):
    """Return (positive, negative) image path lists for a split."""
    images_dir = DATASET_DIR / "images" / split
    labels_dir = DATASET_DIR / "labels" / split
    positive, negative = [], []
    for img_path in sorted(images_dir.glob("*.jpg")):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        text = lbl_path.read_text().strip() if lbl_path.exists() else ""
        if text:
            positive.append(img_path)
        else:
            negative.append(img_path)
    return positive, negative


def visualize(n_per_split: int = 8, seed: int = 42):
    random.seed(seed)

    splits_data = {}
    for split in ("train", "val"):
        pos, neg = collect_split(split)
        splits_data[split] = (pos, neg)
        print(f"  {split}: {len(pos)+len(neg)} total  (pos={len(pos)}, neg={len(neg)})")

    # Sample from each split: mostly positive + a couple negatives
    sample = []  # list of (img_path, split_name)
    for split in ("train", "val"):
        pos, neg = splits_data[split]
        n_pos = min(n_per_split - 1, len(pos))
        n_neg = min(1, len(neg))
        chosen = ([(p, split) for p in random.sample(pos, n_pos)] +
                  [(p, split) for p in random.sample(neg, n_neg)])
        random.shuffle(chosen)
        sample.extend(chosen)

    ncols = 4
    nrows = int(np.ceil(len(sample) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 5.5 * nrows))
    axes = np.array(axes).flatten()

    labels_root = DATASET_DIR / "labels"

    for idx, (img_path, split) in enumerate(sample):
        ax = axes[idx]
        img = Image.open(img_path)
        img_w, img_h = img.size
        ax.imshow(img)

        lbl_path = labels_root / split / f"{img_path.stem}.txt"
        objects = parse_yolo_seg_label(lbl_path)
        draw_yolo_seg(ax, img_w, img_h, objects)

        title = f"[{split.upper()}] {img_path.name}\n{img_w}x{img_h}"
        if objects:
            title += f"  |  {len(objects)} obj(s)"
        else:
            title += "  |  NEGATIVE"
        ax.set_title(title, fontsize=7)
        ax.axis("off")

    for idx in range(len(sample), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(
        "YOLO-seg split check  —  "
        "polygon: red fill, derived bbox: green dashed",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    out_path = OUTPUT_DIR / "yolo_seg_check.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out_path}")
    plt.show()


if __name__ == "__main__":
    visualize(n_per_split=8, seed=42)
