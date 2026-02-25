"""
Visualize samples from the RipDetSeg v1.1.6 validation set.
Annotations are NOT provided (held on Codabench server),
so we only show the images with basic stats.
"""

import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ── Paths (note: directory has trailing space in its name) ─────────
VAL_ROOT   = Path("/media/knru/DataLake/ResAir/RipDetSeg_v1.1.6_val/RipDetSeg_v1.1.6_val ")
VAL_JSON   = VAL_ROOT / "val_no_annotations.json"
VAL_IMAGES = VAL_ROOT / "val_images"
OUTPUT_DIR = Path(__file__).parent


def visualize_val(n_images: int = 16, seed: int = 42):
    random.seed(seed)

    with open(VAL_JSON) as f:
        coco = json.load(f)

    images = coco["images"]
    res_counter = Counter((img["width"], img["height"]) for img in images)

    # Print stats
    print("=" * 55)
    print("  RipDetSeg v1.1.6 — Validation Set")
    print("=" * 55)
    print(f"  Total images:        {len(images)}")
    print(f"  Annotations:         HIDDEN (server-side evaluation)")
    print(f"  Sample annotations:  {len(coco['annotations'])} (format examples only)")
    print()
    print("  Top resolutions:")
    for (w, h), cnt in res_counter.most_common(5):
        print(f"    {w}x{h}: {cnt}")
    print(f"  Unique resolutions: {len(res_counter)}")
    print("=" * 55)

    # Sample random images
    sample = random.sample(images, min(n_images, len(images)))

    ncols = 4
    nrows = int(np.ceil(len(sample) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 5.5 * nrows))
    axes = np.array(axes).flatten()

    for idx, img_info in enumerate(sample):
        ax = axes[idx]
        img_path = VAL_IMAGES / img_info["file_name"]
        img = Image.open(img_path)
        ax.imshow(img)

        w, h = img_info["width"], img_info["height"]
        ax.set_title(f"{img_info['file_name']}\n{w}x{h}", fontsize=7)
        ax.axis("off")

    for idx in range(len(sample), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(
        f"RipDetSeg v1.1.6 Validation  —  {len(images)} images  "
        f"(no ground-truth annotations provided)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    out_path = OUTPUT_DIR / "ripdetseg_val_preview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out_path}")
    plt.show()


if __name__ == "__main__":
    visualize_val(n_images=16, seed=42)
