"""
Visualize samples from the RipDetSeg v1.1.6 training dataset.

Shows:
  - Grid of images with bounding boxes and segmentation polygons
  - Mix of positive (with rip currents) and negative (no rip currents) images
  - Dataset statistics summary
"""

import json
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────
DATASET_ROOT = Path("/media/knru/DataLake/ResAir/RipDetSeg_v1.1.6_train")
ANNOTATIONS  = DATASET_ROOT / "train_annotations.json"
IMAGES_DIR   = DATASET_ROOT / "train_images"
OUTPUT_DIR   = Path(__file__).parent


def load_coco(json_path: Path) -> dict:
    with open(json_path) as f:
        return json.load(f)


def build_index(coco: dict):
    """Build convenient lookup dicts from COCO data."""
    id_to_img = {img["id"]: img for img in coco["images"]}
    id_to_cat = {cat["id"]: cat["name"] for cat in coco["categories"]}
    img_to_anns = defaultdict(list)
    for ann in coco["annotations"]:
        img_to_anns[ann["image_id"]].append(ann)
    return id_to_img, id_to_cat, img_to_anns


# ── Drawing helpers ────────────────────────────────────────────────
COLORS = {
    "rip_currents": "#ff2020",
}
DEFAULT_COLOR = "#00ccff"


def draw_bbox(ax, bbox, label, color):
    """Draw a COCO-format bbox [x, y, w, h]."""
    x, y, w, h = bbox
    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=2, edgecolor=color, facecolor="none",
    )
    ax.add_patch(rect)
    ax.text(
        x, y - 4, label,
        fontsize=7, color=color, fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"),
    )


def draw_polygon(ax, segmentation, color):
    """Draw COCO polygon segmentation with semi-transparent fill."""
    for seg in segmentation:
        if isinstance(seg, list) and len(seg) >= 6:
            pts = np.array(seg).reshape(-1, 2)
            poly = patches.Polygon(
                pts, closed=True,
                linewidth=1.5, edgecolor=color,
                facecolor=color, alpha=0.25,
            )
            ax.add_patch(poly)


# ── Statistics ─────────────────────────────────────────────────────
def print_stats(coco: dict, img_to_anns: dict):
    images = coco["images"]
    annotations = coco["annotations"]

    pos = sum(1 for img in images if img["id"] in img_to_anns)
    neg = len(images) - pos

    res_counter = Counter((img["width"], img["height"]) for img in images)
    top_res = res_counter.most_common(5)

    bpi = Counter(len(anns) for anns in img_to_anns.values())

    areas = [a["area"] for a in annotations]

    print("=" * 60)
    print("  RipDetSeg v1.1.6 — Training Set Statistics")
    print("=" * 60)
    print(f"  Total images:          {len(images)}")
    print(f"  Positive (with rip):   {pos}")
    print(f"  Negative (no rip):     {neg}")
    print(f"  Total annotations:     {len(annotations)}")
    print(f"  Categories:            {[c['name'] for c in coco['categories']]}")
    print()
    print("  Boxes per positive image:")
    for k in sorted(bpi):
        print(f"    {k} box(es): {bpi[k]} images")
    print()
    print(f"  Annotation area: min={min(areas):.0f}  median={np.median(areas):.0f}  max={max(areas):.0f}")
    print()
    print("  Top resolutions:")
    for (w, h), cnt in top_res:
        print(f"    {w}x{h}: {cnt}")
    print(f"  Unique resolutions: {len(res_counter)}")
    print("=" * 60)


# ── Main visualisation ────────────────────────────────────────────
def visualize(n_images: int = 16, seed: int = 42, show_seg: bool = True):
    random.seed(seed)
    print("Loading annotations...")
    coco = load_coco(ANNOTATIONS)
    id_to_img, id_to_cat, img_to_anns = build_index(coco)

    print_stats(coco, img_to_anns)

    # Split positive / negative image ids
    all_ids = [img["id"] for img in coco["images"]]
    pos_ids = [iid for iid in all_ids if iid in img_to_anns]
    neg_ids = [iid for iid in all_ids if iid not in img_to_anns]

    # Sample: mostly positive, a few negatives
    n_pos = min(n_images - 3, len(pos_ids))
    n_neg = min(3, len(neg_ids))
    sample_ids = random.sample(pos_ids, n_pos) + random.sample(neg_ids, n_neg)
    random.shuffle(sample_ids)

    ncols = 4
    nrows = int(np.ceil(len(sample_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 5.5 * nrows))
    axes = np.array(axes).flatten()

    for idx, img_id in enumerate(sample_ids):
        ax = axes[idx]
        img_info = id_to_img[img_id]
        img_path = IMAGES_DIR / img_info["file_name"]
        img = Image.open(img_path)
        ax.imshow(img)

        anns = img_to_anns.get(img_id, [])
        for ann in anns:
            cat_name = id_to_cat[ann["category_id"]]
            color = COLORS.get(cat_name, DEFAULT_COLOR)

            # Draw segmentation polygon first (underneath)
            if show_seg and ann.get("segmentation"):
                draw_polygon(ax, ann["segmentation"], color)

            # Draw bounding box
            if ann.get("bbox"):
                draw_bbox(ax, ann["bbox"], cat_name, color)

        # Title
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]
        title = f"{fname}\n{w}x{h}"
        if anns:
            title += f"  |  {len(anns)} rip(s)"
        else:
            title += "  |  NEGATIVE"
        ax.set_title(title, fontsize=7)
        ax.axis("off")

    for idx in range(len(sample_ids), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(
        f"RipDetSeg v1.1.6 Train  —  {len(coco['images'])} images, "
        f"{len(coco['annotations'])} annotations   "
        f"(bbox: red outline, segmentation: red fill)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    out_path = OUTPUT_DIR / "ripdetseg_preview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out_path}")
    plt.show()


if __name__ == "__main__":
    visualize(n_images=16, seed=42, show_seg=True)
