"""
Visualize a sample of images from the RipAID v1.0.0 dataset
with rotated bounding box annotations (rip_current / doubt).
"""

import xml.etree.ElementTree as ET
from pathlib import Path
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────
DATASET_ROOT = Path(__file__).parent / "RipAID_v1.0.0"
ANNOTATIONS  = DATASET_ROOT / "RipAID_v1.0.0_cvat" / "annotations.xml"
IMAGES_DIR   = DATASET_ROOT / "images" / "default"

# ── Colour map for labels ─────────────────────────────────────────
LABEL_COLORS = {
    "rip_current": "#ff0505",
    "doubt":       "#00ff00",
}

# ── Parse CVAT XML ────────────────────────────────────────────────
def parse_annotations(xml_path: Path) -> dict:
    """Return {filename: [list of box dicts]}."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    data = {}
    for img_el in root.findall("image"):
        fname = img_el.get("name")
        boxes = []
        for box_el in img_el.findall("box"):
            boxes.append({
                "label":    box_el.get("label"),
                "xtl":      float(box_el.get("xtl")),
                "ytl":      float(box_el.get("ytl")),
                "xbr":      float(box_el.get("xbr")),
                "ybr":      float(box_el.get("ybr")),
                "rotation": float(box_el.get("rotation", 0)),
            })
        data[fname] = boxes
    return data


def draw_rotated_box(ax, box: dict):
    """Draw one rotated bounding box on a matplotlib Axes."""
    xtl, ytl = box["xtl"], box["ytl"]
    w = box["xbr"] - xtl
    h = box["ybr"] - ytl
    angle = box["rotation"]          # degrees, CVAT convention
    color = LABEL_COLORS.get(box["label"], "yellow")

    # Centre of the unrotated rectangle
    cx = xtl + w / 2
    cy = ytl + h / 2

    rect = patches.Rectangle(
        (xtl, ytl), w, h,
        linewidth=2, edgecolor=color, facecolor="none",
    )
    # Rotate around the rectangle centre
    t = Affine2D().rotate_deg_around(cx, cy, -angle) + ax.transData
    rect.set_transform(t)
    ax.add_patch(rect)

    # Label text (placed at top‑left corner, unrotated for readability)
    ax.text(
        xtl, ytl - 4, box["label"],
        fontsize=7, color=color,
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"),
    )


# ── Main visualisation ────────────────────────────────────────────
def visualize(n_images: int = 16, seed: int = 42):
    random.seed(seed)
    annotations = parse_annotations(ANNOTATIONS)

    # Split into annotated / unannotated
    annotated   = [f for f, boxes in annotations.items() if boxes]
    unannotated = [f for f, boxes in annotations.items() if not boxes]

    # Sample: mostly annotated, a few without annotations
    n_ann = min(n_images - 2, len(annotated))
    n_no  = min(2, len(unannotated))
    sample = random.sample(annotated, n_ann) + random.sample(unannotated, n_no)
    random.shuffle(sample)

    ncols = 4
    nrows = int(np.ceil(len(sample) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows))
    axes = axes.flatten()

    for idx, fname in enumerate(sample):
        ax = axes[idx]
        img = Image.open(IMAGES_DIR / fname)
        ax.imshow(img)

        boxes = annotations.get(fname, [])
        for box in boxes:
            draw_rotated_box(ax, box)

        n_rip   = sum(1 for b in boxes if b["label"] == "rip_current")
        n_doubt = sum(1 for b in boxes if b["label"] == "doubt")
        title = fname.replace(".png", "")
        if boxes:
            title += f"\nrip={n_rip}  doubt={n_doubt}"
        else:
            title += "\n(no annotations)"
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    # Hide unused subplots
    for idx in range(len(sample), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(
        f"RipAID v1.0.0  —  {len(annotations)} images, "
        f"{sum(len(b) for b in annotations.values())} boxes  "
        f"(rip_current: red, doubt: green)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path = Path(__file__).parent / "dataset_preview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.show()


if __name__ == "__main__":
    visualize()
