"""
Inspect the Banana Shelf-Life YOLO dataset.

This script does NOT modify the dataset.

It determines:
    - YOLO classes
    - class names from data.yaml
    - image counts
    - label counts
    - bounding boxes
    - target values

Run:

    python scripts/inspect_shelf_life_labels.py
"""

from pathlib import Path
from collections import Counter
import yaml

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "shelf_life"
)

YAML_PATH = (
    DATASET_DIR
    / "data.yaml"
)

# ============================================================
# HEADER
# ============================================================

print("=" * 70)

print(
    "BANANA SHELF-LIFE LABEL INSPECTION"
)

print("=" * 70)

# ============================================================
# LOAD YAML
# ============================================================

if not YAML_PATH.exists():

    raise FileNotFoundError(
        f"\ndata.yaml not found:\n{YAML_PATH}"
    )

with open(
    YAML_PATH,
    "r",
    encoding="utf-8"
) as file:

    data = yaml.safe_load(file)

names = data.get(
    "names",
    {}
)

print("\nDataset:")
print(DATASET_DIR)

print("\nClasses:")

if isinstance(names, dict):

    for class_id, name in names.items():

        print(
            f"  {class_id}: {name}"
        )

else:

    for class_id, name in enumerate(names):

        print(
            f"  {class_id}: {name}"
        )

# ============================================================
# TRAIN DATA
# ============================================================

train_images = (
    DATASET_DIR
    / "train"
    / "images"
)

train_labels = (
    DATASET_DIR
    / "train"
    / "labels"
)

if not train_images.exists():

    raise FileNotFoundError(
        f"\nImages directory not found:\n"
        f"{train_images}"
    )

if not train_labels.exists():

    raise FileNotFoundError(
        f"\nLabels directory not found:\n"
        f"{train_labels}"
    )

images = sorted(
    list(train_images.glob("*.jpg"))
    + list(train_images.glob("*.jpeg"))
    + list(train_images.glob("*.png"))
    + list(train_images.glob("*.webp"))
)

labels = sorted(
    train_labels.glob("*.txt")
)

print("\n" + "=" * 70)

print("TRAIN DATA")

print("=" * 70)

print(
    f"\nImages: {len(images)}"
)

print(
    f"Labels: {len(labels)}"
)

# ============================================================
# INSPECT LABELS
# ============================================================

class_counts = Counter()

bbox_counts = Counter()

target_values = []

for label_path in labels:

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    for line in lines:

        parts = line.split()

        if len(parts) != 5:

            continue

        try:

            class_id = int(
                parts[0]
            )

            x_center = float(
                parts[1]
            )

            y_center = float(
                parts[2]
            )

            width = float(
                parts[3]
            )

            height = float(
                parts[4]
            )

        except ValueError:

            continue

        class_counts[
            class_id
        ] += 1

        bbox_counts[
            label_path.name
        ] += 1

        # Get class name
        if isinstance(names, dict):

            class_name = names.get(
                class_id,
                str(class_id)
            )

        else:

            class_name = names[
                class_id
            ]

        try:

            target = float(
                class_name
            )

            target_values.append(
                target
            )

        except ValueError:

            pass

# ============================================================
# RESULTS
# ============================================================

print("\nClass distribution:")

for class_id in sorted(
    class_counts.keys()
):

    if isinstance(names, dict):

        class_name = names.get(
            class_id,
            str(class_id)
        )

    else:

        class_name = names[
            class_id
        ]

    print(
        f"  Class {class_id}: "
        f"{class_name} "
        f"→ {class_counts[class_id]} images"
    )

print("\nTarget values found:")

for value in sorted(
    set(target_values)
):

    print(
        f"  {value}"
    )

# ============================================================
# TARGET SUMMARY
# ============================================================

if target_values:

    print("\nTarget statistics:")

    print(
        f"  Minimum: {min(target_values)}"
    )

    print(
        f"  Maximum: {max(target_values)}"
    )

    print(
        f"  Unique values: "
        f"{len(set(target_values))}"
    )

# ============================================================
# SAMPLE LABELS
# ============================================================

print("\n" + "=" * 70)

print("SAMPLE LABELS")

print("=" * 70)

shown = 0

for label_path in labels:

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not lines:

        continue

    print(
        f"\n{label_path.name}:"
    )

    for line in lines[:3]:

        print(
            f"  {line}"
        )

    shown += 1

    if shown >= 10:

        break

# ============================================================
# IMPORTANT WARNING
# ============================================================

print("\n" + "=" * 70)

print("INTERPRETATION")
print("=" * 70)

print(
    """
The class names currently appear to be numeric
values such as:

    0.1
    24.0
    48.0
    72.0
    96.0
    120.0

We will NOT assume that these values mean
'remaining shelf life' until the dataset
documentation confirms their meaning.

The next training step depends on this.
"""
)

print("=" * 70)

print(
    "\nINSPECTION COMPLETE"
)