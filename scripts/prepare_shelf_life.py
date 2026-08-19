"""
BANANA LIFE AI
Shelf-Life Dataset Preparation

The source dataset contains only a TRAIN split.

This script:
    1. Reads the source train dataset.
    2. Removes invalid/empty annotations.
    3. Creates a stratified train/valid/test split.
    4. Copies images and YOLO labels.
    5. Creates banana crops using YOLO bounding boxes.
    6. Creates metadata.csv.

IMPORTANT:
The numeric class names from data.yaml are preserved as
raw target values. We do not assume their meaning beyond
the values supplied by the dataset.
"""

import sys
import shutil
import random
from pathlib import Path
from collections import defaultdict

import yaml
import csv

from PIL import Image


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


# ============================================================
# SOURCE DATASET
# ============================================================

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Banana Shelf life _150.v1i.yolov8"
)

SOURCE_IMAGES = (
    SOURCE_DIR
    / "train"
    / "images"
)

SOURCE_LABELS = (
    SOURCE_DIR
    / "train"
    / "labels"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "shelf_life"
)

INTERIM_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "shelf_life"
)

CROPS_DIR = (
    INTERIM_DIR
    / "crops"
)


# ============================================================
# SETTINGS
# ============================================================

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}


# ============================================================
# VALIDATE RATIOS
# ============================================================

assert abs(
    TRAIN_RATIO
    + VALID_RATIO
    + TEST_RATIO
    - 1.0
) < 1e-6


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)

print(
    "BANANA SHELF-LIFE DATASET PREPARATION"
)

print("=" * 70)


# ============================================================
# CHECK SOURCE
# ============================================================

if not SOURCE_IMAGES.exists():

    raise FileNotFoundError(
        f"\nSource images directory not found:\n"
        f"{SOURCE_IMAGES}"
    )


if not SOURCE_LABELS.exists():

    raise FileNotFoundError(
        f"\nSource labels directory not found:\n"
        f"{SOURCE_LABELS}"
    )


# ============================================================
# LOAD YAML
# ============================================================

YAML_PATH = (
    SOURCE_DIR
    / "data.yaml"
)

if not YAML_PATH.exists():

    raise FileNotFoundError(
        f"\ndata.yaml not found:\n{YAML_PATH}"
    )


with open(
    YAML_PATH,
    "r",
    encoding="utf-8"
) as file:

    yaml_data = yaml.safe_load(file)


names = yaml_data.get(
    "names",
    {}
)


# Convert YAML class names into dictionary

if isinstance(names, list):

    class_names = {
        index: str(name)
        for index, name in enumerate(names)
    }

else:

    class_names = {
        int(key): str(value)
        for key, value in names.items()
    }


print(
    f"\nLoaded {len(class_names)} classes "
    "from data.yaml:"
)

for class_id, class_name in sorted(
    class_names.items()
):

    print(
        f"  Class {class_id}: "
        f"{class_name}"
    )


# ============================================================
# GET IMAGES
# ============================================================

def get_image_files(directory):

    return sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )


image_files = get_image_files(
    SOURCE_IMAGES
)


print(
    f"\nSource images found: "
    f"{len(image_files)}"
)


# ============================================================
# READ YOLO LABEL
# ============================================================

def read_label(label_path):

    if not label_path.exists():

        return None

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

        return None

    # We expect one banana annotation.
    # Use the first valid annotation.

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

        # Validate normalized coordinates

        values = [
            x_center,
            y_center,
            width,
            height
        ]

        if not all(
            0 <= value <= 1
            for value in values
        ):

            continue

        if class_id not in class_names:

            continue

        return {
            "class_id": class_id,
            "bbox": (
                x_center,
                y_center,
                width,
                height
            )
        }

    return None


# ============================================================
# BUILD VALID SAMPLE LIST
# ============================================================

samples = []

invalid_samples = []


print(
    "\nReading annotations..."
)


for image_path in image_files:

    label_path = (
        SOURCE_LABELS
        / f"{image_path.stem}.txt"
    )

    annotation = read_label(
        label_path
    )

    if annotation is None:

        invalid_samples.append(
            image_path.name
        )

        continue

    class_id = annotation[
        "class_id"
    ]

    raw_target = class_names[
        class_id
    ]

    try:

        target_value = float(
            raw_target
        )

    except ValueError:

        print(
            f"⚠ Non-numeric class name: "
            f"{raw_target}"
        )

        continue

    samples.append(
        {
            "image_path": image_path,
            "label_path": label_path,
            "class_id": class_id,
            "class_name": raw_target,
            "target_value": target_value,
            "bbox": annotation["bbox"]
        }
    )


print(
    f"\nValid samples: "
    f"{len(samples)}"
)

print(
    f"Invalid/empty samples: "
    f"{len(invalid_samples)}"
)


if invalid_samples:

    print(
        "\nExcluded samples:"
    )

    for name in invalid_samples[:10]:

        print(
            f"  {name}"
        )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print(
    "\nClass distribution:"
)

class_distribution = defaultdict(
    list
)

for sample in samples:

    class_distribution[
        sample["class_id"]
    ].append(sample)


for class_id in sorted(
    class_distribution
):

    print(
        f"  {class_names[class_id]}: "
        f"{len(class_distribution[class_id])}"
    )


# ============================================================
# STRATIFIED SPLIT
# ============================================================

print(
    "\nCreating stratified train/valid/test split..."
)

random.seed(
    RANDOM_SEED
)


split_samples = {
    "train": [],
    "valid": [],
    "test": []
}


for class_id, class_samples in (
    class_distribution.items()
):

    random.shuffle(
        class_samples
    )

    total = len(
        class_samples
    )

    train_count = int(
        total * TRAIN_RATIO
    )

    valid_count = int(
        total * VALID_RATIO
    )

    train_samples = (
        class_samples[
            :train_count
        ]
    )

    valid_samples = (
        class_samples[
            train_count:
            train_count
            + valid_count
        ]
    )

    test_samples = (
        class_samples[
            train_count
            + valid_count:
        ]
    )

    split_samples[
        "train"
    ].extend(
        train_samples
    )

    split_samples[
        "valid"
    ].extend(
        valid_samples
    )

    split_samples[
        "test"
    ].extend(
        test_samples
    )


# Shuffle final splits

for split in split_samples:

    random.shuffle(
        split_samples[split]
    )


print(
    f"\nSplit sizes:"
)

for split in [
    "train",
    "valid",
    "test"
]:

    print(
        f"  {split}: "
        f"{len(split_samples[split])}"
    )


# ============================================================
# CREATE DIRECTORIES
# ============================================================

for split in [
    "train",
    "valid",
    "test"
]:

    (
        OUTPUT_DIR
        / split
        / "images"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        OUTPUT_DIR
        / split
        / "labels"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        CROPS_DIR
        / split
    ).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# CROP FUNCTION
# ============================================================

def crop_bbox(
    image,
    bbox,
    padding=0.10,
    target_size=224
):

    x_center, y_center, width, height = bbox

    image_width, image_height = (
        image.size
    )

    x_center *= image_width
    y_center *= image_height

    width *= image_width
    height *= image_height

    x1 = (
        x_center
        - width / 2
    )

    y1 = (
        y_center
        - height / 2
    )

    x2 = (
        x_center
        + width / 2
    )

    y2 = (
        y_center
        + height / 2
    )

    # Add padding

    pad_x = width * padding
    pad_y = height * padding

    x1 -= pad_x
    y1 -= pad_y

    x2 += pad_x
    y2 += pad_y

    # Clamp

    x1 = max(
        0,
        int(x1)
    )

    y1 = max(
        0,
        int(y1)
    )

    x2 = min(
        image_width,
        int(x2)
    )

    y2 = min(
        image_height,
        int(y2)
    )

    crop = image.crop(
        (x1, y1, x2, y2)
    )

    # Resize to target size for feature extraction
    crop = crop.resize(
        (target_size, target_size),
        Image.Resampling.LANCZOS
    )

    return crop


# ============================================================
# PROCESS SPLITS
# ============================================================

metadata_rows = []


for split in [
    "train",
    "valid",
    "test"
]:

    print(
        f"\nProcessing {split}..."
    )

    processed_count = 0

    for index, sample in enumerate(
        split_samples[split]
    ):

        source_image = sample[
            "image_path"
        ]

        source_label = sample[
            "label_path"
        ]

        # ----------------------------------------------------
        # Destination image
        # ----------------------------------------------------

        destination_image = (
            OUTPUT_DIR
            / split
            / "images"
            / source_image.name
        )

        destination_label = (
            OUTPUT_DIR
            / split
            / "labels"
            / source_label.name
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        shutil.copy2(
            source_label,
            destination_label
        )

        # ----------------------------------------------------
        # Create crop
        # ----------------------------------------------------

        try:

            image = Image.open(
                source_image
            ).convert("RGB")

            crop = crop_bbox(
                image,
                sample["bbox"],
                target_size=224
            )

            crop_name = (
                f"{source_image.stem}.jpg"
            )

            crop_path = (
                CROPS_DIR
                / split
                / crop_name
            )

            crop.save(
                crop_path,
                quality=95
            )

        except Exception as error:

            print(
                f"⚠ Failed to crop "
                f"{source_image.name}: "
                f"{error}"
            )

            continue

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        metadata_rows.append(
            {
                "split": split,
                "image_path": str(
                    destination_image.relative_to(
                        PROJECT_ROOT
                    )
                ),
                "crop_path": str(
                    crop_path.relative_to(
                        PROJECT_ROOT
                    )
                ),
                "label_path": str(
                    destination_label.relative_to(
                        PROJECT_ROOT
                    )
                ),
                "class_id": sample[
                    "class_id"
                ],
                "class_name": sample[
                    "class_name"
                ],
                "target_value": sample[
                    "target_value"
                ],
                "bbox_x_center": sample[
                    "bbox"
                ][0],
                "bbox_y_center": sample[
                    "bbox"
                ][1],
                "bbox_width": sample[
                    "bbox"
                ][2],
                "bbox_height": sample[
                    "bbox"
                ][3]
            }
        )

        processed_count += 1

    print(
        f"  Successfully processed: "
        f"{processed_count}"
    )


# ============================================================
# SAVE METADATA
# ============================================================

metadata_path = (
    OUTPUT_DIR
    / "metadata.csv"
)


fieldnames = [
    "split",
    "image_path",
    "crop_path",
    "label_path",
    "class_id",
    "class_name",
    "target_value",
    "bbox_x_center",
    "bbox_y_center",
    "bbox_width",
    "bbox_height"
]


with open(
    metadata_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        metadata_rows
    )


# ============================================================
# SAVE SPLIT SUMMARY
# ============================================================

summary_path = (
    INTERIM_DIR
    / "shelf_life_split_summary.csv"
)


with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(
        file
    )

    writer.writerow(
        [
            "split",
            "class_id",
            "class_name",
            "count"
        ]
    )

    for split in [
        "train",
        "valid",
        "test"
    ]:

        counts = defaultdict(int)

        for sample in split_samples[
            split
        ]:

            counts[
                sample["class_id"]
            ] += 1

        for class_id in sorted(
            class_names
        ):

            writer.writerow(
                [
                    split,
                    class_id,
                    class_names[
                        class_id
                    ],
                    counts[
                        class_id
                    ]
                ]
            )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)

print(
    "SHELF-LIFE DATASET PREPARATION COMPLETE"
)

print("=" * 70)

print(
    f"\nTotal valid samples: "
    f"{len(samples)}"
)

print(
    f"Train: "
    f"{len(split_samples['train'])}"
)

print(
    f"Valid: "
    f"{len(split_samples['valid'])}"
)

print(
    f"Test: "
    f"{len(split_samples['test'])}"
)

print(
    f"\nMetadata:"
)

print(
    metadata_path
)

print(
    f"\nCrops:"
)

print(
    CROPS_DIR
)

print(
    "\nOriginal raw dataset was NOT modified."
)

print(
    "\nNext step:"
)

print(
    "Inspect the generated metadata and crops "
    "before feature extraction."
)