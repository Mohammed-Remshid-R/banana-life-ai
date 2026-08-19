from pathlib import Path
from collections import Counter
import csv
import json
import shutil
import sys


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ------------------------------------------------------------
# Raw datasets
# ------------------------------------------------------------

RIPENESS_RAW = (
    RAW_DIR
    / "Banana Ripeness Classification Dataset"
)

SHELF_LIFE_RAW = (
    RAW_DIR
    / "Banana Shelf life _150.v1i.yolov8"
)

TIMESERIES_RAW = (
    RAW_DIR
    / "banana_ripening_dataset_day0_to_day7"
    / "Image"
)

# ------------------------------------------------------------
# Processed datasets
# ------------------------------------------------------------

RIPENESS_PROCESSED = (
    PROCESSED_DIR / "ripeness"
)

SHELF_LIFE_PROCESSED = (
    PROCESSED_DIR / "shelf_life"
)

TIMESERIES_PROCESSED = (
    PROCESSED_DIR / "timeseries"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "reports"
)

REPORT_PATH = (
    REPORT_DIR
    / "preprocessing_report.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

RIPENESS_SPLITS = [
    "train",
    "valid",
    "test",
]

YOLO_SPLITS = [
    "train",
    "valid",
    "test",
]


# ============================================================
# HELPERS
# ============================================================

def is_image(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower()
        in IMAGE_EXTENSIONS
    )


def recreate_directory(directory: Path):
    """
    Delete an existing processed directory and recreate it.

    IMPORTANT:
    This function is only used inside data/processed.
    Raw data is never modified.
    """

    if directory.exists():
        shutil.rmtree(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


def copy_file(source: Path, destination: Path):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        source,
        destination
    )


# ============================================================
# DATASET 1
# RIPENESS CLASSIFICATION
# ============================================================

def prepare_ripeness_dataset():

    print("\n" + "=" * 70)
    print("PREPARING RIPENESS DATASET")
    print("=" * 70)

    if not RIPENESS_RAW.exists():

        raise FileNotFoundError(
            f"Ripeness dataset not found:\n"
            f"{RIPENESS_RAW}"
        )

    recreate_directory(
        RIPENESS_PROCESSED
    )

    total_images = 0
    class_distribution = Counter()

    report = {
        "source": str(RIPENESS_RAW),
        "destination": str(RIPENESS_PROCESSED),
        "splits": {},
    }

    for split in RIPENESS_SPLITS:

        source_split = (
            RIPENESS_RAW / split
        )

        if not source_split.exists():

            print(
                f"⚠️ Split not found: {split}"
            )

            continue

        destination_split = (
            RIPENESS_PROCESSED / split
        )

        split_count = 0
        split_classes = Counter()

        # Expected structure:
        #
        # train/
        #   ripe/
        #   unripe/
        #   overripe/
        #   rotten/

        for class_dir in sorted(
            source_split.iterdir()
        ):

            if not class_dir.is_dir():
                continue

            class_name = class_dir.name

            images = [
                path
                for path in class_dir.rglob("*")
                if is_image(path)
            ]

            for image_path in images:

                destination = (
                    destination_split
                    / class_name
                    / image_path.name
                )

                copy_file(
                    image_path,
                    destination
                )

                split_count += 1
                split_classes[class_name] += 1
                class_distribution[class_name] += 1

        total_images += split_count

        report["splits"][split] = {
            "image_count": split_count,
            "classes": dict(split_classes),
        }

        print(
            f"{split}: "
            f"{split_count} images"
        )

    report["total_images"] = total_images
    report["class_distribution"] = dict(
        class_distribution
    )

    print(
        f"\nTotal ripeness images copied: "
        f"{total_images}"
    )

    return report


# ============================================================
# DATASET 2
# SHELF-LIFE YOLO
# ============================================================

def prepare_shelf_life_dataset():

    print("\n" + "=" * 70)
    print("PREPARING SHELF-LIFE YOLO DATASET")
    print("=" * 70)

    if not SHELF_LIFE_RAW.exists():

        raise FileNotFoundError(
            f"Shelf-life dataset not found:\n"
            f"{SHELF_LIFE_RAW}"
        )

    recreate_directory(
        SHELF_LIFE_PROCESSED
    )

    total_images = 0
    copied_images = 0
    excluded_images = 0
    class_distribution = Counter()

    excluded_samples = []

    # --------------------------------------------------------
    # Locate actual YOLO splits
    # --------------------------------------------------------

    for split in YOLO_SPLITS:

        source_images = (
            SHELF_LIFE_RAW
            / split
            / "images"
        )

        source_labels = (
            SHELF_LIFE_RAW
            / split
            / "labels"
        )

        if not source_images.exists():

            continue

        destination_images = (
            SHELF_LIFE_PROCESSED
            / split
            / "images"
        )

        destination_labels = (
            SHELF_LIFE_PROCESSED
            / split
            / "labels"
        )

        destination_images.mkdir(
            parents=True,
            exist_ok=True
        )

        destination_labels.mkdir(
            parents=True,
            exist_ok=True
        )

        images = [
            path
            for path in source_images.rglob("*")
            if is_image(path)
        ]

        print(
            f"\n{split}: "
            f"{len(images)} source images"
        )

        for image_path in images:

            total_images += 1

            label_path = (
                source_labels
                / f"{image_path.stem}.txt"
            )

            # ------------------------------------------------
            # Missing label
            # ------------------------------------------------

            if not label_path.exists():

                excluded_images += 1

                excluded_samples.append({
                    "split": split,
                    "image": str(image_path),
                    "reason": "missing_label",
                })

                continue

            # ------------------------------------------------
            # Empty label
            # ------------------------------------------------

            label_content = (
                label_path
                .read_text(
                    encoding="utf-8"
                )
                .strip()
            )

            if not label_content:

                excluded_images += 1

                excluded_samples.append({
                    "split": split,
                    "image": str(image_path),
                    "label": str(label_path),
                    "reason": "empty_label",
                })

                print(
                    "  ⚠️ Excluding empty annotation:"
                )

                print(
                    f"     {image_path.name}"
                )

                continue

            # ------------------------------------------------
            # Validate label rows
            # ------------------------------------------------

            valid_label = True

            for line_number, line in enumerate(
                label_content.splitlines(),
                start=1
            ):

                parts = line.split()

                if len(parts) != 5:

                    valid_label = False

                    excluded_samples.append({
                        "split": split,
                        "image": str(image_path),
                        "label": str(label_path),
                        "reason": (
                            "invalid_label_format"
                        ),
                        "line": line_number,
                    })

                    break

                try:

                    class_id = int(parts[0])

                    coordinates = [
                        float(value)
                        for value in parts[1:]
                    ]

                except ValueError:

                    valid_label = False

                    excluded_samples.append({
                        "split": split,
                        "image": str(image_path),
                        "label": str(label_path),
                        "reason": (
                            "non_numeric_label"
                        ),
                        "line": line_number,
                    })

                    break

                # YOLO normalized coordinates
                if not all(
                    0 <= value <= 1
                    for value in coordinates
                ):

                    valid_label = False

                    excluded_samples.append({
                        "split": split,
                        "image": str(image_path),
                        "label": str(label_path),
                        "reason": (
                            "invalid_coordinates"
                        ),
                        "line": line_number,
                    })

                    break

                class_distribution[class_id] += 1

            if not valid_label:

                excluded_images += 1
                continue

            # ------------------------------------------------
            # Copy valid sample
            # ------------------------------------------------

            copy_file(
                image_path,
                destination_images
                / image_path.name
            )

            copy_file(
                label_path,
                destination_labels
                / label_path.name
            )

            copied_images += 1

        print(
            f"  Valid samples copied: "
            f"{copied_images}"
        )

    # --------------------------------------------------------
    # Copy data.yaml
    # --------------------------------------------------------

    source_yaml = (
        SHELF_LIFE_RAW / "data.yaml"
    )

    if source_yaml.exists():

        destination_yaml = (
            SHELF_LIFE_PROCESSED
            / "data.yaml"
        )

        # We intentionally create our own YAML
        # later rather than blindly copying paths.

    # --------------------------------------------------------
    # Create clean YOLO data.yaml
    # --------------------------------------------------------

    yaml_content = """\
train: train/images
val: valid/images
test: test/images

nc: 6

names:
  - '0.1'
  - '120.0'
  - '24.0'
  - '48.0'
  - '72.0'
  - '96.0'
"""

    (
        SHELF_LIFE_PROCESSED
        / "data.yaml"
    ).write_text(
        yaml_content,
        encoding="utf-8"
    )

    report = {
        "source": str(SHELF_LIFE_RAW),
        "destination": str(
            SHELF_LIFE_PROCESSED
        ),
        "total_source_images": total_images,
        "copied_images": copied_images,
        "excluded_images": excluded_images,
        "class_distribution": {
            str(key): value
            for key, value
            in sorted(
                class_distribution.items()
            )
        },
        "excluded_samples": excluded_samples,
        "classes": [
            "0.1",
            "120.0",
            "24.0",
            "48.0",
            "72.0",
            "96.0",
        ],
    }

    print(
        f"\nSource images: "
        f"{total_images}"
    )

    print(
        f"Copied images: "
        f"{copied_images}"
    )

    print(
        f"Excluded images: "
        f"{excluded_images}"
    )

    return report


# ============================================================
# DATASET 3
# TIME-SERIES
# ============================================================

def prepare_timeseries_dataset():

    print("\n" + "=" * 70)
    print("PREPARING TIME-SERIES DATASET")
    print("=" * 70)

    if not TIMESERIES_RAW.exists():

        raise FileNotFoundError(
            f"Time-series dataset not found:\n"
            f"{TIMESERIES_RAW}"
        )

    recreate_directory(
        TIMESERIES_PROCESSED
    )

    metadata = []

    total_images = 0
    known_day_images = 0
    unknown_images = 0

    banana_summary = {}

    banana_dirs = sorted(
        [
            directory
            for directory
            in TIMESERIES_RAW.iterdir()
            if directory.is_dir()
        ]
    )

    for banana_dir in banana_dirs:

        banana_id = banana_dir.name

        destination_banana = (
            TIMESERIES_PROCESSED
            / banana_id
        )

        destination_banana.mkdir(
            parents=True,
            exist_ok=True
        )

        banana_rows = []

        for image_path in sorted(
            banana_dir.iterdir()
        ):

            if not is_image(image_path):
                continue

            total_images += 1

            filename = image_path.name

            # ------------------------------------------------
            # Determine day from filename
            # ------------------------------------------------

            day = None

            stem = image_path.stem

            if stem.lower().startswith(
                "day_"
            ):

                value = stem[4:]

                if value.isdigit():

                    day = int(value)

            # ------------------------------------------------
            # Copy image
            # ------------------------------------------------

            copy_file(
                image_path,
                destination_banana
                / image_path.name
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            if day is not None:

                known_day_images += 1

                status = "known"

            else:

                unknown_images += 1

                status = "unknown"

            row = {
                "banana_id": banana_id,
                "day": (
                    day
                    if day is not None
                    else ""
                ),
                "image_filename": filename,
                "image_path": str(
                    destination_banana
                    / image_path.name
                ),
                "status": status,
            }

            metadata.append(row)
            banana_rows.append(row)

        banana_summary[banana_id] = {
            "image_count": len(
                banana_rows
            ),
            "known_day_count": sum(
                1
                for row in banana_rows
                if row["status"] == "known"
            ),
            "unknown_day_count": sum(
                1
                for row in banana_rows
                if row["status"] == "unknown"
            ),
        }

    # --------------------------------------------------------
    # Save metadata CSV
    # --------------------------------------------------------

    metadata_path = (
        TIMESERIES_PROCESSED
        / "metadata.csv"
    )

    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "banana_id",
                "day",
                "image_filename",
                "image_path",
                "status",
            ],
        )

        writer.writeheader()

        writer.writerows(metadata)

    # --------------------------------------------------------
    # Save banana summary
    # --------------------------------------------------------

    summary_path = (
        TIMESERIES_PROCESSED
        / "banana_summary.json"
    )

    summary_data = {
        "total_bananas": len(
            banana_dirs
        ),
        "total_images": total_images,
        "known_day_images": known_day_images,
        "unknown_day_images": unknown_images,
        "bananas": banana_summary,
    }

    summary_path.write_text(
        json.dumps(
            summary_data,
            indent=4
        ),
        encoding="utf-8"
    )

    print(
        f"\nBananas processed: "
        f"{len(banana_dirs)}"
    )

    print(
        f"Images processed: "
        f"{total_images}"
    )

    print(
        f"Known Day 0-7 images: "
        f"{known_day_images}"
    )

    print(
        f"Unknown-day images: "
        f"{unknown_images}"
    )

    if unknown_images:

        print(
            "\n⚠️ Unknown-day images "
            "were preserved."
        )

        print(
            "They will NOT be used as "
            "Day 7 until confirmed."
        )

    return summary_data


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("BANANALIFE AI - DATASET PREPARATION")
    print("=" * 70)

    print(
        "\nIMPORTANT:"
    )

    print(
        "Raw datasets will NOT be modified."
    )

    # --------------------------------------------------------
    # Create processed root
    # --------------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Prepare each dataset
    # --------------------------------------------------------

    ripeness_report = (
        prepare_ripeness_dataset()
    )

    shelf_life_report = (
        prepare_shelf_life_dataset()
    )

    timeseries_report = (
        prepare_timeseries_dataset()
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {
        "project": "BananaLife AI",
        "status": "completed",
        "datasets": {
            "ripeness": ripeness_report,
            "shelf_life": shelf_life_report,
            "timeseries": timeseries_report,
        },
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)

    print(
        f"\nProcessed data:"
    )

    print(
        f"  {PROCESSED_DIR}"
    )

    print(
        f"\nReport:"
    )

    print(
        f"  {REPORT_PATH}"
    )

    print(
        "\nNext step:"
    )

    print(
        "Review the processed datasets before "
        "training the models."
    )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print(
            "\n\nProcess cancelled."
        )

        sys.exit(1)

    except Exception as exc:

        print(
            "\n\nERROR:"
        )

        print(exc)

        sys.exit(1)