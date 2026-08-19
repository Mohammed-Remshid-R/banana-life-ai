"""
Dataset utilities for the Banana Shelf-Life dataset.
"""

from pathlib import Path
import csv

from PIL import Image

class ShelfLifeSample:

    def __init__(
        self,
        image_path,
        label_path,
        class_id,
        target_value,
        bbox=None
    ):

        self.image_path = Path(image_path)

        self.label_path = Path(label_path)

        self.class_id = int(class_id)

        self.target_value = float(
            target_value
        )

        self.bbox = bbox

    def to_dict(self):

        return {
            "image_path": str(
                self.image_path
            ),

            "label_path": str(
                self.label_path
            ),

            "class_id": self.class_id,

            "target_value": self.target_value,

            "bbox_x_center": (
                self.bbox[0]
                if self.bbox
                else None
            ),

            "bbox_y_center": (
                self.bbox[1]
                if self.bbox
                else None
            ),

            "bbox_width": (
                self.bbox[2]
                if self.bbox
                else None
            ),

            "bbox_height": (
                self.bbox[3]
                if self.bbox
                else None
            )
        }

def read_yolo_label(label_path):
    """
    Read the first valid YOLO annotation.

    YOLO format:

        class_id
        x_center
        y_center
        width
        height

    All coordinates are normalized to 0-1.
    """

    label_path = Path(label_path)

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

    first = lines[0].split()

    if len(first) != 5:

        return None

    try:

        class_id = int(
            first[0]
        )

        x_center = float(
            first[1]
        )

        y_center = float(
            first[2]
        )

        width = float(
            first[3]
        )

        height = float(
            first[4]
        )

    except ValueError:

        return None

    return {
        "class_id": class_id,
        "bbox": (
            x_center,
            y_center,
            width,
            height
        )
    }

def crop_yolo_bbox(
    image,
    bbox,
    padding=0.10
):
    """
    Crop a YOLO bounding box from an image.

    A small padding is added around the banana.
    """

    x_center, y_center, width, height = bbox

    image_width, image_height = image.size

    x_center *= image_width
    y_center *= image_height

    width *= image_width
    height *= image_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2

    x2 = x_center + width / 2
    y2 = y_center + height / 2

    # Padding
    pad_x = width * padding
    pad_y = height * padding

    x1 -= pad_x
    y1 -= pad_y
    x2 += pad_x
    y2 += pad_y

    # Keep inside image
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))

    x2 = min(
        image_width,
        int(x2)
    )

    y2 = min(
        image_height,
        int(y2)
    )

    return image.crop(
        (x1, y1, x2, y2)
    )

def save_metadata(samples, output_path):

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "image_path",
        "label_path",
        "class_id",
        "target_value",
        "bbox_x_center",
        "bbox_y_center",
        "bbox_width",
        "bbox_height"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for sample in samples:

            writer.writerow(
                sample.to_dict()
            )