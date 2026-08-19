"""
Evaluate the fine-tuned Banana Ripeness ResNet18 model.

Model:
    models/ripeness/best_model.pt

Dataset:
    data/processed/ripeness/test

Classes:
    overripe
    ripe
    rotten
    unripe
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "ripeness" / "best_model.pt"

TEST_DIR = PROJECT_ROOT / "data" / "processed" / "ripeness" / "test"

METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "artifacts" / "plots"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 32

CLASS_NAMES = [
    "overripe",
    "ripe",
    "rotten",
    "unripe",
]


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("BANANA RIPENESS MODEL EVALUATION")
print("=" * 70)

print(f"\nDevice: {DEVICE}")
print(f"Model:  {MODEL_PATH}")
print(f"Test:   {TEST_DIR}")


# ============================================================
# CHECK PATHS
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nModel not found:\n{MODEL_PATH}\n"
        "Make sure best_model.pt is inside models/ripeness/"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"\nTest dataset not found:\n{TEST_DIR}"
    )


# ============================================================
# TRANSFORMS
# ============================================================

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============================================================
# DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    root=str(TEST_DIR),
    transform=test_transform
)

print("\nDataset information:")
print(f"  Number of test images: {len(test_dataset)}")
print(f"  Dataset classes:       {test_dataset.classes}")
print(f"  Class mapping:         {test_dataset.class_to_idx}")


# Verify class order
expected_mapping = {
    "overripe": 0,
    "ripe": 1,
    "rotten": 2,
    "unripe": 3,
}

if test_dataset.class_to_idx != expected_mapping:
    print("\n⚠ WARNING:")
    print("The ImageFolder class mapping is different from expected.")
    print("Actual:", test_dataset.class_to_idx)
    print("Expected:", expected_mapping)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# CREATE RESNET18 WITH BOTTLENECK CLASSIFIER
# ============================================================

print("\nCreating ResNet18 with bottleneck classifier...")

model = models.resnet18(weights=None)

# Replace fc with a bottleneck + classifier to match checkpoint architecture
# Checkpoint has: classifier.1 (Linear 512->128) and classifier.4 (Linear 128->4)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 128),  # bottleneck: 512 -> 128
    nn.ReLU(inplace=True),
    nn.Dropout(0.5),
    nn.Linear(128, len(CLASS_NAMES))       # classifier: 128 -> 4
)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading fine-tuned checkpoint...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

print("Checkpoint type:", type(checkpoint))


# ------------------------------------------------------------
# Extract state dictionary
# ------------------------------------------------------------

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif "model" in checkpoint and isinstance(
        checkpoint["model"], dict
    ):
        state_dict = checkpoint["model"]

    else:
        # Assume checkpoint itself is state_dict
        state_dict = checkpoint

else:
    raise ValueError(
        "Unsupported checkpoint format."
    )


# ------------------------------------------------------------
# Remove DataParallel prefix and handle backbone/classifier format
# ------------------------------------------------------------

clean_state_dict = {}

for key, value in state_dict.items():

    new_key = key

    # Remove DataParallel prefix
    if new_key.startswith("module."):
        new_key = new_key[len("module."):]

    # Remove backbone prefix
    if new_key.startswith("backbone."):
        new_key = new_key[len("backbone."):]

    # Map classifier to fc Sequential
    # classifier.1 (Linear 512->128) -> fc.0
    # classifier.4 (Linear 128->4) -> fc.3
    if new_key.startswith("classifier."):
        if new_key == "classifier.1.weight":
            new_key = "fc.0.weight"
        elif new_key == "classifier.1.bias":
            new_key = "fc.0.bias"
        elif new_key == "classifier.4.weight":
            new_key = "fc.3.weight"
        elif new_key == "classifier.4.bias":
            new_key = "fc.3.bias"
        else:
            # Skip other classifier layers (like ReLU, Dropout which don't have weights)
            continue

    clean_state_dict[new_key] = value


# ============================================================
# INSPECT FINAL LAYER
# ============================================================

fc_weight_key = None

for key in clean_state_dict.keys():

    if key == "fc.weight":
        fc_weight_key = key
        break


if fc_weight_key is not None:

    output_classes = clean_state_dict[
        fc_weight_key
    ].shape[0]

    print(
        f"\nCheckpoint final layer output classes: "
        f"{output_classes}"
    )

    if output_classes != len(CLASS_NAMES):

        raise ValueError(
            f"\nCheckpoint has {output_classes} output classes, "
            f"but our dataset has {len(CLASS_NAMES)} classes."
        )


# ============================================================
# LOAD MODEL
# ============================================================

missing_keys, unexpected_keys = model.load_state_dict(
    clean_state_dict,
    strict=False
)

print("\nModel loaded.")

if missing_keys:
    print("\nMissing keys:")
    for key in missing_keys:
        print("  ", key)

if unexpected_keys:
    print("\nUnexpected keys:")
    for key in unexpected_keys:
        print("  ", key)


model = model.to(DEVICE)
model.eval()


# ============================================================
# EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("RUNNING TEST EVALUATION")
print("=" * 70)

all_predictions = []
all_targets = []

correct = 0
total = 0

with torch.no_grad():

    for images, targets in test_loader:

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == targets
        ).sum().item()

        total += targets.size(0)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            targets.cpu().numpy()
        )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    all_targets,
    all_predictions
)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        all_targets,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0
    )
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0
    )
)


print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

print(f"\nTest images : {total}")
print(f"Accuracy    : {accuracy * 100:.2f}%")

print("\nWeighted metrics:")
print(f"Precision   : {weighted_precision * 100:.2f}%")
print(f"Recall      : {weighted_recall * 100:.2f}%")
print(f"F1 Score    : {weighted_f1 * 100:.2f}%")


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\nPer-class results:")

for i, class_name in enumerate(CLASS_NAMES):

    print(
        f"\n{class_name.upper()}"
    )

    print(
        f"  Precision: {precision[i] * 100:.2f}%"
    )

    print(
        f"  Recall:    {recall[i] * 100:.2f}%"
    )

    print(
        f"  F1 Score:  {f1[i] * 100:.2f}%"
    )

    print(
        f"  Images:    {support[i]}"
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    all_targets,
    all_predictions,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_targets,
    all_predictions
)

print("\nConfusion matrix:")
print(cm)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SAVE METRICS JSON
# ============================================================

metrics = {
    "model": str(MODEL_PATH),
    "dataset": str(TEST_DIR),
    "test_images": int(total),
    "accuracy": float(accuracy),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "classes": CLASS_NAMES,
    "per_class": {}
}

for i, class_name in enumerate(CLASS_NAMES):

    metrics["per_class"][class_name] = {
        "precision": float(precision[i]),
        "recall": float(recall[i]),
        "f1": float(f1[i]),
        "support": int(support[i])
    }


metrics_path = (
    METRICS_DIR /
    "ripeness_test_metrics.json"
)

with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = (
    REPORTS_DIR /
    "ripeness_classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "BANANA RIPENESS MODEL EVALUATION\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"Test images: {total}\n"
    )

    f.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Weighted Precision: "
        f"{weighted_precision * 100:.2f}%\n"
    )

    f.write(
        f"Weighted Recall: "
        f"{weighted_recall * 100:.2f}%\n"
    )

    f.write(
        f"Weighted F1: "
        f"{weighted_f1 * 100:.2f}%\n\n"
    )

    f.write(
        report
    )


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(8, 7))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Banana Ripeness Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(CLASS_NAMES)
)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            horizontalalignment="center"
        )


plt.ylabel("Actual")
plt.xlabel("Predicted")

plt.tight_layout()

confusion_path = (
    PLOTS_DIR /
    "ripeness_confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PER-CLASS METRICS PLOT
# ============================================================

x = np.arange(len(CLASS_NAMES))

width = 0.25

plt.figure(figsize=(10, 6))

plt.bar(
    x - width,
    precision,
    width,
    label="Precision"
)

plt.bar(
    x,
    recall,
    width,
    label="Recall"
)

plt.bar(
    x + width,
    f1,
    width,
    label="F1"
)

plt.xticks(
    x,
    CLASS_NAMES
)

plt.ylabel("Score")

plt.title(
    "Banana Ripeness Model - Per-Class Metrics"
)

plt.ylim(0, 1)

plt.legend()

plt.tight_layout()

metrics_plot_path = (
    PLOTS_DIR /
    "ripeness_per_class_metrics.png"
)

plt.savefig(
    metrics_plot_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print("\nGenerated files:")

print(
    f"  Metrics : {metrics_path}"
)

print(
    f"  Report  : {report_path}"
)

print(
    f"  Matrix  : {confusion_path}"
)

print(
    f"  Plot    : {metrics_plot_path}"
)

print("\n")