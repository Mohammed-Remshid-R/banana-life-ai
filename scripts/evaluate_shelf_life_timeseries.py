#!/usr/bin/env python
"""
Time-series shelf-life evaluation using the CORRECT pipeline:

1. Load fine-tuned ripeness model (Colab architecture)
2. Extract 512-dim features + 4 ripeness probs = 516 features per image
3. Load shelf-life GradientBoostingRegressor + scaler
4. Predict shelf-life hours for each day
5. Check monotonic decrease per banana
"""

import sys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ripeness.model import load_model as load_ripeness_model
from src.shelf_life.utils import project_root


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RIPENESS_MODEL_PATH = PROJECT_ROOT / "models" / "ripeness" / "best_model.pt"
SHELF_LIFE_MODEL_PATH = PROJECT_ROOT / "models" / "shelf_life" / "best_model.pkl"
SCALER_PATH = PROJECT_ROOT / "models" / "shelf_life" / "scaler.pkl"
TIMESERIES_DIR = PROJECT_ROOT / "data" / "processed" / "timeseries"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ImageNet normalization (matches Colab training)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Class names in correct order (matches Colab)
CLASS_NAMES = ["overripe", "ripe", "rotten", "unripe"]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(ripeness_model, image_path):
    """
    Extract 512-dim ResNet18 features + 4 ripeness probabilities = 516 features.
    """
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    ripeness_model.eval()
    with torch.no_grad():
        # 512-dim features
        features = ripeness_model.get_features(tensor).cpu().numpy().flatten()

        # 4-class probabilities
        logits = ripeness_model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()

    # Concatenate: 512 + 4 = 516
    combined = np.concatenate([features, probs])
    return combined, probs


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("=" * 70)
    print("TIME-SERIES SHELF-LIFE EVALUATION (CORRECTED PIPELINE)")
    print("=" * 70)

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    print(f"\nDevice: {DEVICE}")

    print("\nLoading fine-tuned ripeness model...")
    ripeness_model = load_ripeness_model(
        checkpoint_path=str(RIPENESS_MODEL_PATH),
        num_classes=4,
        device=DEVICE,
    )

    print("Loading shelf-life GradientBoostingRegressor...")
    shelf_life_model = joblib.load(SHELF_LIFE_MODEL_PATH)

    print("Loading scaler...")
    scaler = joblib.load(SCALER_PATH)

    # --------------------------------------------------------
    # Process each banana
    # --------------------------------------------------------

    banana_dirs = sorted([d for d in TIMESERIES_DIR.iterdir() if d.is_dir()])

    print(f"\nFound {len(banana_dirs)} banana directories")

    all_predictions = []
    monotonic_count = 0

    for banana_dir in banana_dirs:
        banana_id = banana_dir.name
        print(f"\n--- {banana_id} ---")

        # Get all day images
        day_files = sorted(banana_dir.glob("Day_*.jpg"))

        if len(day_files) < 2:
            print(f"  Skipping: only {len(day_files)} images")
            continue

        banana_predictions = []
        prev_hours = None

        for day_file in day_files:
            day_num = int(day_file.stem.split("_")[1])

            # Extract features
            features, probs = extract_features(ripeness_model, day_file)

            # Scale features
            features_scaled = scaler.transform(features.reshape(1, -1))

            # Predict shelf-life hours
            pred_hours = shelf_life_model.predict(features_scaled)[0]
            pred_hours = max(0.0, pred_hours)  # No negative hours

            # Get predicted ripeness class
            pred_class_idx = np.argmax(probs)
            pred_class = CLASS_NAMES[pred_class_idx]
            pred_conf = probs[pred_class_idx]

            banana_predictions.append({
                "banana_id": banana_id,
                "day": day_num,
                "image": str(day_file),
                "predicted_hours": float(pred_hours),
                "predicted_class": pred_class,
                "class_confidence": float(pred_conf),
                "ripeness_probs": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
            })

            print(f"  Day {day_num}: {pred_hours:.1f}h | {pred_class} ({pred_conf:.2f})")

            # Check monotonic decrease
            if prev_hours is not None:
                if pred_hours > prev_hours + 1e-6:  # Allow tiny floating point noise
                    print(f"    ⚠️  NON-MONOTONIC: {prev_hours:.1f} → {pred_hours:.1f}")
            prev_hours = pred_hours

        # Check if this banana's predictions are monotonic
        hours_seq = [p["predicted_hours"] for p in banana_predictions]
        is_monotonic = all(hours_seq[i] >= hours_seq[i+1] - 1e-6 for i in range(len(hours_seq)-1))

        if is_monotonic:
            monotonic_count += 1
            print(f"  ✅ Monotonic decrease")
        else:
            print(f"  ❌ NOT monotonic")

        all_predictions.extend(banana_predictions)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total bananas processed: {len(banana_dirs)}")
    print(f"Monotonic bananas:       {monotonic_count} / {len(banana_dirs)}")
    print(f"Monotonic rate:          {monotonic_count/len(banana_dirs)*100:.1f}%")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    # Detailed predictions
    pred_path = OUTPUT_DIR / "timeseries_shelf_life_predictions.json"
    with open(pred_path, "w") as f:
        json.dump(all_predictions, f, indent=2)
    print(f"\nPredictions saved to: {pred_path}")

    # Summary
    summary = {
        "total_bananas": len(banana_dirs),
        "monotonic_bananas": monotonic_count,
        "monotonic_rate": monotonic_count / len(banana_dirs) if banana_dirs else 0,
        "device": DEVICE,
        "ripeness_model": str(RIPENESS_MODEL_PATH),
        "shelf_life_model": str(SHELF_LIFE_MODEL_PATH),
    }
    summary_path = OUTPUT_DIR / "timeseries_shelf_life_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")

    print("\n" + "=" * 70)
    if monotonic_count == len(banana_dirs):
        print("✅ ALL BANANAS SHOW MONOTONIC SHELF-LIFE DECREASE")
    else:
        print(f"⚠️  {len(banana_dirs) - monotonic_count} banana(s) show non-monotonic behavior")
    print("=" * 70)

    return 0 if monotonic_count == len(banana_dirs) else 1


if __name__ == "__main__":
    sys.exit(main())