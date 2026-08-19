#!/usr/bin/env python
"""
Banana Ripening Time-Series Evaluation

Evaluates the fine-tuned ripeness model on the 36-banana time-series dataset.
Checks if ripeness predictions follow the expected progression:
UNRIPE → RIPE → OVERRIPE → ROTTEN
"""

import sys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ripeness.model import load_model as load_ripeness_model


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RIPENESS_MODEL_PATH = PROJECT_ROOT / "models" / "ripeness" / "best_model.pt"
TIMESERIES_DIR = PROJECT_ROOT / "data" / "processed" / "timeseries"
REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"
OUTPUT_PATH = REPORT_DIR / "ripening_timeseries_evaluation.json"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

# Expected progression order (indices in CLASS_NAMES)
# unripe(3) → ripe(1) → overripe(0) → rotten(2)
EXPECTED_ORDER = [3, 1, 0, 2]  # indices: unripe=3, ripe=1, overripe=0, rotten=2
CLASS_TO_ORDER_IDX = {3: 0, 1: 1, 0: 2, 2: 3}  # maps class_idx to progression position


def get_progression_score(pred_classes):
    """
    Calculate how well the predicted class sequence follows expected ripening order.
    Returns score 0-1 where 1 = perfect progression.
    """
    if len(pred_classes) < 2:
        return 1.0
    
    # Convert class indices to progression positions
    positions = [CLASS_TO_ORDER_IDX.get(c, -1) for c in pred_classes]
    
    # Count non-decreasing transitions (allowing same or forward progression)
    correct_transitions = 0
    total_transitions = 0
    
    for i in range(len(positions) - 1):
        if positions[i] == -1 or positions[i+1] == -1:
            continue
        total_transitions += 1
        if positions[i+1] >= positions[i]:  # Same or forward in progression
            correct_transitions += 1
    
    if total_transitions == 0:
        return 1.0
    
    return correct_transitions / total_transitions


def predict_ripeness(ripeness_model, image_path):
    """Predict ripeness class for a single image."""
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    ripeness_model.eval()
    with torch.no_grad():
        logits = ripeness_model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()
        pred_class_idx = int(np.argmax(probs))
        pred_conf = float(probs[pred_class_idx])
    
    return pred_class_idx, CLASS_NAMES[pred_class_idx], pred_conf, probs


def main():
    print("=" * 70)
    print("BANANA RIPENING TIME-SERIES EVALUATION")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    # Load fine-tuned ripeness model
    print("\nLoading fine-tuned ripeness model...")
    ripeness_model = load_ripeness_model(
        checkpoint_path=str(RIPENESS_MODEL_PATH),
        num_classes=4,
        device=DEVICE,
    )
    print("Model loaded successfully")

    # Get all banana directories
    banana_dirs = sorted([d for d in TIMESERIES_DIR.iterdir() if d.is_dir()])
    print(f"\nBananas found: {len(banana_dirs)}")

    all_results = []
    scores = []

    for banana_dir in banana_dirs:
        banana_id = banana_dir.name
        print(f"\n{banana_id}")
        print("-" * 60)

        # Get all day images sorted by day number
        day_files = sorted(banana_dir.glob("Day_*.jpg"), 
                          key=lambda x: int(x.stem.split("_")[1]))

        if len(day_files) < 2:
            print(f"  Skipping: only {len(day_files)} images")
            continue

        banana_results = []
        pred_classes = []

        for day_file in day_files:
            day_num = int(day_file.stem.split("_")[1])
            
            pred_class_idx, pred_class_name, pred_conf, probs = predict_ripeness(
                ripeness_model, day_file
            )
            
            banana_results.append({
                "day": day_num,
                "image": str(day_file),
                "predicted_class": pred_class_name,
                "predicted_class_idx": pred_class_idx,
                "confidence": pred_conf,
                "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
            })
            
            pred_classes.append(pred_class_idx)
            
            print(f"  Day {day_num}: {pred_class_name.upper():8s}  confidence={pred_conf:.3f}")

        # Calculate progression score
        score = get_progression_score(pred_classes)
        scores.append(score)
        
        print(f"  Progression score: {score:.3f}")

        all_results.append({
            "banana_id": banana_id,
            "num_days": len(day_files),
            "predictions": banana_results,
            "progression_score": score,
        })

    # Summary
    average_score = np.mean(scores) if scores else 0.0
    good_progression = sum(1 for s in scores if s >= 0.75)  # threshold for "good"

    summary = {
        "total_bananas": len(banana_dirs),
        "evaluated_bananas": len(all_results),
        "average_progression_score": float(average_score),
        "good_progression_count": good_progression,
        "good_progression_rate": good_progression / len(all_results) if all_results else 0,
        "device": DEVICE,
        "model_path": str(RIPENESS_MODEL_PATH),
    }

    # ========================================================
    # SAVE
    # ========================================================
    output = {
        "summary": summary,
        "bananas": all_results,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    # ========================================================
    # FINAL
    # ========================================================
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\nAverage progression score: {average_score:.3f}")
    print(f"Good progression: {good_progression}/{len(banana_dirs)}")
    print(f"\nReport:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()