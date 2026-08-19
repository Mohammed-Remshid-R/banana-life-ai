#!/usr/bin/env python3
"""
Analyze time-series ripening progression to determine end-of-life and create shelf-life labels.

This script:
1. Uses the fine-tuned ripeness model to predict ripeness class for each day of each banana
2. Analyzes the visual/ripening progression to determine end-of-life point
3. Creates shelf-life labels (remaining_days) for each banana-day combination
4. Outputs a CSV dataset for training a new shelf-life model

The dataset documentation describes:
- Day 0-2: unripe
- Day 3-5: semi-ripe
- Day 6-7: ripe

But our model predicts the actual visual state. We define end-of-life as when
the banana reaches ROTTEN state (no longer edible).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import json
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from src.ripeness.model import load_model, BananaRipenessModel


# Configuration
TIMESERIES_DIR = Path("data/processed/timeseries")
MODEL_PATH = Path("models/ripeness/best_model.pt")
OUTPUT_CSV = Path("data/processed/timeseries_shelf_life_labels.csv")
OUTPUT_JSON = Path("artifacts/reports/timeseries_shelf_life_analysis.json")

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Class names from model (order matters!)
CLASS_NAMES = ["overripe", "ripe", "rotten", "unripe"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Define ripeness progression order (from fresh to spoiled)
# Lower index = fresher, Higher index = more spoiled
RIPENESS_ORDER = ["unripe", "ripe", "overripe", "rotten"]
RIPENESS_RANK = {name: i for i, name in enumerate(RIPENESS_ORDER)}


def predict_ripeness(model, image_path, device):
    """Predict ripeness class for a single image."""
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_idx].item()
        probs = probabilities[0].cpu().numpy()
    
    predicted_class = CLASS_NAMES[predicted_idx]
    return predicted_class, confidence, probs


def analyze_banana_progression(banana_dir, model, device):
    """
    Analyze a single banana's ripening progression across days.
    Returns the predicted class for each day and the determined end-of-life day.
    """
    day_files = sorted(banana_dir.glob("Day_*.jpg"))
    if not day_files:
        return None
    
    predictions = []
    for day_file in day_files:
        day_num = int(day_file.stem.split("_")[1])
        pred_class, confidence, probs = predict_ripeness(model, day_file, device)
        predictions.append({
            "day": day_num,
            "image_path": str(day_file),
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
            "ripeness_rank": RIPENESS_RANK.get(pred_class, 0)
        })
    
    # Sort by day
    predictions.sort(key=lambda x: x["day"])
    
    # Determine end-of-life: first day where banana is ROTTEN
    # (or OVERRIPE if it never reaches ROTTEN)
    end_of_life_day = None
    end_of_life_class = None
    
    for pred in predictions:
        if pred["predicted_class"] == "rotten":
            end_of_life_day = pred["day"]
            end_of_life_class = "rotten"
            break
    
    # If never rotten, check for overripe
    if end_of_life_day is None:
        for pred in predictions:
            if pred["predicted_class"] == "overripe":
                end_of_life_day = pred["day"]
                end_of_life_class = "overripe"
                break
    
    # If still none, use last day
    if end_of_life_day is None:
        end_of_life_day = predictions[-1]["day"]
        end_of_life_class = predictions[-1]["predicted_class"]
    
    # Calculate remaining days for each day
    for pred in predictions:
        pred["remaining_days"] = max(0, end_of_life_day - pred["day"])
        pred["end_of_life_day"] = end_of_life_day
        pred["end_of_life_class"] = end_of_life_class
    
    return {
        "banana_id": banana_dir.name,
        "predictions": predictions,
        "end_of_life_day": end_of_life_day,
        "end_of_life_class": end_of_life_class,
        "num_days": len(predictions)
    }


def main():
    print("=" * 70)
    print("TIME-SERIES SHELF-LIFE LABEL ANALYSIS")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load fine-tuned ripeness model
    print(f"\nLoading fine-tuned ripeness model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH, device=device)
    print(f"  Classes: {CLASS_NAMES}")
    print(f"  Model loaded successfully")
    
    # Find all banana directories
    banana_dirs = sorted([d for d in TIMESERIES_DIR.iterdir() if d.is_dir() and d.name.startswith("Banana_ID_")])
    print(f"\nFound {len(banana_dirs)} banana directories")
    
    # Analyze each banana
    all_results = []
    all_labels = []  # For CSV output
    
    for banana_dir in tqdm(banana_dirs, desc="Analyzing bananas"):
        result = analyze_banana_progression(banana_dir, model, device)
        if result is None:
            print(f"  Warning: No images found in {banana_dir.name}")
            continue
        
        all_results.append(result)
        
        # Add to labels for CSV
        for pred in result["predictions"]:
            all_labels.append({
                "banana_id": result["banana_id"],
                "day": pred["day"],
                "image_path": pred["image_path"],
                "predicted_class": pred["predicted_class"],
                "confidence": pred["confidence"],
                "remaining_days": pred["remaining_days"],
                "end_of_life_day": pred["end_of_life_day"],
                "end_of_life_class": pred["end_of_life_class"]
            })
    
    # Create DataFrame and save CSV
    df = pd.DataFrame(all_labels)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Saved shelf-life labels to: {OUTPUT_CSV}")
    print(f"   Total samples: {len(df)}")
    print(f"   Unique bananas: {df['banana_id'].nunique()}")
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    # End-of-life distribution
    eol_dist = df.groupby("banana_id")["end_of_life_day"].first().value_counts().sort_index()
    print("\nEnd-of-life day distribution:")
    for day, count in eol_dist.items():
        print(f"  Day {day}: {count} bananas")
    
    eol_class_dist = df.groupby("banana_id")["end_of_life_class"].first().value_counts()
    print("\nEnd-of-life class distribution:")
    for cls, count in eol_class_dist.items():
        print(f"  {cls}: {count} bananas")
    
    # Remaining days distribution
    print("\nRemaining days distribution:")
    rem_dist = df["remaining_days"].value_counts().sort_index()
    for days, count in rem_dist.items():
        print(f"  {days} days remaining: {count} samples")
    
    # Per-banana summary
    print("\nPer-banana summary:")
    for result in all_results:
        banana_id = result["banana_id"]
        eol_day = result["end_of_life_day"]
        eol_class = result["end_of_life_class"]
        preds = [f"Day {p['day']}: {p['predicted_class']}" for p in result["predictions"]]
        print(f"  {banana_id}: EOL=Day {eol_day} ({eol_class}) | {' → '.join(preds)}")
    
    # Save detailed JSON report
    report = {
        "summary": {
            "total_bananas": len(all_results),
            "total_samples": len(df),
            "end_of_life_day_distribution": eol_dist.to_dict(),
            "end_of_life_class_distribution": eol_class_dist.to_dict(),
            "remaining_days_distribution": rem_dist.to_dict(),
            "model_path": str(MODEL_PATH),
            "classes": CLASS_NAMES,
            "ripeness_order": RIPENESS_ORDER
        },
        "bananas": all_results
    }
    
    with open(OUTPUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved detailed report to: {OUTPUT_JSON}")
    
    # Show CSV preview
    print("\n" + "=" * 70)
    print("CSV PREVIEW (first 20 rows)")
    print("=" * 70)
    print(df.head(20).to_string(index=False))
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    
    return df


if __name__ == "__main__":
    main()