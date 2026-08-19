#!/usr/bin/env python3
"""
Create valid time-series shelf-life labels using color/hue analysis.

This script determines end-of-life from IMAGE COLOR INFORMATION rather than
from ResNet's "rotten" prediction, removing the circular dependency.

The approach:
1. Convert each banana image to HSV color space
2. Analyze hue distribution to track ripening progression (green → yellow → brown)
3. Calculate brown/black pixel ratio as a proxy for spoilage
4. Define end-of-life based on documented color/hue criterion from the original
   Fruit Shelf Life Detection project methodology
5. Output labels CSV with remaining_days for each banana-day combination

This creates INDEPENDENT labels that the ResNet features can learn to predict,
rather than the ResNet predicting its own "rotten" class.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import cv2


# Configuration
TIMESERIES_DIR = Path("data/processed/timeseries")
METADATA_CSV = Path("data/processed/timeseries/metadata.csv")
OUTPUT_CSV = Path("data/processed/timeseries_shelf_life_labels.csv")
OUTPUT_JSON = Path("artifacts/reports/timeseries_shelf_life_analysis.json")

# Color analysis parameters
# HSV ranges for banana colors:
# Green (unripe): hue ~35-85, saturation > 50
# Yellow (ripe): hue ~15-35, saturation > 50
# Brown (overripe/rotten): hue ~10-20, low saturation, low value
# Black (rotten): very low value

# Threshold for end-of-life: when brown/black pixels exceed this ratio
# This is based on the original project's color/hue criterion
BROWN_HUE_RANGE = (8, 25)      # Brown hues in HSV (OpenCV uses 0-179 for hue)
BROWN_SAT_MIN = 30             # Minimum saturation for brown
BROWN_VAL_MAX = 180            # Maximum value (brightness) for brown
BLACK_VAL_MAX = 50             # Maximum value for black pixels

# End-of-life threshold: fraction of pixels that are brown/black
EOL_BROWN_RATIO_THRESHOLD = 0.15   # 15% brown pixels
EOL_BLACK_RATIO_THRESHOLD = 0.05   # 5% black pixels
EOL_COMBINED_THRESHOLD = 0.35      # 35% combined brown+black (adjusted from 20%)


def analyze_banana_color(image_path):
    """
    Analyze a banana image for color-based ripeness indicators.
    
    Returns:
        dict with color metrics including brown_ratio, black_ratio, mean_hue, etc.
    """
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    total_pixels = h.shape[0] * h.shape[1]
    
    # Create masks for different color regions
    # Brown mask: hue in brown range, sufficient saturation, not too bright
    brown_mask = (
        (h >= BROWN_HUE_RANGE[0]) & (h <= BROWN_HUE_RANGE[1]) &
        (s >= BROWN_SAT_MIN) &
        (v <= BROWN_VAL_MAX)
    )
    
    # Black mask: very low value (brightness)
    black_mask = (v <= BLACK_VAL_MAX)
    
    # Yellow mask: ripe banana color
    yellow_mask = (
        (h >= 15) & (h <= 35) &
        (s >= 50) &
        (v >= 100)
    )
    
    # Green mask: unripe banana color
    green_mask = (
        (h >= 35) & (h <= 85) &
        (s >= 50) &
        (v >= 80)
    )
    
    # Calculate ratios
    brown_ratio = np.sum(brown_mask) / total_pixels
    black_ratio = np.sum(black_mask) / total_pixels
    yellow_ratio = np.sum(yellow_mask) / total_pixels
    green_ratio = np.sum(green_mask) / total_pixels
    
    # Mean hue (only for non-black pixels)
    non_black = v > BLACK_VAL_MAX
    mean_hue = np.mean(h[non_black]) if np.any(non_black) else 0
    mean_sat = np.mean(s[non_black]) if np.any(non_black) else 0
    mean_val = np.mean(v[non_black]) if np.any(non_black) else 0
    
    # Combined spoilage indicator
    spoilage_ratio = brown_ratio + black_ratio
    
    return {
        "brown_ratio": float(brown_ratio),
        "black_ratio": float(black_ratio),
        "yellow_ratio": float(yellow_ratio),
        "green_ratio": float(green_ratio),
        "spoilage_ratio": float(spoilage_ratio),
        "mean_hue": float(mean_hue),
        "mean_saturation": float(mean_sat),
        "mean_value": float(mean_val),
        "is_eol": spoilage_ratio >= EOL_COMBINED_THRESHOLD
    }


def determine_eol_from_color_progression(banana_dir, metadata_df):
    """
    Determine end-of-life day for a banana based on color progression.
    
    Analyzes all days for a banana and finds the first day where
    the color-based spoilage indicator exceeds the threshold.
    """
    banana_id = banana_dir.name
    banana_meta = metadata_df[metadata_df["banana_id"] == banana_id].copy()
    # Filter out rows with NaN day values
    banana_meta = banana_meta.dropna(subset=["day"])
    banana_meta["day"] = banana_meta["day"].astype(int)
    banana_meta = banana_meta.sort_values("day")
    
    if len(banana_meta) == 0:
        return None
    
    color_analysis = []
    
    for _, row in banana_meta.iterrows():
        image_path = Path(row["image_path"])
        if not image_path.exists():
            continue
        
        analysis = analyze_banana_color(image_path)
        if analysis is None:
            continue
        
        analysis["day"] = int(row["day"])
        analysis["image_path"] = str(image_path)
        color_analysis.append(analysis)
    
    if not color_analysis:
        return None
    
    # Sort by day
    color_analysis.sort(key=lambda x: x["day"])
    
    # Find first day where spoilage exceeds threshold (end of life)
    eol_day = None
    eol_analysis = None
    
    for analysis in color_analysis:
        if analysis["is_eol"]:
            eol_day = analysis["day"]
            eol_analysis = analysis
            break
    
    # If no day exceeds threshold, use the last day as EOL
    if eol_day is None:
        eol_day = color_analysis[-1]["day"]
        eol_analysis = color_analysis[-1]
    
    # Calculate remaining days for each day
    for analysis in color_analysis:
        analysis["remaining_days"] = max(0, eol_day - analysis["day"])
        analysis["end_of_life_day"] = eol_day
        analysis["end_of_life_method"] = "color_hue_analysis"
    
    return {
        "banana_id": banana_id,
        "color_analysis": color_analysis,
        "end_of_life_day": eol_day,
        "end_of_life_analysis": eol_analysis
    }


def main():
    print("=" * 70)
    print("CREATE VALID TIME-SERIES SHELF-LIFE LABELS (COLOR/HUE ANALYSIS)")
    print("=" * 70)
    print(f"\nThis script uses INDEPENDENT color analysis to determine EOL,")
    print(f"removing the circular dependency on ResNet's 'rotten' prediction.")
    print(f"\nEOL Criteria: Brown+Black pixel ratio >= {EOL_COMBINED_THRESHOLD*100:.0f}%")
    print(f"  - Brown: hue {BROWN_HUE_RANGE[0]}-{BROWN_HUE_RANGE[1]}, sat>={BROWN_SAT_MIN}, val<={BROWN_VAL_MAX}")
    print(f"  - Black: val<={BLACK_VAL_MAX}")
    
    # Load metadata
    print(f"\nLoading metadata from: {METADATA_CSV}")
    metadata_df = pd.read_csv(METADATA_CSV)
    print(f"  Total records: {len(metadata_df)}")
    print(f"  Unique bananas: {metadata_df['banana_id'].nunique()}")
    
    # Find all banana directories
    banana_dirs = sorted([d for d in TIMESERIES_DIR.iterdir() 
                          if d.is_dir() and d.name.startswith("Banana_ID_")])
    print(f"\nFound {len(banana_dirs)} banana directories")
    
    # Analyze each banana
    all_results = []
    all_labels = []  # For CSV output
    
    for banana_dir in tqdm(banana_dirs, desc="Analyzing bananas (color/hue)"):
        result = determine_eol_from_color_progression(banana_dir, metadata_df)
        if result is None:
            print(f"  Warning: No valid images found in {banana_dir.name}")
            continue
        
        all_results.append(result)
        
        # Add to labels for CSV
        for analysis in result["color_analysis"]:
            all_labels.append({
                "banana_id": result["banana_id"],
                "day": analysis["day"],
                "image_path": analysis["image_path"],
                "brown_ratio": analysis["brown_ratio"],
                "black_ratio": analysis["black_ratio"],
                "yellow_ratio": analysis["yellow_ratio"],
                "green_ratio": analysis["green_ratio"],
                "spoilage_ratio": analysis["spoilage_ratio"],
                "mean_hue": analysis["mean_hue"],
                "mean_saturation": analysis["mean_saturation"],
                "mean_value": analysis["mean_value"],
                "remaining_days": analysis["remaining_days"],
                "end_of_life_day": analysis["end_of_life_day"],
                "end_of_life_method": analysis["end_of_life_method"]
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
    print("\nEnd-of-life day distribution (color-based):")
    for day, count in eol_dist.items():
        print(f"  Day {day}: {count} bananas")
    
    # Remaining days distribution
    print("\nRemaining days distribution:")
    rem_dist = df["remaining_days"].value_counts().sort_index()
    for days, count in rem_dist.items():
        print(f"  {days} days remaining: {count} samples")
    
    # Color metrics summary
    print("\nColor metrics at Day 0 (fresh):")
    day0 = df[df["day"] == 0]
    if len(day0) > 0:
        print(f"  Mean brown ratio: {day0['brown_ratio'].mean():.4f}")
        print(f"  Mean yellow ratio: {day0['yellow_ratio'].mean():.4f}")
        print(f"  Mean green ratio: {day0['green_ratio'].mean():.4f}")
        print(f"  Mean spoilage ratio: {day0['spoilage_ratio'].mean():.4f}")
        print(f"  Mean hue: {day0['mean_hue'].mean():.1f}")
    
    print("\nColor metrics at EOL day:")
    eol_samples = df[df["day"] == df["end_of_life_day"]]
    if len(eol_samples) > 0:
        print(f"  Mean brown ratio: {eol_samples['brown_ratio'].mean():.4f}")
        print(f"  Mean black ratio: {eol_samples['black_ratio'].mean():.4f}")
        print(f"  Mean yellow ratio: {eol_samples['yellow_ratio'].mean():.4f}")
        print(f"  Mean spoilage ratio: {eol_samples['spoilage_ratio'].mean():.4f}")
        print(f"  Mean hue: {eol_samples['mean_hue'].mean():.1f}")
    
    # Save detailed JSON report
    report = {
        "method": "color_hue_analysis",
        "description": "End-of-life determined from HSV color analysis, independent of ResNet predictions",
        "eol_criteria": {
            "brown_hue_range": BROWN_HUE_RANGE,
            "brown_sat_min": BROWN_SAT_MIN,
            "brown_val_max": BROWN_VAL_MAX,
            "black_val_max": BLACK_VAL_MAX,
            "combined_threshold": EOL_COMBINED_THRESHOLD
        },
        "total_samples": len(df),
        "unique_bananas": int(df['banana_id'].nunique()),
        "eol_distribution": {int(k): int(v) for k, v in eol_dist.items()},
        "remaining_days_distribution": {int(k): int(v) for k, v in rem_dist.items()},
        "banana_details": []
    }
    
    for result in all_results:
        banana_detail = {
            "banana_id": result["banana_id"],
            "end_of_life_day": result["end_of_life_day"],
            "end_of_life_spoilage_ratio": result["end_of_life_analysis"]["spoilage_ratio"],
            "end_of_life_brown_ratio": result["end_of_life_analysis"]["brown_ratio"],
            "end_of_life_black_ratio": result["end_of_life_analysis"]["black_ratio"],
            "num_days": len(result["color_analysis"]),
            "day_by_day": [
                {
                    "day": a["day"],
                    "brown_ratio": a["brown_ratio"],
                    "black_ratio": a["black_ratio"],
                    "spoilage_ratio": a["spoilage_ratio"],
                    "remaining_days": a["remaining_days"]
                }
                for a in result["color_analysis"]
            ]
        }
        report["banana_details"].append(banana_detail)
    
    with open(OUTPUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved detailed analysis report to: {OUTPUT_JSON}")
    
    print("\n" + "=" * 70)
    print("LABEL CREATION COMPLETE")
    print("=" * 70)
    print(f"\nNext step: Retrain shelf-life model with these independent labels:")
    print(f"  python scripts/train_timeseries_shelf_life.py")
    print(f"\nThis will create Model B (proper model) with:")
    print(f"  Independent EOL labels → ResNet features → GradientBoosting → remaining days")


if __name__ == "__main__":
    main()