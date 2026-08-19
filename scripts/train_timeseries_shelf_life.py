#!/usr/bin/env python3
"""
Train shelf-life model on time-series data with banana-level splits.

This script:
1. Loads the time-series shelf-life labels created by analyze_timeseries_shelf_life.py
2. Extracts features using the fine-tuned ripeness model (512 features + 4 probs = 516)
3. Splits data by banana_id (not by image) to prevent data leakage
4. Trains a GradientBoostingRegressor on the time-series data
5. Evaluates on held-out bananas
6. Saves the model and scaler

Banana-level splits:
- TRAIN: Bananas 001-025 (25 bananas)
- VALIDATION: Bananas 026-030 (5 bananas)  
- TEST: Bananas 031-036 (6 bananas)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.ripeness.model import load_model, BananaRipenessModel


# Configuration
LABELS_CSV = Path("data/processed/timeseries_shelf_life_labels.csv")
MODEL_PATH = Path("models/ripeness/best_model.pt")
OUTPUT_MODEL = Path("models/shelf_life/timeseries_gb_model.pkl")
OUTPUT_SCALER = Path("models/shelf_life/timeseries_scaler.pkl")
OUTPUT_REPORT = Path("artifacts/reports/timeseries_shelf_life_training.json")
OUTPUT_PREDICTIONS = Path("artifacts/predictions/timeseries_shelf_life_predictions.csv")

# Banana-level splits (by banana_id number)
TRAIN_BANANAS = [f"Banana_ID_{i:03d}" for i in range(1, 26)]      # 001-025
VAL_BANANAS = [f"Banana_ID_{i:03d}" for i in range(26, 31)]       # 026-030
TEST_BANANAS = [f"Banana_ID_{i:03d}" for i in range(31, 37)]      # 031-036

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_features_for_dataset(df, model, device):
    """Extract 516-dim features (512 ResNet + 4 ripeness probs) for all images in dataframe."""
    features_list = []
    targets_list = []
    metadata_list = []
    
    model.eval()
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        image_path = row["image_path"]
        remaining_days = row["remaining_days"]
        banana_id = row["banana_id"]
        day = row["day"]
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Extract features using the feature extractor
        with torch.no_grad():
            # Get backbone features (512-dim) and ripeness probabilities (4-dim)
            backbone_features = model.backbone(image_tensor)
            backbone_features = torch.flatten(backbone_features, 1)  # [1, 512]
            
            # Get ripeness probabilities
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)  # [1, 4]
            
            # Combine: 512 + 4 = 516 features
            combined_features = torch.cat([backbone_features, probs], dim=1)  # [1, 516]
        
        features_list.append(combined_features.cpu().numpy().flatten())
        targets_list.append(remaining_days)
        metadata_list.append({
            "banana_id": banana_id,
            "day": day,
            "image_path": image_path,
            "remaining_days": remaining_days
        })
    
    X = np.array(features_list)
    y = np.array(targets_list)
    
    return X, y, metadata_list


def main():
    print("=" * 70)
    print("TIME-SERIES SHELF-LIFE MODEL TRAINING (BANANA-LEVEL SPLITS)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    
    # Load labels
    print(f"\nLoading labels from: {LABELS_CSV}")
    df = pd.read_csv(LABELS_CSV)
    print(f"  Total samples: {len(df)}")
    print(f"  Unique bananas: {df['banana_id'].nunique()}")
    print(f"  Remaining days range: {df['remaining_days'].min()} - {df['remaining_days'].max()}")
    
    # Load fine-tuned ripeness model
    print(f"\nLoading fine-tuned ripeness model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH, device=DEVICE)
    print("  Model loaded successfully")
    
    # Split by banana_id
    train_df = df[df["banana_id"].isin(TRAIN_BANANAS)]
    val_df = df[df["banana_id"].isin(VAL_BANANAS)]
    test_df = df[df["banana_id"].isin(TEST_BANANAS)]
    
    print(f"\nBanana-level splits:")
    print(f"  TRAIN: {len(TRAIN_BANANAS)} bananas, {len(train_df)} samples")
    print(f"  VAL:   {len(VAL_BANANAS)} bananas, {len(val_df)} samples")
    print(f"  TEST:  {len(TEST_BANANAS)} bananas, {len(test_df)} samples")
    
    # Extract features for each split
    print("\nExtracting features for TRAIN set...")
    X_train, y_train, train_meta = extract_features_for_dataset(train_df, model, DEVICE)
    
    print("\nExtracting features for VAL set...")
    X_val, y_val, val_meta = extract_features_for_dataset(val_df, model, DEVICE)
    
    print("\nExtracting features for TEST set...")
    X_test, y_test, test_meta = extract_features_for_dataset(test_df, model, DEVICE)
    
    print(f"\nFeature shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_val:   {X_val.shape}")
    print(f"  X_test:  {X_test.shape}")
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train GradientBoostingRegressor
    print("\nTraining GradientBoostingRegressor...")
    gb_model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=42,
        verbose=1
    )
    
    gb_model.fit(X_train_scaled, y_train)
    print("  Training complete")
    
    # Evaluate on all splits
    def evaluate_split(X, y, split_name):
        preds = gb_model.predict(X)
        mae = mean_absolute_error(y, preds)
        rmse = np.sqrt(mean_squared_error(y, preds))
        r2 = r2_score(y, preds)
        print(f"\n  {split_name} Metrics:")
        print(f"    MAE:  {mae:.4f} days")
        print(f"    RMSE: {rmse:.4f} days")
        print(f"    R²:   {r2:.4f}")
        return preds, mae, rmse, r2
    
    train_preds, train_mae, train_rmse, train_r2 = evaluate_split(X_train_scaled, y_train, "TRAIN")
    val_preds, val_mae, val_rmse, val_r2 = evaluate_split(X_val_scaled, y_val, "VAL")
    test_preds, test_mae, test_rmse, test_r2 = evaluate_split(X_test_scaled, y_test, "TEST")
    
    # Save model and scaler
    print(f"\nSaving model to: {OUTPUT_MODEL}")
    joblib.dump(gb_model, OUTPUT_MODEL)
    
    print(f"Saving scaler to: {OUTPUT_SCALER}")
    joblib.dump(scaler, OUTPUT_SCALER)
    
    # Save predictions for analysis
    all_preds = np.concatenate([train_preds, val_preds, test_preds])
    all_targets = np.concatenate([y_train, y_val, y_test])
    all_meta = train_meta + val_meta + test_meta
    
    pred_df = pd.DataFrame(all_meta)
    pred_df["predicted_days"] = all_preds
    pred_df["actual_days"] = all_targets
    pred_df["error"] = pred_df["predicted_days"] - pred_df["actual_days"]
    pred_df["abs_error"] = np.abs(pred_df["error"])
    pred_df["split"] = ["train"] * len(train_meta) + ["val"] * len(val_meta) + ["test"] * len(test_meta)
    
    pred_df.to_csv(OUTPUT_PREDICTIONS, index=False)
    print(f"Saved predictions to: {OUTPUT_PREDICTIONS}")
    
    # Per-banana analysis on TEST set
    print("\n" + "=" * 70)
    print("PER-BANANA ANALYSIS (TEST SET)")
    print("=" * 70)
    
    test_pred_df = pred_df[pred_df["split"] == "test"]
    for banana_id in TEST_BANANAS:
        banana_data = test_pred_df[test_pred_df["banana_id"] == banana_id].sort_values("day")
        if len(banana_data) == 0:
            continue
        print(f"\n  {banana_id}:")
        for _, row in banana_data.iterrows():
            print(f"    Day {row['day']}: actual={row['actual_days']:.1f}, pred={row['predicted_days']:.1f}, error={row['error']:.1f}")
        
        # Check monotonicity
        pred_values = banana_data["predicted_days"].values
        is_monotonic = all(pred_values[i] >= pred_values[i+1] for i in range(len(pred_values)-1))
        print(f"    Monotonic: {'✅' if is_monotonic else '❌'}")
    
    # Save training report
    report = {
        "model_type": "GradientBoostingRegressor",
        "feature_dim": 516,
        "feature_composition": "512 ResNet18 backbone + 4 ripeness probabilities",
        "ripeness_model": str(MODEL_PATH),
        "splits": {
            "train_bananas": TRAIN_BANANAS,
            "val_bananas": VAL_BANANAS,
            "test_bananas": TEST_BANANAS,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df)
        },
        "hyperparameters": {
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 5,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "subsample": 0.8,
            "random_state": 42
        },
        "metrics": {
            "train": {"mae": float(train_mae), "rmse": float(train_rmse), "r2": float(train_r2)},
            "val": {"mae": float(val_mae), "rmse": float(val_rmse), "r2": float(val_r2)},
            "test": {"mae": float(test_mae), "rmse": float(test_rmse), "r2": float(test_r2)}
        },
        "model_path": str(OUTPUT_MODEL),
        "scaler_path": str(OUTPUT_SCALER),
        "predictions_path": str(OUTPUT_PREDICTIONS)
    }
    
    with open(OUTPUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved training report to: {OUTPUT_REPORT}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Test MAE:  {test_mae:.4f} days")
    print(f"Test RMSE: {test_rmse:.4f} days")
    print(f"Test R²:   {test_r2:.4f}")


if __name__ == "__main__":
    main()