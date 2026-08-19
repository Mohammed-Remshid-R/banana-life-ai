"""BANANA LIFE AI
Shelf-Life Regression Training

Input:
    512 ResNet18 visual features
    + 4 ripeness probabilities
Total features: 516

Target:
    Shelf-life target value

Models:
    - Linear Regression
    - Random Forest
    - Gradient Boosting
    - XGBoost (if installed)

Run:
    python scripts/train_shelf_life.py
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# PROJECT PATH
# ============================================================
PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)
FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "shelf_life"
    / "features"
)
MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "shelf_life"
)
METRICS_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "metrics"
)
REPORTS_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "reports"
)

# Create output directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD FEATURES
# ============================================================
def load_split_features(split: str):
    """Load features and targets for a given split."""
    split_dir = FEATURE_DIR / split
    
    # Load ResNet features (512-dim)
    resnet_features = np.load(split_dir / "resnet_features.npy")
    
    # Load ripeness probabilities (4-dim)
    ripeness_probs = np.load(split_dir / "ripeness_probs.npy")
    
    # Combine features: 512 + 4 = 516
    X = np.hstack([resnet_features, ripeness_probs])
    
    # Load targets
    y = np.load(split_dir / "targets.npy")
    
    return X, y


print("=" * 60)
print("SHELF-LIFE REGRESSION TRAINING")
print("=" * 60)

# Load all splits
print("\nLoading features...")
X_train, y_train = load_split_features("train")
X_valid, y_valid = load_split_features("valid")
X_test, y_test = load_split_features("test")

print(f"Train: X={X_train.shape}, y={y_train.shape}")
print(f"Valid: X={X_valid.shape}, y={y_valid.shape}")
print(f"Test:  X={X_test.shape}, y={y_test.shape}")

# ============================================================
# FEATURE SCALING
# ============================================================
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
X_test_scaled = scaler.transform(X_test)

# Save scaler
with open(MODEL_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print(f"Scaler saved to: {MODEL_DIR / 'scaler.pkl'}")


# ============================================================
# MODEL DEFINITIONS
# ============================================================
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    ),
}

# Try to add XGBoost if available
try:
    from xgboost import XGBRegressor
    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    print("XGBoost available - added to models")
except ImportError:
    print("XGBoost not installed - skipping")


# ============================================================
# TRAINING & EVALUATION
# ============================================================
def evaluate_model(y_true, y_pred, split_name):
    """Calculate regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "split": split_name,
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2)
    }


results = {}
best_model = None
best_valid_mae = float("inf")

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    # Train
    if name == "LinearRegression":
        model.fit(X_train_scaled, y_train)
        y_train_pred = model.predict(X_train_scaled)
        y_valid_pred = model.predict(X_valid_scaled)
        y_test_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_valid_pred = model.predict(X_valid)
        y_test_pred = model.predict(X_test)
    
    # Evaluate
    train_metrics = evaluate_model(y_train, y_train_pred, "train")
    valid_metrics = evaluate_model(y_valid, y_valid_pred, "valid")
    test_metrics = evaluate_model(y_test, y_test_pred, "test")
    
    results[name] = {
        "train": train_metrics,
        "valid": valid_metrics,
        "test": test_metrics
    }
    
    print(f"  Train: MAE={train_metrics['mae']:.4f}, RMSE={train_metrics['rmse']:.4f}, R²={train_metrics['r2']:.4f}")
    print(f"  Valid: MAE={valid_metrics['mae']:.4f}, RMSE={valid_metrics['rmse']:.4f}, R²={valid_metrics['r2']:.4f}")
    print(f"  Test:  MAE={test_metrics['mae']:.4f}, RMSE={test_metrics['rmse']:.4f}, R²={test_metrics['r2']:.4f}")
    
    # Track best model on validation
    if valid_metrics["mae"] < best_valid_mae:
        best_valid_mae = valid_metrics["mae"]
        best_model = (name, model)
        print(f"  >>> New best model!")


# ============================================================
# SAVE BEST MODEL
# ============================================================
best_name, best_model_obj = best_model
print(f"\n{'=' * 60}")
print(f"BEST MODEL: {best_name} (Valid MAE: {best_valid_mae:.4f})")
print(f"{'=' * 60}")

# Save best model
model_path = MODEL_DIR / "best_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(best_model_obj, f)
print(f"Best model saved to: {model_path}")

# Save all results
results_path = METRICS_DIR / "shelf_life_training_results.json"
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"All results saved to: {results_path}")

# Save best model name
with open(MODEL_DIR / "best_model_name.txt", "w") as f:
    f.write(best_name)


# ============================================================
# DETAILED TEST SET EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("DETAILED TEST SET EVALUATION (Best Model)")
print("=" * 60)

if best_name == "LinearRegression":
    y_test_pred = best_model_obj.predict(X_test_scaled)
else:
    y_test_pred = best_model_obj.predict(X_test)

# Per-class metrics
test_results = []
for target_val in sorted(np.unique(y_test)):
    mask = y_test == target_val
    if mask.sum() > 0:
        class_mae = mean_absolute_error(y_test[mask], y_test_pred[mask])
        class_rmse = np.sqrt(mean_squared_error(y_test[mask], y_test_pred[mask]))
        test_results.append({
            "target_value": float(target_val),
            "n_samples": int(mask.sum()),
            "mae": float(class_mae),
            "rmse": float(class_rmse)
        })
        print(f"  Target {target_val:>6.1f}h: n={mask.sum():>3}, MAE={class_mae:.4f}, RMSE={class_rmse:.4f}")

# Save per-class results
with open(METRICS_DIR / "shelf_life_per_class_test.json", "w") as f:
    json.dump(test_results, f, indent=2)

# Overall test metrics
overall_mae = mean_absolute_error(y_test, y_test_pred)
overall_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
overall_r2 = r2_score(y_test, y_test_pred)

print(f"\n  OVERALL: MAE={overall_mae:.4f}, RMSE={overall_rmse:.4f}, R²={overall_r2:.4f}")

# Save overall test metrics
with open(METRICS_DIR / "shelf_life_test_metrics.json", "w") as f:
    json.dump({
        "model": best_name,
        "mae": float(overall_mae),
        "rmse": float(overall_rmse),
        "r2": float(overall_r2),
        "n_samples": int(len(y_test))
    }, f, indent=2)


# ============================================================
# FEATURE IMPORTANCE (for tree-based models)
# ============================================================
if hasattr(best_model_obj, "feature_importances_"):
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (Top 20)")
    print("=" * 60)
    
    importances = best_model_obj.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    feature_names = [f"resnet_{i}" for i in range(512)] + \
                    [f"ripeness_{i}" for i in range(4)]
    
    for i in range(min(20, len(indices))):
        idx = indices[i]
        print(f"  {feature_names[idx]:>15}: {importances[idx]:.6f}")
    
    # Save feature importances
    importance_dict = {
        feature_names[idx]: float(importances[idx])
        for idx in indices
    }
    with open(METRICS_DIR / "shelf_life_feature_importance.json", "w") as f:
        json.dump(importance_dict, f, indent=2)


print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print(f"Best model: {best_name}")
print(f"Model saved to: {MODEL_DIR}")
print(f"Metrics saved to: {METRICS_DIR}")
print(f"Reports saved to: {REPORTS_DIR}")