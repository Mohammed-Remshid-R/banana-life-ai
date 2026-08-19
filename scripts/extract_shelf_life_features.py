#!/usr/bin/env python
"""
Feature extraction script for shelf-life prediction.
Extracts ResNet18 features and ripeness probabilities from cropped banana images
using a pretrained ripeness classification model.
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ripeness.model import BananaRipenessModel, load_model
from src.shelf_life.utils import project_root, load_json, save_json


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG_PATH = PROJECT_ROOT / "configs" / "shelf_life_config.json"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "shelf_life" / "metadata.csv"
CROPS_DIR = PROJECT_ROOT / "data" / "interim" / "shelf_life" / "crops"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "shelf_life" / "features"

# Load config
with open(CONFIG_PATH, 'r') as f:
    import yaml
    config = yaml.safe_load(f)

RIPENESS_MODEL_PATH = PROJECT_ROOT / config["feature_extraction"]["ripeness_model"]
USE_RIPENESS_PROBS = config["feature_extraction"]["use_ripeness_probabilities"]
USE_RESNET_FEATURES = config["feature_extraction"]["use_resnet_features"]
IMAGE_SIZE = config["data"]["image_size"]

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ============================================================
# TRANSFORMS
# ============================================================

# Standard ImageNet normalization for ResNet
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ============================================================
# LOAD RIPENESS MODEL
# ============================================================

print(f"Loading ripeness model from: {RIPENESS_MODEL_PATH}")

# The ripeness model has 4 classes (based on the ripeness classification task)
ripeness_model = load_model(
    checkpoint_path=str(RIPENESS_MODEL_PATH),
    num_classes=4,
    device=DEVICE
)
ripeness_model.eval()

print("Ripeness model loaded successfully")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(image_path: Path) -> dict:
    """Extract features from a single cropped image."""
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        results = {}
        
        with torch.no_grad():
            # Extract ResNet features (512-dim)
            if USE_RESNET_FEATURES:
                features = ripeness_model.get_features(tensor)
                features = features.cpu().numpy().flatten()
                results['resnet_features'] = features
            
            # Extract ripeness class probabilities (4 classes)
            if USE_RIPENESS_PROBS:
                logits = ripeness_model(tensor)
                probs = F.softmax(logits, dim=1).cpu().numpy().flatten()
                results['ripeness_probs'] = probs
        
        return results
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def main():
    print("=" * 60)
    print("SHELF-LIFE FEATURE EXTRACTION")
    print("=" * 60)
    
    # Load metadata
    print(f"Loading metadata from: {METADATA_PATH}")
    metadata = pd.read_csv(METADATA_PATH)
    print(f"Total samples: {len(metadata)}")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process each split
    for split in ["train", "valid", "test"]:
        print(f"\nProcessing {split} split...")
        
        split_metadata = metadata[metadata["split"] == split]
        print(f"  Samples: {len(split_metadata)}")
        
        # Storage for features
        all_resnet_features = []
        all_ripeness_probs = []
        all_targets = []
        all_class_names = []
        all_image_names = []
        
        for _, row in tqdm(split_metadata.iterrows(), total=len(split_metadata), desc=f"  {split}"):
            crop_path = PROJECT_ROOT / row["crop_path"]
            
            if not crop_path.exists():
                print(f"  Warning: Crop not found: {crop_path}")
                continue
            
            features = extract_features(crop_path)
            
            if features is None:
                continue
            
            if USE_RESNET_FEATURES:
                all_resnet_features.append(features['resnet_features'])
            
            if USE_RIPENESS_PROBS:
                all_ripeness_probs.append(features['ripeness_probs'])
            
            all_targets.append(row["target_value"])
            all_class_names.append(row["class_name"])
            all_image_names.append(row["image_path"])
        
        # Save features for this split
        split_output_dir = OUTPUT_DIR / split
        split_output_dir.mkdir(parents=True, exist_ok=True)
        
        if USE_RESNET_FEATURES and all_resnet_features:
            resnet_features = np.array(all_resnet_features)
            np.save(split_output_dir / "resnet_features.npy", resnet_features)
            print(f"  Saved ResNet features: {resnet_features.shape}")
        
        if USE_RIPENESS_PROBS and all_ripeness_probs:
            ripeness_probs = np.array(all_ripeness_probs)
            np.save(split_output_dir / "ripeness_probs.npy", ripeness_probs)
            print(f"  Saved ripeness probs: {ripeness_probs.shape}")
        
        # Save targets and metadata
        targets = np.array(all_targets)
        np.save(split_output_dir / "targets.npy", targets)
        
        # Save class names and image names as JSON
        with open(split_output_dir / "class_names.json", 'w') as f:
            json.dump(all_class_names, f)
        
        with open(split_output_dir / "image_names.json", 'w') as f:
            json.dump(all_image_names, f)
        
        print(f"  Saved targets: {targets.shape}")
    
    # Create combined feature info
    feature_info = {
        "resnet_feature_dim": 512 if USE_RESNET_FEATURES else 0,
        "ripeness_num_classes": 4 if USE_RIPENESS_PROBS else 0,
        "use_resnet_features": USE_RESNET_FEATURES,
        "use_ripeness_probs": USE_RIPENESS_PROBS,
        "image_size": IMAGE_SIZE,
        "ripeness_model": str(RIPENESS_MODEL_PATH),
        "splits": {
            "train": len(metadata[metadata["split"] == "train"]),
            "valid": len(metadata[metadata["split"] == "valid"]),
            "test": len(metadata[metadata["split"] == "test"])
        }
    }
    
    with open(OUTPUT_DIR / "feature_info.json", 'w') as f:
        json.dump(feature_info, f, indent=2)
    
    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"Features saved to: {OUTPUT_DIR}")
    print(f"Feature info: {OUTPUT_DIR / 'feature_info.json'}")


if __name__ == "__main__":
    main()