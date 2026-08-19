#!/usr/bin/env python3
"""
Inspect the pretrained banana ripeness ResNet18 model checkpoint.
Determines the checkpoint format and final layer dimensions.
"""

import torch
import torch.nn as nn
from torchvision import models

def inspect_checkpoint(checkpoint_path):
    """Load and inspect the pretrained model checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    print("\n" + "="*60)
    print("CHECKPOINT KEYS:")
    print("="*60)
    if isinstance(checkpoint, dict):
        for key in checkpoint.keys():
            print(f"  {key}")
            if isinstance(checkpoint[key], torch.Tensor):
                print(f"    Shape: {checkpoint[key].shape}")
            elif isinstance(checkpoint[key], dict):
                print(f"    Dict with keys: {list(checkpoint[key].keys())}")
            else:
                print(f"    Type: {type(checkpoint[key])}")
    else:
        print(f"  Checkpoint is not a dict, type: {type(checkpoint)}")
    
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE INSPECTION:")
    print("="*60)
    
    # Create a ResNet18 model to compare
    model = models.resnet18(weights=None)
    print(f"\nStandard ResNet18 final layer (fc): {model.fc}")
    print(f"Standard ResNet18 fc.in_features: {model.fc.in_features}")
    print(f"Standard ResNet18 fc.out_features: {model.fc.out_features}")
    
    # Try to load state dict into model
    if isinstance(checkpoint, dict):
        # Check if it's a state_dict directly or wrapped
        state_dict = None
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("\nFound 'state_dict' key in checkpoint")
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("\nFound 'model_state_dict' key in checkpoint")
        else:
            state_dict = checkpoint
            print("\nUsing checkpoint directly as state_dict")
        
        # Try loading
        try:
            model.load_state_dict(state_dict, strict=False)
            print("✓ State dict loaded successfully (strict=False)")
        except Exception as e:
            print(f"✗ Failed to load state dict: {e}")
        
        # Inspect final layer
        print(f"\nLoaded model final layer (fc): {model.fc}")
        print(f"Loaded model fc.in_features: {model.fc.in_features}")
        print(f"Loaded model fc.out_features: {model.fc.out_features}")
        
        # Check if final layer matches our 4 classes (overripe, ripe, rotten, unripe)
        if model.fc.out_features == 4:
            print("\n✓ Final layer has 4 output classes - matches ripeness dataset!")
        elif model.fc.out_features == 6:
            print("\n⚠ Final layer has 6 output classes - matches shelf-life dataset!")
        elif model.fc.out_features == 1000:
            print("\n⚠ Final layer has 1000 output classes - ImageNet pretrained!")
        else:
            print(f"\n? Final layer has {model.fc.out_features} output classes")
        
        # Print class names if available
        if 'class_names' in checkpoint:
            print(f"\nClass names in checkpoint: {checkpoint['class_names']}")
        elif 'classes' in checkpoint:
            print(f"\nClasses in checkpoint: {checkpoint['classes']}")
        
        # Print epoch/info if available
        for key in ['epoch', 'best_acc', 'accuracy', 'val_acc']:
            if key in checkpoint:
                print(f"{key}: {checkpoint[key]}")
    
    return checkpoint

if __name__ == "__main__":
    checkpoint_path = r"c:\Users\ACER\Desktop\Git\banana-life-ai\models\pretrained\banana_ripeness_resnet18.pt"
    inspect_checkpoint(checkpoint_path)