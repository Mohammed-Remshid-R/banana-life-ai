#!/usr/bin/env python
"""
Test script to verify the Colab fine-tuned ripeness checkpoint loads correctly.

This script MUST pass before running the time-series evaluation.
"""

import sys
from pathlib import Path

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ripeness.model import load_model, count_parameters


def main():
    print("=" * 60)
    print("RIPENESS CHECKPOINT TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    MODEL_PATH = PROJECT_ROOT / "models" / "ripeness" / "best_model.pt"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nDevice: {DEVICE}")
    print(f"Model:  {MODEL_PATH}")

    if not MODEL_PATH.exists():
        print(f"\n❌ ERROR: Model not found at {MODEL_PATH}")
        return 1

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    try:
        model = load_model(
            checkpoint_path=str(MODEL_PATH),
            num_classes=4,
            device=DEVICE,
        )
    except RuntimeError as e:
        print(f"\n❌ CHECKPOINT TEST FAILED: {e}")
        return 1

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    params = count_parameters(model)

    print("\nParameters:")
    print(f"  Total:     {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Frozen:    {params['frozen']:,}")

    # --------------------------------------------------------
    # Test forward pass
    # --------------------------------------------------------

    dummy = torch.randn(2, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        features = model.get_features(dummy)
        output = model(dummy)

    print(f"\nFeature shape: {features.shape}")
    print(f"Output shape:  {output.shape}")

    assert features.shape == (2, 512), f"Expected (2, 512), got {features.shape}"
    assert output.shape == (2, 4), f"Expected (2, 4), got {output.shape}"

    # --------------------------------------------------------
    # Test class names
    # --------------------------------------------------------

    print(f"\nClass names: {model.CLASS_NAMES}")
    assert model.CLASS_NAMES == ["overripe", "ripe", "rotten", "unripe"]

    # --------------------------------------------------------
    # Success
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("✅ CHECKPOINT TEST PASSED")
    print("=" * 60)
    print("\nThe fine-tuned ripeness model loads correctly.")
    print("You can now run the time-series evaluation.")

    return 0


if __name__ == "__main__":
    sys.exit(main())