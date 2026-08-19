"""
Banana Ripeness Model

Architecture matches the model trained in Google Colab:

ResNet18 backbone
      ↓
512-dimensional features
      ↓
Dropout
      ↓
Linear(512 → 128)
      ↓
ReLU
      ↓
Dropout
      ↓
Linear(128 → 4)
"""

import json
from pathlib import Path
from typing import Optional, Dict, List

import torch
import torch.nn as nn
from torchvision import models

class BananaRipenessModel(nn.Module):
    """
    ResNet18-based banana ripeness classifier.

    IMPORTANT:
    This architecture must match the model trained in Colab.
    """

    CLASS_NAMES = [
        "overripe",
        "ripe",
        "rotten",
        "unripe",
    ]

    def __init__(
        self,
        num_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.num_classes = num_classes

        # ----------------------------------------------------
        # ResNet18 backbone
        # ----------------------------------------------------

        base_model = models.resnet18(weights=None)

        self.feature_dim = base_model.fc.in_features

        # Remove the original ImageNet classifier
        base_model.fc = nn.Identity()

        self.backbone = base_model

        # ----------------------------------------------------
        # Banana ripeness classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Dropout(dropout),

            nn.Linear(
                self.feature_dim,
                128
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                num_classes
            )
        )

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        features = self.backbone(x)

        logits = self.classifier(features)

        return logits

    # --------------------------------------------------------
    # Feature extraction
    # --------------------------------------------------------

    def get_features(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract the 512-dimensional ResNet18 features.

        These features are used by the shelf-life model.
        """

        return self.backbone(x)

# ============================================================
# MODEL CREATION
# ============================================================

def create_model(
    num_classes: int = 4,
    dropout: float = 0.3,
    device: str = "cpu",
) -> BananaRipenessModel:

    model = BananaRipenessModel(
        num_classes=num_classes,
        dropout=dropout,
    )

    model = model.to(device)

    return model

# ============================================================
# LOAD FINE-TUNED COLAB MODEL
# ============================================================

def load_model(
    checkpoint_path: str,
    num_classes: int = 4,
    device: str = "cpu",
) -> BananaRipenessModel:
    """
    Load the exact fine-tuned model produced by Colab.

    Expected checkpoint:

        {
            "model_state_dict": ...,
            "class_names": ...,
            "num_classes": 4,
            ...
        }
    """

    print(
        f"Loading fine-tuned ripeness model from:\n"
        f"{checkpoint_path}"
    )

    # --------------------------------------------------------
    # Create EXACT architecture
    # --------------------------------------------------------

    model = create_model(
        num_classes=num_classes,
        dropout=0.3,
        device=device,
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    # --------------------------------------------------------
    # Extract state dictionary
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        else:

            state_dict = checkpoint

    else:

        raise ValueError(
            "Unsupported checkpoint format."
        )

    # --------------------------------------------------------
    # Remove DataParallel prefix if present
    # --------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):

            key = key[len("module."):]

        cleaned_state_dict[key] = value

    # --------------------------------------------------------
    # Load EXACT checkpoint
    # --------------------------------------------------------

    missing_keys, unexpected_keys = (
        model.load_state_dict(
            cleaned_state_dict,
            strict=False,
        )
    )

    print("\nCheckpoint loading result:")

    print(
        f"  Missing keys:    {len(missing_keys)}"
    )

    print(
        f"  Unexpected keys: {len(unexpected_keys)}"
    )

    if missing_keys:

        print("\nMissing keys:")

        for key in missing_keys:

            print(
                f"  {key}"
            )

    if unexpected_keys:

        print("\nUnexpected keys:")

        for key in unexpected_keys:

            print(
                f"  {key}"
            )

    # --------------------------------------------------------
    # Important validation
    # --------------------------------------------------------

    if missing_keys or unexpected_keys:

        raise RuntimeError(
            "\nThe checkpoint does NOT exactly match "
            "the Colab architecture.\n"
            "Do not continue until this is fixed."
        )

    # --------------------------------------------------------
    # Evaluation mode
    # --------------------------------------------------------

    model.eval()

    print(
        "\n✅ Fine-tuned ripeness model loaded successfully."
    )

    # --------------------------------------------------------
    # Check checkpoint metadata
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "class_names" in checkpoint:

            print(
                f"  Classes: "
                f"{checkpoint['class_names']}"
            )

        if "architecture" in checkpoint:

            print(
                f"  Architecture: "
                f"{checkpoint['architecture']}"
            )

        if "model_type" in checkpoint:

            print(
                f"  Model type: "
                f"{checkpoint['model_type']}"
            )

    return model

# ============================================================
# SAVE MODEL
# ============================================================

def save_model(
    model: BananaRipenessModel,
    checkpoint_path: str,
    epoch: int = 0,
    optimizer=None,
    scheduler=None,
    metrics: Optional[Dict] = None,
    class_names: Optional[List[str]] = None,
):
    """
    Save a BananaRipenessModel checkpoint.
    This function is kept for compatibility with the existing
    training pipeline.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "feature_dim": model.feature_dim,
        "architecture": "resnet18",
        "model_type": "banana_ripeness",
        "class_names": class_names
            if class_names is not None
            else BananaRipenessModel.CLASS_NAMES,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if metrics is not None:
        checkpoint["metrics"] = metrics
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    print(
        f"Model saved to:\n"
        f"{checkpoint_path}"
    )

# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(
    model: nn.Module
) -> Dict[str, int]:

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }

# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(
        __file__
    ).resolve().parents[2]

    MODEL_PATH = (
        PROJECT_ROOT
        / "models"
        / "ripeness"
        / "best_model.pt"
    )

    DEVICE = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("BANANA RIPENESS MODEL TEST")
    print("=" * 60)

    print(
        f"\nDevice: {DEVICE}"
    )

    print(
        f"Model: {MODEL_PATH}"
    )

    model = load_model(
        checkpoint_path=str(MODEL_PATH),
        num_classes=4,
        device=DEVICE,
    )

    params = count_parameters(model)

    print("\nParameters:")

    print(
        f"  Total:     {params['total']:,}"
    )

    print(
        f"  Trainable: {params['trainable']:,}"
    )

    print(
        f"  Frozen:    {params['frozen']:,}"
    )

    # --------------------------------------------------------
    # Test forward pass
    # --------------------------------------------------------

    dummy = torch.randn(
        2,
        3,
        224,
        224,
    ).to(DEVICE)

    with torch.no_grad():

        features = model.get_features(
            dummy
        )

        output = model(
            dummy
        )

    print(
        f"\nFeature shape: {features.shape}"
    )

    print(
        f"Output shape:  {output.shape}"
    )

    assert features.shape == (
        2,
        512,
    )

    assert output.shape == (
        2,
        4,
    )

    print(
        "\n✅ MODEL TEST PASSED"
    )
    print(f"Model saved to {checkpoint_path}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable and total parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': frozen_params
    }


if __name__ == "__main__":
    # Test model creation
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test with custom pretrained path
    pretrained_path = r"c:\Users\ACER\Desktop\Git\banana-life-ai\models\pretrained\banana_ripeness_resnet18.pt"
    
    model = create_model(
        num_classes=4,
        pretrained=True,
        freeze_backbone=False,
        pretrained_path=pretrained_path,
        device=device
    )
    
    params = count_parameters(model)
    print(f"Parameters: {params}")
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(x)
    print(f"Output shape: {output.shape}")