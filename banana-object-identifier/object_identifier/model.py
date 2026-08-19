"""
Pretrained ResNet18 model loader.

Uses ImageNet pretrained weights.
No training or fine-tuning is performed.
"""

import sys
import torch
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Model:
    """Wrapper around pretrained ResNet18."""

    def __init__(self):

        print("Loading pretrained ResNet18...", file=sys.stderr)

        self.weights = ResNet18_Weights.DEFAULT

        self.model = resnet18(
            weights=self.weights
        )

        self.model.eval()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model = self.model.to(
            self.device
        )

        self.preprocess = (
            self.weights.transforms()
        )

        self.categories = (
            self.weights.meta["categories"]
        )

        print(
            f"Model loaded on: {self.device}",
            file=sys.stderr
        )

    def predict(self, image):
        """
        Run ImageNet classification.

        Args:
            image: PIL Image

        Returns:
            Tensor containing probabilities.
        """

        input_tensor = self.preprocess(
            image
        )

        input_batch = (
            input_tensor
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():

            output = self.model(
                input_batch
            )

        probabilities = (
            torch.nn.functional.softmax(
                output[0],
                dim=0
            )
        )

        return probabilities