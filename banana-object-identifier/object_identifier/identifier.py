"""
Banana identification logic.
"""

from typing import Dict, List

import torch

from config import (
    BANANA_CONFIDENCE_THRESHOLD,
    TOP_K
)

from object_identifier.model import ResNet18Model


class BananaIdentifier:
    """Identify whether an image is a banana."""

    def __init__(
        self,
        confidence_threshold=(
            BANANA_CONFIDENCE_THRESHOLD
        ),
        top_k=TOP_K
    ):

        self.model = ResNet18Model()

        self.confidence_threshold = (
            confidence_threshold
        )

        self.top_k = top_k

        self.banana_index = (
            self._find_banana_index()
        )

    def _find_banana_index(self):
        """
        Find the ImageNet class index
        corresponding to banana.
        """

        for index, category in enumerate(
            self.model.categories
        ):

            if category.lower() == "banana":
                return index

        raise RuntimeError(
            "Banana class not found."
        )

    def predict(self, image) -> Dict:
        """
        Predict whether image is banana.
        """

        probabilities = (
            self.model.predict(image)
        )

        top_probabilities, top_indices = (
            torch.topk(
                probabilities,
                self.top_k
            )
        )

        top_predictions: List[Dict] = []

        for probability, index in zip(
            top_probabilities,
            top_indices
        ):

            class_index = index.item()

            confidence = (
                probability.item()
            )

            label = (
                self.model.categories[
                    class_index
                ]
            )

            top_predictions.append(
                {
                    "label": label,
                    "confidence": confidence
                }
            )

        banana_probability = (
            probabilities[
                self.banana_index
            ].item()
        )

        is_banana = (
            banana_probability
            >= self.confidence_threshold
        )

        return {
            "is_banana": is_banana,

            "banana_confidence":
                banana_probability,

            "top_predictions":
                top_predictions
        }


def is_banana(image):
    """
    Check whether the supplied image contains a banana.

    Args:
        image: PIL Image object.

    Returns:
        dict containing:
            is_banana: bool
            confidence: float
    """

    identifier = BananaIdentifier()

    prediction = identifier.predict(image)

    return {
        "is_banana": prediction["is_banana"],
        "confidence": prediction["banana_confidence"],
        "top_predictions": prediction["top_predictions"]
    }