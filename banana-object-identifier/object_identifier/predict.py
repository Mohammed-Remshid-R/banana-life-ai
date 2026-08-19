"""
Image prediction interface.
"""

from pathlib import Path

from PIL import Image

from object_identifier.identifier import BananaIdentifier


class ImagePredictor:
    """High-level image prediction interface."""

    def __init__(self):

        self.identifier = (
            BananaIdentifier()
        )

    def predict_image(
        self,
        image_path: str
    ):

        path = Path(image_path)

        if not path.exists():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = (
            Image.open(path)
            .convert("RGB")
        )

        return self.identifier.predict(
            image
        )

    def predict_pil_image(
        self,
        image
    ):

        image = image.convert("RGB")

        return self.identifier.predict(
            image
        )