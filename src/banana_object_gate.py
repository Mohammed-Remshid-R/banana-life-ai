"""
Banana Object Gate

Connects banana-object-identifier with Banana Life AI.
"""

import sys
from pathlib import Path
from typing import Dict

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OBJECT_IDENTIFIER_ROOT = (
    PROJECT_ROOT / "banana-object-identifier"
)


def load_object_identifier():

    if not OBJECT_IDENTIFIER_ROOT.exists():

        raise FileNotFoundError(
            "Object identifier directory not found:\n"
            f"{OBJECT_IDENTIFIER_ROOT}"
        )

    root = str(
        OBJECT_IDENTIFIER_ROOT
    )

    if root not in sys.path:
        sys.path.insert(
            0,
            root
        )

    from object_identifier.identifier import (
        is_banana
    )

    return is_banana


def check_banana(
    image: Image.Image
) -> Dict:

    identifier = (
        load_object_identifier()
    )

    result = identifier(
        image
    )

    return {
        "is_banana": bool(
            result["is_banana"]
        ),

        "confidence": float(
            result["confidence"]
        ),

        "top_predictions": result.get(
            "top_predictions",
            []
        )
    }