"""
Utility functions for the Banana Life AI shelf-life pipeline.
"""

from pathlib import Path
import json

def project_root():
    """
    Return the project root directory.
    """

    return Path(__file__).resolve().parents[2]

def load_json(path):
    """
    Load a JSON file.
    """

    path = Path(path)

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)

def save_json(data, path):
    """
    Save data as JSON.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )