"""
BANANA LIFE AI
Local Banana Ripeness Prediction GUI

Features:
    - Upload banana image from local computer
    - Predict ripeness using fine-tuned ResNet18
    - Display prediction confidence
    - Display probability for all classes
    - Select actual class to verify prediction
    - Track testing accuracy
    - Reset testing statistics

Run from project root:

    python scripts/predict_ripeness.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "ripeness"
    / "best_model.pt"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

CLASS_NAMES = [
    "overripe",
    "ripe",
    "rotten",
    "unripe",
]

IMAGE_SIZE = 224


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found:\n\n{MODEL_PATH}"
        )

    # Exact architecture used during fine-tuning
    model = models.resnet18(weights=None)

    model.fc = nn.Sequential(
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 4)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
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

        elif (
            "model" in checkpoint
            and isinstance(checkpoint["model"], dict)
        ):

            state_dict = checkpoint["model"]

        else:

            state_dict = checkpoint

    else:

        raise ValueError(
            "Unsupported model checkpoint format."
        )

    # --------------------------------------------------------
    # Remove module. prefix
    # --------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith("module."):

            new_key = new_key[
                len("module."):]
        
        cleaned_state_dict[new_key] = value

    # --------------------------------------------------------
    # Handle backbone / classifier prefixes
    # --------------------------------------------------------
    # Checkpoint has: classifier.1 (Linear 512->128) and classifier.4 (Linear 128->4)
    # Model fc Sequential: fc.0 (Linear 512->128), fc.1 (ReLU), fc.2 (Dropout), fc.3 (Linear 128->4)
    # So we need: classifier.1 -> fc.0, classifier.4 -> fc.3

    converted_state_dict = {}

    for key, value in cleaned_state_dict.items():

        new_key = key

        if new_key.startswith("backbone."):

            new_key = new_key[
                len("backbone."):
            ]

        if new_key.startswith("classifier."):

            # Map classifier layers to fc Sequential indices
            if new_key == "classifier.1.weight":
                new_key = "fc.0.weight"
            elif new_key == "classifier.1.bias":
                new_key = "fc.0.bias"
            elif new_key == "classifier.4.weight":
                new_key = "fc.3.weight"
            elif new_key == "classifier.4.bias":
                new_key = "fc.3.bias"
            else:
                # Skip other classifier layers (ReLU, Dropout have no weights)
                continue

        converted_state_dict[new_key] = value

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    missing, unexpected = model.load_state_dict(
        converted_state_dict,
        strict=False
    )

    if missing:

        print("Missing keys:")

        for key in missing:
            print("  ", key)

    if unexpected:

        print("Unexpected keys:")

        for key in unexpected:
            print("  ", key)

    model = model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# MAIN APPLICATION
# ============================================================

class BananaRipenessApp:

    def __init__(self, root, model):

        self.root = root

        self.model = model

        self.root.title(
            "Banana Life AI - Ripeness Detector"
        )

        self.root.geometry(
            "900x700"
        )

        self.root.minsize(
            800,
            650
        )

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.total_tests = 0

        self.correct_tests = 0

        self.current_prediction = None

        self.current_confidence = None

        self.current_image = None

        self.current_image_path = None

        # ----------------------------------------------------
        # Build UI
        # ----------------------------------------------------

        self.create_ui()


    # ========================================================
    # UI
    # ========================================================

    def create_ui(self):

        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------

        title = tk.Label(
            self.root,
            text="🍌 Banana Life AI",
            font=("Arial", 26, "bold")
        )

        title.pack(
            pady=(20, 5)
        )

        subtitle = tk.Label(
            self.root,
            text="Banana Ripeness Detection",
            font=("Arial", 15)
        )

        subtitle.pack(
            pady=(0, 15)
        )

        # ----------------------------------------------------
        # Upload button
        # ----------------------------------------------------

        upload_button = tk.Button(
            self.root,
            text="📁 Upload Banana Image",
            command=self.upload_image,
            font=("Arial", 14, "bold"),
            padx=20,
            pady=10
        )

        upload_button.pack(
            pady=10
        )

        # ----------------------------------------------------
        # Image display
        # ----------------------------------------------------

        self.image_label = tk.Label(
            self.root,
            text="No image selected",
            width=60,
            height=15,
            relief="solid"
        )

        self.image_label.pack(
            pady=15
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        self.prediction_label = tk.Label(
            self.root,
            text="Prediction: --",
            font=("Arial", 20, "bold")
        )

        self.prediction_label.pack(
            pady=5
        )

        self.confidence_label = tk.Label(
            self.root,
            text="Confidence: --",
            font=("Arial", 16)
        )

        self.confidence_label.pack(
            pady=5
        )

        # ----------------------------------------------------
        # Probabilities
        # ----------------------------------------------------

        probability_frame = tk.Frame(
            self.root
        )

        probability_frame.pack(
            pady=10
        )

        self.probability_labels = {}

        for class_name in CLASS_NAMES:

            label = tk.Label(
                probability_frame,
                text=(
                    f"{class_name.capitalize():10}: --"
                ),
                font=("Arial", 12),
                anchor="w"
            )

            label.pack(
                anchor="w"
            )

            self.probability_labels[
                class_name
            ] = label

        # ----------------------------------------------------
        # Actual class verification
        # ----------------------------------------------------

        verification_frame = tk.LabelFrame(
            self.root,
            text="Verify Prediction",
            padx=15,
            pady=10
        )

        verification_frame.pack(
            pady=15
        )

        actual_label = tk.Label(
            verification_frame,
            text="Actual ripeness:"
        )

        actual_label.grid(
            row=0,
            column=0,
            padx=5
        )

        self.actual_class = tk.StringVar()

        self.actual_dropdown = ttk.Combobox(
            verification_frame,
            textvariable=self.actual_class,
            values=[
                name.capitalize()
                for name in CLASS_NAMES
            ],
            state="readonly",
            width=15
        )

        self.actual_dropdown.grid(
            row=0,
            column=1,
            padx=5
        )

        verify_button = tk.Button(
            verification_frame,
            text="Check Prediction",
            command=self.verify_prediction
        )

        verify_button.grid(
            row=0,
            column=2,
            padx=5
        )

        # ----------------------------------------------------
        # Verification result
        # ----------------------------------------------------

        self.verification_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 14, "bold")
        )

        self.verification_label.pack(
            pady=5
        )

        # ----------------------------------------------------
        # Accuracy
        # ----------------------------------------------------

        self.accuracy_label = tk.Label(
            self.root,
            text="Testing Accuracy: --",
            font=("Arial", 15, "bold")
        )

        self.accuracy_label.pack(
            pady=5
        )

        # ----------------------------------------------------
        # Reset
        # ----------------------------------------------------

        reset_button = tk.Button(
            self.root,
            text="Reset Testing Statistics",
            command=self.reset_statistics
        )

        reset_button.pack(
            pady=5
        )

        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        device_label = tk.Label(
            self.root,
            text=f"Model device: {DEVICE}",
            font=("Arial", 9)
        )

        device_label.pack(
            side="bottom",
            pady=8
        )


    # ========================================================
    # UPLOAD IMAGE
    # ========================================================

    def upload_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Banana Image",
            filetypes=[
                (
                    "Image files",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                ),
                (
                    "All files",
                    "*.*"
                )
            ]
        )

        if not file_path:

            return

        self.current_image_path = file_path

        try:

            image = Image.open(
                file_path
            ).convert("RGB")

            # ------------------------------------------------
            # Display image
            # ------------------------------------------------

            display_image = image.copy()

            display_image.thumbnail(
                (500, 300)
            )

            photo = ImageTk.PhotoImage(
                display_image
            )

            self.image_label.config(
                image=photo,
                text=""
            )

            self.image_label.image = photo

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            self.predict(image)

        except Exception as e:

            messagebox.showerror(
                "Error",
                f"Could not process image:\n\n{e}"
            )


    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(self, image):

        input_tensor = TRANSFORM(
            image
        ).unsqueeze(0)

        input_tensor = input_tensor.to(
            DEVICE
        )

        with torch.no_grad():

            output = self.model(
                input_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )

            confidence, predicted_index = (
                torch.max(
                    probabilities,
                    dim=1
                )
            )

        predicted_index = (
            predicted_index.item()
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = (
            confidence.item() * 100
        )

        self.current_prediction = (
            predicted_class
        )

        self.current_confidence = (
            confidence
        )

        # ----------------------------------------------------
        # Prediction text
        # ----------------------------------------------------

        self.prediction_label.config(
            text=(
                "Prediction: "
                f"{predicted_class.upper()}"
            )
        )

        self.confidence_label.config(
            text=(
                f"Confidence: "
                f"{confidence:.2f}%"
            )
        )

        # ----------------------------------------------------
        # Class probabilities
        # ----------------------------------------------------

        for index, class_name in enumerate(
            CLASS_NAMES
        ):

            probability = (
                probabilities[0][index].item()
                * 100
            )

            self.probability_labels[
                class_name
            ].config(
                text=(
                    f"{class_name.capitalize():10}: "
                    f"{probability:.2f}%"
                )
            )

        # Reset verification

        self.actual_class.set("")

        self.verification_label.config(
            text=""
        )


    # ========================================================
    # VERIFY PREDICTION
    # ========================================================

    def verify_prediction(self):

        if self.current_prediction is None:

            messagebox.showwarning(
                "No prediction",
                "Please upload a banana image first."
            )

            return

        actual = self.actual_class.get()

        if not actual:

            messagebox.showwarning(
                "Select actual class",
                "Please select the actual ripeness."
            )

            return

        actual = actual.lower()

        self.total_tests += 1

        if (
            actual
            == self.current_prediction
        ):

            self.correct_tests += 1

            self.verification_label.config(
                text="✅ CORRECT PREDICTION",
                fg="green"
            )

        else:

            self.verification_label.config(
                text=(
                    "❌ INCORRECT PREDICTION\n"
                    f"Actual: {actual.upper()}\n"
                    f"Predicted: "
                    f"{self.current_prediction.upper()}"
                ),
                fg="red"
            )

        # ----------------------------------------------------
        # Calculate accuracy
        # ----------------------------------------------------

        accuracy = (
            self.correct_tests
            / self.total_tests
            * 100
        )

        self.accuracy_label.config(
            text=(
                f"Testing Accuracy: "
                f"{accuracy:.2f}% "
                f"({self.correct_tests}/"
                f"{self.total_tests})"
            )
        )


    # ========================================================
    # RESET
    # ========================================================

    def reset_statistics(self):

        self.total_tests = 0

        self.correct_tests = 0

        self.accuracy_label.config(
            text="Testing Accuracy: --"
        )

        self.verification_label.config(
            text=""
        )

        self.actual_class.set("")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("BANANA LIFE AI - RIPENESS DETECTOR")
    print("=" * 60)

    print(
        f"\nLoading model from:\n{MODEL_PATH}"
    )

    print(
        f"\nDevice: {DEVICE}"
    )

    try:

        model = load_model()

    except Exception as e:

        print(
            "\n❌ Failed to load model:"
        )

        print(e)

        return

    print(
        "\n✅ Model loaded successfully."
    )

    print(
        "\nStarting local prediction interface..."
    )

    root = tk.Tk()

    app = BananaRipenessApp(
        root,
        model
    )

    root.mainloop()


if __name__ == "__main__":

    main()