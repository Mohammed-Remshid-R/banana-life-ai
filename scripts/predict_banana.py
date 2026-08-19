"""
Banana Life AI
---------------
Interactive UI for banana ripeness and shelf-life prediction.
Also supports CLI mode for API integration.

Run Streamlit UI:
    streamlit run scripts/predict_banana.py

Run CLI mode:
    python scripts/predict_banana.py --image path/to/image.jpg --json
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Streamlit availability flag (set when actually imported in run_streamlit_mode)
STREAMLIT_AVAILABLE = False

# ============================================================
# BANANA OBJECT GATE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

try:
    from banana_object_gate import check_banana
    BANANA_GATE_AVAILABLE = True
except ImportError:
    BANANA_GATE_AVAILABLE = False
    check_banana = None

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RIPENESS_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "ripeness"
    / "best_model.pt"
)

SHELF_LIFE_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "shelf_life"
    / "best_model.pkl"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "shelf_life"
    / "scaler.pkl"
)

# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224

CLASS_NAMES = [
    "overripe",
    "ripe",
    "rotten",
    "unripe",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# CLI ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Banana Life AI - Ripeness and Shelf Life Prediction")
    parser.add_argument("--image", type=str, help="Path to input image file")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    parser.add_argument("--stdin", action="store_true", help="Read image from stdin (for piping)")
    return parser.parse_args()

# ============================================================
# CLI MODE FUNCTIONS
# ============================================================

def load_image_cli(image_path):
    """Load image from file path for CLI mode."""
    try:
        image = Image.open(image_path).convert("RGB")
        return image
    except Exception as e:
        raise ValueError(f"Failed to load image: {e}")

def load_image_stdin():
    """Load image from stdin for CLI mode."""
    try:
        import io
        image_data = sys.stdin.buffer.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        return image
    except Exception as e:
        raise ValueError(f"Failed to load image from stdin: {e}")

def run_cli_mode(args):
    """Run prediction in CLI mode."""
    # Load image
    if args.stdin:
        image = load_image_stdin()
    elif args.image:
        image = load_image_cli(args.image)
    elif args.json and not sys.stdin.isatty():
        # Auto-detect stdin input when --json is provided and no --image given
        image = load_image_stdin()
    else:
        print(json.dumps({"error": "No image provided. Use --image or --stdin"}), file=sys.stderr)
        sys.exit(1)

    # Check models exist
    missing_files = check_models()
    if missing_files:
        result = {"error": "Required model files are missing", "missing_files": missing_files}
        if args.json:
            print(json.dumps(result))
        else:
            print(json.dumps(result), file=sys.stderr)
        sys.exit(1)

    # Banana object gate check
    gate_confidence = 0.0
    gate_says_banana = False

    if BANANA_GATE_AVAILABLE:
        gate_result = check_banana(image)
        gate_confidence = gate_result["confidence"]
        gate_says_banana = gate_result["is_banana"]
        if not gate_says_banana:
            result = {
                "is_banana": False,
                "object_confidence": gate_result["confidence"],
                "object_top_predictions": gate_result.get(
                    "top_predictions",
                    []
                ),
                "error": "Image does not appear to contain a banana"
            }
            if args.json:
                print(json.dumps(result))
            else:
                print(json.dumps(result), file=sys.stderr)
            sys.exit(1)
    else:
        if not args.json:
            print("Warning: Banana object gate not available. Skipping banana detection check.", file=sys.stderr)
        gate_says_banana = True
        gate_confidence = 1.0

    # Load models and predict
    try:
        ripeness_model = load_ripeness_model()
        shelf_model = load_shelf_life_model()
        scaler = load_scaler()

        result = predict(image, ripeness_model, shelf_model, scaler)

        # Format output
        output = {
            "is_banana": True,
            "object_confidence": gate_confidence,
            "object_top_predictions": gate_result.get(
                "top_predictions",
                []
            ),
            "ripeness": result["class"],
            "ripeness_confidence": result["confidence"],
            "probabilities": {
                class_name: float(result["probabilities"][i])
                for i, class_name in enumerate(CLASS_NAMES)
            },
            "remaining_days": round(result["days"], 2)
        }

        if args.json:
            print(json.dumps(output))
        else:
            # Human-readable output
            print(f"Ripeness: {result['class'].upper()} (confidence: {result['confidence']*100:.2f}%)")
            print(f"Remaining shelf life: {result['days']:.2f} days")
            print("Probabilities:")
            for class_name, prob in output["probabilities"].items():
                print(f"  {class_name}: {prob*100:.2f}%")

    except Exception as e:
        result = {"error": f"Prediction failed: {str(e)}"}
        if args.json:
            print(json.dumps(result))
        else:
            print(json.dumps(result), file=sys.stderr)
        sys.exit(1)

    # Explicit success exit
    sys.exit(0)

# ============================================================
# STREAMLIT MODE FUNCTION
# ============================================================

def run_streamlit_mode():
    """Run the Streamlit UI."""
    # Import streamlit only when needed (avoids CLI mode side effects)
    try:
        import streamlit as st
    except ImportError:
        print("Error: Streamlit is not installed. Install with: pip install streamlit", file=sys.stderr)
        sys.exit(1)

    # ============================================================
    # PAGE CONFIGURATION (only for Streamlit mode)
    # ============================================================

    st.set_page_config(
        page_title="Banana Life AI",
        page_icon="🍌",
        layout="centered",
    )

    # ============================================================
    # CUSTOM CSS
    # ============================================================

    st.markdown(
        """
        <style>

        .main {
            background-color: #f7f9f4;
        }

        .title {
            text-align: center;
            font-size: 42px;
            font-weight: 800;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #666666;
            margin-bottom: 30px;
        }

        .result-card {
            padding: 25px;
            border-radius: 18px;
            background: white;
            box-shadow: 0 4px 18px rgba(0,0,0,0.08);
            margin-top: 20px;
        }

        .prediction {
            font-size: 32px;
            font-weight: 800;
            text-align: center;
        }

        .confidence {
            font-size: 20px;
            text-align: center;
            color: #555555;
        }

        .shelf-life {
            font-size: 34px;
            font-weight: 800;
            text-align: center;
        }

        .warning {
            padding: 15px;
            border-radius: 12px;
            background: #fff4d6;
            color: #6b5200;
            margin-top: 20px;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# TRANSFORMS
# ============================================================

TRANSFORM = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    ),
])

# ============================================================
# CREATE RIPENESS MODEL
# ============================================================

def create_ripeness_model():

    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Sequential(
        nn.Linear(
            512,
            128
        ),

        nn.ReLU(
            inplace=True
        ),

        nn.Dropout(
            0.5
        ),

        nn.Linear(
            128,
            4
        )
    )

    return model

# ============================================================
# LOAD RIPENESS MODEL (non-cached for CLI mode)
# ============================================================

def _load_ripeness_model_uncached():

    model = create_ripeness_model()

    checkpoint = torch.load(
        RIPENESS_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # --------------------------------------------------------
    # Extract state dict
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif (
            "model" in checkpoint
            and isinstance(
                checkpoint["model"],
                dict
            )
        ):
            state_dict = checkpoint["model"]

        else:
            state_dict = checkpoint

    else:
        raise ValueError(
            "Unsupported checkpoint format."
        )

    # --------------------------------------------------------
    # Clean checkpoint keys
    # --------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        new_key = key

        # DataParallel prefix
        if new_key.startswith("module."):
            new_key = new_key[7:]

        # Our model wrapper
        if new_key.startswith("backbone."):
            new_key = new_key[9:]

        # Map classifier → fc
        if new_key.startswith("classifier."):

            mapping = {
                "classifier.1.weight":
                    "fc.0.weight",

                "classifier.1.bias":
                    "fc.0.bias",

                "classifier.4.weight":
                    "fc.3.weight",

                "classifier.4.bias":
                    "fc.3.bias",
            }

            if new_key in mapping:
                new_key = mapping[new_key]
            else:
                continue

        cleaned_state_dict[new_key] = value

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    missing, unexpected = model.load_state_dict(
        cleaned_state_dict,
        strict=False
    )

    if missing:
        print("Missing keys:", missing, file=sys.stderr)

    if unexpected:
        print("Unexpected keys:", unexpected, file=sys.stderr)

    model.to(DEVICE)
    model.eval()

    return model

# ============================================================
# LOAD SHELF-LIFE MODEL (non-cached for CLI mode)
# ============================================================

def _load_shelf_life_model_uncached():

    with open(
        SHELF_LIFE_MODEL_PATH,
        "rb"
    ) as f:

        model = pickle.load(f)

    return model

# ============================================================
# LOAD SCALER (non-cached for CLI mode)
# ============================================================

def _load_scaler_uncached():

    with open(
        SCALER_PATH,
        "rb"
    ) as f:

        scaler = pickle.load(f)

    return scaler

# ============================================================
# LOAD RIPENESS MODEL (cached for Streamlit mode)
# ============================================================

if STREAMLIT_AVAILABLE:
    @st.cache_resource
    def load_ripeness_model():
        return _load_ripeness_model_uncached()

    @st.cache_resource
    def load_shelf_life_model():
        return _load_shelf_life_model_uncached()

    @st.cache_resource
    def load_scaler():
        return _load_scaler_uncached()
else:
    # CLI mode - use uncached versions directly
    load_ripeness_model = _load_ripeness_model_uncached
    load_shelf_life_model = _load_shelf_life_model_uncached
    load_scaler = _load_scaler_uncached

# ============================================================
# CHECK MODELS
# ============================================================

def check_models():

    missing = []

    if not RIPENESS_MODEL_PATH.exists():
        missing.append(
            str(RIPENESS_MODEL_PATH)
        )

    if not SHELF_LIFE_MODEL_PATH.exists():
        missing.append(
            str(SHELF_LIFE_MODEL_PATH)
        )

    if not SCALER_PATH.exists():
        missing.append(
            str(SCALER_PATH)
        )

    return missing

# ============================================================
# EXTRACT RESNET FEATURES
# ============================================================

def extract_features(
    model,
    image
):

    image_tensor = TRANSFORM(
        image
    ).unsqueeze(0)

    image_tensor = image_tensor.to(
        DEVICE
    )

    with torch.no_grad():

        # ---------------------------------------------
        # ResNet backbone
        # ---------------------------------------------

        x = model.conv1(
            image_tensor
        )

        x = model.bn1(x)

        x = model.relu(x)

        x = model.maxpool(x)

        x = model.layer1(x)

        x = model.layer2(x)

        x = model.layer3(x)

        x = model.layer4(x)

        x = model.avgpool(x)

        features = torch.flatten(
            x,
            1
        )

        # ---------------------------------------------
        # Ripeness classifier
        # ---------------------------------------------

        logits = model.fc(
            features
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    features = (
        features
        .cpu()
        .numpy()
        .flatten()
    )

    probabilities = (
        probabilities
        .cpu()
        .numpy()
        .flatten()
    )

    return (
        features,
        probabilities
    )

# ============================================================
# PREDICTION
# ============================================================

def predict(
    image,
    ripeness_model,
    shelf_model,
    scaler
):

    features, probabilities = (
        extract_features(
            ripeness_model,
            image
        )
    )

    # --------------------------------------------------------
    # Ripeness
    # --------------------------------------------------------

    predicted_index = int(
        np.argmax(
            probabilities
        )
    )

    predicted_class = (
        CLASS_NAMES[
            predicted_index
        ]
    )

    confidence = float(
        probabilities[
            predicted_index
        ]
    )

    # --------------------------------------------------------
    # Shelf life
    # --------------------------------------------------------

    combined_features = np.concatenate(
        [
            features,
            probabilities
        ]
    ).reshape(
        1,
        -1
    )

    scaled_features = scaler.transform(
        combined_features
    )

    remaining_hours = float(
        shelf_model.predict(
            scaled_features
        )[0]
    )

    # Prevent negative values
    remaining_hours = max(
        0.0,
        remaining_hours
    )

    remaining_days = (
        remaining_hours / 24.0
    )

    return {
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "hours": remaining_hours,
        "days": remaining_days,
    }

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main entry point - handles both CLI and Streamlit modes."""
    args = parse_args()

    # CLI mode: if --json or --image or --stdin is provided
    if args.json or args.image or args.stdin:
        run_cli_mode(args)
        return

    # Streamlit mode (default)
    if not STREAMLIT_AVAILABLE:
        print("Error: Streamlit is not installed. Install with: pip install streamlit", file=sys.stderr)
        sys.exit(1)

    run_streamlit_mode()

def run_streamlit_mode():
    """Run the Streamlit UI."""
    # ============================================================
    # CUSTOM CSS
    # ============================================================

    st.markdown(
        """
        <style>

        .main {
            background-color: #f7f9f4;
        }

        .title {
            text-align: center;
            font-size: 42px;
            font-weight: 800;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #666666;
            margin-bottom: 30px;
        }

        .result-card {
            padding: 25px;
            border-radius: 18px;
            background: white;
            box-shadow: 0 4px 18px rgba(0,0,0,0.08);
            margin-top: 20px;
        }

        .prediction {
            text-align: center;
            font-size: 36px;
            font-weight: 700;
            color: #2e7d32;
        }

        .confidence {
            text-align: center;
            font-size: 16px;
            color: #666666;
            margin-top: 5px;
        }

        .shelf-life {
            text-align: center;
            font-size: 48px;
            font-weight: 800;
            color: #1565c0;
        }

        .warning {
            padding: 15px;
            border-radius: 10px;
            background: #fff3e0;
            color: #e65100;
            font-size: 14px;
            margin-top: 20px;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

    # ============================================================
    # HEADER
    # ============================================================

    st.markdown('<div class="title">🍌 Banana Life AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Ripeness Classification & Shelf-Life Estimation</div>',
        unsafe_allow_html=True,
    )

    # ============================================================
    # MODEL CHECK
    # ============================================================

    missing_files = check_models()

    if missing_files:
        st.error("❌ Required model files are missing:")
        for f in missing_files:
            st.code(str(f))
        st.info(
            "Please ensure the following files exist:\n"
            "- models/ripeness/best_model.pt\n"
            "- models/shelf_life/best_model.pkl\n"
            "- models/shelf_life/scaler.pkl"
        )
        st.stop()

    # ============================================================
    # IMAGE INPUT
    # ============================================================

    st.markdown("### 📸 Upload or Capture Banana Image")

    input_method = st.radio(
        "Choose input method:",
        ["Upload Image", "Take Photo"],
        horizontal=True,
    )

    image = None

    if input_method == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear photo of a banana"
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    else:  # Take Photo
        camera_image = st.camera_input("Take a photo of a banana")
        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")
            st.image(image, caption="Captured Image", use_container_width=True)

    if image is None:
        st.info("Please upload an image or take a photo to continue.")
        st.stop()

    # --------------------------------------------------------
    # Banana Object Gate Check
    # --------------------------------------------------------

    if BANANA_GATE_AVAILABLE:
        with st.spinner("Checking if image contains a banana..."):
            gate_result = check_banana(image)

        if not gate_result["is_banana"]:
            st.error(
                f"❌ The image does not appear to contain a banana "
                f"(confidence: {gate_result['confidence'] * 100:.2f}%). "
                f"Please provide an image of a banana."
            )
            st.stop()
        else:
            st.success(
                f"✅ Banana detected "
                f"(confidence: {gate_result['confidence'] * 100:.2f}%)"
            )
    else:
        st.warning(
            "⚠️ Banana object gate not available. "
            "Skipping banana detection check."
        )

    # --------------------------------------------------------
    # Predict button
    # --------------------------------------------------------

    predict_button = st.button(
        "🔍 Analyze Banana",
        type="primary",
        use_container_width=True
    )

    if predict_button:

        with st.spinner("Analyzing banana..."):

            try:

                ripeness_model = load_ripeness_model()
                shelf_model = load_shelf_life_model()
                scaler = load_scaler()

                result = predict(image, ripeness_model, shelf_model, scaler)

            except Exception as e:

                st.error("Prediction failed.")
                st.exception(e)
                st.stop()

        # ====================================================
        # RESULTS
        # ====================================================

        st.markdown("## 🍌 Prediction Results")

        # ----------------------------------------------------
        # Ripeness result
        # ----------------------------------------------------

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown("### 🌱 Ripeness")
        st.markdown(
            f'<div class="prediction">{result["class"].upper()}</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="confidence">Confidence: {result["confidence"] * 100:.2f}%</div>',
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

        # ----------------------------------------------------
        # Probability chart
        # ----------------------------------------------------

        st.markdown("### 📊 Ripeness Probabilities")

        probability_data = {
            class_name.capitalize(): result["probabilities"][i]
            for i, class_name in enumerate(CLASS_NAMES)
        }

        st.bar_chart(probability_data)

        # ----------------------------------------------------
        # Shelf life
        # ----------------------------------------------------

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown("### ⏳ Estimated Remaining Shelf Life")
        st.markdown(
            f'<div class="shelf-life">{result["days"]:.2f} days</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="confidence">≈ {result["hours"]:.2f} hours</div>',
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

        # ----------------------------------------------------
        # Interpretation
        # ----------------------------------------------------

        days = result["days"]

        if days <= 0.25:
            interpretation = "⚠️ The model estimates very little remaining shelf life."
        elif days <= 1:
            interpretation = "The banana is estimated to have approximately one day or less of remaining shelf life."
        elif days <= 3:
            interpretation = f"The banana is estimated to have approximately {days:.1f} days of remaining shelf life."
        else:
            interpretation = f"The banana is estimated to have approximately {days:.1f} days of remaining shelf life."

        st.info(interpretation)

        # ----------------------------------------------------
        # Important disclaimer
        # ----------------------------------------------------

        st.markdown(
            '<div class="warning">'
            '<b>⚠️ Important:</b><br>'
            'This is an ML estimate and should not '
            'be treated as an exact food-safety '
            'expiry date. Actual shelf life depends '
            'on temperature, humidity, storage '
            'conditions, handling and banana variety.'
            '</div>',
            unsafe_allow_html=True
        )

    # ============================================================
    # FOOTER
    # ============================================================

    st.markdown("---")
    st.caption("Banana Life AI • ResNet18 + GradientBoosting")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"Unhandled exception: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)