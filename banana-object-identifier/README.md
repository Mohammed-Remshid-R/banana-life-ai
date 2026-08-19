# 🍌 Banana Object Identifier

A standalone banana verification module using a pretrained
PyTorch ResNet18 model trained on ImageNet.

No model training or fine-tuning is required.

## Features

- Pretrained ResNet18
- ImageNet classification
- Banana detection
- Confidence score
- Top-K predictions
- CPU/GPU support
- Standalone architecture

## Project Structure

banana-object-identifier/
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── identifier.py
│   └── predict.py
│
├── test_images/
│   ├── banana/
│   └── not_banana/
│
├── outputs/
│
├── requirements.txt
├── config.py
├── main.py
└── README.md

## Installation

Create a virtual environment:

python -m venv venv

Activate on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Running the GUI

Run:

python main.py

This launches the graphical interface where you can:
- Upload an image
- Take a photo using your webcam
- Check whether the image is a banana

## Output

The system returns:

- Whether the image is a banana
- Banana confidence
- Top ImageNet predictions

## Model

The project uses:

ResNet18

with pretrained ImageNet weights provided by torchvision.

No training is performed.

## Future Integration

After testing, this module can be integrated into the
Banana AI Life Prediction system.

Pipeline:

Image
  ↓
Banana Identifier
  ↓
Banana?
  ↓
Ripeness Model
  ↓
Remaining Life Prediction