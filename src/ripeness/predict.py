"""
Prediction script for banana ripeness classification.
Supports single image, batch, and directory inference.
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

from .model import load_model, BananaRipenessModel
from .dataset import BananaRipenessDataset


class RipenessPredictor:
    """Predictor for banana ripeness classification."""
    
    def __init__(
        self,
        model_path: str,
        class_names: Optional[List[str]] = None,
        device: str = 'cpu',
        image_size: int = 224
    ):
        """
        Args:
            model_path: Path to model checkpoint
            class_names: List of class names (if not in checkpoint)
            device: Device to run inference on
            image_size: Input image size
        """
        self.device = device
        self.image_size = image_size
        
        # Default class names
        if class_names is None:
            class_names = BananaRipenessDataset.CLASS_NAMES
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        # Load model
        self.model = load_model(
            model_path,
            num_classes=self.num_classes,
            device=device
        )
        self.model.eval()
        
        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Predictor initialized with model: {model_path}")
        print(f"Classes: {self.class_names}")
        print(f"Device: {device}")
    
    def predict_image(self, image_path: Union[str, Path]) -> Dict:
        """Predict ripeness for a single image."""
        image_path = Path(image_path)
        
        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            return {
                'image_path': str(image_path),
                'error': f'Failed to load image: {e}',
                'prediction': None,
                'confidence': None,
                'probabilities': None
            }
        
        # Transform
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probs, 1)
        
        pred_class = self.class_names[pred_idx.item()]
        confidence = confidence.item()
        probabilities = probs[0].cpu().numpy().tolist()
        
        return {
            'image_path': str(image_path),
            'prediction': pred_class,
            'confidence': confidence,
            'probabilities': dict(zip(self.class_names, probabilities)),
            'error': None
        }
    
    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[Dict]:
        """Predict ripeness for a batch of images."""
        results = []
        
        # Process in batches for efficiency
        batch_size = 32
        for i in tqdm(range(0, len(image_paths), batch_size), desc='Predicting'):
            batch_paths = image_paths[i:i+batch_size]
            batch_tensors = []
            valid_indices = []
            
            for j, img_path in enumerate(batch_paths):
                try:
                    image = Image.open(img_path).convert('RGB')
                    tensor = self.transform(image)
                    batch_tensors.append(tensor)
                    valid_indices.append(j)
                except Exception as e:
                    results.append({
                        'image_path': str(img_path),
                        'error': f'Failed to load image: {e}',
                        'prediction': None,
                        'confidence': None,
                        'probabilities': None
                    })
            
            if batch_tensors:
                batch_tensor = torch.stack(batch_tensors).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(batch_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    confidences, pred_indices = torch.max(probs, 1)
                
                for k, idx in enumerate(valid_indices):
                    pred_class = self.class_names[pred_indices[k].item()]
                    confidence = confidences[k].item()
                    probabilities = probs[k].cpu().numpy().tolist()
                    
                    results.insert(i + idx, {
                        'image_path': str(batch_paths[idx]),
                        'prediction': pred_class,
                        'confidence': confidence,
                        'probabilities': dict(zip(self.class_names, probabilities)),
                        'error': None
                    })
        
        return results
    
    def predict_directory(
        self,
        dir_path: Union[str, Path],
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'),
        recursive: bool = True
    ) -> List[Dict]:
        """Predict ripeness for all images in a directory."""
        dir_path = Path(dir_path)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")
        
        # Find all images
        image_paths = []
        if recursive:
            for ext in extensions:
                image_paths.extend(dir_path.rglob(f'*{ext}'))
                image_paths.extend(dir_path.rglob(f'*{ext.upper()}'))
        else:
            for ext in extensions:
                image_paths.extend(dir_path.glob(f'*{ext}'))
                image_paths.extend(dir_path.glob(f'*{ext.upper()}'))
        
        print(f"Found {len(image_paths)} images in {dir_path}")
        
        if not image_paths:
            return []
        
        return self.predict_batch(image_paths)
    
    def save_predictions(self, predictions: List[Dict], output_path: Union[str, Path]):
        """Save predictions to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Predictions saved to {output_path}")
    
    def print_predictions(self, predictions: List[Dict], show_probs: bool = False):
        """Print predictions in a formatted way."""
        print("\n" + "=" * 80)
        print("PREDICTIONS")
        print("=" * 80)
        
        for pred in predictions:
            if pred['error']:
                print(f"\n{pred['image_path']}")
                print(f"  ERROR: {pred['error']}")
            else:
                print(f"\n{pred['image_path']}")
                print(f"  Prediction: {pred['prediction']} (confidence: {pred['confidence']:.4f})")
                if show_probs:
                    print("  Probabilities:")
                    for cls, prob in pred['probabilities'].items():
                        print(f"    {cls}: {prob:.4f}")


def main():
    """Main prediction function with CLI."""
    parser = argparse.ArgumentParser(description='Banana Ripeness Prediction')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image, directory, or batch file')
    parser.add_argument('--output', type=str, help='Output JSON file for predictions')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    parser.add_argument('--image-size', type=int, default=224, help='Input image size')
    parser.add_argument('--recursive', action='store_true', help='Recursively search directories')
    parser.add_argument('--show-probs', action='store_true', help='Show all class probabilities')
    
    args = parser.parse_args()
    
    # Device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    # Create predictor
    predictor = RipenessPredictor(
        model_path=args.model,
        device=device,
        image_size=args.image_size
    )
    
    input_path = Path(args.input)
    
    # Determine input type and predict
    if input_path.is_file():
        # Single image
        if input_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            predictions = [predictor.predict_image(input_path)]
        else:
            # Assume it's a text file with image paths
            with open(input_path, 'r') as f:
                image_paths = [line.strip() for line in f if line.strip()]
            predictions = predictor.predict_batch(image_paths)
    elif input_path.is_dir():
        # Directory
        predictions = predictor.predict_directory(input_path, recursive=args.recursive)
    else:
        raise ValueError(f"Input path not found: {input_path}")
    
    # Print results
    predictor.print_predictions(predictions, show_probs=args.show_probs)
    
    # Save if output specified
    if args.output:
        predictor.save_predictions(predictions, args.output)
    
    # Summary
    successful = [p for p in predictions if not p['error']]
    if successful:
        print(f"\n{'='*80}")
        print(f"SUMMARY: {len(successful)}/{len(predictions)} successful predictions")
        print(f"{'='*80}")
        
        # Class distribution
        from collections import Counter
        pred_counts = Counter(p['prediction'] for p in successful)
        print("\nPrediction distribution:")
        for cls, count in pred_counts.most_common():
            print(f"  {cls}: {count}")


if __name__ == "__main__":
    main()