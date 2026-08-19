"""
Dataset module for banana ripeness classification.
Handles data loading, transforms, and train/valid/test splits.
"""

import os
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import json


class BananaRipenessDataset(Dataset):
    """Dataset for banana ripeness classification."""
    
    CLASS_NAMES = ['overripe', 'ripe', 'rotten', 'unripe']
    CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        transform: Optional[transforms.Compose] = None,
        image_size: int = 224
    ):
        """
        Args:
            root_dir: Root directory containing train/valid/test subdirectories
            split: One of 'train', 'valid', 'test'
            transform: Optional transform to apply
            image_size: Target image size
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        
        # Default transforms
        if transform is None:
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
        else:
            self.transform = transform
        
        # Load image paths and labels
        self.samples = self._load_samples()
        self.targets = [s[1] for s in self.samples]
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        self._print_class_distribution()
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load all image paths and their corresponding labels."""
        samples = []
        split_dir = self.root_dir / self.split
        
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        
        for class_name in self.CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            class_idx = self.CLASS_TO_IDX[class_name]
            for img_path in class_dir.glob('*.jpg'):
                samples.append((str(img_path), class_idx))
            for img_path in class_dir.glob('*.jpeg'):
                samples.append((str(img_path), class_idx))
            for img_path in class_dir.glob('*.png'):
                samples.append((str(img_path), class_idx))
        
        return samples
    
    def _print_class_distribution(self):
        """Print class distribution for this split."""
        from collections import Counter
        counts = Counter(self.targets)
        print(f"  Class distribution for {self.split}:")
        for class_name in self.CLASS_NAMES:
            idx = self.CLASS_TO_IDX[class_name]
            print(f"    {class_name}: {counts.get(idx, 0)}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (self.image_size, self.image_size), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Calculate class weights for balanced sampling."""
        from collections import Counter
        counts = Counter(self.targets)
        total = len(self.targets)
        weights = []
        for class_name in self.CLASS_NAMES:
            idx = self.CLASS_TO_IDX[class_name]
            count = counts.get(idx, 1)
            weights.append(total / (len(self.CLASS_NAMES) * count))
        return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    use_weighted_sampler: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create train, validation, and test dataloaders.
    
    Returns:
        train_loader, valid_loader, test_loader, class_info
    """
    # Create datasets
    train_dataset = BananaRipenessDataset(data_dir, 'train', image_size=image_size)
    valid_dataset = BananaRipenessDataset(data_dir, 'valid', image_size=image_size)
    test_dataset = BananaRipenessDataset(data_dir, 'test', image_size=image_size)
    
    # Create weighted sampler for training
    train_sampler = None
    shuffle = True
    if use_weighted_sampler:
        class_weights = train_dataset.get_class_weights()
        sample_weights = [class_weights[label] for _, label in train_dataset.samples]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle = False  # Sampler handles shuffling
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    class_info = {
        'class_names': BananaRipenessDataset.CLASS_NAMES,
        'class_to_idx': BananaRipenessDataset.CLASS_TO_IDX,
        'num_classes': len(BananaRipenessDataset.CLASS_NAMES)
    }
    
    return train_loader, valid_loader, test_loader, class_info


if __name__ == "__main__":
    # Test the dataset
    data_dir = r"c:\Users\ACER\Desktop\Git\banana-life-ai\data\processed\ripeness"
    train_loader, valid_loader, test_loader, class_info = get_dataloaders(data_dir, batch_size=4, num_workers=0)
    
    print(f"\nClass info: {class_info}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Valid batches: {len(valid_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test one batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}, Labels: {labels}")
        break