"""
Training script for banana ripeness classification.
Handles training loop, validation, checkpointing, and logging.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from .dataset import get_dataloaders, BananaRipenessDataset
from .model import create_model, save_model, count_parameters


class Trainer:
    """Trainer class for banana ripeness model."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        valid_loader,
        test_loader,
        class_names: list,
        device: str = 'cpu',
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        num_epochs: int = 50,
        patience: int = 10,
        checkpoint_dir: str = 'models/ripeness',
        use_amp: bool = False
    ):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp and device == 'cuda'
        
        # Loss function with class weights
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=learning_rate * 0.01
        )
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Tracking
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        print(f"Trainer initialized on {device}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
        print(f"Mixed precision: {self.use_amp}")
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def validate(self, loader, desc: str = 'Validation') -> Tuple[float, float, Dict]:
        """Validate on given loader."""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(loader, desc=desc, leave=False)
            for images, labels in pbar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * images.size(0)
                
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        epoch_loss = running_loss / len(loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, zero_division=0
        )
        
        metrics = {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'per_class': {
                self.class_names[i]: {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support[i])
                }
                for i in range(len(self.class_names))
            },
            'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist(),
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        return epoch_loss, epoch_acc, metrics
    
    def train(self) -> Dict:
        """Main training loop."""
        print(f"\nStarting training for {self.num_epochs} epochs...")
        print(f"Model parameters: {count_parameters(self.model)}")
        
        start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_metrics = self.validate(self.valid_loader, 'Validation')
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            # Print progress
            print(f"\nEpoch {epoch}/{self.num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"  LR: {current_lr:.2e}")
            
            # Print per-class metrics
            print("  Per-class metrics:")
            for cls_name, metrics in val_metrics['per_class'].items():
                print(f"    {cls_name}: P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")
            
            # Save best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
                
                save_model(
                    self.model,
                    self.checkpoint_dir / 'best_model.pt',
                    epoch=epoch,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    metrics=val_metrics,
                    class_names=self.class_names
                )
                print(f"  ✓ New best model saved! Val Acc: {val_acc:.4f}")
            else:
                self.epochs_no_improve += 1
            
            # Save latest model
            save_model(
                self.model,
                self.checkpoint_dir / 'latest_model.pt',
                epoch=epoch,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metrics=val_metrics,
                class_names=self.class_names
            )
            
            # Early stopping
            if self.epochs_no_improve >= self.patience:
                print(f"\nEarly stopping triggered after {epoch} epochs (no improvement for {self.patience} epochs)")
                break
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.1f}s")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        
        # Load best model for final evaluation
        best_checkpoint = torch.load(self.checkpoint_dir / 'best_model.pt', map_location=self.device)
        self.model.load_state_dict(best_checkpoint['model_state_dict'])
        
        # Final evaluation on test set
        print("\nEvaluating on test set...")
        test_loss, test_acc, test_metrics = self.validate(self.test_loader, 'Test')
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        
        # Save final model
        save_model(
            self.model,
            self.checkpoint_dir / 'final_model.pt',
            epoch=epoch,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            metrics=test_metrics,
            class_names=self.class_names
        )
        
        # Save training history
        self.save_history()
        
        return {
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'test_metrics': test_metrics,
            'history': self.history,
            'total_time': total_time
        }
    
    def save_history(self):
        """Save training history to JSON."""
        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")


def main():
    """Main training function."""
    # Configuration
    config = {
        'data_dir': r'c:\Users\ACER\Desktop\Git\banana-life-ai\data\processed\ripeness',
        'checkpoint_dir': r'c:\Users\ACER\Desktop\Git\banana-life-ai\models\ripeness',
        'pretrained_path': r'c:\Users\ACER\Desktop\Git\banana-life-ai\models\pretrained\banana_ripeness_resnet18.pt',
        'batch_size': 32,
        'num_workers': 4,
        'image_size': 224,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'num_epochs': 50,
        'patience': 10,
        'freeze_backbone': False,
        'dropout': 0.5,
        'use_amp': False,  # Set to True if CUDA available
        'use_weighted_sampler': True
    }
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    config['use_amp'] = config['use_amp'] and device == 'cuda'
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, valid_loader, test_loader, class_info = get_dataloaders(
        config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        image_size=config['image_size'],
        use_weighted_sampler=config['use_weighted_sampler']
    )
    
    # Create model
    print("Creating model...")
    model = create_model(
        num_classes=config['num_classes'] if 'num_classes' in config else class_info['num_classes'],
        pretrained=True,
        freeze_backbone=config['freeze_backbone'],
        dropout=config['dropout'],
        pretrained_path=config['pretrained_path'],
        device=device
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        class_names=class_info['class_names'],
        device=device,
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        num_epochs=config['num_epochs'],
        patience=config['patience'],
        checkpoint_dir=config['checkpoint_dir'],
        use_amp=config['use_amp']
    )
    
    # Train
    results = trainer.train()
    
    # Save results
    results_path = Path(config['checkpoint_dir']) / 'training_results.json'
    with open(results_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {
            'best_val_acc': float(results['best_val_acc']),
            'best_val_loss': float(results['best_val_loss']),
            'test_acc': float(results['test_acc']),
            'test_loss': float(results['test_loss']),
            'total_time': float(results['total_time']),
            'history': results['history']
        }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    print("Training complete!")


if __name__ == "__main__":
    main()