"""
Evaluation script for banana ripeness classification.
Generates detailed metrics, confusion matrix, and visualizations.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, auc
)
from tqdm import tqdm

from .dataset import get_dataloaders, BananaRipenessDataset
from .model import load_model, BananaRipenessModel


class Evaluator:
    """Evaluator for banana ripeness model."""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader,
        class_names: List[str],
        device: str = 'cpu',
        output_dir: str = 'artifacts'
    ):
        self.model = model
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / 'metrics').mkdir(exist_ok=True)
        (self.output_dir / 'plots').mkdir(exist_ok=True)
        (self.output_dir / 'reports').mkdir(exist_ok=True)
    
    def evaluate(self) -> Dict:
        """Run full evaluation on test set."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        all_logits = []
        
        print("Running evaluation...")
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc='Evaluating'):
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_logits.extend(outputs.cpu().numpy())
        
        # Compute metrics
        metrics = self._compute_metrics(all_labels, all_preds, all_probs)
        
        # Generate visualizations
        self._plot_confusion_matrix(metrics['confusion_matrix'])
        self._plot_roc_curves(all_labels, all_probs)
        self._plot_per_class_metrics(metrics['per_class'])
        
        # Save metrics
        self._save_metrics(metrics)
        
        # Generate report
        self._generate_report(metrics, all_labels, all_preds)
        
        return metrics
    
    def _compute_metrics(
        self,
        labels: List[int],
        preds: List[int],
        probs: List[List[float]]
    ) -> Dict:
        """Compute comprehensive metrics."""
        # Overall metrics
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_pc, recall_pc, f1_pc, support_pc = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        
        per_class = {}
        for i, class_name in enumerate(self.class_names):
            per_class[class_name] = {
                'precision': float(precision_pc[i]),
                'recall': float(recall_pc[i]),
                'f1': float(f1_pc[i]),
                'support': int(support_pc[i])
            }
        
        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        
        # ROC AUC (one-vs-rest)
        try:
            labels_onehot = np.eye(len(self.class_names))[labels]
            roc_auc = roc_auc_score(labels_onehot, probs, multi_class='ovr', average='weighted')
            roc_auc_per_class = roc_auc_score(labels_onehot, probs, multi_class='ovr', average=None)
        except:
            roc_auc = 0.0
            roc_auc_per_class = [0.0] * len(self.class_names)
        
        # Add ROC AUC to per-class
        for i, class_name in enumerate(self.class_names):
            per_class[class_name]['roc_auc'] = float(roc_auc_per_class[i])
        
        metrics = {
            'accuracy': float(accuracy),
            'precision_weighted': float(precision),
            'recall_weighted': float(recall),
            'f1_weighted': float(f1),
            'roc_auc_weighted': float(roc_auc),
            'per_class': per_class,
            'confusion_matrix': cm.tolist(),
            'num_samples': len(labels)
        }
        
        return metrics
    
    def _plot_confusion_matrix(self, cm: List[List[int]]):
        """Plot and save confusion matrix."""
        plt.figure(figsize=(8, 6))
        cm_array = np.array(cm)
        
        # Normalize for display
        cm_normalized = cm_array.astype('float') / cm_array.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Normalized Count'}
        )
        
        plt.title('Confusion Matrix (Normalized)')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        save_path = self.output_dir / 'plots' / 'ripeness_confusion_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to {save_path}")
        
        # Also save raw counts version
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm_array,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix (Raw Counts)')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        save_path_raw = self.output_dir / 'plots' / 'ripeness_confusion_matrix_raw.png'
        plt.savefig(save_path_raw, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curves(self, labels: List[int], probs: List[List[float]]):
        """Plot ROC curves for each class."""
        from sklearn.preprocessing import label_binarize
        
        labels_bin = label_binarize(labels, classes=range(len(self.class_names)))
        probs_array = np.array(probs)
        
        plt.figure(figsize=(10, 8))
        
        for i, class_name in enumerate(self.class_names):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs_array[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves (One-vs-Rest)')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = self.output_dir / 'plots' / 'ripeness_roc_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ROC curves saved to {save_path}")
    
    def _plot_per_class_metrics(self, per_class: Dict):
        """Plot per-class precision, recall, F1."""
        classes = list(per_class.keys())
        precision = [per_class[c]['precision'] for c in classes]
        recall = [per_class[c]['recall'] for c in classes]
        f1 = [per_class[c]['f1'] for c in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width, precision, width, label='Precision', color='#1f77b4')
        bars2 = ax.bar(x, recall, width, label='Recall', color='#ff7f0e')
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#2ca02c')
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend()
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords='offset points',
                           ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        save_path = self.output_dir / 'plots' / 'ripeness_per_class_metrics.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Per-class metrics plot saved to {save_path}")
    
    def _save_metrics(self, metrics: Dict):
        """Save metrics to JSON."""
        metrics_path = self.output_dir / 'metrics' / 'ripeness_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to {metrics_path}")
    
    def _generate_report(self, metrics: Dict, labels: List[int], preds: List[int]):
        """Generate detailed classification report."""
        report = classification_report(
            labels, preds,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Add overall metrics
        report['overall_accuracy'] = metrics['accuracy']
        report['weighted_precision'] = metrics['precision_weighted']
        report['weighted_recall'] = metrics['recall_weighted']
        report['weighted_f1'] = metrics['f1_weighted']
        report['weighted_roc_auc'] = metrics['roc_auc_weighted']
        
        report_path = self.output_dir / 'reports' / 'ripeness_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to {report_path}")
        
        # Also save human-readable version
        report_text_path = self.output_dir / 'reports' / 'ripeness_report.txt'
        with open(report_text_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("BANANA RIPENESS CLASSIFICATION - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total Samples: {metrics['num_samples']}\n")
            f.write(f"Overall Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"Weighted Precision: {metrics['precision_weighted']:.4f}\n")
            f.write(f"Weighted Recall: {metrics['recall_weighted']:.4f}\n")
            f.write(f"Weighted F1-Score: {metrics['f1_weighted']:.4f}\n")
            f.write(f"Weighted ROC-AUC: {metrics['roc_auc_weighted']:.4f}\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("PER-CLASS METRICS\n")
            f.write("-" * 60 + "\n")
            for class_name in self.class_names:
                m = metrics['per_class'][class_name]
                f.write(f"\n{class_name.upper()}:\n")
                f.write(f"  Precision: {m['precision']:.4f}\n")
                f.write(f"  Recall:    {m['recall']:.4f}\n")
                f.write(f"  F1-Score:  {m['f1']:.4f}\n")
                f.write(f"  ROC-AUC:   {m['roc_auc']:.4f}\n")
                f.write(f"  Support:   {m['support']}\n")
            
            f.write("\n" + "-" * 60 + "\n")
            f.write("CONFUSION MATRIX\n")
            f.write("-" * 60 + "\n")
            f.write("Rows: True Labels, Columns: Predicted Labels\n\n")
            cm = np.array(metrics['confusion_matrix'])
            header = "       " + "  ".join(f"{c:>8}" for c in self.class_names)
            f.write(header + "\n")
            for i, row in enumerate(cm):
                row_str = f"{self.class_names[i]:>8}" + "  ".join(f"{v:>8}" for v in row)
                f.write(row_str + "\n")
        
        print(f"Human-readable report saved to {report_text_path}")


def main():
    """Main evaluation function."""
    # Configuration
    config = {
        'data_dir': r'c:\Users\ACER\Desktop\Git\banana-life-ai\data\processed\ripeness',
        'model_path': r'c:\Users\ACER\Desktop\Git\banana-life-ai\models\ripeness\best_model.pt',
        'output_dir': r'c:\Users\ACER\Desktop\Git\banana-life-ai\artifacts',
        'batch_size': 32,
        'num_workers': 4,
        'image_size': 224
    }
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    _, _, test_loader, class_info = get_dataloaders(
        config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        image_size=config['image_size'],
        use_weighted_sampler=False
    )
    
    # Load model
    print("Loading model...")
    model = load_model(
        config['model_path'],
        num_classes=class_info['num_classes'],
        device=device
    )
    
    # Create evaluator
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        class_names=class_info['class_names'],
        device=device,
        output_dir=config['output_dir']
    )
    
    # Evaluate
    metrics = evaluator.evaluate()
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Weighted F1: {metrics['f1_weighted']:.4f}")
    print(f"Weighted ROC-AUC: {metrics['roc_auc_weighted']:.4f}")
    print(f"\nResults saved to {config['output_dir']}")


if __name__ == "__main__":
    main()