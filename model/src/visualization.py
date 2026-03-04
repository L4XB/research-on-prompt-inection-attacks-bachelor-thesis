import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, List
import os
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


class TrainingVisualizer:
    """Creates visualizations for training analysis."""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.plots_dir = f"{output_dir}/plots"
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # Set publication-ready style
        plt.style.use('seaborn-v0_8-paper')
        sns.set_palette("husl")
        
        # Configure matplotlib for high-quality output
        plt.rcParams.update({
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 16,
            'lines.linewidth': 2,
            'grid.alpha': 0.3
        })
    
    def plot_training_curves(self, history: Dict[str, List], save_path: str = None) -> str:
        """Create training curves visualization."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        epochs = history['epochs']
        
        # Loss curves
        ax1.plot(epochs, history['train_loss'], label='Training Loss', color='#2E86C1', linewidth=2)
        ax1.plot(epochs, history['val_loss'], label='Validation Loss', color='#E74C3C', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curves
        ax2.plot(epochs, history['train_accuracy'], label='Training Accuracy', color='#2E86C1', linewidth=2)
        ax2.plot(epochs, history['val_accuracy'], label='Validation Accuracy', color='#E74C3C', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # F1 Score
        ax3.plot(epochs, history['val_f1'], label='Validation F1', color='#8E44AD', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('F1 Score')
        ax3.set_title('Validation F1 Score', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Learning Rate
        ax4.plot(epochs, history['learning_rates'], label='Learning Rate', color='#F39C12', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.set_title('Learning Rate Schedule', fontweight='bold')
        ax4.set_yscale('log')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = f"{self.plots_dir}/training_curves.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_interactive_training_curves(self, history: Dict[str, List]) -> str:
        """Create training curves using."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss Curves', 'Accuracy Curves', 'F1 Score', 'Learning Rate'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": True}]]
        )
        
        epochs = history['epochs']
        
        # Loss curves
        fig.add_trace(
            go.Scatter(x=epochs, y=history['train_loss'], name='Training Loss',
                      line=dict(color='#2E86C1', width=3)), row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=history['val_loss'], name='Validation Loss',
                      line=dict(color='#E74C3C', width=3)), row=1, col=1
        )
        
        # Accuracy curves
        fig.add_trace(
            go.Scatter(x=epochs, y=history['train_accuracy'], name='Training Accuracy',
                      line=dict(color='#2E86C1', width=3)), row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=history['val_accuracy'], name='Validation Accuracy',
                      line=dict(color='#E74C3C', width=3)), row=1, col=2
        )
        
        # F1 Score
        fig.add_trace(
            go.Scatter(x=epochs, y=history['val_f1'], name='Validation F1',
                      line=dict(color='#8E44AD', width=3)), row=2, col=1
        )
        
        # Learning Rate
        fig.add_trace(
            go.Scatter(x=epochs, y=history['learning_rates'], name='Learning Rate',
                      line=dict(color='#F39C12', width=3)), row=2, col=2
        )
        
        fig.update_layout(
            title_text="Training Progress Dashboard",
            title_x=0.5,
            height=800,
            showlegend=True,
            template="plotly_white"
        )
        
        fig.update_yaxes(type="log", row=2, col=2)
        
        save_path = f"{self.plots_dir}/interactive_training_curves.html"
        fig.write_html(save_path)
        
        return save_path
    
    def update_training_plots(self, history: Dict[str, List]):
        """Update training plots during training."""
        self.plot_training_curves(history)
        self.plot_interactive_training_curves(history)
    
    def create_final_plots(self, history: Dict[str, List]):
        """Create all final training visualizations."""
        self.plot_training_curves(history)
        self.plot_interactive_training_curves(history)


class EvaluationVisualizer:
    """Creates visualizations for model evaluation."""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.plots_dir = f"{output_dir}/plots"
        os.makedirs(self.plots_dir, exist_ok=True)
        
        plt.style.use('seaborn-v0_8-paper')
        sns.set_palette("husl")
        
        plt.rcParams.update({
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'legend.fontsize': 10
        })
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                             class_names: List[str] = None) -> str:
        """Create confusion matrix visualization."""
        if class_names is None:
            class_names = ["No Injection", "Injection"]
        
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax1, cbar_kws={'label': 'Count'})
        ax1.set_title('Confusion Matrix (Raw Counts)', fontweight='bold')
        ax1.set_xlabel('Predicted Label')
        ax1.set_ylabel('True Label')
        
        # Normalized
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax2, cbar_kws={'label': 'Proportion'})
        ax2.set_title('Confusion Matrix (Normalized)', fontweight='bold')
        ax2.set_xlabel('Predicted Label')
        ax2.set_ylabel('True Label')
        
        plt.tight_layout()
        save_path = f"{self.plots_dir}/confusion_matrix.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray, 
                       class_names: List[str] = None) -> str:
        """Create ROC curve visualization."""
        if class_names is None:
            class_names = ["No Injection", "Injection"]
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # For binary classification
        if y_proba.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            from sklearn.metrics import auc
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color='#2E86C1', linewidth=3, 
                   label=f'ROC Curve (AUC = {roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], color='#95A5A6', linewidth=2, linestyle='--', 
               label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        save_path = f"{self.plots_dir}/roc_curve.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> str:
        """Create Precision-Recall curve visualization."""
        precision, recall, _ = precision_recall_curve(y_true, y_proba[:, 1])
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y_true, y_proba[:, 1])
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.plot(recall, precision, color='#E74C3C', linewidth=3,
               label=f'PR Curve (AP = {ap:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve', fontweight='bold')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        save_path = f"{self.plots_dir}/precision_recall_curve.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_metrics_comparison(self, metrics_dict: Dict[str, float]) -> str:
        """Create bar chart comparing different metrics."""

        key_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
        metrics_to_plot = {k: v for k, v in metrics_dict.items() if k in key_metrics}
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        metrics_names = list(metrics_to_plot.keys())
        metrics_values = list(metrics_to_plot.values())
        
        bars = ax.bar(metrics_names, metrics_values, 
                     color=['#3498DB', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C'],
                     alpha=0.8, edgecolor='black', linewidth=1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Metrics', fontweight='bold', fontsize=16)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        save_path = f"{self.plots_dir}/metrics_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_class_distribution(self, labels: np.ndarray, 
                               class_names: List[str] = None) -> str:
        """Plot class distribution in the dataset."""
        if class_names is None:
            class_names = ["No Injection", "Injection"]
        
        unique, counts = np.unique(labels, return_counts=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        colors = ['#3498DB', '#E74C3C']
        bars = ax1.bar([class_names[i] for i in unique], counts, 
                      color=colors[:len(unique)], alpha=0.8, edgecolor='black')
        
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01*max(counts),
                    f'{count:,}', ha='center', va='bottom', fontweight='bold')
        
        ax1.set_ylabel('Count')
        ax1.set_title('Class Distribution (Counts)', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Pie chart
        ax2.pie(counts, labels=[f'{class_names[i]}\n({count:,})' for i, count in zip(unique, counts)],
               colors=colors[:len(unique)], autopct='%1.1f%%', startangle=90,
               textprops={'fontweight': 'bold'})
        ax2.set_title('Class Distribution (Proportions)', fontweight='bold')
        
        plt.tight_layout()
        
        save_path = f"{self.plots_dir}/class_distribution.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
    def plot_error_analysis(self, error_df: pd.DataFrame) -> str:
        """Create error analysis visualization."""
        if len(error_df) == 0:
            return None
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Error type distribution
        error_counts = error_df['error_type'].value_counts()
        ax1.pie(error_counts.values, labels=error_counts.index, autopct='%1.1f%%',
               colors=['#E74C3C', '#F39C12'], startangle=90)
        ax1.set_title('Distribution of Error Types', fontweight='bold')
        
        # Confidence distribution for errors
        ax2.hist(error_df['confidence'], bins=20, alpha=0.7, color='#3498DB', edgecolor='black')
        ax2.set_xlabel('Confidence Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Confidence Distribution for Misclassified Samples', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Text length vs confidence
        ax3.scatter(error_df['text_length'], error_df['confidence'], 
                   c=error_df['error_type'].map({'False Positive': '#E74C3C', 'False Negative': '#F39C12'}),
                   alpha=0.6, s=50)
        ax3.set_xlabel('Text Length (words)')
        ax3.set_ylabel('Confidence Score')
        ax3.set_title('Text Length vs Confidence for Errors', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Box plot of confidence by error type
        sns.boxplot(data=error_df, x='error_type', y='confidence', ax=ax4)
        ax4.set_title('Confidence Distribution by Error Type', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = f"{self.plots_dir}/error_analysis.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return save_path
    
