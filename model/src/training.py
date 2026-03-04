import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm
import numpy as np
import os
from typing import Dict, List, Tuple
import json
import logging
from .model import PromptInjectionClassifier
from .evaluation import ModelEvaluator
from .visualization import TrainingVisualizer
from .utils import export_model_to_onnx, save_onnx_metadata


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'min':
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        else:
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        
        if self.counter >= self.patience:
            self.early_stop = True
        
        return self.early_stop


class TrainingService:
    """Service for training prompt injection detection models."""
    
    def __init__(self, model: PromptInjectionClassifier, device: str, 
                 output_dir: str = "outputs"):
        self.model = model
        self.device = device
        self.output_dir = output_dir
        self.model.to(device)
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/checkpoints", exist_ok=True)
        
        self.evaluator = ModelEvaluator()
        self.visualizer = TrainingVisualizer(output_dir)
        
        self.training_history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_f1': [],
            'learning_rates': [],
            'epochs': []
        }
        
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f'{self.output_dir}/training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def setup_optimizer(self, learning_rate: float, weight_decay: float, 
                       num_training_steps: int, warmup_steps: int):
        """Setup optimizer and learning rate scheduler."""
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    
    def train_epoch(self, train_loader, epoch: int) -> Tuple[float, float]:
        """Train the model for one epoch."""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch}')
        
        for batch_idx, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(input_ids, attention_mask, labels)
            loss = outputs['loss']
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            predictions = torch.argmax(outputs['logits'], dim=-1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)
            
            current_lr = self.scheduler.get_last_lr()[0]
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct_predictions/total_samples:.4f}',
                'lr': f'{current_lr:.2e}'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct_predictions / total_samples
        
        return avg_loss, accuracy
    
    def validate(self, val_loader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs['loss']
                
                total_loss += loss.item()
                predictions = torch.argmax(outputs['logits'], dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        metrics = self.evaluator.compute_metrics(all_predictions, all_labels)
        
        return {
            'val_loss': avg_loss,
            'val_accuracy': metrics['accuracy'],
            'val_precision': metrics['precision'],
            'val_recall': metrics['recall'],
            'val_f1': metrics['f1']
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        checkpoint_path = f"{self.output_dir}/checkpoints/checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        if metrics.get('val_f1', 0) == max([h.get('val_f1', 0) for h in [metrics]]):
            best_path = f"{self.output_dir}/checkpoints/best_model.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best model saved with F1: {metrics['val_f1']:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_history = checkpoint['training_history']
        return checkpoint['epoch'], checkpoint['metrics']
    
    def train(self, train_loader, val_loader, num_epochs: int, 
              learning_rate: float = 2e-5, weight_decay: float = 0.01,
              warmup_steps: int = 100, early_stopping_patience: int = 3,
              save_steps: int = 1000) -> Dict[str, List]:
        """Main training loop."""
        num_training_steps = len(train_loader) * num_epochs
        self.setup_optimizer(learning_rate, weight_decay, num_training_steps, warmup_steps)
        
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max')
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Training steps per epoch: {len(train_loader)}")
        self.logger.info(f"Total training steps: {num_training_steps}")
        
        for epoch in range(1, num_epochs + 1):
            self.logger.info(f"\nEpoch {epoch}/{num_epochs}")
            
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            val_metrics = self.validate(val_loader)
            
            current_lr = self.scheduler.get_last_lr()[0]
            
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_accuracy'].append(train_acc)
            self.training_history['val_loss'].append(val_metrics['val_loss'])
            self.training_history['val_accuracy'].append(val_metrics['val_accuracy'])
            self.training_history['val_f1'].append(val_metrics['val_f1'])
            self.training_history['learning_rates'].append(current_lr)
            self.training_history['epochs'].append(epoch)
            
            self.logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            self.logger.info(f"Val Loss: {val_metrics['val_loss']:.4f}, Val Acc: {val_metrics['val_accuracy']:.4f}")
            self.logger.info(f"Val F1: {val_metrics['val_f1']:.4f}, Val Precision: {val_metrics['val_precision']:.4f}")
            self.logger.info(f"Learning Rate: {current_lr:.2e}")
            
            self.save_checkpoint(epoch, val_metrics)
            self.visualizer.update_training_plots(self.training_history)
            
            if early_stopping(val_metrics['val_f1']):
                self.logger.info(f"Early stopping triggered after epoch {epoch}")
                break
        
        self.visualizer.create_final_plots(self.training_history)
        
        return self.training_history
    
    def save_training_summary(self, tokenizer=None):
        """Save training summary to JSON and export model to ONNX."""
        summary = {
            'model_name': self.model.model_name,
            'num_parameters': int(sum(p.numel() for p in self.model.parameters())),
            'trainable_parameters': int(sum(p.numel() for p in self.model.parameters() if p.requires_grad)),
            'best_epoch': int(np.argmax(self.training_history['val_f1']) + 1),
            'best_val_f1': float(max(self.training_history['val_f1'])),
            'best_val_accuracy': float(max(self.training_history['val_accuracy'])),
            'final_train_loss': float(self.training_history['train_loss'][-1]),
            'final_val_loss': float(self.training_history['val_loss'][-1]),
            'training_history': {k: [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in v] 
                               for k, v in self.training_history.items()}
        }
        
        with open(f"{self.output_dir}/training_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        self.logger.info(f"Training completed. Best F1: {summary['best_val_f1']:.4f} at epoch {summary['best_epoch']}")
        
        # Export best model to ONNX
        if tokenizer is not None:
            self.export_best_model_to_onnx(tokenizer)
    
    def export_best_model_to_onnx(self, tokenizer):
        """Export the best trained model to ONNX format."""
        try:
            # Load the best model
            best_model_path = f"{self.output_dir}/checkpoints/best_model.pt"
            if not os.path.exists(best_model_path):
                self.logger.warning("Best model checkpoint not found, skipping ONNX export")
                return False
            
            # Load best model state
            checkpoint = torch.load(best_model_path, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            # Export to ONNX
            onnx_path = f"{self.output_dir}/model.onnx"
            max_length = getattr(self.model, 'max_length', 512)  # Default to 512 if not set
            
            success = export_model_to_onnx(
                model=self.model,
                tokenizer=tokenizer,
                output_path=onnx_path,
                max_length=max_length,
                device='cpu'  # Export on CPU for compatibility
            )
            
            if success:
                # Save ONNX metadata
                model_config = {
                    'model_name': self.model.model_name,
                    'num_labels': getattr(self.model, 'num_labels', 2),
                    'max_length': max_length
                }
                
                tokenizer_info = {
                    'model_name': tokenizer.name_or_path,
                    'vocab_size': tokenizer.vocab_size,
                    'special_tokens': tokenizer.special_tokens_map,
                    'pad_token_id': tokenizer.pad_token_id,
                    'cls_token_id': tokenizer.cls_token_id,
                    'sep_token_id': tokenizer.sep_token_id,
                }
                
                metadata_path = save_onnx_metadata(self.output_dir, model_config, tokenizer_info)
                self.logger.info(f"ONNX metadata saved to: {metadata_path}")
                
                return True
            else:
                self.logger.error("ONNX export failed")
                return False
                
        except Exception as e:
            self.logger.error(f"Error during ONNX export: {e}")
            return False
