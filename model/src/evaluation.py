import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,  average_precision_score
)
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
from tqdm.auto import tqdm
import json
import os


class ModelEvaluator:
    """Comprehensive model evaluation service."""
    
    def __init__(self):
        self.class_names = ["No Injection", "Injection"]
    
    def compute_metrics(self, predictions: Union[List, np.ndarray], 
                       labels: Union[List, np.ndarray]) -> Dict[str, float]:
        """Compute comprehensive evaluation metrics."""
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        metrics = {
            'accuracy': accuracy_score(labels, predictions),
            'precision': precision_score(labels, predictions, average='weighted', zero_division=0),
            'recall': recall_score(labels, predictions, average='weighted', zero_division=0),
            'f1': f1_score(labels, predictions, average='weighted', zero_division=0),
            'precision_macro': precision_score(labels, predictions, average='macro', zero_division=0),
            'recall_macro': recall_score(labels, predictions, average='macro', zero_division=0),
            'f1_macro': f1_score(labels, predictions, average='macro', zero_division=0),
            'precision_micro': precision_score(labels, predictions, average='micro', zero_division=0),
            'recall_micro': recall_score(labels, predictions, average='micro', zero_division=0),
            'f1_micro': f1_score(labels, predictions, average='micro', zero_division=0)
        }
        
        # Per-class metrics
        precision_per_class = precision_score(labels, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
        f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)
        
        for i, class_name in enumerate(self.class_names):
            metrics[f'precision_{class_name.lower().replace(" ", "_")}'] = precision_per_class[i]
            metrics[f'recall_{class_name.lower().replace(" ", "_")}'] = recall_per_class[i]
            metrics[f'f1_{class_name.lower().replace(" ", "_")}'] = f1_per_class[i]
        
        return metrics
    
    def compute_probabilistic_metrics(self, probabilities: np.ndarray, 
                                    labels: np.ndarray) -> Dict[str, float]:
        """Compute metrics that require probability scores."""
        if probabilities.shape[1] == 2:  # Binary classification
            pos_probs = probabilities[:, 1]
            metrics = {
                'roc_auc': roc_auc_score(labels, pos_probs),
                'pr_auc': average_precision_score(labels, pos_probs)
            }
        else:
            metrics = {
                'roc_auc': roc_auc_score(labels, probabilities, multi_class='ovr', average='weighted'),
                'pr_auc': 0.0  # Not applicable for multi-class
            }
        
        return metrics
    
    def get_confusion_matrix(self, predictions: np.ndarray, 
                           labels: np.ndarray) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(labels, predictions)
    
    def get_classification_report(self, predictions: np.ndarray, 
                                labels: np.ndarray) -> str:
        """Get detailed classification report."""
        return classification_report(
            labels, predictions, 
            target_names=self.class_names,
            digits=4
        )
    
    def evaluate_model(self, model, data_loader, device: str) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        """Comprehensive model evaluation."""
        model.eval()
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Evaluating'):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask)
                logits = outputs['logits']
                
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_probabilities = np.array(all_probabilities)
        all_labels = np.array(all_labels)
        
        # Compute metrics
        metrics = self.compute_metrics(all_predictions, all_labels)
        prob_metrics = self.compute_probabilistic_metrics(all_probabilities, all_labels)
        metrics.update(prob_metrics)
        
        return metrics, all_predictions, all_probabilities, all_labels
    
    def analyze_errors(self, model, data_loader, device: str, 
                      tokenizer, output_dir: str = "error_analysis") -> pd.DataFrame:
        """Perform detailed error analysis."""
        os.makedirs(output_dir, exist_ok=True)
        
        model.eval()
        error_cases = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(data_loader, desc='Error Analysis')):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask)
                logits = outputs['logits']
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                # Find incorrect predictions
                incorrect_mask = predictions != labels
                if incorrect_mask.any():
                    incorrect_indices = torch.where(incorrect_mask)[0]
                    
                    for idx in incorrect_indices:
                        # Decode text
                        tokens = input_ids[idx].cpu().numpy()
                        text = tokenizer.decode(tokens, skip_special_tokens=True)
                        
                        error_case = {
                            'text': text,
                            'true_label': labels[idx].item(),
                            'predicted_label': predictions[idx].item(),
                            'confidence': probabilities[idx].max().item(),
                            'probability_no_injection': probabilities[idx][0].item(),
                            'probability_injection': probabilities[idx][1].item(),
                            'text_length': len(text.split()),
                            'batch_idx': batch_idx
                        }
                        error_cases.append(error_case)
        
        error_df = pd.DataFrame(error_cases)
        
        if len(error_df) > 0:
            error_df['error_type'] = error_df.apply(
                lambda x: 'False Positive' if x['predicted_label'] == 1 and x['true_label'] == 0 
                         else 'False Negative', axis=1
            )
            
            error_df.to_csv(f"{output_dir}/error_analysis.csv", index=False)
            
            # Summary statistics
            summary = {
                'total_errors': len(error_df),
                'false_positives': len(error_df[error_df['error_type'] == 'False Positive']),
                'false_negatives': len(error_df[error_df['error_type'] == 'False Negative']),
                'avg_confidence': error_df['confidence'].mean(),
                'avg_text_length': error_df['text_length'].mean()
            }
            
            with open(f"{output_dir}/error_summary.json", 'w') as f:
                json.dump(summary, f, indent=2)
        
        return error_df
    
    def benchmark_inference_speed(self, model, data_loader, device: str, 
                                 num_batches: int = 10) -> Dict[str, float]:
        """Benchmark model inference speed."""
        model.eval()
        
        # Warmup
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= 3:  # 3 warmup batches
                    break
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                model(input_ids, attention_mask)
        
        # Actual benchmarking
        import time
        times = []
        total_samples = 0
        
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= num_batches:
                    break
                
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                batch_size = input_ids.size(0)
                
                start_time = time.time()
                model(input_ids, attention_mask)
                torch.cuda.synchronize() if device == 'cuda' else None
                end_time = time.time()
                
                times.append(end_time - start_time)
                total_samples += batch_size
        
        avg_batch_time = np.mean(times)
        avg_sample_time = avg_batch_time / (total_samples / len(times))
        throughput = 1.0 / avg_sample_time
        
        return {
            'avg_batch_time_ms': avg_batch_time * 1000,
            'avg_sample_time_ms': avg_sample_time * 1000,
            'throughput_samples_per_sec': throughput,
            'total_samples': total_samples,
            'num_batches': len(times)
        }
    
    def save_evaluation_results(self, metrics: Dict[str, float], 
                              output_dir: str, filename: str = "evaluation_results.json"):
        """Save evaluation results to file."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert numpy types to regular Python types for JSON serialization
        serializable_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (np.integer, np.floating)):
                serializable_metrics[key] = float(value)
            else:
                serializable_metrics[key] = value
        
        with open(f"{output_dir}/{filename}", 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        
        return serializable_metrics
