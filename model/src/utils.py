import torch
import numpy as np
import random
import os
import json
from typing import Dict, Any, Optional
from datetime import datetime
import logging


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_directory_structure(base_dir: str, experiment_name: str) -> str:
    """Create organized directory structure for experiment outputs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = f"{base_dir}/{experiment_name}_{timestamp}"
    
    directories = [
        experiment_dir,
        f"{experiment_dir}/checkpoints",
        f"{experiment_dir}/plots",
        f"{experiment_dir}/logs",
        f"{experiment_dir}/error_analysis"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    return experiment_dir


def save_model_info(model: torch.nn.Module, output_dir: str) -> Dict[str, Any]:
    """Save detailed model information to file."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    model_info = {
        'model_class': model.__class__.__name__,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
        'architecture_summary': str(model),
        'creation_timestamp': datetime.now().isoformat()
    }
    
    # Save detailed parameter breakdown
    param_breakdown = {}
    for name, param in model.named_parameters():
        param_breakdown[name] = {
            'shape': list(param.shape),
            'parameters': param.numel(),
            'requires_grad': param.requires_grad,
            'dtype': str(param.dtype)
        }
    
    model_info['parameter_breakdown'] = param_breakdown
    
    with open(f"{output_dir}/model_info.json", 'w') as f:
        json.dump(model_info, f, indent=2, default=str)
    
    return model_info


def calculate_memory_usage(model: torch.nn.Module, input_shape: tuple, 
                         device: str = 'cpu') -> Dict[str, float]:
    """Calculate approximate memory usage for model and inputs."""
    model.eval()
    
    # Model parameters memory
    model_memory = sum(p.numel() * p.element_size() for p in model.parameters())
    
    # Create dummy input
    batch_size, seq_length = input_shape
    dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    dummy_attention_mask = torch.ones(batch_size, seq_length)
    
    if device == 'cuda':
        model = model.cuda()
        dummy_input_ids = dummy_input_ids.cuda()
        dummy_attention_mask = dummy_attention_mask.cuda()
    
    # Forward pass to estimate activation memory
    with torch.no_grad():
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
        outputs = model(dummy_input_ids, dummy_attention_mask)
        
        if device == 'cuda':
            activation_memory = torch.cuda.max_memory_allocated()
        else:
            # Rough estimation for CPU
            activation_memory = model_memory * 2  # Conservative estimate
    
    return {
        'model_memory_mb': model_memory / (1024 * 1024),
        'activation_memory_mb': activation_memory / (1024 * 1024),
        'total_memory_mb': (model_memory + activation_memory) / (1024 * 1024)
    }


def format_training_time(seconds: float) -> str:
    """Format training time in human-readable format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def load_config_from_json(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def save_predictions(predictions: Dict[str, Any], output_path: str):
    """Save model predictions to file."""
    with open(output_path, 'w') as f:
        json.dump(predictions, f, indent=2, default=str)


def count_parameters_by_layer(model: torch.nn.Module) -> Dict[str, int]:
    """Count parameters for each layer in the model."""
    layer_params = {}
    
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf module
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                layer_params[name] = params
    
    return layer_params


def get_device_info() -> Dict[str, Any]:
    """Get information about available compute devices."""
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'mps_available': torch.backends.mps.is_available(),
        'cpu_count': torch.get_num_threads()
    }
    
    if torch.cuda.is_available():
        device_info.update({
            'cuda_device_count': torch.cuda.device_count(),
            'cuda_current_device': torch.cuda.current_device(),
            'cuda_device_name': torch.cuda.get_device_name(0),
            'cuda_memory_total': torch.cuda.get_device_properties(0).total_memory,
            'cuda_memory_reserved': torch.cuda.memory_reserved(0),
            'cuda_memory_allocated': torch.cuda.memory_allocated(0)
        })
    
    return device_info


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration parameters."""
    required_keys = [
        'model_name', 'num_labels', 'learning_rate', 'batch_size', 
        'num_epochs', 'max_length'
    ]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required configuration key: {key}")
    
    # Validate ranges
    if config['learning_rate'] <= 0 or config['learning_rate'] > 1:
        raise ValueError("Learning rate must be between 0 and 1")
    
    if config['batch_size'] <= 0:
        raise ValueError("Batch size must be positive")
    
    if config['num_epochs'] <= 0:
        raise ValueError("Number of epochs must be positive")
    
    if config['max_length'] <= 0:
        raise ValueError("Max length must be positive")
    
    return True


def create_experiment_summary(results: Dict[str, Any], output_dir: str):
    """Create a comprehensive experiment summary."""
    summary = {
        'experiment_info': {
            'timestamp': datetime.now().isoformat(),
            'output_directory': output_dir
        }
    }
    
    # Extract key metrics
    if 'evaluation_results' in results:
        eval_results = results['evaluation_results']
        if 'validation_metrics' in eval_results:
            summary['validation_performance'] = {
                k: v for k, v in eval_results['validation_metrics'].items()
                if k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            }
        
        if 'test_metrics' in eval_results and eval_results['test_metrics']:
            summary['test_performance'] = {
                k: v for k, v in eval_results['test_metrics'].items()
                if k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            }
        
        if 'speed_metrics' in eval_results:
            summary['inference_speed'] = eval_results['speed_metrics']
    
    # Training info
    if 'training_history' in results:
        history = results['training_history']
        if 'val_f1' in history and history['val_f1']:
            summary['training_info'] = {
                'best_val_f1': max(history['val_f1']),
                'best_epoch': np.argmax(history['val_f1']) + 1,
                'total_epochs': len(history['epochs']),
                'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
                'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None
            }
    
    with open(f"{output_dir}/experiment_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    return summary


class ProgressCallback:
    """Callback for tracking training progress."""
    
    def __init__(self, log_file: Optional[str] = None):
        self.log_file = log_file
        self.start_time = None
        self.epoch_start_time = None
        
        if log_file:
            logging.basicConfig(
                filename=log_file,
                level=logging.INFO,
                format='%(asctime)s - %(message)s'
            )
            self.logger = logging.getLogger(__name__)
    
    def on_training_start(self, num_epochs: int):
        """Called when training starts."""
        self.start_time = datetime.now()
        message = f"Training started for {num_epochs} epochs"
        print(message)
        if self.log_file:
            self.logger.info(message)
    
    def on_epoch_start(self, epoch: int):
        """Called when each epoch starts."""
        self.epoch_start_time = datetime.now()
        message = f"Starting epoch {epoch}"
        print(message)
        if self.log_file:
            self.logger.info(message)
    
    def on_epoch_end(self, epoch: int, metrics: Dict[str, float]):
        """Called when each epoch ends."""
        epoch_time = datetime.now() - self.epoch_start_time
        message = f"Epoch {epoch} completed in {epoch_time}. Metrics: {metrics}"
        print(message)
        if self.log_file:
            self.logger.info(message)
    
    def on_training_end(self, final_metrics: Dict[str, float]):
        """Called when training ends."""
        total_time = datetime.now() - self.start_time
        message = f"Training completed in {total_time}. Final metrics: {final_metrics}"
        print(message)
        if self.log_file:
            self.logger.info(message)


def export_model_to_onnx(model: torch.nn.Module, tokenizer, output_path: str, 
                        max_length: int = 512, device: str = 'cpu') -> bool:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: The trained PyTorch model
        tokenizer: The tokenizer used for preprocessing
        output_path: Path where to save the ONNX model
        max_length: Maximum sequence length for the model
        device: Device to use for export
        
    Returns:
        bool: True if export was successful, False otherwise
    """
    try:
        import onnx
        import torch.onnx
        
        # Move model to the specified device and set to eval mode
        model.to(device)
        model.eval()
        
        # Create dummy inputs for tracing
        dummy_input_ids = torch.randint(0, tokenizer.vocab_size, (1, max_length), dtype=torch.long).to(device)
        dummy_attention_mask = torch.ones(1, max_length, dtype=torch.long).to(device)
        
        # Define input and output names
        input_names = ['input_ids', 'attention_mask']
        output_names = ['logits']
        
        # Define dynamic axes for variable batch size and sequence length
        dynamic_axes = {
            'input_ids': {0: 'batch_size', 1: 'sequence'},
            'attention_mask': {0: 'batch_size', 1: 'sequence'},
            'logits': {0: 'batch_size'}
        }
        
        # Export the model
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_input_ids, dummy_attention_mask),
                output_path,
                export_params=True,
                opset_version=14,  # Use a recent opset version
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                verbose=False
            )
        
        # Verify the exported model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        
        # Log export info
        model_size = os.path.getsize(output_path) / (1024 * 1024)  # Size in MB
        print(f"ONNX model exported successfully:")
        print(f"  Path: {output_path}")
        print(f"  Size: {model_size:.2f} MB")
        print(f"  Opset Version: 14")
        print(f"  Input Names: {input_names}")
        print(f"  Output Names: {output_names}")
        
        return True
        
    except ImportError as e:
        print(f"ONNX export failed - missing dependencies: {e}")
        print("Please install: pip install onnx onnxruntime")
        return False
    except Exception as e:
        print(f"ONNX export failed with error: {e}")
        return False


def save_onnx_metadata(output_dir: str, model_config: Dict[str, Any], 
                      tokenizer_info: Dict[str, Any]) -> str:
    """
    Save metadata needed for ONNX model inference.
    
    Args:
        output_dir: Directory to save metadata
        model_config: Model configuration dictionary
        tokenizer_info: Tokenizer information
        
    Returns:
        str: Path to saved metadata file
    """
    metadata = {
        'model_info': {
            'type': 'prompt_injection_classifier',
            'architecture': 'DistilBERT',
            'num_labels': model_config.get('num_labels', 2),
            'max_length': model_config.get('max_length', 512),
            'class_names': ['No Injection', 'Injection']
        },
        'tokenizer_info': tokenizer_info,
        'preprocessing': {
            'truncation': True,
            'padding': 'max_length',
            'return_tensors': 'np'  # For ONNX inference
        },
        'postprocessing': {
            'apply_softmax': True,
            'prediction_threshold': 0.5
        },
        'export_info': {
            'timestamp': datetime.now().isoformat(),
            'opset_version': 14,
            'input_names': ['input_ids', 'attention_mask'],
            'output_names': ['logits']
        }
    }
    
    metadata_path = f"{output_dir}/onnx_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    return metadata_path
