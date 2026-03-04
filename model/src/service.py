import torch
import os
import json
import logging
from typing import Optional, Dict, Any
from datetime import datetime

from .config import get_config
from .data_loader import DataProcessor
from .model import PromptInjectionClassifier
from .training import TrainingService
from .evaluation import ModelEvaluator
from .visualization import EvaluationVisualizer
from .utils import set_seed, create_directory_structure, save_model_info


class PromptInjectionService:
    """Main service class for prompt injection detection."""
    
    def __init__(self, experiment_name: Optional[str] = None):
        """Initialize the service with configuration."""
        self.model_config, self.training_config, self.data_config, self.experiment_config = get_config()
        
        if experiment_name:
            self.experiment_config.experiment_name = experiment_name
        
        # Set random seed for reproducibility
        set_seed(self.training_config.seed)
        
        # Create directory structure
        self.base_dir = create_directory_structure(
            self.experiment_config.output_dir, 
            self.experiment_config.experiment_name
        )
        
        # Update paths
        self.experiment_config.output_dir = self.base_dir
        self.experiment_config.plots_dir = f"{self.base_dir}/plots"
        self.experiment_config.logs_dir = f"{self.base_dir}/logs"
        self.experiment_config.checkpoints_dir = f"{self.base_dir}/checkpoints"
        
        # Initialize components
        self.data_processor = None
        self.model = None
        self.training_service = None
        self.evaluator = ModelEvaluator()
        self.visualizer = EvaluationVisualizer(self.base_dir)
        
        self.setup_logging()
        
    def setup_logging(self):
        """Configure logging for the service."""
        log_file = f"{self.experiment_config.logs_dir}/service.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Initialized PromptInjectionService")
        self.logger.info(f"Experiment: {self.experiment_config.experiment_name}")
        self.logger.info(f"Output directory: {self.base_dir}")
        self.logger.info(f"Device: {self.experiment_config.device}")
    
    def initialize_data_processor(self):
        """Initialize the data processor."""
        self.data_processor = DataProcessor(
            model_name=self.model_config.model_name,
            max_length=self.model_config.max_length
        )
        self.logger.info(f"Initialized data processor with model: {self.model_config.model_name}")
    
    def initialize_model(self):
        """Initialize the model."""
        self.model = PromptInjectionClassifier(
            model_name=self.model_config.model_name,
            num_labels=self.model_config.num_labels,
            hidden_dropout_prob=self.model_config.hidden_dropout_prob,
            attention_dropout_prob=self.model_config.attention_dropout_prob
        )
        
        # Save model information
        model_info = save_model_info(self.model, self.base_dir)
        self.logger.info(f"Initialized model with {model_info['total_parameters']:,} parameters")
        self.logger.info(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    
    def prepare_data(self):
        """Prepare training, validation, and test datasets."""
        if self.data_processor is None:
            self.initialize_data_processor()
        
        self.logger.info("Preparing datasets...")
        
        # Create datasets
        self.train_dataset, self.val_dataset, self.test_dataset = self.data_processor.create_datasets(
            train_file=self.data_config.train_file,
            test_file=self.data_config.test_file,
            train_split_ratio=self.data_config.train_split_ratio
        )
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader = self.data_processor.create_data_loaders(
            self.train_dataset,
            self.val_dataset,
            self.test_dataset,
            batch_size=self.training_config.batch_size,
            eval_batch_size=self.training_config.eval_batch_size
        )
        
        self.logger.info(f"Training samples: {len(self.train_dataset):,}")
        self.logger.info(f"Validation samples: {len(self.val_dataset):,}")
        if self.test_dataset:
            self.logger.info(f"Test samples: {len(self.test_dataset):,}")
        
        # Visualize class distribution
        train_labels = [self.train_dataset[i]['labels'].item() for i in range(len(self.train_dataset))]
        self.visualizer.plot_class_distribution(train_labels)
    
    def train_model(self) -> Dict[str, Any]:
        """Train the model."""
        if self.model is None:
            self.initialize_model()
        
        if not hasattr(self, 'train_loader'):
            self.prepare_data()
        
        # Initialize training service
        self.training_service = TrainingService(
            model=self.model,
            device=self.experiment_config.device,
            output_dir=self.base_dir
        )
        
        self.logger.info("Starting model training...")
        
        # Train the model
        training_history = self.training_service.train(
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            num_epochs=self.training_config.num_epochs,
            learning_rate=self.model_config.learning_rate,
            weight_decay=self.model_config.weight_decay,
            warmup_steps=self.training_config.warmup_steps,
            early_stopping_patience=self.training_config.early_stopping_patience,
            save_steps=self.training_config.save_steps
        )
        
        # Save training summary and export to ONNX
        self.training_service.save_training_summary(tokenizer=self.data_processor.tokenizer)
        
        self.logger.info("Training completed successfully!")
        return training_history
    
    def evaluate_model(self, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate the trained model."""
        if self.model is None:
            self.initialize_model()
        
        if not hasattr(self, 'val_loader'):
            self.prepare_data()
        
        # Load best checkpoint if available
        if checkpoint_path is None:
            checkpoint_path = f"{self.experiment_config.checkpoints_dir}/best_model.pt"
        
        if os.path.exists(checkpoint_path):
            self.logger.info(f"Loading checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.experiment_config.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.logger.info("Evaluating model...")
        
        # Evaluate on validation set
        val_metrics, val_predictions, val_probabilities, val_labels = self.evaluator.evaluate_model(
            self.model, self.val_loader, self.experiment_config.device
        )
        
        # Evaluate on test set if available
        test_metrics = None
        if self.test_loader:
            test_metrics, test_predictions, test_probabilities, test_labels = self.evaluator.evaluate_model(
                self.model, self.test_loader, self.experiment_config.device
            )
            
            # Create comprehensive visualizations for test set
            self.visualizer.create_evaluation_dashboard(
                test_metrics, test_labels, test_predictions, test_probabilities
            )
            
            # Error analysis
            if hasattr(self, 'data_processor'):
                error_df = self.evaluator.analyze_errors(
                    self.model, self.test_loader, self.experiment_config.device,
                    self.data_processor.tokenizer, f"{self.base_dir}/error_analysis"
                )
                if len(error_df) > 0:
                    self.visualizer.plot_error_analysis(error_df)
        else:
            # Use validation set for visualization if no test set
            self.visualizer.create_evaluation_dashboard(
                val_metrics, val_labels, val_predictions, val_probabilities
            )
        
        # Benchmark inference speed
        speed_metrics = self.evaluator.benchmark_inference_speed(
            self.model, self.val_loader, self.experiment_config.device
        )
        
        # Save evaluation results
        evaluation_results = {
            'validation_metrics': val_metrics,
            'test_metrics': test_metrics,
            'speed_metrics': speed_metrics,
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        self.evaluator.save_evaluation_results(
            evaluation_results, self.base_dir, "evaluation_results.json"
        )
        
        self.logger.info("Evaluation completed successfully!")
        self.logger.info(f"Validation F1: {val_metrics['f1']:.4f}")
        if test_metrics:
            self.logger.info(f"Test F1: {test_metrics['f1']:.4f}")
        
        return evaluation_results
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """Run the complete training and evaluation pipeline."""
        self.logger.info("Starting full pipeline...")
        
        # Save configuration
        config_dict = {
            'model_config': self.model_config.__dict__,
            'training_config': self.training_config.__dict__,
            'data_config': self.data_config.__dict__,
            'experiment_config': self.experiment_config.__dict__,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f"{self.base_dir}/config.json", 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
        
        # Run pipeline
        results = {}
        
        # 1. Prepare data
        self.prepare_data()
        results['data_preparation'] = "completed"
        
        # 2. Train model
        training_history = self.train_model()
        results['training_history'] = training_history
        
        # 3. Evaluate model
        evaluation_results = self.evaluate_model()
        results['evaluation_results'] = evaluation_results
        
        # 4. Save final results
        with open(f"{self.base_dir}/final_results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        self.logger.info("Full pipeline completed successfully!")
        return results
    
    def predict(self, texts: list, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
        """Make predictions on new texts."""
        if self.model is None:
            self.initialize_model()
        
        if self.data_processor is None:
            self.initialize_data_processor()
        
        # Try MPS first, fallback to CPU if there are issues
        try:
            device = self.experiment_config.device
            if device == 'mps':
                # Test MPS with a small tensor
                test_tensor = torch.randn(1, 1).to('mps')
                del test_tensor
        except:
            device = 'cpu'
            self.logger.info("MPS device issues detected, falling back to CPU for inference")
        
        # Move model to the correct device
        self.model.to(device)
        
        # Load checkpoint if provided
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                encoding = self.data_processor.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.model_config.max_length,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(device)
                attention_mask = encoding['attention_mask'].to(device)
                
                # Predict
                outputs = self.model(input_ids, attention_mask)
                logits = outputs['logits']
                probs = torch.softmax(logits, dim=-1)
                pred = torch.argmax(logits, dim=-1)
                
                predictions.append(pred.cpu().item())
                probabilities.append(probs.cpu().numpy()[0])
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'class_names': ["No Injection", "Injection"]
        }
