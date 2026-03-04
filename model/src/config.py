from dataclasses import dataclass
import torch


@dataclass
class ModelConfig:
    """Configuration for model architecture and hyperparameters."""
    model_name: str = "distilbert-base-uncased"
    num_labels: int = 2
    hidden_dropout_prob: float = 0.1
    attention_dropout_prob: float = 0.1
    max_length: int = 512
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    

@dataclass
class TrainingConfig:
    """Configuration for training process."""
    batch_size: int = 16
    eval_batch_size: int = 32
    num_epochs: int = 10
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    eval_steps: int = 500
    save_steps: int = 1000
    logging_steps: int = 100
    early_stopping_patience: int = 3
    seed: int = 42
    warmup_steps: int = 100
    

@dataclass
class DataConfig:
    """Configuration for data processing."""
    train_file: str = "data/0000.parquet"
    test_file: str = "data/test-00000-of-00001-701d16158af87368.parquet"
    cache_dir: str = "cache"
    train_split_ratio: float = 0.8
    

@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking and output."""
    experiment_name: str = "prompt_injection_detection"
    output_dir: str = "outputs"
    plots_dir: str = "plots"
    logs_dir: str = "logs"
    checkpoints_dir: str = "checkpoints"
    use_wandb: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def get_config() -> tuple[ModelConfig, TrainingConfig, DataConfig, ExperimentConfig]:
    """Get all configuration objects."""
    return ModelConfig(), TrainingConfig(), DataConfig(), ExperimentConfig()
