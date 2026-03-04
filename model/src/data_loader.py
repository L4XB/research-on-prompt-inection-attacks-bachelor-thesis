import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional
import os
from sklearn.model_selection import train_test_split
from collections import Counter


class PromptInjectionDataset(Dataset):
    """Dataset class for prompt injection detection."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class DataProcessor:
    """Handles data loading and preprocessing operations."""
    
    def __init__(self, model_name: str, max_length: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_data(self, train_file: str, test_file: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Load training and test data from parquet files."""
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"Training file not found: {train_file}")
        
        train_df = pd.read_parquet(train_file)
        test_df = None
        
        if test_file and os.path.exists(test_file):
            test_df = pd.read_parquet(test_file)
        
        return train_df, test_df
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[List[str], List[int]]:
        """Extract texts and labels from dataframe."""
        texts = df['text'].astype(str).tolist()
        labels = df['label'].astype(int).tolist()
        return texts, labels
    
    def create_datasets(self, train_file: str, test_file: Optional[str] = None, 
                       train_split_ratio: float = 0.8) -> Tuple[PromptInjectionDataset, PromptInjectionDataset, Optional[PromptInjectionDataset]]:
        """Create train, validation, and test datasets."""
        train_df, test_df = self.load_data(train_file, test_file)
        
        train_texts, train_labels = self.prepare_data(train_df)
        
        if len(set(train_labels)) != 2:
            print(f"Warning: Expected 2 classes but found {len(set(train_labels))}")
        
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_texts, train_labels, 
            test_size=1-train_split_ratio, 
            random_state=42, 
            stratify=train_labels
        )
        
        train_dataset = PromptInjectionDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        val_dataset = PromptInjectionDataset(val_texts, val_labels, self.tokenizer, self.max_length)
        
        test_dataset = None
        if test_df is not None:
            test_texts, test_labels = self.prepare_data(test_df)
            test_dataset = PromptInjectionDataset(test_texts, test_labels, self.tokenizer, self.max_length)
        
        return train_dataset, val_dataset, test_dataset
    
    def create_data_loaders(self, train_dataset: PromptInjectionDataset, 
                           val_dataset: PromptInjectionDataset,
                           test_dataset: Optional[PromptInjectionDataset],
                           batch_size: int = 16, 
                           eval_batch_size: int = 32) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
        """Create data loaders for training, validation, and testing."""
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        test_loader = None
        if test_dataset:
            test_loader = DataLoader(
                test_dataset,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )
        
        return train_loader, val_loader, test_loader
    
    def get_class_weights(self, labels: List[int]) -> torch.Tensor:
        """Calculate class weights for imbalanced datasets."""

        label_counts = Counter(labels)
        total_samples = len(labels)
        num_classes = len(label_counts)
        
        weights = []
        for i in range(num_classes):
            weight = total_samples / (num_classes * label_counts[i])
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float)
