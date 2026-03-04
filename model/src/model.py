import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Dict, Optional


class PromptInjectionClassifier(nn.Module):
    """Transformer-based classifier for prompt injection detection."""
    
    def __init__(self, model_name: str, num_labels: int = 2, 
                 hidden_dropout_prob: float = 0.1, 
                 attention_dropout_prob: float = 0.1):
        super().__init__()
        
        self.num_labels = num_labels
        self.model_name = model_name
        
        config = AutoConfig.from_pretrained(model_name)
        config.hidden_dropout_prob = hidden_dropout_prob
        config.attention_probs_dropout_prob = attention_dropout_prob
        
        self.backbone = AutoModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(hidden_dropout_prob),
            nn.Linear(config.hidden_size // 2, num_labels)
        )
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize classifier weights."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: torch.Tensor, 
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        last_hidden_state = outputs.last_hidden_state
        pooled_output = last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions
        }
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Make predictions without computing loss."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            predictions = torch.argmax(outputs['logits'], dim=-1)
        return predictions
    
    def predict_proba(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Get prediction probabilities."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            probabilities = torch.softmax(outputs['logits'], dim=-1)
        return probabilities
    
    def get_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Extract embeddings from the model."""
        self.eval()
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        # Use [CLS] token for DistilBERT
        return outputs.last_hidden_state[:, 0, :]


class EnsembleClassifier(nn.Module):
    """Ensemble of multiple prompt injection classifiers."""
    
    def __init__(self, models: list, weights: Optional[list] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = weights if weights else [1.0] * len(models)
        self.num_models = len(models)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through ensemble."""
        all_logits = []
        
        for model in self.models:
            outputs = model(input_ids, attention_mask)
            all_logits.append(outputs['logits'])
        
        weighted_logits = torch.zeros_like(all_logits[0])
        total_weight = sum(self.weights)
        
        for i, logits in enumerate(all_logits):
            weighted_logits += (self.weights[i] / total_weight) * logits
        
        return {'logits': weighted_logits}
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Make ensemble predictions."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            predictions = torch.argmax(outputs['logits'], dim=-1)
        return predictions
