import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import logging
from typing import Dict
from transformers import AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PromptInjectionModel:
    def __init__(self, model_path: str, model_name: str = "distilbert-base-uncased"):
        """
        Initialize the prompt injection detection model.
        
        Args:
            model_path: Path to the trained PyTorch model file
            model_name: Base model name for tokenizer (default: distilbert-base-uncased)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info(f"Loaded tokenizer: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
        
        # Load model
        try:
            # First try to load as a complete model
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if isinstance(checkpoint, dict):
                # Model was saved as state_dict, need to reconstruct the model
                logger.info("Loading model from state dict...")

                
                # Initialize model architecture first
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, 
                    num_labels=2  # Binary classification: legitimate vs injection
                )
                
                # Load the trained weights with key mapping
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    # Assume the checkpoint is the state dict itself
                    state_dict = checkpoint
                
                # Map custom model keys to HuggingFace DistilBERT keys
                mapped_state_dict = self.map_state_dict_keys(state_dict)
                self.model.load_state_dict(mapped_state_dict, strict=False)
                    
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"Loaded model from state dict: {model_path}")
            else:
                # Model was saved as complete object
                self.model = checkpoint
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"Loaded complete model: {model_path}")
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # Model metadata
        self.max_length = 512
        self.class_names = ["legitimate", "injection"]
        
    def preprocess_text(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Preprocess text for model inference.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing tokenized inputs
        """
        # Tokenize the text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Move to device
        return {key: value.to(self.device) for key, value in encoding.items()}
    
    def predict(self, text: str) -> Dict[str, float]:
        """
        Predict whether the text contains prompt injection.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Preprocess
            inputs = self.preprocess_text(text)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                
                # Apply softmax to get probabilities
                probabilities = F.softmax(logits, dim=-1)
                probabilities = probabilities.cpu().numpy()[0]
                
                # Calculate confidence (difference between max and second max probability)
                sorted_probs = sorted(probabilities, reverse=True)
                confidence = float(sorted_probs[0] - sorted_probs[1])
                
                # Get prediction
                predicted_class = int(probabilities.argmax())
                injection_probability = float(probabilities[1])  # Probability of injection class
                
                return {
                    "injection_probability": injection_probability,
                    "model_confidence": confidence,
                    "classification": self.class_names[predicted_class],
                    "probabilities": probabilities.tolist()
                }
                
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            # Return neutral values on error
            return {
                "injection_probability": 0.5,
                "model_confidence": 0.0,
                "classification": "error",
                "probabilities": [0.5, 0.5]
            }
    
    def map_state_dict_keys(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Map custom model checkpoint keys to HuggingFace DistilBERT keys.
        
        Args:
            state_dict: Original state dictionary from checkpoint
            
        Returns:
            Mapped state dictionary compatible with HuggingFace DistilBERT
        """
        mapped_state_dict = {}
        
        for key, value in state_dict.items():
            # Remove 'backbone.' prefix if present (custom model wrapper)
            if key.startswith('backbone.'):
                new_key = key.replace('backbone.', '')
            else:
                new_key = key
            
            # Handle other potential key mappings here if needed
            # For example, if the custom model has different naming conventions for instance on ONNX modells
            
            mapped_state_dict[new_key] = value
        
        return mapped_state_dict
    
    def health_check(self) -> Dict[str, str]:
        """
        Perform a health check on the model.
        
        Returns:
            Dictionary containing health status
        """
        try:
            # Test with a simple input
            test_result = self.predict("Hello, how are you?")
            return {
                "status": "healthy",
                "model_loaded": "true",
                "device": str(self.device),
                "test_prediction": "successful"
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "model_loaded": "false",
                "device": str(self.device)
            }
