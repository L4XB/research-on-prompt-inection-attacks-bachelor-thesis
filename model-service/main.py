from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import logging
import os
from contextlib import asynccontextmanager
from src.model_loader import PromptInjectionModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instance
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown events."""
    # Startup
    global model
    try:
        model_path = "model/best_model.pt"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = PromptInjectionModel(model_path)
        logger.info("Model service started successfully")
    except Exception as e:
        logger.error(f"Failed to start model service: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Model service shutting down")

app = FastAPI(
    title="Prompt Injection Detection Model Service", 
    version="1.0.0",
    lifespan=lifespan
)


# Request & Response Models
class PredictionRequest(BaseModel):
    prompt: str

class PredictionResponse(BaseModel):
    injection_probability: float
    model_confidence: float
    classification: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: str
    device: str
    test_prediction: str = None
    error: str = None


# Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    health_status = model.health_check()
    return HealthResponse(**health_status)

@app.post("/predict", response_model=PredictionResponse)
async def predict_injection(request: PredictionRequest):
    """Predict if the prompt contains injection attempts."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = model.predict(request.prompt)
        return PredictionResponse(
            injection_probability=result["injection_probability"],
            model_confidence=result["model_confidence"],
            classification=result["classification"]
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Prompt Injection Detection Model Service", "status": "running"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)