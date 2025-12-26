"""FastAPI application for health checks and direct API access."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import os

from app.config import settings
from app.predictor import EnsemblePredictor

app = FastAPI(
    title="Sentiment Analysis Service",
    description="Arabic sentiment analysis with dialect detection",
    version="1.0.0"
)

# Initialize predictor (lazy loading)
_predictor: Optional[EnsemblePredictor] = None


def get_predictor() -> EnsemblePredictor:
    """Get or create predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = EnsemblePredictor(
            model_path=settings.model_path,
            use_mock=not os.path.exists(settings.model_path)
        )
    return _predictor


# Request/Response models
class PredictRequest(BaseModel):
    """Request model for single prediction."""
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "شكراً جداً على المساعدة، خدمة ممتازة!"
            }
        }


class PredictBatchRequest(BaseModel):
    """Request model for batch prediction."""
    texts: List[str]

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "شكراً جداً على المساعدة",
                    "ده مش كويس خالص"
                ]
            }
        }


class SentimentResult(BaseModel):
    """Sentiment analysis result."""
    label: str
    score: float
    emotions: List[str]
    dialect: str
    intensity: str


class PredictResponse(BaseModel):
    """Response model for prediction."""
    text: str
    sentiment: SentimentResult


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    mock_mode: bool


# Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Check service health and model status.

    Returns model loading status and whether running in mock mode.
    """
    predictor = get_predictor()
    return HealthResponse(
        status="healthy",
        model_loaded=predictor.session is not None,
        mock_mode=predictor.use_mock
    )


@app.get("/")
async def root():
    """Root endpoint with service info."""
    return {
        "service": "Sentiment Analysis",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Analyze sentiment of a single text.

    Supports Arabic (all dialects) and English text.
    Returns sentiment label, confidence score, detected emotions,
    Arabic dialect, and emotional intensity.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    predictor = get_predictor()
    result = predictor.predict(request.text)

    return PredictResponse(
        text=request.text,
        sentiment=SentimentResult(**result)
    )


@app.post("/predict/batch", response_model=List[PredictResponse])
async def predict_batch(request: PredictBatchRequest):
    """
    Analyze sentiment of multiple texts.

    Limited to 100 texts per request for performance.
    """
    if len(request.texts) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum 100 texts per batch request"
        )

    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")

    predictor = get_predictor()
    results = predictor.predict_batch(request.texts)

    return [
        PredictResponse(
            text=text,
            sentiment=SentimentResult(**result)
        )
        for text, result in zip(request.texts, results)
    ]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
