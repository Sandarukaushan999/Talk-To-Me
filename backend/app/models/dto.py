"""Data Transfer Objects (DTOs) for API requests and responses."""
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request model for gesture prediction."""
    image_base64: str = Field(..., description="Base64-encoded image frame")


class PredictionResponse(BaseModel):
    """Response model for gesture prediction."""
    label: str = Field(..., description="Predicted gesture label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence (0-1)")

