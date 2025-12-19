"""Data Transfer Objects (DTOs) for API requests and responses."""
from pydantic import BaseModel, Field
from typing import List, Optional


class PredictionRequest(BaseModel):
    """Request model for gesture prediction."""
    image_base64: str = Field(..., description="Base64-encoded image frame")


class PredictionResponse(BaseModel):
    """Response model for gesture prediction."""
    label: str = Field(..., description="Predicted gesture label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence (0-1)")


class LandmarkPoint(BaseModel):
    """Single 3D landmark point."""

    x: float = Field(..., description="Normalized x coordinate (0-1)")
    y: float = Field(..., description="Normalized y coordinate (0-1)")
    z: float = Field(..., description="Normalized depth coordinate")


class HandLandmarks(BaseModel):
    """
    Container for left and right hand landmarks.
    Each hand contains 21 points, matching MediaPipe Hands indexing.
    """

    left: Optional[List[LandmarkPoint]] = Field(
        default=None, description="Landmarks for the left hand (if detected)"
    )
    right: Optional[List[LandmarkPoint]] = Field(
        default=None, description="Landmarks for the right hand (if detected)"
    )


class PredictionResponse(BaseModel):
    """Response model for gesture prediction including optional landmarks."""

    label: str = Field(..., description="Predicted gesture label")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Prediction confidence (0-1)"
    )
    landmarks: Optional[HandLandmarks] = Field(
        default=None,
        description="Optional hand landmarks for visualization on the client",
    )

