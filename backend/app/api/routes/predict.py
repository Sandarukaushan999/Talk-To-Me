"""Prediction API routes."""
from fastapi import APIRouter, HTTPException
from app.models.dto import PredictionRequest, PredictionResponse
from app.services.prediction_service import predict_gesture_from_image
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict_gesture(request: PredictionRequest):
    """
    Predict gesture from an image frame.
    
    Args:
        request: PredictionRequest containing base64-encoded image
    
    Returns:
        PredictionResponse with label and confidence
    
    Raises:
        HTTPException: If prediction fails
    """
    try:
        label, confidence = predict_gesture_from_image(request.image_base64)
        
        return PredictionResponse(
            label=label,
            confidence=confidence
        )
    
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process prediction: {str(e)}"
        )

