"""Prediction API routes."""
from fastapi import APIRouter, HTTPException
from app.models.dto import PredictionRequest, PredictionResponse, HandLandmarks
from app.services.prediction_service import predict_gesture_from_image
from app.models.ml_model import get_model
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict_gesture(request: PredictionRequest):
    """
    Predict gesture from an image frame using accumulated sequence.
    
    Args:
        request: PredictionRequest containing base64-encoded image
    
    Returns:
        PredictionResponse with label and confidence (empty label if confidence too low)
    
    Raises:
        HTTPException: If prediction fails
    """
    try:
        # Use a lower confidence threshold so valid gestures surface more reliably
        # Lower threshold helps with detection when model confidence is borderline
        label, confidence, landmarks = predict_gesture_from_image(
            request.image_base64, 
            min_confidence=0.3  # Lowered from 0.5 to catch more gestures
        )
        
        # Always return a valid response, even if label is empty
        return PredictionResponse(
            label=label or "",
            confidence=confidence or 0.0,
            landmarks=landmarks if landmarks is not None else None,
        )
    
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        # Return empty prediction instead of error for better UX
        return PredictionResponse(label="", confidence=0.0)
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        # Return empty prediction instead of 500 error for better UX
        return PredictionResponse(label="", confidence=0.0)


@router.post("/predict/reset")
async def reset_prediction_buffer():
    """
    Reset the prediction buffer (clear accumulated frames).
    Useful when starting a new gesture sequence.
    """
    try:
        model = get_model()
        model.clear_buffer()
        logger.info("Prediction buffer cleared")
        return {"status": "buffer_cleared"}
    except Exception as e:
        logger.error(f"Error clearing buffer: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear buffer: {str(e)}"
        )

