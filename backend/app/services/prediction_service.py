"""Prediction service for processing images and making predictions."""
import base64
import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple
import logging

from app.models.ml_model import get_model

logger = logging.getLogger(__name__)

# Initialize MediaPipe (same configuration as training)
mp_holistic = mp.solutions.holistic


def decode_base64_image(image_base64: str) -> np.ndarray:
    """
    Decode base64-encoded image string to OpenCV image.
    
    Args:
        image_base64: Base64-encoded image string (with or without data URL prefix)
    
    Returns:
        OpenCV image (BGR format)
    """
    # Remove data URL prefix if present
    if ',' in image_base64:
        image_base64 = image_base64.split(',')[1]
    
    # Decode base64
    image_bytes = base64.b64decode(image_base64)
    
    # Convert to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    
    # Decode image
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Failed to decode image from base64 string")
    
    return image


def extract_landmarks_from_image(image: np.ndarray) -> np.ndarray:
    """
    Extract hand landmarks from image using MediaPipe.
    
    Args:
        image: OpenCV image (BGR format)
    
    Returns:
        Landmark features array of shape (126,) - same as training
    """
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process with MediaPipe Holistic
    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:
        results = holistic.process(image_rgb)
    
    landmarks = []
    
    # Extract left hand landmarks (21 points * 3 coords = 63)
    if results.left_hand_landmarks:
        for landmark in results.left_hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
    else:
        landmarks.extend([0.0] * 63)  # Padding if no hand detected
    
    # Extract right hand landmarks (21 points * 3 coords = 63)
    if results.right_hand_landmarks:
        for landmark in results.right_hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
    else:
        landmarks.extend([0.0] * 63)  # Padding if no hand detected
    
    return np.array(landmarks, dtype=np.float32)


def predict_gesture_from_image(image_base64: str) -> Tuple[str, float]:
    """
    Predict gesture from base64-encoded image.
    
    Args:
        image_base64: Base64-encoded image string
    
    Returns:
        Tuple of (label, confidence)
    
    Raises:
        ValueError: If image cannot be decoded or processed
        RuntimeError: If model prediction fails
    """
    try:
        # Decode image
        image = decode_base64_image(image_base64)
        logger.debug(f"Decoded image with shape: {image.shape}")
        
        # Extract landmarks
        landmarks = extract_landmarks_from_image(image)
        logger.debug(f"Extracted landmarks with shape: {landmarks.shape}")
        
        # Get model and predict
        model = get_model()
        label, confidence = model.predict_from_landmarks(landmarks)
        
        logger.info(f"Prediction: {label} (confidence: {confidence:.4f})")
        
        return label, confidence
    
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}", exc_info=True)
        raise

