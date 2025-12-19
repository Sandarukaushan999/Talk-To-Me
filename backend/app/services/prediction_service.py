"""Prediction service for processing images and making predictions."""
import base64
import cv2
import numpy as np
from typing import Tuple, Dict, List, Optional, TypedDict
import logging

from app.models.ml_model import get_model

logger = logging.getLogger(__name__)

# Try to use MediaPipe if available
USE_MEDIAPIPE = False
USE_NEW_API = False
mp_holistic = None
hand_landmarker = None

try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        # Old API (mediapipe 0.9.x) - use solutions
        mp_holistic = mp.solutions.holistic
        USE_NEW_API = False
        USE_MEDIAPIPE = True
        logger.info("✓ MediaPipe solutions API detected - hand tracking enabled")
    else:
        # New API (mediapipe 0.10+) - not supported in this backend
        logger.warning("MediaPipe new API detected but not supported. Use mediapipe 0.9.x")
        USE_MEDIAPIPE = False
except ImportError:
    logger.warning("MediaPipe not installed. Install with: pip install mediapipe==0.9.1.0")
    USE_MEDIAPIPE = False
except Exception as e:
    logger.warning(f"MediaPipe import failed: {e}. Landmarks will be zeros.")
    USE_MEDIAPIPE = False

if not USE_MEDIAPIPE:
    logger.warning("⚠ MediaPipe is disabled - gesture recognition will not work properly!")
    logger.warning("  For proper recognition, install Python 3.10 + mediapipe==0.9.1.0")


class LandmarkPointDict(TypedDict):
    """Simple dict representation of a single landmark point."""

    x: float
    y: float
    z: float


class HandLandmarksDict(TypedDict, total=False):
    """
    Container for left and right hand landmarks in a format that
    can be returned via the API and used by the frontend UI.
    """

    left: List[LandmarkPointDict]
    right: List[LandmarkPointDict]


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


def extract_landmarks_from_image(
    image: np.ndarray,
) -> Tuple[np.ndarray, Optional[HandLandmarksDict]]:
    """
    Extract hand landmarks from image using MediaPipe.
    
    Args:
        image: OpenCV image (BGR format)
    
    Returns:
        Tuple containing:
            - Landmark features array of shape (126,) - same as training
            - Optional dict of per-hand landmarks suitable for visualization
    """
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    landmarks_vector: List[float] = []
    viz_landmarks: HandLandmarksDict = {}
    
    if USE_MEDIAPIPE and not USE_NEW_API and mp_holistic:
        # Old API - use Holistic
        try:
            with mp_holistic.Holistic(
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            ) as holistic:
                results = holistic.process(image_rgb)
                
                # Extract left hand landmarks (21 points * 3 coords = 63)
                left_points: List[LandmarkPointDict] = []
                if results.left_hand_landmarks:
                    for landmark in results.left_hand_landmarks.landmark:
                        landmarks_vector.extend([landmark.x, landmark.y, landmark.z])
                        left_points.append(
                            {"x": float(landmark.x), "y": float(landmark.y), "z": float(landmark.z)}
                        )
                    if left_points:
                        viz_landmarks["left"] = left_points
                else:
                    landmarks_vector.extend([0.0] * 63)  # Padding if no hand detected

                # Extract right hand landmarks (21 points * 3 coords = 63)
                right_points: List[LandmarkPointDict] = []
                if results.right_hand_landmarks:
                    for landmark in results.right_hand_landmarks.landmark:
                        landmarks_vector.extend([landmark.x, landmark.y, landmark.z])
                        right_points.append(
                            {"x": float(landmark.x), "y": float(landmark.y), "z": float(landmark.z)}
                        )
                    if right_points:
                        viz_landmarks["right"] = right_points
                else:
                    landmarks_vector.extend([0.0] * 63)  # Padding if no hand detected
        except Exception as e:
            logger.warning(f"MediaPipe processing failed: {e}. Using zero landmarks.")
            landmarks_vector.extend([0.0] * 126)
            return np.array(landmarks_vector, dtype=np.float32), None
    elif USE_MEDIAPIPE and USE_NEW_API:
        # New API - use HandLandmarker
        try:
            # Lazy import to avoid errors if not available
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            from mediapipe import Image as MPImage
            
            # Initialize HandLandmarker if not already done
            global hand_landmarker
            if hand_landmarker is None:
                base_options = python.BaseOptions(model_asset_path=None)  # Use default model
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                hand_landmarker = vision.HandLandmarker.create_from_options(options)
            
            mp_image = MPImage(image_format=vision.ImageFormat.SRGB, data=image_rgb)
            detection_result = hand_landmarker.detect(mp_image)
            
            # Process detected hands
            left_hand_found = False
            right_hand_found = False
            
            # Process hands with handedness information
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                # Get handedness for this hand
                if idx < len(detection_result.handedness):
                    handedness = detection_result.handedness[idx]
                    is_left = handedness[0].category_name == "Left" if handedness else False
                else:
                    # Fallback: first hand is left, second is right
                    is_left = not left_hand_found
                
                hand_points: List[LandmarkPointDict] = []
                for landmark in hand_landmarks:
                    landmarks_vector.extend([landmark.x, landmark.y, landmark.z])
                    hand_points.append(
                        {"x": float(landmark.x), "y": float(landmark.y), "z": float(landmark.z)}
                    )
                
                if is_left and not left_hand_found:
                    viz_landmarks["left"] = hand_points
                    left_hand_found = True
                elif not is_left and not right_hand_found:
                    viz_landmarks["right"] = hand_points
                    right_hand_found = True
            
            # Pad if hands not detected
            if not left_hand_found:
                landmarks_vector.extend([0.0] * 63)
            if not right_hand_found:
                landmarks_vector.extend([0.0] * 63)
        except Exception as e:
            logger.warning(f"MediaPipe new API failed: {e}. Using zero landmarks.")
            landmarks_vector.extend([0.0] * 126)
            return np.array(landmarks_vector, dtype=np.float32), None
    else:
        # MediaPipe not available - return zeros
        logger.debug("MediaPipe not available, returning zero landmarks")
        landmarks_vector.extend([0.0] * 126)

    # If neither hand was detected, return None for visualization landmarks
    viz_landmarks_result: Optional[HandLandmarksDict] = viz_landmarks if viz_landmarks else None

    return np.array(landmarks_vector, dtype=np.float32), viz_landmarks_result


def predict_gesture_from_image(
    image_base64: str, min_confidence: float = 0.6
) -> Tuple[str, float, Optional[HandLandmarksDict]]:
    """
    Predict gesture from base64-encoded image using accumulated sequence.
    
    Args:
        image_base64: Base64-encoded image string
        min_confidence: Minimum confidence threshold (default: 0.6)
    
    Returns:
        Tuple of (label, confidence). Returns ("", 0.0) if confidence too low.
    
    Raises:
        ValueError: If image cannot be decoded or processed
        RuntimeError: If model prediction fails
    """
    try:
        # Decode image
        image = decode_base64_image(image_base64)
        logger.debug(f"Decoded image with shape: {image.shape}")

        # Extract landmarks for prediction and visualization
        landmarks_vector, viz_landmarks = extract_landmarks_from_image(image)
        logger.debug(
            "Extracted landmarks with shape: %s", getattr(landmarks_vector, "shape", None)
        )

        # If MediaPipe failed or is unavailable, we can end up with an all‑zero
        # landmark vector, which means "no hand detected". In that situation we
        # should *not* try to classify anything – otherwise the softmax layer
        # will still pick some label (e.g. "hello") even when the user shows no
        # gesture at all.
        #
        # When all landmarks are zero we therefore return an empty prediction,
        # which the frontend interprets as "no / can't guess".
        if np.all(landmarks_vector == 0):
            logger.debug("All landmarks are zero – treating as 'no gesture'")
            return "", 0.0, None

        # Get model and add frame to buffer, then predict from sequence
        try:
            model = get_model()
            model.add_frame(landmarks_vector)
            
            # Lower confidence threshold for better detection
            # Use even lower threshold to catch more gestures
            effective_min_confidence = max(0.3, min_confidence * 0.7)
            label, confidence = model.predict_from_sequence(
                min_confidence=effective_min_confidence
            )

            if label:
                logger.info(f"Prediction: {label} (confidence: {confidence:.4f})")
            else:
                logger.debug(f"Low confidence or insufficient frames. Confidence: {confidence:.4f}")

            # Always return the visualization landmarks alongside the prediction
            return label, confidence, viz_landmarks
        except Exception as e:
            logger.error(f"Error in prediction: {str(e)}", exc_info=True)
            # Return empty result instead of raising to avoid 500 error
            return "", 0.0, None
    
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}", exc_info=True)
        # Return empty result instead of raising to avoid 500 error
        return "", 0.0, None

