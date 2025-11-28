"""Tests for prediction functionality."""
import numpy as np
import pytest
from app.models.ml_model import SignLanguageModel
from app.services.prediction_service import decode_base64_image, extract_landmarks_from_image
from pathlib import Path
import cv2
import base64


def create_dummy_image_base64() -> str:
    """Create a dummy base64-encoded image for testing."""
    # Create a simple test image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (500, 380), (255, 255, 255), -1)
    
    # Encode to base64
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64


def test_decode_base64_image():
    """Test base64 image decoding."""
    img_base64 = create_dummy_image_base64()
    image = decode_base64_image(img_base64)
    
    assert image is not None
    assert image.shape[2] == 3  # BGR channels


def test_extract_landmarks():
    """Test landmark extraction from image."""
    img_base64 = create_dummy_image_base64()
    image = decode_base64_image(img_base64)
    landmarks = extract_landmarks_from_image(image)
    
    assert landmarks is not None
    assert landmarks.shape == (126,)  # 63 per hand * 2


@pytest.mark.skipif(
    not Path("../ml/models/sign_language_model.h5").exists(),
    reason="Model not trained yet"
)
def test_model_prediction():
    """Test model prediction with dummy landmarks."""
    from app.core.config import settings
    
    model = SignLanguageModel(
        settings.get_model_path(),
        settings.get_label_encoder_path()
    )
    
    # Create dummy landmark sequence
    dummy_landmarks = np.random.rand(30, 126).astype(np.float32)
    
    label, confidence = model.predict_from_landmarks(dummy_landmarks)
    
    assert label is not None
    assert isinstance(label, str)
    assert 0.0 <= confidence <= 1.0


def test_model_singleton():
    """Test that get_model returns the same instance."""
    from app.models.ml_model import get_model
    
    model1 = get_model()
    model2 = get_model()
    
    assert model1 is model2

