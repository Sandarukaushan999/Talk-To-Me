"""ML model loader and prediction wrapper."""
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SignLanguageModel:
    """Wrapper for loading and using the trained sign language recognition model."""
    
    def __init__(self, model_path: Path, label_encoder_path: Path):
        """
        Initialize the model.
        
        Args:
            model_path: Path to the trained model (.h5 file)
            label_encoder_path: Path to the label encoder (.npy file)
        """
        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        self.model: Optional[tf.keras.Model] = None
        self.label_encoder_classes: Optional[np.ndarray] = None
        
        self._load_model()
        self._load_label_encoder()
    
    def _load_model(self):
        """Load the trained model."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Please train the model first (see ml/README.md)."
            )
        
        logger.info(f"Loading model from {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        logger.info("Model loaded successfully")
    
    def _load_label_encoder(self):
        """Load the label encoder."""
        if not self.label_encoder_path.exists():
            raise FileNotFoundError(
                f"Label encoder file not found at {self.label_encoder_path}. "
                "Please train the model first (see ml/README.md)."
            )
        
        logger.info(f"Loading label encoder from {self.label_encoder_path}")
        self.label_encoder_classes = np.load(
            self.label_encoder_path, allow_pickle=True
        )
        logger.info(f"Label encoder loaded. Classes: {self.label_encoder_classes}")
    
    def predict_from_landmarks(self, sequence: np.ndarray) -> Tuple[str, float]:
        """
        Predict gesture from landmark sequence.
        
        Args:
            sequence: Array of shape (TIMESTEPS, N_FEATURES) or (N_FEATURES,)
                     If single frame, it will be repeated to match TIMESTEPS
        
        Returns:
            Tuple of (label, confidence)
        """
        if self.model is None or self.label_encoder_classes is None:
            raise RuntimeError("Model not loaded")
        
        # Ensure sequence is 2D
        if sequence.ndim == 1:
            # Single frame - repeat to match TIMESTEPS
            sequence = np.tile(sequence, (30, 1))
        elif sequence.ndim == 2:
            # Already a sequence
            if sequence.shape[0] < 30:
                # Pad if too short
                padding = np.zeros((30 - sequence.shape[0], sequence.shape[1]))
                sequence = np.vstack([sequence, padding])
            elif sequence.shape[0] > 30:
                # Truncate if too long
                sequence = sequence[:30]
        else:
            raise ValueError(f"Invalid sequence shape: {sequence.shape}")
        
        # Add batch dimension
        sequence = np.expand_dims(sequence, axis=0)
        
        # Predict
        predictions = self.model.predict(sequence, verbose=0)
        
        # Get predicted class and confidence
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        label = str(self.label_encoder_classes[predicted_class_idx])
        
        return label, confidence


# Global model instance (singleton pattern)
_model_instance: Optional[SignLanguageModel] = None


def get_model() -> SignLanguageModel:
    """Get or create the global model instance."""
    global _model_instance
    if _model_instance is None:
        from app.core.config import settings
        _model_instance = SignLanguageModel(
            settings.get_model_path(),
            settings.get_label_encoder_path()
        )
    return _model_instance

