"""ML model loader and prediction wrapper."""
import numpy as np
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None
from pathlib import Path
from typing import Tuple, Optional, List
import logging
from collections import deque

logger = logging.getLogger(__name__)


class SignLanguageModel:
    """Wrapper for loading and using the trained sign language recognition model."""
    
    def __init__(self, model_path: Path, label_encoder_path: Path, sequence_length: int = 30):
        """
        Initialize the model.
        
        Args:
            model_path: Path to the trained model (.h5 file)
            label_encoder_path: Path to the label encoder (.npy file)
            sequence_length: Number of frames in a sequence (default: 30)
        """
        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        self.model: Optional[tf.keras.Model] = None
        self.label_encoder_classes: Optional[np.ndarray] = None
        self.sequence_length = sequence_length
        self.frame_buffer: deque = deque(maxlen=sequence_length)
        
        self._load_model()
        self._load_label_encoder()
    
    def _load_model(self):
        """Load the trained model."""
        if not self.model_path.exists():
            logger.warning(
                f"Model file not found at {self.model_path}. "
                "Please train the model first (see ml/README.md)."
                "The API will continue but predictions will fail."
            )
            # Don't raise error - let the API start but predictions will fail gracefully
            return
        
        if not TENSORFLOW_AVAILABLE:
            logger.warning("TensorFlow is not available. Model cannot be loaded.")
            self.model = None
            return
        
        logger.info(f"Loading model from {self.model_path}")
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.model = None
    
    def _load_label_encoder(self):
        """Load the label encoder."""
        if not self.label_encoder_path.exists():
            logger.warning(
                f"Label encoder file not found at {self.label_encoder_path}. "
                "Please train the model first (see ml/README.md)."
            )
            # Don't raise error - let the API start but predictions will fail gracefully
            return
        
        logger.info(f"Loading label encoder from {self.label_encoder_path}")
        try:
            self.label_encoder_classes = np.load(
                self.label_encoder_path, allow_pickle=True
            )
            logger.info(f"Label encoder loaded. Classes: {self.label_encoder_classes}")
        except Exception as e:
            logger.error(f"Failed to load label encoder: {e}")
            self.label_encoder_classes = None
    
    def add_frame(self, landmarks: np.ndarray):
        """
        Add a frame to the sequence buffer.
        
        Args:
            landmarks: Array of shape (N_FEATURES,) - single frame landmarks
        """
        if landmarks.ndim != 1:
            raise ValueError(f"Expected 1D array, got shape: {landmarks.shape}")
        self.frame_buffer.append(landmarks.copy())
    
    def predict_from_sequence(self, min_confidence: float = 0.5) -> Tuple[str, float]:
        """
        Predict gesture from accumulated sequence buffer.
        
        Args:
            min_confidence: Minimum confidence threshold (default: 0.5)
        
        Returns:
            Tuple of (label, confidence) or ("", 0.0) if confidence too low
        """
        if self.model is None or self.label_encoder_classes is None:
            logger.warning("Model not loaded - cannot make predictions")
            return "", 0.0
        
        # Require only a small number of frames so the system starts predicting sooner.
        if len(self.frame_buffer) < 3:
            logger.debug(f"Buffer too small: {len(self.frame_buffer)} frames")
            return "", 0.0
        
        try:
            # Build sequence from buffer
            sequence = np.array(list(self.frame_buffer))
            
            # Check if sequence is valid
            if sequence.size == 0 or sequence.shape[1] == 0:
                logger.warning("Empty sequence buffer")
                return "", 0.0
            
            # Ensure correct length
            if sequence.shape[0] < self.sequence_length:
                # Pad with last frame if too short
                last_frame = sequence[-1] if sequence.shape[0] > 0 else np.zeros(sequence.shape[1])
                padding = np.tile(last_frame, (self.sequence_length - sequence.shape[0], 1))
                sequence = np.vstack([sequence, padding])
            elif sequence.shape[0] > self.sequence_length:
                # Use most recent frames
                sequence = sequence[-self.sequence_length:]
            
            # NOTE:
            # In some deployment environments (especially on Windows) MediaPipe may be
            # unavailable due to dependency conflicts. In that case both the training
            # pipeline and the runtime can end up using zero-valued landmark vectors.
            # Previously, we treated an all‑zero sequence as "no hands detected" and
            # bailed out early, which completely disabled predictions in those
            # environments even when a model had been trained on the same type of data.
            #
            # We now always pass the sequence through the model and rely on the
            # confidence threshold to decide whether to emit a label. This keeps
            # training and inference behaviour consistent.
            
            # Add batch dimension without extra normalization to match training distribution
            sequence_batch = np.expand_dims(sequence, axis=0)
            
            # Predict
            predictions = self.model.predict(sequence_batch, verbose=0)
            
            # Get predicted class and confidence
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            label = str(self.label_encoder_classes[predicted_class_idx])
            
            # Filter by confidence threshold
            if confidence < min_confidence:
                logger.debug(f"Low confidence: {confidence:.4f} < {min_confidence}")
                return "", 0.0
            
            return label, confidence
        
        except Exception as e:
            logger.error(f"Error in predict_from_sequence: {str(e)}", exc_info=True)
            return "", 0.0
    
    def predict_from_landmarks(self, sequence: np.ndarray, min_confidence: float = 0.5) -> Tuple[str, float]:
        """
        Predict gesture from landmark sequence (legacy method for single predictions).
        
        Args:
            sequence: Array of shape (TIMESTEPS, N_FEATURES) or (N_FEATURES,)
            min_confidence: Minimum confidence threshold (default: 0.5)
        
        Returns:
            Tuple of (label, confidence) or ("", 0.0) if confidence too low
        """
        if self.model is None or self.label_encoder_classes is None:
            raise RuntimeError("Model not loaded")
        
        # If single frame, add to buffer and use sequence prediction
        if sequence.ndim == 1:
            self.add_frame(sequence)
            return self.predict_from_sequence(min_confidence)
        
        # Already a sequence
        if sequence.ndim == 2:
            if sequence.shape[0] < self.sequence_length:
                # Pad if too short
                last_frame = sequence[-1] if sequence.shape[0] > 0 else np.zeros(sequence.shape[1])
                padding = np.tile(last_frame, (self.sequence_length - sequence.shape[0], 1))
                sequence = np.vstack([sequence, padding])
            elif sequence.shape[0] > self.sequence_length:
                # Use most recent frames
                sequence = sequence[-self.sequence_length:]
        else:
            raise ValueError(f"Invalid sequence shape: {sequence.shape}")
        
        # Add batch dimension
        sequence_batch = np.expand_dims(sequence, axis=0)
        
        # Predict
        predictions = self.model.predict(sequence_batch, verbose=0)
        
        # Get predicted class and confidence
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        label = str(self.label_encoder_classes[predicted_class_idx])
        
        # Filter by confidence threshold
        if confidence < min_confidence:
            return "", 0.0
        
        return label, confidence
    
    def clear_buffer(self):
        """Clear the frame buffer."""
        self.frame_buffer.clear()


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

