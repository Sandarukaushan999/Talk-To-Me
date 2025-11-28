"""Model architecture definitions."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.config import TIMESTEPS, N_FEATURES, LEARNING_RATE

def build_lstm_model(num_classes: int):
    """
    Build an LSTM-based model for sequence classification.
    
    Args:
        num_classes: Number of gesture classes
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(TIMESTEPS, N_FEATURES)),
        
        # LSTM layers
        layers.LSTM(128, return_sequences=True, dropout=0.2),
        layers.LSTM(64, return_sequences=False, dropout=0.2),
        
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def build_cnn_lstm_model(num_classes: int):
    """
    Build a CNN + LSTM hybrid model.
    
    Args:
        num_classes: Number of gesture classes
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(TIMESTEPS, N_FEATURES)),
        
        # 1D Convolutional layers
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        
        # LSTM layers
        layers.LSTM(128, return_sequences=True, dropout=0.2),
        layers.LSTM(64, return_sequences=False, dropout=0.2),
        
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def get_model(model_type: str = "lstm", num_classes: int = None):
    """
    Get a model by type.
    
    Args:
        model_type: "lstm" or "cnn_lstm"
        num_classes: Number of classes (required)
    
    Returns:
        Compiled Keras model
    """
    if num_classes is None:
        raise ValueError("num_classes must be provided")
    
    if model_type == "lstm":
        return build_lstm_model(num_classes)
    elif model_type == "cnn_lstm":
        return build_cnn_lstm_model(num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

