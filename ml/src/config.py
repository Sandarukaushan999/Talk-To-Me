"""Configuration constants for ML pipeline."""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
RAW_DATA_DIR.mkdir(exist_ok=True)
PROCESSED_DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Model parameters
TIMESTEPS = 30  # Number of frames per sequence
N_FEATURES = 126  # MediaPipe Holistic: 21 hand landmarks * 3 (x,y,z) * 2 hands = 126
# Or if using only one hand: 21 * 3 = 63

# Training parameters
BATCH_SIZE = 32
EPOCHS = 50
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 0.001

# MediaPipe settings
MEDIAPIPE_HANDS = True
MEDIAPIPE_HOLISTIC = True  # Use holistic for full body (hands + pose)

