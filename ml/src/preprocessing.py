"""Data preprocessing functions for training."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, TIMESTEPS, N_FEATURES

def load_all_samples():
    """
    Load all gesture samples from processed data directory.
    
    Returns:
        X: numpy array of shape (n_samples, TIMESTEPS, N_FEATURES)
        y: numpy array of labels (strings)
    """
    X = []
    y = []
    
    # Iterate through gesture directories
    for gesture_dir in PROCESSED_DATA_DIR.iterdir():
        if not gesture_dir.is_dir():
            continue
        
        gesture_name = gesture_dir.name
        
        # Load all samples for this gesture
        for sample_file in gesture_dir.glob("*.npy"):
            sequence = np.load(sample_file)
            
            # Ensure sequence has correct shape
            if sequence.shape[0] < TIMESTEPS:
                # Pad with zeros if too short
                padding = np.zeros((TIMESTEPS - sequence.shape[0], N_FEATURES))
                sequence = np.vstack([sequence, padding])
            elif sequence.shape[0] > TIMESTEPS:
                # Truncate if too long
                sequence = sequence[:TIMESTEPS]
            
            # Ensure correct feature dimension
            if sequence.shape[1] != N_FEATURES:
                # Reshape or pad as needed
                if sequence.shape[1] < N_FEATURES:
                    padding = np.zeros((TIMESTEPS, N_FEATURES - sequence.shape[1]))
                    sequence = np.hstack([sequence, padding])
                else:
                    sequence = sequence[:, :N_FEATURES]
            
            X.append(sequence)
            y.append(gesture_name)
    
    if len(X) == 0:
        raise ValueError(f"No samples found in {PROCESSED_DATA_DIR}. Please collect data first.")
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    
    print(f"Loaded {len(X)} samples from {len(np.unique(y))} gesture classes")
    print(f"Sample shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    
    return X, y

def prepare_data(test_size=0.2, random_state=42):
    """
    Load data and prepare for training.
    
    Args:
        test_size: Proportion of data to use for validation
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_val, y_train, y_val, label_encoder
    """
    X, y = load_all_samples()
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    print(f"\nData split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Number of classes: {len(label_encoder.classes_)}")
    
    return X_train, X_val, y_train, y_val, label_encoder

