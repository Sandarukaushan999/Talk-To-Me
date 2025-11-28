"""Training script for sign language recognition model."""
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path
from src.config import MODELS_DIR, BATCH_SIZE, EPOCHS, VALIDATION_SPLIT
from src.preprocessing import prepare_data
from src.model_definitions import get_model

def train_model(model_type: str = "lstm", save_history: bool = True):
    """
    Train the sign language recognition model.
    
    Args:
        model_type: Type of model to train ("lstm" or "cnn_lstm")
        save_history: Whether to save training history
    """
    print("="*50)
    print("Starting Training")
    print("="*50)
    
    # Load and prepare data
    print("\n1. Loading and preparing data...")
    X_train, X_val, y_train, y_val, label_encoder = prepare_data(
        test_size=VALIDATION_SPLIT
    )
    
    num_classes = len(label_encoder.classes_)
    print(f"   Number of classes: {num_classes}")
    print(f"   Classes: {label_encoder.classes_}")
    
    # Build model
    print(f"\n2. Building {model_type} model...")
    model = get_model(model_type=model_type, num_classes=num_classes)
    model.summary()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Train model
    print(f"\n3. Training model for {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print("\n4. Saving model and label encoder...")
    model_path = MODELS_DIR / "sign_language_model.h5"
    model.save(model_path)
    print(f"   Model saved to: {model_path}")
    
    # Save label encoder
    label_encoder_path = MODELS_DIR / "label_encoder.npy"
    np.save(label_encoder_path, label_encoder.classes_)
    print(f"   Label encoder saved to: {label_encoder_path}")
    
    # Save training history if requested
    if save_history:
        history_path = MODELS_DIR / "training_history.npy"
        np.save(history_path, history.history, allow_pickle=True)
        print(f"   Training history saved to: {history_path}")
    
    # Final evaluation
    print("\n5. Final evaluation on validation set...")
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"   Validation Loss: {val_loss:.4f}")
    print(f"   Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sign language recognition model")
    parser.add_argument("--model-type", type=str, default="lstm",
                       choices=["lstm", "cnn_lstm"],
                       help="Type of model to train (default: lstm)")
    parser.add_argument("--no-history", action="store_true",
                       help="Don't save training history")
    
    args = parser.parse_args()
    train_model(model_type=args.model_type, save_history=not args.no_history)

