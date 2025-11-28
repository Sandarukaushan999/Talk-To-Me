"""Evaluation script for trained model."""
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from src.config import MODELS_DIR
from src.preprocessing import load_all_samples

def evaluate_model():
    """Evaluate the trained model on the full dataset."""
    print("="*50)
    print("Model Evaluation")
    print("="*50)
    
    # Load model
    model_path = MODELS_DIR / "sign_language_model.h5"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    print(f"\n1. Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # Load label encoder
    label_encoder_path = MODELS_DIR / "label_encoder.npy"
    if not label_encoder_path.exists():
        raise FileNotFoundError(f"Label encoder not found at {label_encoder_path}")
    
    label_encoder_classes = np.load(label_encoder_path, allow_pickle=True)
    print(f"   Loaded {len(label_encoder_classes)} classes: {label_encoder_classes}")
    
    # Load data
    print("\n2. Loading data...")
    X, y = load_all_samples()
    
    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    label_encoder.classes_ = label_encoder_classes
    y_encoded = label_encoder.transform(y)
    
    # Split data (same as training)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Evaluate on validation set
    print("\n3. Evaluating on validation set...")
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"   Validation Loss: {val_loss:.4f}")
    print(f"   Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    
    # Predictions
    print("\n4. Generating predictions...")
    y_pred = model.predict(X_val, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification report
    print("\n5. Classification Report:")
    print("="*50)
    print(classification_report(
        y_val, y_pred_classes,
        target_names=label_encoder_classes,
        digits=4
    ))
    
    # Confusion matrix
    print("\n6. Confusion Matrix:")
    print("="*50)
    cm = confusion_matrix(y_val, y_pred_classes)
    print(cm)
    
    # Plot confusion matrix
    print("\n7. Saving confusion matrix plot...")
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(label_encoder_classes))
    plt.xticks(tick_marks, label_encoder_classes, rotation=45)
    plt.yticks(tick_marks, label_encoder_classes)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    confusion_matrix_path = MODELS_DIR / "confusion_matrix.png"
    plt.savefig(confusion_matrix_path)
    print(f"   Saved to: {confusion_matrix_path}")
    
    print("\n" + "="*50)
    print("Evaluation Complete!")
    print("="*50)

if __name__ == "__main__":
    evaluate_model()

