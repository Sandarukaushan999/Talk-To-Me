# ML Module - Sign Language Recognition

This module handles data collection, model training, and evaluation for sign language gesture recognition.

## Setup

1. Create a virtual environment:
```bash
python -m venv .venv
```

2. Activate the virtual environment:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Collection

Collect gesture samples from your webcam:

```bash
python -m src.data_collection --gesture HELLO --num-samples 50
```

**Instructions:**
- Press **SPACE** to start recording a sample
- Perform the gesture while the camera records
- The system will record 30 frames per sample
- Repeat for the specified number of samples
- Press **q** to quit early

**Tips:**
- Collect samples for multiple gestures (e.g., HELLO, THANK_YOU, YES, NO)
- Try to vary lighting and hand positions for better generalization
- Aim for at least 30-50 samples per gesture

## Training

Train the model on collected data:

```bash
python -m src.training --model-type lstm
```

Options:
- `--model-type`: Choose `lstm` or `cnn_lstm` (default: `lstm`)
- `--no-history`: Skip saving training history

The training script will:
1. Load all samples from `data/processed/`
2. Split data into training/validation sets
3. Train the model with early stopping
4. Save the model to `models/sign_language_model.h5`
5. Save the label encoder to `models/label_encoder.npy`

## Evaluation

Evaluate the trained model:

```bash
python -m src.evaluation
```

This will:
- Load the trained model
- Evaluate on the validation set
- Print accuracy metrics
- Generate a confusion matrix plot

## Output Files

- `models/sign_language_model.h5`: Trained model
- `models/label_encoder.npy`: Label encoder (maps class indices to gesture names)
- `models/best_model.h5`: Best model during training (based on validation accuracy)
- `models/training_history.npy`: Training history (optional)
- `models/confusion_matrix.png`: Confusion matrix visualization

## Data Structure

```
data/
  processed/
    HELLO/
      sample_0000.npy
      sample_0001.npy
      ...
    THANK_YOU/
      sample_0000.npy
      ...
```

Each `.npy` file contains a numpy array of shape `(30, 126)` representing 30 frames of landmark data.

## Model Architecture

The default LSTM model:
- Input: `(30, 126)` - 30 timesteps, 126 features (63 per hand)
- LSTM layers: 128 → 64 units
- Dense layers: 64 → 32 → num_classes
- Output: Softmax over gesture classes

## Notes

- The model accuracy depends on:
  - Quality and quantity of training data
  - Lighting conditions
  - Consistency of gesture performance
  - Model architecture and hyperparameters
- Aim for high accuracy, but expect some variation in real-world conditions
- Collect more diverse samples to improve generalization

