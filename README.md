# Talk To Me - Sign Language Recognition System

A complete full-stack system for recognizing custom sign language gestures from video input, with real-time prediction and text-to-speech capabilities.

## Architecture

```
┌─────────────┐
│  Frontend   │  React + TypeScript + Vite
│  (Web UI)   │  - Camera access
└──────┬──────┘  - Frame capture
       │         - Prediction display
       │         - Text-to-speech
       │
       │ HTTP POST
       │ (base64 image)
       ▼
┌─────────────┐
│   Backend    │  FastAPI
│   (Python)   │  - Loads trained model
└──────┬──────┘  - MediaPipe landmark extraction
       │         - Model prediction
       │
       │ Uses
       ▼
┌─────────────┐
│  ML Module   │  TensorFlow/Keras
│  (Python)    │  - Data collection
└─────────────┘  - Model training
                 - Evaluation
```

## Project Structure

```
talk-to-me/
├── ml/                    # Machine Learning module
│   ├── data/
│   │   ├── raw/          # Raw video data (optional)
│   │   └── processed/    # Processed landmark sequences
│   ├── models/           # Trained models
│   └── src/              # ML source code
│       ├── data_collection.py
│       ├── preprocessing.py
│       ├── model_definitions.py
│       ├── training.py
│       └── evaluation.py
│
├── backend/              # FastAPI backend
│   ├── app/
│   │   ├── core/        # Configuration
│   │   ├── models/      # ML model loader, DTOs
│   │   ├── services/    # Prediction service
│   │   └── api/         # API routes
│   └── tests/
│
└── frontend/            # React frontend
    └── src/
        ├── api/         # API client
        ├── features/    # Feature modules
        │   ├── camera/
        │   ├── prediction/
        │   └── tts/
        └── pages/
```

## Quick Start

### 1. ML Module - Collect Data & Train Model

```bash
cd ml

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Collect gesture samples
python -m src.data_collection --gesture HELLO --num-samples 50
python -m src.data_collection --gesture THANK_YOU --num-samples 50

# Train model
python -m src.training --model-type lstm

# Evaluate model
python -m src.evaluation
```

See `ml/README.md` for detailed instructions.

### 2. Backend - Start API Server

```bash
cd backend

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Create .env file (copy from .env.example)
# Set MODEL_PATH and LABEL_ENCODER_PATH

# Start server
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

See `backend/README.md` for detailed instructions.

### 3. Frontend - Start Web App

```bash
cd frontend

# Install dependencies
npm install

# Create .env file (copy from .env.example)
# Set VITE_API_URL=http://localhost:8000

# Start dev server
npm run dev
```

The app will be available at `http://localhost:5173`

See `frontend/README.md` for detailed instructions.

## End-to-End Workflow

1. **Collect Training Data**:
   - Run data collection script for each gesture
   - Collect at least 30-50 samples per gesture
   - Vary lighting and hand positions

2. **Train Model**:
   - Run training script
   - Model will be saved to `ml/models/`
   - Check evaluation metrics

3. **Start Backend**:
   - Ensure model files exist
   - Start FastAPI server
   - Verify `/health` endpoint works

4. **Start Frontend**:
   - Start Vite dev server
   - Allow camera access
   - Perform gestures in front of camera

5. **Test Recognition**:
   - Perform a trained gesture
   - See prediction appear on screen
   - Listen to text-to-speech output

## Configuration

### Backend `.env`:
```env
MODEL_PATH=../ml/models/sign_language_model.h5
LABEL_ENCODER_PATH=../ml/models/label_encoder.npy
FRONTEND_ORIGINS=http://localhost:5173,http://localhost:3000
```

### Frontend `.env`:
```env
VITE_API_URL=http://localhost:8000
```

## Technology Stack

### ML & Backend:
- Python 3.11
- TensorFlow/Keras
- MediaPipe (hand/pose landmarks)
- OpenCV (video processing)
- FastAPI (REST API)
- uvicorn (ASGI server)

### Frontend:
- React 18
- TypeScript
- Vite
- Tailwind CSS
- Axios (HTTP client)
- Web Speech API (TTS)
- WebRTC (camera access)

## Development Notes

- **Model Accuracy**: Accuracy depends on data quality and quantity. Collect diverse samples for better generalization.
- **Real-time Performance**: Frame capture is debounced (1 second intervals) to reduce API calls.
- **CORS**: Backend is configured to allow requests from frontend origins.
- **Error Handling**: All components include error handling and user feedback.

## Troubleshooting

### Model not found
- Ensure you've trained the model first (see ML module)
- Check that model paths in `.env` are correct

### Camera not working
- Check browser permissions
- Try a different browser
- Ensure HTTPS in production (HTTP works for localhost)

### Predictions not working
- Verify backend is running
- Check browser console for errors
- Verify API URL in frontend `.env`

### Low accuracy
- Collect more training samples
- Ensure consistent gesture performance
- Try different model architectures
- Check evaluation metrics

## License

This project is for educational and personal use.

