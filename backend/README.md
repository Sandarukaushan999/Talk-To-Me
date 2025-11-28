# Backend API - Talk To Me

FastAPI backend for sign language gesture recognition.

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

4. Create a `.env` file (see `.env.example`):
```bash
MODEL_PATH=../ml/models/sign_language_model.h5
LABEL_ENCODER_PATH=../ml/models/label_encoder.npy
FRONTEND_ORIGINS=http://localhost:5173,http://localhost:3000
```

## Running the Server

Start the development server:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### Health Check
```
GET /health
```

### Predict Gesture
```
POST /api/v1/predict
Content-Type: application/json

{
  "image_base64": "base64-encoded-image-string"
}
```

Response:
```json
{
  "label": "HELLO",
  "confidence": 0.95
}
```

## API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Testing

Run tests:
```bash
pytest tests/
```

## Notes

- The model must be trained first (see `ml/README.md`)
- The model is loaded at startup for better performance
- CORS is configured to allow requests from the frontend

