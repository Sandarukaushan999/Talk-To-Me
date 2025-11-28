"""FastAPI application entry point."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.routes import predict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Talk To Me API",
    description="Sign Language Recognition API",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(
    predict.router,
    prefix=settings.API_V1_PREFIX,
    tags=["prediction"]
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "talk-to-me-api"}


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    logger.info("Starting up Talk To Me API...")
    try:
        # Pre-load model to check if it's available
        from app.models.ml_model import get_model
        model = get_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.warning(f"Model not loaded at startup: {str(e)}")
        logger.warning("API will start, but predictions will fail until model is available")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

