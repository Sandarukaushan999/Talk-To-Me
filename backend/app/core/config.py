"""Application configuration."""
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List


class Settings(BaseSettings):
    """Application settings."""
    
    # Model paths (relative to backend/ or absolute)
    MODEL_PATH: str = "../ml/models/sign_language_model.h5"
    LABEL_ENCODER_PATH: str = "../ml/models/label_encoder.npy"
    
    # CORS settings (include common dev ports so frontend can call the API)
    FRONTEND_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:3000",
    ]
    
    # API settings
    API_V1_PREFIX: str = "/api/v1"
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    def get_model_path(self) -> Path:
        """Get absolute path to model file."""
        model_path = Path(self.MODEL_PATH)
        if not model_path.is_absolute():
            # Relative to backend directory
            backend_dir = Path(__file__).parent.parent.parent
            model_path = backend_dir / model_path
        return model_path
    
    def get_label_encoder_path(self) -> Path:
        """Get absolute path to label encoder file."""
        encoder_path = Path(self.LABEL_ENCODER_PATH)
        if not encoder_path.is_absolute():
            # Relative to backend directory
            backend_dir = Path(__file__).parent.parent.parent
            encoder_path = backend_dir / encoder_path
        return encoder_path


settings = Settings()

