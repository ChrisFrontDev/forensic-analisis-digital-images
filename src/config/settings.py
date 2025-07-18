"""Configuration settings for the ID Tampering Detector system."""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class APISettings(BaseSettings):
    """API configuration settings."""
    
    host: str = Field(default="0.0.0.0", env="API_HOST")
    port: int = Field(default=8000, env="API_PORT")
    debug: bool = Field(default=False, env="DEBUG")
    max_file_size: int = Field(default=10 * 1024 * 1024, env="MAX_FILE_SIZE")  # 10MB
    allowed_extensions: list[str] = Field(default=["jpg", "jpeg", "png"])
    cors_origins: list[str] = Field(default=["*"])
    allowed_hosts: list[str] = Field(default=["*"])
    
    class Config:
        env_file = ".env"


class ModelSettings(BaseSettings):
    """Model configuration settings."""
    
    # CNN Model settings
    cnn_model_path: Optional[str] = Field(default=None, env="CNN_MODEL_PATH")
    cnn_input_size: tuple[int, int] = Field(default=(224, 224))
    cnn_batch_size: int = Field(default=32, env="CNN_BATCH_SIZE")
    
    # Traditional ML settings
    ml_model_path: Optional[str] = Field(default=None, env="ML_MODEL_PATH")
    feature_extraction_timeout: int = Field(default=30, env="FEATURE_TIMEOUT")
    
    # Ensemble settings
    ensemble_weights: Dict[str, float] = Field(default={
        "cnn": 0.6,
        "traditional_ml": 0.4
    })
    confidence_threshold: float = Field(default=0.5, env="CONFIDENCE_THRESHOLD")
    
    class Config:
        env_file = ".env"


class ForensicsSettings(BaseSettings):
    """Digital forensics detection engine settings."""
    
    # Error Level Analysis settings
    ela_quality: int = Field(default=90, env="ELA_QUALITY")
    ela_scale: int = Field(default=10, env="ELA_SCALE")
    
    # Statistical analysis settings
    statistical_window_size: int = Field(default=8, env="STAT_WINDOW_SIZE")
    statistical_threshold: float = Field(default=0.1, env="STAT_THRESHOLD")
    
    # Lighting analysis settings
    lighting_window_size: int = Field(default=16, env="LIGHTING_WINDOW_SIZE")
    lighting_threshold: float = Field(default=0.15, env="LIGHTING_THRESHOLD")
    
    # Copy-move detection settings
    sift_features: int = Field(default=1000, env="SIFT_FEATURES")
    match_threshold: float = Field(default=0.7, env="MATCH_THRESHOLD")
    
    # Metadata analysis settings
    check_exif: bool = Field(default=True, env="CHECK_EXIF")
    check_timestamps: bool = Field(default=True, env="CHECK_TIMESTAMPS")
    
    # CFA analysis settings
    cfa_block_size: int = Field(default=64, env="CFA_BLOCK_SIZE")
    cfa_threshold: float = Field(default=0.15, env="CFA_THRESHOLD")
    
    class Config:
        env_file = ".env"


class TrainingSettings(BaseSettings):
    """Training configuration settings."""
    
    # Dataset settings
    dataset_path: str = Field(default="dataset", env="DATASET_PATH")
    train_split: float = Field(default=0.7, env="TRAIN_SPLIT")
    val_split: float = Field(default=0.2, env="VAL_SPLIT")
    test_split: float = Field(default=0.1, env="TEST_SPLIT")
    
    # Training parameters
    epochs: int = Field(default=100, env="EPOCHS")
    learning_rate: float = Field(default=0.001, env="LEARNING_RATE")
    batch_size: int = Field(default=32, env="BATCH_SIZE")
    early_stopping_patience: int = Field(default=10, env="EARLY_STOPPING_PATIENCE")
    
    # Model saving
    model_save_path: str = Field(default="models", env="MODEL_SAVE_PATH")
    checkpoint_frequency: int = Field(default=10, env="CHECKPOINT_FREQ")
    
    class Config:
        env_file = ".env"


class LoggingSettings(BaseSettings):
    """Logging configuration settings."""
    
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: Optional[str] = Field(default=None, env="LOG_FILE")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT"
    )
    enable_audit_log: bool = Field(default=True, env="ENABLE_AUDIT_LOG")
    audit_log_file: str = Field(default="audit.log", env="AUDIT_LOG_FILE")
    
    class Config:
        env_file = ".env"


class Settings:
    """Main settings class that combines all configuration sections."""
    
    def __init__(self):
        self.api = APISettings()
        self.model = ModelSettings()
        self.forensics = ForensicsSettings()
        self.training = TrainingSettings()
        self.logging = LoggingSettings()
        
        # Create necessary directories
        self._create_directories()
    
    def _create_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.training.model_save_path,
            self.training.dataset_path,
            "logs",
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def get_all_settings(self) -> Dict[str, Any]:
        """Get all settings as a dictionary."""
        return {
            "api": self.api.dict(),
            "model": self.model.dict(),
            "forensics": self.forensics.dict(),
            "training": self.training.dict(),
            "logging": self.logging.dict(),
        }


# Global settings instance
_settings = None


def get_settings() -> Settings:
    """Get global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings