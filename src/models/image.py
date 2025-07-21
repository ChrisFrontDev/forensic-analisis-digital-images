"""Data models for image processing and analysis."""

from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field, validator
import numpy as np


class ImageFormat(str, Enum):
    """Supported image formats."""
    JPEG = "jpeg"
    JPG = "jpg"
    PNG = "png"


class TamperingType(str, Enum):
    """Types of tampering that can be detected."""
    NONE = "none"
    COPY_MOVE = "copy_move"
    SPLICING = "splicing"
    RESAMPLING = "resampling"
    COMPRESSION = "compression"
    METADATA_MANIPULATION = "metadata_manipulation"
    UNKNOWN = "unknown"


class DetectionMethod(str, Enum):
    """Detection methods used in analysis."""
    ERROR_LEVEL_ANALYSIS = "error_level_analysis"
    METADATA_ANALYSIS = "metadata_analysis"
    STATISTICAL_ANALYSIS = "statistical_analysis"
    COPY_MOVE_DETECTION = "copy_move_detection"
    PRNU_ANALYSIS = "prnu_analysis"
    WAVELET_ANALYSIS = "wavelet_analysis"
    RESAMPLING_DETECTION = "resampling_detection"
    JPEG_GHOST_DETECTION = "jpeg_ghost_detection"
    LIGHTING_ANALYSIS = "lighting_analysis"
    CFA_ANALYSIS = "cfa_analysis"
    CNN_CLASSIFIER = "cnn_classifier"
    TRADITIONAL_ML = "traditional_ml"
    ENSEMBLE = "ensemble"


class ImageMetadata(BaseModel):
    """Image metadata extracted from file."""
    
    filename: str
    file_size: int = Field(..., description="File size in bytes")
    format: ImageFormat
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    channels: int = Field(..., ge=1, le=4)
    bit_depth: int = Field(default=8)
    
    # EXIF data
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None
    creation_date: Optional[datetime] = None
    modification_date: Optional[datetime] = None
    gps_coordinates: Optional[Dict[str, float]] = None
    software: Optional[str] = None
    
    # Technical metadata
    compression_quality: Optional[int] = Field(None, ge=0, le=100)
    color_space: Optional[str] = None
    dpi: Optional[tuple[int, int]] = None
    
    @validator('file_size')
    def validate_file_size(cls, v):
        if v <= 0:
            raise ValueError('File size must be positive')
        if v > 50 * 1024 * 1024:  # 50MB limit
            raise ValueError('File size exceeds maximum allowed size')
        return v


class ImageData(BaseModel):
    """Core image data container."""
    
    metadata: ImageMetadata
    image_array: Optional[np.ndarray] = Field(None, exclude=True)
    image_hash: Optional[str] = None
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            np.ndarray: lambda v: v.tolist() if v is not None else None,
            datetime: lambda v: v.isoformat()
        }
    
    @validator('image_hash')
    def validate_image_hash(cls, v):
        if v and len(v) != 64:  # SHA-256 hash length
            raise ValueError('Image hash must be 64 characters long')
        return v


class DetectionScore(BaseModel):
    """Individual detection method score."""
    
    method: DetectionMethod
    confidence: float = Field(..., ge=0.0, le=1.0)
    tampering_probability: float = Field(..., ge=0.0, le=1.0)
    detected_regions: Optional[List[Dict[str, Any]]] = None  # Bounding boxes with metadata
    processing_time: float = Field(..., ge=0.0)  # seconds
    additional_info: Optional[Dict[str, Any]] = None
    
    @validator('confidence', 'tampering_probability')
    def validate_probabilities(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Probability values must be between 0.0 and 1.0')
        return float(v)  # Ensure native Python float
    
    @validator('processing_time')
    def validate_processing_time(cls, v):
        return float(v)  # Ensure native Python float
    
    @validator('additional_info')
    def validate_additional_info(cls, v):
        """Convert any numpy types in additional_info to native Python types."""
        if v is None:
            return v
        
        def convert_numpy_types(obj):
            """Recursively convert numpy types to Python native types."""
            import numpy as np
            
            if isinstance(obj, np.number):
                return obj.item()  # Convert numpy scalar to Python type
            elif isinstance(obj, np.ndarray):
                return obj.tolist()  # Convert numpy array to Python list
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        return convert_numpy_types(v)


class DetectionResult(BaseModel):
    """Complete detection analysis result."""
    
    image_id: str
    is_tampered: bool
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    tampering_type: TamperingType
    tampering_probability: float = Field(..., ge=0.0, le=1.0)
    
    # Individual method scores
    method_scores: List[DetectionScore]
    
    # Processing metadata
    processing_time: float = Field(..., ge=0.0)  # Total processing time in seconds
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    model_version: Optional[str] = None
    
    # Analysis details
    detected_regions: Optional[List[Dict[str, int]]] = None
    confidence_breakdown: Optional[Dict[str, float]] = None
    
    @validator('overall_confidence', 'tampering_probability')
    def validate_probabilities(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Probability values must be between 0.0 and 1.0')
        return v
    
    @validator('method_scores')
    def validate_method_scores(cls, v):
        if not v:
            raise ValueError('At least one detection method score is required')
        return v
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }