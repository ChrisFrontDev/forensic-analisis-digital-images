"""API request and response models."""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
# Note: UploadFile is imported in the route handlers where needed

from .image import DetectionResult, TamperingType, DetectionMethod


class DetectionRequest(BaseModel):
    """Request model for image tampering detection."""
    
    # Processing options
    methods: Optional[List[DetectionMethod]] = Field(
        default=None,
        description="Specific detection methods to use. If None, all available methods are used."
    )
    confidence_threshold: Optional[float] = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for tampering detection"
    )
    include_regions: bool = Field(
        default=True,
        description="Whether to include detected tampering regions in response"
    )
    include_method_details: bool = Field(
        default=True,
        description="Whether to include individual method scores and details"
    )
    
    # Metadata options
    preserve_metadata: bool = Field(
        default=True,
        description="Whether to preserve and analyze image metadata"
    )
    
    @validator('methods')
    def validate_methods(cls, v):
        if v is not None and len(v) == 0:
            raise ValueError('If methods are specified, at least one method must be provided')
        return v


class BatchDetectionRequest(BaseModel):
    """Request model for batch image processing."""
    
    # Inherits all options from DetectionRequest
    confidence_threshold: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)
    methods: Optional[List[DetectionMethod]] = None
    include_regions: bool = True
    include_method_details: bool = True
    preserve_metadata: bool = True
    
    # Batch-specific options
    max_concurrent: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of images to process concurrently"
    )
    fail_fast: bool = Field(
        default=False,
        description="Whether to stop processing on first error"
    )


class DetectionResponse(BaseModel):
    """Response model for single image detection."""
    
    success: bool
    result: Optional[DetectionResult] = None
    error: Optional[str] = None
    processing_info: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class BatchDetectionResponse(BaseModel):
    """Response model for batch image processing."""
    
    success: bool
    total_images: int
    processed_images: int
    failed_images: int
    
    results: List[DetectionResponse]
    errors: List[Dict[str, str]] = Field(default_factory=list)
    
    # Processing statistics
    total_processing_time: float
    average_processing_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class HealthCheckResponse(BaseModel):
    """Health check response model."""
    
    status: str = "healthy"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str
    uptime: float  # seconds
    
    # System status
    models_loaded: Dict[str, bool] = Field(default_factory=dict)
    memory_usage: Optional[Dict[str, float]] = None
    disk_space: Optional[Dict[str, float]] = None
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ErrorResponse(BaseModel):
    """Standard error response model."""
    
    error: str
    error_code: str
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_id: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ValidationErrorResponse(BaseModel):
    """Validation error response model."""
    
    error: str = "validation_error"
    message: str
    validation_errors: List[Dict[str, Any]]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


# File upload validation models
class FileUploadInfo(BaseModel):
    """File upload information."""
    
    filename: str
    content_type: str
    file_size: int
    
    @validator('file_size')
    def validate_file_size(cls, v):
        max_size = 10 * 1024 * 1024  # 10MB
        if v > max_size:
            raise ValueError(f'File size {v} exceeds maximum allowed size {max_size}')
        return v
    
    @validator('content_type')
    def validate_content_type(cls, v):
        allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
        if v.lower() not in allowed_types:
            raise ValueError(f'Content type {v} not allowed. Allowed types: {allowed_types}')
        return v


# Statistics and monitoring models
class ProcessingStats(BaseModel):
    """Processing statistics model."""
    
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    
    # Detection statistics
    tampered_detected: int = 0
    valid_detected: int = 0
    
    # Performance metrics
    average_processing_time: float = 0.0
    min_processing_time: float = 0.0
    max_processing_time: float = 0.0
    
    # Method usage statistics
    method_usage: Dict[str, int] = Field(default_factory=dict)
    
    # Time-based statistics
    last_reset: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }