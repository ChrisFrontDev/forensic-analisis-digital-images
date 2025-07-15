"""Data models for image processing and API responses."""

from .image import (
    ImageFormat,
    TamperingType,
    DetectionMethod,
    ImageMetadata,
    ImageData,
    DetectionScore,
    DetectionResult,
)

from .api import (
    DetectionRequest,
    BatchDetectionRequest,
    DetectionResponse,
    BatchDetectionResponse,
    HealthCheckResponse,
    ErrorResponse,
    ValidationErrorResponse,
    FileUploadInfo,
    ProcessingStats,
)

from .validation import (
    ValidationError,
    ImageValidator,
    RequestValidator,
)

__all__ = [
    # Image models
    "ImageFormat",
    "TamperingType", 
    "DetectionMethod",
    "ImageMetadata",
    "ImageData",
    "DetectionScore",
    "DetectionResult",
    
    # API models
    "DetectionRequest",
    "BatchDetectionRequest",
    "DetectionResponse",
    "BatchDetectionResponse",
    "HealthCheckResponse",
    "ErrorResponse",
    "ValidationErrorResponse",
    "FileUploadInfo",
    "ProcessingStats",
    
    # Validation utilities
    "ValidationError",
    "ImageValidator",
    "RequestValidator",
]