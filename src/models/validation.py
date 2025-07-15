"""Validation utilities for image processing and API requests."""

import hashlib
import mimetypes
from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image
import numpy as np

from .image import ImageFormat, ImageMetadata
from .api import FileUploadInfo


class ValidationError(Exception):
    """Custom validation error."""
    
    def __init__(self, message: str, error_code: str = "validation_error"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class ImageValidator:
    """Validator for image files and data."""
    
    # Supported formats and their MIME types
    SUPPORTED_FORMATS = {
        ImageFormat.JPEG: ["image/jpeg", "image/jpg"],
        ImageFormat.JPG: ["image/jpeg", "image/jpg"],
        ImageFormat.PNG: ["image/png"],
    }
    
    # File size limits (in bytes)
    MIN_FILE_SIZE = 100  # 100 bytes (more reasonable for small test images)
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    
    # Image dimension limits
    MIN_DIMENSION = 10  # More reasonable for test images
    MAX_DIMENSION = 8192
    
    @classmethod
    def validate_file_upload(cls, file_content: bytes, filename: str, content_type: str) -> FileUploadInfo:
        """Validate uploaded file and return file info."""
        
        # Validate file size
        file_size = len(file_content)
        if file_size < cls.MIN_FILE_SIZE:
            raise ValidationError(
                f"File size {file_size} bytes is too small. Minimum: {cls.MIN_FILE_SIZE} bytes",
                "file_too_small"
            )
        
        if file_size > cls.MAX_FILE_SIZE:
            raise ValidationError(
                f"File size {file_size} bytes exceeds maximum: {cls.MAX_FILE_SIZE} bytes",
                "file_too_large"
            )
        
        # Validate content type
        if not cls._is_supported_content_type(content_type):
            raise ValidationError(
                f"Unsupported content type: {content_type}",
                "unsupported_format"
            )
        
        # Validate file extension
        file_ext = Path(filename).suffix.lower().lstrip('.')
        if not cls._is_supported_extension(file_ext):
            raise ValidationError(
                f"Unsupported file extension: {file_ext}",
                "unsupported_extension"
            )
        
        # Validate actual image content
        try:
            cls._validate_image_content(file_content)
        except ValidationError:
            # Re-raise ValidationError as-is to preserve the specific error code
            raise
        except Exception as e:
            raise ValidationError(
                f"Invalid image content: {str(e)}",
                "invalid_image_content"
            )
        
        return FileUploadInfo(
            filename=filename,
            content_type=content_type,
            file_size=file_size
        )
    
    @classmethod
    def validate_image_metadata(cls, metadata: ImageMetadata) -> None:
        """Validate image metadata."""
        
        # Validate dimensions
        if metadata.width < cls.MIN_DIMENSION or metadata.width > cls.MAX_DIMENSION:
            raise ValidationError(
                f"Image width {metadata.width} is outside allowed range: {cls.MIN_DIMENSION}-{cls.MAX_DIMENSION}",
                "invalid_dimensions"
            )
        
        if metadata.height < cls.MIN_DIMENSION or metadata.height > cls.MAX_DIMENSION:
            raise ValidationError(
                f"Image height {metadata.height} is outside allowed range: {cls.MIN_DIMENSION}-{cls.MAX_DIMENSION}",
                "invalid_dimensions"
            )
        
        # Validate channels
        if metadata.channels not in [1, 3, 4]:  # Grayscale, RGB, RGBA
            raise ValidationError(
                f"Unsupported number of channels: {metadata.channels}",
                "invalid_channels"
            )
        
        # Validate bit depth
        if metadata.bit_depth not in [8, 16]:
            raise ValidationError(
                f"Unsupported bit depth: {metadata.bit_depth}",
                "invalid_bit_depth"
            )
    
    @classmethod
    def validate_image_array(cls, image_array: np.ndarray) -> None:
        """Validate numpy image array."""
        
        if image_array is None:
            raise ValidationError("Image array cannot be None", "null_image_array")
        
        if not isinstance(image_array, np.ndarray):
            raise ValidationError("Image must be a numpy array", "invalid_image_type")
        
        if image_array.ndim not in [2, 3]:
            raise ValidationError(
                f"Image array must be 2D or 3D, got {image_array.ndim}D",
                "invalid_array_dimensions"
            )
        
        if image_array.ndim == 3 and image_array.shape[2] not in [1, 3, 4]:
            raise ValidationError(
                f"Image array must have 1, 3, or 4 channels, got {image_array.shape[2]}",
                "invalid_channels"
            )
        
        # Validate data type
        if image_array.dtype not in [np.uint8, np.uint16, np.float32, np.float64]:
            raise ValidationError(
                f"Unsupported image data type: {image_array.dtype}",
                "invalid_data_type"
            )
        
        # Validate value ranges
        if image_array.dtype in [np.uint8, np.uint16]:
            if np.any(image_array < 0):
                raise ValidationError("Image array contains negative values", "invalid_pixel_values")
        elif image_array.dtype in [np.float32, np.float64]:
            if np.any(image_array < 0.0) or np.any(image_array > 1.0):
                raise ValidationError("Float image array values must be in range [0.0, 1.0]", "invalid_pixel_values")
    
    @classmethod
    def compute_image_hash(cls, image_content: bytes) -> str:
        """Compute SHA-256 hash of image content."""
        return hashlib.sha256(image_content).hexdigest()
    
    @classmethod
    def _is_supported_content_type(cls, content_type: str) -> bool:
        """Check if content type is supported."""
        content_type_lower = content_type.lower()
        for format_types in cls.SUPPORTED_FORMATS.values():
            if content_type_lower in format_types:
                return True
        return False
    
    @classmethod
    def _is_supported_extension(cls, extension: str) -> bool:
        """Check if file extension is supported."""
        extension_lower = extension.lower()
        return extension_lower in [fmt.value for fmt in cls.SUPPORTED_FORMATS.keys()]
    
    @classmethod
    def _validate_image_content(cls, file_content: bytes) -> None:
        """Validate that file content is a valid image."""
        try:
            # Try to open with PIL
            from io import BytesIO
            image = Image.open(BytesIO(file_content))
            
            # Verify the image can be loaded
            image.verify()
            
            # Re-open for dimension check (verify() closes the image)
            image = Image.open(BytesIO(file_content))
            width, height = image.size
            
            if width < cls.MIN_DIMENSION or height < cls.MIN_DIMENSION:
                raise ValidationError(
                    f"Image dimensions {width}x{height} are too small. Minimum: {cls.MIN_DIMENSION}x{cls.MIN_DIMENSION}",
                    "image_too_small"
                )
            
            if width > cls.MAX_DIMENSION or height > cls.MAX_DIMENSION:
                raise ValidationError(
                    f"Image dimensions {width}x{height} are too large. Maximum: {cls.MAX_DIMENSION}x{cls.MAX_DIMENSION}",
                    "image_too_large"
                )
                
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"Failed to validate image content: {str(e)}", "invalid_image_content")


class RequestValidator:
    """Validator for API requests."""
    
    @classmethod
    def validate_detection_methods(cls, methods: Optional[List[str]]) -> None:
        """Validate detection methods list."""
        if methods is None:
            return
        
        if not methods:
            raise ValidationError("Detection methods list cannot be empty", "empty_methods_list")
        
        from .image import DetectionMethod
        valid_methods = [method.value for method in DetectionMethod]
        
        for method in methods:
            if method not in valid_methods:
                raise ValidationError(
                    f"Invalid detection method: {method}. Valid methods: {valid_methods}",
                    "invalid_detection_method"
                )
    
    @classmethod
    def validate_confidence_threshold(cls, threshold: float) -> None:
        """Validate confidence threshold value."""
        if not 0.0 <= threshold <= 1.0:
            raise ValidationError(
                f"Confidence threshold {threshold} must be between 0.0 and 1.0",
                "invalid_confidence_threshold"
            )
    
    @classmethod
    def validate_batch_size(cls, batch_size: int, max_batch_size: int = 50) -> None:
        """Validate batch processing size."""
        if batch_size <= 0:
            raise ValidationError(
                f"Batch size {batch_size} must be positive",
                "invalid_batch_size"
            )
        
        if batch_size > max_batch_size:
            raise ValidationError(
                f"Batch size {batch_size} exceeds maximum allowed: {max_batch_size}",
                "batch_size_too_large"
            )