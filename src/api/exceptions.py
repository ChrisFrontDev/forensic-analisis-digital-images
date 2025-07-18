"""Custom exceptions for the API."""

from typing import Optional, Dict, Any, List


class APIException(Exception):
    """Base API exception class."""
    
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_type: str = "api_error",
        error_code: str = "generic_error",
        details: Optional[Dict[str, Any]] = None
    ):
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.error_code = error_code
        self.details = details or {}
        super().__init__(self.message)


class ValidationException(APIException):
    """Exception for validation errors."""
    
    def __init__(
        self,
        message: str,
        validation_errors: List[Dict[str, Any]],
        field: Optional[str] = None
    ):
        self.validation_errors = validation_errors
        self.field = field
        super().__init__(
            message=message,
            status_code=422,
            error_type="validation_error",
            error_code="validation_failed"
        )


class FileProcessingException(APIException):
    """Exception for file processing errors."""
    
    def __init__(self, message: str, file_name: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=400,
            error_type="file_processing_error",
            error_code="file_processing_failed",
            details={"file_name": file_name} if file_name else None
        )


class ModelException(APIException):
    """Exception for model-related errors."""
    
    def __init__(self, message: str, model_name: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=503,
            error_type="model_error",
            error_code="model_unavailable",
            details={"model_name": model_name} if model_name else None
        )


class DetectionException(APIException):
    """Exception for detection processing errors."""
    
    def __init__(self, message: str, engine_name: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=500,
            error_type="detection_error",
            error_code="detection_failed",
            details={"engine_name": engine_name} if engine_name else None
        )


class ConfigurationException(APIException):
    """Exception for configuration errors."""
    
    def __init__(self, message: str, config_key: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=500,
            error_type="configuration_error",
            error_code="configuration_invalid",
            details={"config_key": config_key} if config_key else None
        )


class ResourceException(APIException):
    """Exception for resource-related errors."""
    
    def __init__(self, message: str, resource_type: Optional[str] = None):
        super().__init__(
            message=message,
            status_code=507,
            error_type="resource_error",
            error_code="resource_unavailable",
            details={"resource_type": resource_type} if resource_type else None
        )