"""Main FastAPI application for ID tampering detection."""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
import traceback
import psutil
import os

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.models.api import ErrorResponse, ValidationErrorResponse, HealthCheckResponse
from src.config.settings import get_settings
from .routes import detection, health, monitoring
from .middleware import LoggingMiddleware, RequestIDMiddleware, ErrorHandlingMiddleware
from .exceptions import APIException, ValidationException

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for application state
app_start_time = time.time()
models_loaded = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting ID Tampering Detection API")
    
    try:
        # Initialize models and detection engines
        await initialize_models()
        logger.info("Models initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize models: {str(e)}")
        # Continue startup even if some models fail to load
    
    yield
    
    # Shutdown
    logger.info("Shutting down ID Tampering Detection API")
    await cleanup_resources()


async def initialize_models():
    """Initialize detection models and engines."""
    global models_loaded
    
    try:
        # Initialize detection engines
        from ..detection_engines.ml.ensemble_predictor import EnsemblePredictor
        from ..processing.feature_extractor import FeatureExtractor
        from ..processing.result_aggregator import ResultAggregator
        
        # Load ensemble predictor
        try:
            ensemble_predictor = EnsemblePredictor()
            models_loaded['ensemble_predictor'] = True
            logger.info("Ensemble predictor loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load ensemble predictor: {str(e)}")
            models_loaded['ensemble_predictor'] = False
        
        # Initialize feature extractor
        try:
            feature_extractor = FeatureExtractor()
            models_loaded['feature_extractor'] = True
            logger.info("Feature extractor initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize feature extractor: {str(e)}")
            models_loaded['feature_extractor'] = False
        
        # Initialize result aggregator
        try:
            result_aggregator = ResultAggregator()
            models_loaded['result_aggregator'] = True
            logger.info("Result aggregator initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize result aggregator: {str(e)}")
            models_loaded['result_aggregator'] = False
        
        # Store initialized components in app state
        app.state.ensemble_predictor = ensemble_predictor if models_loaded.get('ensemble_predictor') else None
        app.state.feature_extractor = feature_extractor if models_loaded.get('feature_extractor') else None
        app.state.result_aggregator = result_aggregator if models_loaded.get('result_aggregator') else None
        
    except Exception as e:
        logger.error(f"Model initialization failed: {str(e)}")
        raise


async def cleanup_resources():
    """Clean up resources on shutdown."""
    try:
        # Clean up any resources if needed
        logger.info("Resources cleaned up successfully")
    except Exception as e:
        logger.error(f"Error during cleanup: {str(e)}")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()
    
    # Create FastAPI app with lifespan manager
    app = FastAPI(
        title="ID Tampering Detection API",
        description="API for detecting tampering in digital ID documents",
        version="1.0.0",
        docs_url="/docs" if settings.api.debug else None,
        redoc_url="/redoc" if settings.api.debug else None,
        lifespan=lifespan
    )
    
    # Add middleware
    setup_middleware(app, settings)
    
    # Add exception handlers
    setup_exception_handlers(app)
    
    # Include routers
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(detection.router, prefix="/detect", tags=["detection"])
    app.include_router(monitoring.router, prefix="/monitoring", tags=["monitoring"])
    
    # Store app start time and models status
    app.state.start_time = app_start_time
    app.state.models_loaded = models_loaded
    
    return app


def setup_middleware(app: FastAPI, settings):
    """Setup application middleware."""
    
    # Request ID middleware (first)
    app.add_middleware(RequestIDMiddleware)
    
    # Logging middleware
    app.add_middleware(LoggingMiddleware)
    
    # Error handling middleware
    app.add_middleware(ErrorHandlingMiddleware)
    
    # CORS middleware
    if settings.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )
    
    # Trusted host middleware
    if settings.api.allowed_hosts:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=settings.api.allowed_hosts
        )


def setup_exception_handlers(app: FastAPI):
    """Setup custom exception handlers."""
    
    @app.exception_handler(APIException)
    async def api_exception_handler(request: Request, exc: APIException):
        """Handle custom API exceptions."""
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error=exc.error_type,
                error_code=exc.error_code,
                message=exc.message,
                request_id=getattr(request.state, 'request_id', None),
                details=exc.details
            ).model_dump(mode='json')
        )
    
    @app.exception_handler(ValidationException)
    async def validation_exception_handler(request: Request, exc: ValidationException):
        """Handle validation exceptions."""
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ValidationErrorResponse(
                message=exc.message,
                validation_errors=exc.validation_errors
            ).model_dump(mode='json')
        )
    
    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
        """Handle Pydantic validation errors."""
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ValidationErrorResponse(
                message="Request validation failed",
                validation_errors=[
                    {
                        "field": ".".join(str(loc) for loc in error["loc"]),
                        "message": error["msg"],
                        "type": error["type"]
                    }
                    for error in exc.errors()
                ]
            ).model_dump(mode='json')
        )
    
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        """Handle HTTP exceptions."""
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error="http_error",
                error_code=f"http_{exc.status_code}",
                message=exc.detail,
                request_id=getattr(request.state, 'request_id', None)
            ).model_dump(mode='json')
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Handle unexpected exceptions."""
        logger.error(f"Unexpected error: {str(exc)}\n{traceback.format_exc()}")
        
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="internal_server_error",
                error_code="unexpected_error",
                message="An unexpected error occurred",
                request_id=getattr(request.state, 'request_id', None),
                details={"error_type": type(exc).__name__} if get_settings().api.debug else None
            ).model_dump(mode='json')
        )


# Create the app instance
app = create_app()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "ID Tampering Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs_url": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.debug,
        log_level="info"
    )