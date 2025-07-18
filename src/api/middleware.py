"""Custom middleware for the FastAPI application."""

import logging
import time
import uuid
from typing import Callable
import traceback

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from src.models.api import ErrorResponse

logger = logging.getLogger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware to add unique request ID to each request."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Add request ID to request state and response headers."""
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        
        return response


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for request/response logging."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Log request and response information."""
        start_time = time.time()
        request_id = getattr(request.state, 'request_id', 'unknown')
        
        # Log request
        logger.info(
            f"Request started - ID: {request_id}, Method: {request.method}, "
            f"URL: {request.url}, Client: {request.client.host if request.client else 'unknown'}"
        )
        
        try:
            response = await call_next(request)
            
            # Calculate processing time
            process_time = time.time() - start_time
            
            # Log response
            logger.info(
                f"Request completed - ID: {request_id}, Status: {response.status_code}, "
                f"Processing time: {process_time:.3f}s"
            )
            
            # Add processing time to response headers
            response.headers["X-Process-Time"] = str(process_time)
            
            return response
            
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(
                f"Request failed - ID: {request_id}, Error: {str(e)}, "
                f"Processing time: {process_time:.3f}s"
            )
            raise


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Middleware for centralized error handling."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Handle errors and provide consistent error responses."""
        try:
            return await call_next(request)
        except Exception as e:
            request_id = getattr(request.state, 'request_id', None)
            
            # Log the error
            logger.error(
                f"Unhandled error in request {request_id}: {str(e)}\n"
                f"Traceback: {traceback.format_exc()}"
            )
            
            # Return standardized error response
            error_response = ErrorResponse(
                error="internal_server_error",
                error_code="middleware_error",
                message="An unexpected error occurred while processing the request",
                request_id=request_id,
                details={"error_type": type(e).__name__}
            )
            
            return JSONResponse(
                status_code=500,
                content=error_response.model_dump(mode='json')
            )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Middleware to add security headers."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Add security headers to response."""
        response = await call_next(request)
        
        # Add security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple rate limiting middleware."""
    
    def __init__(self, app, calls_per_minute: int = 60):
        super().__init__(app)
        self.calls_per_minute = calls_per_minute
        self.client_requests = {}  # In production, use Redis or similar
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Apply rate limiting based on client IP."""
        client_ip = request.client.host if request.client else "unknown"
        current_time = time.time()
        
        # Clean old entries (older than 1 minute)
        cutoff_time = current_time - 60
        self.client_requests = {
            ip: [t for t in times if t > cutoff_time]
            for ip, times in self.client_requests.items()
        }
        
        # Check current client's request count
        client_times = self.client_requests.get(client_ip, [])
        
        if len(client_times) >= self.calls_per_minute:
            error_response = ErrorResponse(
                error="rate_limit_exceeded",
                error_code="too_many_requests",
                message=f"Rate limit exceeded. Maximum {self.calls_per_minute} requests per minute.",
                request_id=getattr(request.state, 'request_id', None)
            )
            
            return JSONResponse(
                status_code=429,
                content=error_response.dict(),
                headers={"Retry-After": "60"}
            )
        
        # Add current request time
        client_times.append(current_time)
        self.client_requests[client_ip] = client_times
        
        return await call_next(request)