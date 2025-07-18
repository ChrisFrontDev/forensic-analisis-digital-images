"""Monitoring and statistics endpoints."""

import time
from typing import Dict, Any

from fastapi import APIRouter, Request
from src.models.api import ProcessingStats

router = APIRouter()

# Global statistics (in production, use Redis or database)
processing_stats = ProcessingStats()


@router.get("/stats", response_model=ProcessingStats)
async def get_processing_stats():
    """Get processing statistics."""
    return processing_stats


@router.post("/stats/reset")
async def reset_processing_stats():
    """Reset processing statistics."""
    global processing_stats
    processing_stats = ProcessingStats()
    return {"message": "Statistics reset successfully", "timestamp": time.time()}


@router.get("/metrics")
async def get_metrics(request: Request):
    """Get detailed metrics for monitoring systems."""
    models_loaded = getattr(request.app.state, 'models_loaded', {})
    start_time = getattr(request.app.state, 'start_time', time.time())
    
    return {
        "uptime_seconds": time.time() - start_time,
        "models_status": models_loaded,
        "processing_stats": processing_stats.model_dump(),
        "timestamp": time.time()
    }


def update_processing_stats(
    success: bool,
    processing_time: float,
    is_tampered: bool = None,
    methods_used: list = None
):
    """Update global processing statistics."""
    global processing_stats
    
    processing_stats.total_requests += 1
    
    if success:
        processing_stats.successful_requests += 1
        if is_tampered is not None:
            if is_tampered:
                processing_stats.tampered_detected += 1
            else:
                processing_stats.valid_detected += 1
    else:
        processing_stats.failed_requests += 1
    
    # Update processing time statistics
    if processing_stats.total_requests == 1:
        processing_stats.min_processing_time = processing_time
        processing_stats.max_processing_time = processing_time
        processing_stats.average_processing_time = processing_time
    else:
        processing_stats.min_processing_time = min(
            processing_stats.min_processing_time, processing_time
        )
        processing_stats.max_processing_time = max(
            processing_stats.max_processing_time, processing_time
        )
        
        # Update average (simple moving average)
        total_time = (processing_stats.average_processing_time * 
                     (processing_stats.total_requests - 1) + processing_time)
        processing_stats.average_processing_time = total_time / processing_stats.total_requests
    
    # Update method usage statistics
    if methods_used:
        for method in methods_used:
            processing_stats.method_usage[method] = (
                processing_stats.method_usage.get(method, 0) + 1
            )