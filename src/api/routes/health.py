"""Health check endpoints."""

import time
import psutil
import shutil
from typing import Dict, Any

from fastapi import APIRouter, Request
from src.models.api import HealthCheckResponse

router = APIRouter()


@router.get("/", response_model=HealthCheckResponse)
async def health_check(request: Request):
    """
    Health check endpoint for system monitoring.
    
    Returns system status, uptime, and model availability.
    """
    # Calculate uptime
    start_time = getattr(request.app.state, 'start_time', time.time())
    uptime = time.time() - start_time
    
    # Get models status
    models_loaded = getattr(request.app.state, 'models_loaded', {})
    
    # Get system metrics
    memory_info = get_memory_info()
    disk_info = get_disk_info()
    
    return HealthCheckResponse(
        status="healthy",
        version="1.0.0",
        uptime=uptime,
        models_loaded=models_loaded,
        memory_usage=memory_info,
        disk_space=disk_info
    )


@router.get("/detailed", response_model=Dict[str, Any])
async def detailed_health_check(request: Request):
    """
    Detailed health check with comprehensive system information.
    """
    start_time = getattr(request.app.state, 'start_time', time.time())
    uptime = time.time() - start_time
    
    # Get models status
    models_loaded = getattr(request.app.state, 'models_loaded', {})
    
    # System information
    system_info = {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "cpu_count": psutil.cpu_count(),
        "memory": get_memory_info(),
        "disk": get_disk_info(),
        "boot_time": psutil.boot_time(),
        "load_average": psutil.getloadavg() if hasattr(psutil, 'getloadavg') else None
    }
    
    # Process information
    process = psutil.Process()
    process_info = {
        "pid": process.pid,
        "memory_percent": process.memory_percent(),
        "cpu_percent": process.cpu_percent(),
        "num_threads": process.num_threads(),
        "create_time": process.create_time()
    }
    
    return {
        "status": "healthy",
        "version": "1.0.0",
        "uptime": uptime,
        "models_loaded": models_loaded,
        "system": system_info,
        "process": process_info,
        "timestamp": time.time()
    }


@router.get("/ready")
async def readiness_check(request: Request):
    """
    Readiness check - returns 200 if service is ready to handle requests.
    """
    models_loaded = getattr(request.app.state, 'models_loaded', {})
    
    # Check if critical models are loaded
    critical_models = ['feature_extractor', 'result_aggregator']
    ready = all(models_loaded.get(model, False) for model in critical_models)
    
    if ready:
        return {"status": "ready", "message": "Service is ready to handle requests"}
    else:
        failed_models = [model for model in critical_models if not models_loaded.get(model, False)]
        return {
            "status": "not_ready",
            "message": f"Service not ready. Failed models: {failed_models}"
        }


@router.get("/live")
async def liveness_check():
    """
    Liveness check - returns 200 if service is alive.
    """
    return {"status": "alive", "timestamp": time.time()}


def get_memory_info() -> Dict[str, float]:
    """Get memory usage information."""
    try:
        memory = psutil.virtual_memory()
        return {
            "total_gb": memory.total / (1024**3),
            "available_gb": memory.available / (1024**3),
            "used_gb": memory.used / (1024**3),
            "percent": memory.percent
        }
    except Exception:
        return {"error": "Unable to get memory info"}


def get_disk_info() -> Dict[str, float]:
    """Get disk usage information."""
    try:
        disk = shutil.disk_usage("/")
        return {
            "total_gb": disk.total / (1024**3),
            "free_gb": disk.free / (1024**3),
            "used_gb": (disk.total - disk.free) / (1024**3),
            "percent": ((disk.total - disk.free) / disk.total) * 100
        }
    except Exception:
        return {"error": "Unable to get disk info"}