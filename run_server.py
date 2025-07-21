#!/usr/bin/env python3
"""Run the ID tampering detection API server."""

import uvicorn
from src.config.settings import get_settings

if __name__ == "__main__":
    settings = get_settings()
    
    print("Starting ID Tampering Detection API Server...")
    print(f"Server will be available at: http://{settings.api.host}:{settings.api.port}")
    print("API documentation will be available at: http://localhost:8000/docs")
    
    uvicorn.run(
        "src.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=True,  # Enable auto-reload for development
        log_level="info"
    )