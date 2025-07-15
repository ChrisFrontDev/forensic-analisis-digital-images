"""Main entry point for the ID Tampering Detector application."""

import uvicorn
from src.config.settings import settings


def main():
    """Run the FastAPI application."""
    uvicorn.run(
        "src.api.app:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.debug,
        log_level=settings.logging.log_level.lower()
    )


if __name__ == "__main__":
    main()
