"""Tests for FastAPI application structure."""

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint returns correct information."""
    response = client.get("/")
    assert response.status_code == 200
    
    data = response.json()
    assert data["message"] == "ID Tampering Detection API"
    assert data["version"] == "1.0.0"
    assert data["status"] == "running"
    assert data["docs_url"] == "/docs"


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health/")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"
    assert "uptime" in data
    assert "models_loaded" in data
    assert "memory_usage" in data
    assert "disk_space" in data


def test_health_ready():
    """Test readiness check endpoint."""
    response = client.get("/health/ready")
    assert response.status_code == 200
    
    data = response.json()
    assert "status" in data
    assert "message" in data


def test_health_live():
    """Test liveness check endpoint."""
    response = client.get("/health/live")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "alive"
    assert "timestamp" in data


def test_monitoring_stats():
    """Test monitoring stats endpoint."""
    response = client.get("/monitoring/stats")
    assert response.status_code == 200
    
    data = response.json()
    assert "total_requests" in data
    assert "successful_requests" in data
    assert "failed_requests" in data


def test_monitoring_metrics():
    """Test monitoring metrics endpoint."""
    response = client.get("/monitoring/metrics")
    assert response.status_code == 200
    
    data = response.json()
    assert "uptime_seconds" in data
    assert "models_status" in data
    assert "processing_stats" in data
    assert "timestamp" in data


def test_security_headers():
    """Test security headers are present."""
    response = client.get("/")
    
    # Check for request ID header
    assert "X-Request-ID" in response.headers
    assert "X-Process-Time" in response.headers


if __name__ == "__main__":
    pytest.main([__file__])