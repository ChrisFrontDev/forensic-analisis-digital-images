#!/usr/bin/env python3
"""Test script for the detection endpoint."""

import sys
import io
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from fastapi.testclient import TestClient
from src.api.main import app

def test_detection_endpoint():
    """Test the detection endpoint with a sample image."""
    client = TestClient(app)
    
    # Create a simple test image (1x1 pixel PNG)
    test_image_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\tpHYs\x00\x00\x0b\x13\x00\x00\x0b\x13\x01\x00\x9a\x9c\x18\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xdd\x8d\xb4\x1c\x00\x00\x00\x00IEND\xaeB`\x82'
    
    # Test the detection endpoint
    files = {"image": ("test.png", io.BytesIO(test_image_data), "image/png")}
    
    try:
        response = client.post("/detect", files=files)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = test_detection_endpoint()
    print(f"Test {'PASSED' if success else 'FAILED'}")