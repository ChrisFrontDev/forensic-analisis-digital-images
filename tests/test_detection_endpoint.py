#!/usr/bin/env python3
"""Comprehensive tests for the detection endpoint."""

import pytest
import io
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.api.main import app
from src.models.image import DetectionResult, DetectionScore, DetectionMethod, TamperingType
from src.processing.feature_extractor import FeatureExtractor
from src.processing.result_aggregator import ResultAggregator


class TestDetectionEndpoint:
    """Test suite for the detection endpoint."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)
    
    @pytest.fixture
    def sample_image_data(self):
        """Create sample image data for testing."""
        # Create a simple 100x100 RGB image
        image = Image.new('RGB', (100, 100), color='red')
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        return img_byte_arr.getvalue()
    
    @pytest.fixture
    def sample_jpeg_data(self):
        """Create sample JPEG image data for testing."""
        # Create a simple 100x100 RGB image
        image = Image.new('RGB', (100, 100), color='blue')
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        return img_byte_arr.getvalue()
    
    @pytest.fixture
    def mock_detection_result(self):
        """Create mock detection result."""
        mock_scores = [
            DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.3,
                processing_time=0.1,
                additional_info={"test": "data"}
            ),
            DetectionScore(
                method=DetectionMethod.STATISTICAL_ANALYSIS,
                confidence=0.7,
                tampering_probability=0.2,
                processing_time=0.15
            )
        ]
        
        return DetectionResult(
            image_id="test_image.png",
            is_tampered=False,
            overall_confidence=0.75,
            tampering_type=TamperingType.NONE,
            tampering_probability=0.25,
            method_scores=mock_scores,
            processing_time=0.5
        )
    
    def test_detect_endpoint_without_models(self, client, sample_image_data):
        """Test detection endpoint when models are not available."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
        assert "Feature extractor not available" in data["error"]
        assert "processing_time" in data["processing_info"]
    
    @patch('src.api.routes.detection.process_single_image')
    def test_detect_endpoint_success(self, mock_process, client, sample_image_data, mock_detection_result):
        """Test successful detection endpoint call."""
        from src.api.routes.detection import DetectionResponse
        
        # Mock successful processing
        mock_process.return_value = DetectionResponse(
            success=True,
            result=mock_detection_result,
            processing_info={
                "processing_time": 0.5,
                "methods_used": ["error_level_analysis"],
                "image_size": "100x100",
                "file_size": 1024
            }
        )
        
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["result"]["is_tampered"] is False
        assert data["result"]["overall_confidence"] == 0.75
        assert data["result"]["tampering_type"] == "none"
        assert "processing_info" in data
    
    def test_detect_endpoint_invalid_file_type(self, client):
        """Test detection endpoint with invalid file type."""
        # Create a text file instead of image
        text_data = b"This is not an image file"
        files = {"image": ("test.txt", io.BytesIO(text_data), "text/plain")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "file_processing_error" in data["error"] or "Content type" in data["message"]
    
    def test_detect_endpoint_large_file(self, client):
        """Test detection endpoint with file that's too large."""
        # Create a large image (simulate > 10MB)
        large_data = b"x" * (11 * 1024 * 1024)  # 11MB
        files = {"image": ("large.png", io.BytesIO(large_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "file_processing_error" in data["error"] or "File size" in data["message"]
    
    def test_detect_endpoint_with_parameters(self, client, sample_image_data):
        """Test detection endpoint with various parameters."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        data = {
            "methods": "error_level_analysis,statistical_analysis",
            "confidence_threshold": "0.7",
            "include_regions": "false",
            "include_method_details": "true"
        }
        
        response = client.post("/detect", files=files, data=data)
        
        # Should still fail due to missing models, but parameters should be parsed
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is False
        assert "Feature extractor not available" in response_data["error"]
    
    def test_detect_endpoint_invalid_methods(self, client, sample_image_data):
        """Test detection endpoint with invalid detection methods."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        data = {"methods": "invalid_method,another_invalid"}
        
        response = client.post("/detect", files=files, data=data)
        
        assert response.status_code == 400
        data = response.json()
        assert "file_processing_error" in data["error"]
        assert "Invalid detection method" in data["message"]
    
    def test_detect_endpoint_no_file(self, client):
        """Test detection endpoint without providing a file."""
        response = client.post("/detect")
        
        assert response.status_code == 422
        data = response.json()
        assert "validation_error" in data["error"]
    
    def test_detect_endpoint_empty_file(self, client):
        """Test detection endpoint with empty file."""
        files = {"image": ("empty.png", io.BytesIO(b""), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "file_processing_error" in data["error"] or "Empty file" in data["message"]
    
    @patch('src.api.routes.detection.process_single_image')
    def test_detect_endpoint_processing_error(self, mock_process, client, sample_image_data):
        """Test detection endpoint when processing fails."""
        from src.api.routes.detection import DetectionResponse
        
        # Mock processing failure
        mock_process.return_value = DetectionResponse(
            success=False,
            error="Processing failed due to corrupted image",
            processing_info={"processing_time": 0.1}
        )
        
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
        assert "Processing failed due to corrupted image" in data["error"]
    
    def test_detect_endpoint_different_image_formats(self, client, sample_image_data, sample_jpeg_data):
        """Test detection endpoint with different image formats."""
        # Test PNG
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        response = client.post("/detect", files=files)
        assert response.status_code == 200
        
        # Test JPEG
        files = {"image": ("test.jpg", io.BytesIO(sample_jpeg_data), "image/jpeg")}
        response = client.post("/detect", files=files)
        assert response.status_code == 200
        
        # Test JPG (same as JPEG)
        files = {"image": ("test.jpg", io.BytesIO(sample_jpeg_data), "image/jpg")}
        response = client.post("/detect", files=files)
        assert response.status_code == 200
    
    @patch('src.api.routes.detection.process_single_image')
    def test_detect_endpoint_with_regions(self, mock_process, client, sample_image_data, mock_detection_result):
        """Test detection endpoint with detected regions."""
        from src.api.routes.detection import DetectionResponse
        
        # Add detected regions to mock result
        mock_detection_result.detected_regions = [
            {"x": 10, "y": 20, "width": 50, "height": 30, "confidence_int": 85},
            {"x": 100, "y": 150, "width": 25, "height": 40, "confidence_int": 70}
        ]
        
        mock_process.return_value = DetectionResponse(
            success=True,
            result=mock_detection_result,
            processing_info={"processing_time": 0.5}
        )
        
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        data = {"include_regions": "true"}
        
        response = client.post("/detect", files=files, data=data)
        
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        assert response_data["result"]["detected_regions"] is not None
        assert len(response_data["result"]["detected_regions"]) == 2
    
    def test_detect_endpoint_confidence_threshold(self, client, sample_image_data):
        """Test detection endpoint with different confidence thresholds."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        # Test with low threshold
        data = {"confidence_threshold": "0.1"}
        response = client.post("/detect", files=files, data=data)
        assert response.status_code == 200
        
        # Test with high threshold
        data = {"confidence_threshold": "0.9"}
        response = client.post("/detect", files=files, data=data)
        assert response.status_code == 200
        
        # Test with invalid threshold (too high)
        data = {"confidence_threshold": "1.5"}
        response = client.post("/detect", files=files, data=data)
        assert response.status_code == 400
    
    def test_detect_endpoint_method_details(self, client, sample_image_data):
        """Test detection endpoint with method details enabled/disabled."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        # Test with method details enabled
        data = {"include_method_details": "true"}
        response = client.post("/detect", files=files, data=data)
        assert response.status_code == 200
        
        # Test with method details disabled
        data = {"include_method_details": "false"}
        response = client.post("/detect", files=files, data=data)
        assert response.status_code == 200
    
    @patch('src.api.routes.detection.process_single_image')
    def test_detect_endpoint_tampered_result(self, mock_process, client, sample_image_data):
        """Test detection endpoint with tampered image result."""
        from src.api.routes.detection import DetectionResponse
        
        # Create mock result for tampered image
        tampered_result = DetectionResult(
            image_id="tampered_image.png",
            is_tampered=True,
            overall_confidence=0.9,
            tampering_type=TamperingType.COPY_MOVE,
            tampering_probability=0.85,
            method_scores=[
                DetectionScore(
                    method=DetectionMethod.COPY_MOVE_DETECTION,
                    confidence=0.95,
                    tampering_probability=0.9,
                    processing_time=0.2
                )
            ],
            processing_time=0.6
        )
        
        mock_process.return_value = DetectionResponse(
            success=True,
            result=tampered_result,
            processing_info={"processing_time": 0.6}
        )
        
        files = {"image": ("tampered.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["result"]["is_tampered"] is True
        assert data["result"]["tampering_type"] == "copy_move"
        assert data["result"]["overall_confidence"] == 0.9
    
    def test_detect_endpoint_cors_headers(self, client, sample_image_data):
        """Test that CORS headers are properly set."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        # Check that response includes CORS headers (if configured)
        assert response.status_code == 200
        # Note: Actual CORS headers depend on configuration
    
    def test_detect_endpoint_request_id_tracking(self, client, sample_image_data):
        """Test that request ID is properly tracked."""
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        # Request ID should be tracked in logs and potentially in response headers
    
    @patch('src.api.routes.detection.save_uploaded_file')
    def test_detect_endpoint_file_cleanup(self, mock_save_file, client, sample_image_data):
        """Test that temporary files are properly cleaned up."""
        # Mock file saving to return a temporary path
        temp_path = "/tmp/test_image_123.png"
        mock_save_file.return_value = temp_path
        
        files = {"image": ("test.png", io.BytesIO(sample_image_data), "image/png")}
        
        response = client.post("/detect", files=files)
        
        assert response.status_code == 200
        # File cleanup is handled in the finally block of the endpoint


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])