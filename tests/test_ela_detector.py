"""Unit tests for Error Level Analysis detector."""

import pytest
import numpy as np
from PIL import Image
from io import BytesIO

from src.detection_engines.traditional.ela_detector import ErrorLevelAnalyzer
from src.models import DetectionMethod, ValidationError


class TestErrorLevelAnalyzer:
    """Test cases for ErrorLevelAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = ErrorLevelAnalyzer(quality=90, scale=10, threshold=0.1)
        
        # Create test images
        self.test_image_rgb = self._create_test_image((100, 100), 'RGB')
        self.test_image_grayscale = self._create_test_image((50, 50), 'L')
        self.test_image_small = self._create_test_image((20, 20), 'RGB')
    
    def _create_test_image(self, size: tuple, mode: str) -> np.ndarray:
        """Create a test image as numpy array."""
        image = Image.new(mode, size, color='red' if mode != 'L' else 128)
        return np.array(image)
    
    def _create_tampered_image(self, size: tuple) -> np.ndarray:
        """Create a synthetic tampered image."""
        # Create base image
        image = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
        
        # Add a "tampered" region with different characteristics
        h, w = size
        tampered_region = np.ones((h//4, w//4, 3), dtype=np.uint8) * 200
        
        # Place tampered region in center
        start_h, start_w = h//2 - h//8, w//2 - w//8
        image[start_h:start_h + h//4, start_w:start_w + w//4] = tampered_region
        
        return image
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization with default parameters."""
        analyzer = ErrorLevelAnalyzer()
        assert analyzer.quality > 0
        assert analyzer.scale > 0
        assert 0.0 <= analyzer.threshold <= 1.0
    
    def test_analyzer_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = ErrorLevelAnalyzer(quality=80, scale=15, threshold=0.2)
        assert analyzer.quality == 80
        assert analyzer.scale == 15
        assert analyzer.threshold == 0.2
    
    def test_analyzer_initialization_invalid_quality(self):
        """Test analyzer initialization with invalid quality."""
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(quality=0)
        
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(quality=101)
    
    def test_analyzer_initialization_invalid_scale(self):
        """Test analyzer initialization with invalid scale."""
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(scale=0)
        
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(scale=51)
    
    def test_analyzer_initialization_invalid_threshold(self):
        """Test analyzer initialization with invalid threshold."""
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(threshold=-0.1)
        
        with pytest.raises(ValueError):
            ErrorLevelAnalyzer(threshold=1.1)
    
    def test_analyze_rgb_image(self):
        """Test ELA analysis on RGB image."""
        result = self.analyzer.analyze(self.test_image_rgb, "JPEG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        assert "ela_quality" in result.additional_info
        assert "anomaly_score" in result.additional_info
    
    def test_analyze_grayscale_image(self):
        """Test ELA analysis on grayscale image."""
        result = self.analyzer.analyze(self.test_image_grayscale, "JPEG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_analyze_non_jpeg_format(self):
        """Test ELA analysis on non-JPEG format (should still work but with warning)."""
        result = self.analyzer.analyze(self.test_image_rgb, "PNG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_analyze_empty_image(self):
        """Test ELA analysis on empty image."""
        empty_image = np.array([])
        result = self.analyzer.analyze(empty_image, "JPEG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert "error" in result.additional_info
    
    def test_analyze_none_image(self):
        """Test ELA analysis on None image."""
        result = self.analyzer.analyze(None, "JPEG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert "error" in result.additional_info
    
    def test_analyze_tampered_image(self):
        """Test ELA analysis on synthetically tampered image."""
        tampered_image = self._create_tampered_image((100, 100))
        result = self.analyzer.analyze(tampered_image, "JPEG")
        
        assert result.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Tampered image should have some suspicious characteristics
        assert "anomaly_score" in result.additional_info
        assert result.additional_info["anomaly_score"] >= 0.0
    
    def test_generate_ela_image_rgb(self):
        """Test ELA image generation for RGB image."""
        ela_image = self.analyzer._generate_ela_image(self.test_image_rgb)
        
        assert ela_image is not None
        assert isinstance(ela_image, np.ndarray)
        assert ela_image.dtype == np.uint8
        assert len(ela_image.shape) in [2, 3]  # Grayscale or RGB
        assert ela_image.shape[:2] == self.test_image_rgb.shape[:2]
    
    def test_generate_ela_image_grayscale(self):
        """Test ELA image generation for grayscale image."""
        ela_image = self.analyzer._generate_ela_image(self.test_image_grayscale)
        
        assert ela_image is not None
        assert isinstance(ela_image, np.ndarray)
        assert ela_image.dtype == np.uint8
    
    def test_generate_ela_image_rgba(self):
        """Test ELA image generation for RGBA image."""
        rgba_image = np.random.randint(0, 256, (50, 50, 4), dtype=np.uint8)
        ela_image = self.analyzer._generate_ela_image(rgba_image)
        
        assert ela_image is not None
        assert isinstance(ela_image, np.ndarray)
        assert ela_image.dtype == np.uint8
    
    def test_generate_ela_image_invalid_channels(self):
        """Test ELA image generation with invalid number of channels."""
        invalid_image = np.random.randint(0, 256, (50, 50, 5), dtype=np.uint8)
        
        with pytest.raises(ValidationError):
            self.analyzer._generate_ela_image(invalid_image)
    
    def test_calculate_anomaly_score(self):
        """Test anomaly score calculation."""
        # Create a test ELA image
        ela_image = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        score = self.analyzer._calculate_anomaly_score(ela_image)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
    
    def test_calculate_anomaly_score_high_intensity(self):
        """Test anomaly score calculation with high intensity ELA image."""
        # Create high-intensity ELA image (should indicate tampering)
        ela_image = np.ones((50, 50), dtype=np.uint8) * 200
        score = self.analyzer._calculate_anomaly_score(ela_image)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        # High intensity should result in higher score
        assert score > 0.1
    
    def test_calculate_anomaly_score_low_intensity(self):
        """Test anomaly score calculation with low intensity ELA image."""
        # Create low-intensity ELA image (should indicate no tampering)
        ela_image = np.ones((50, 50), dtype=np.uint8) * 10
        score = self.analyzer._calculate_anomaly_score(ela_image)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
    
    def test_detect_suspicious_regions(self):
        """Test suspicious region detection."""
        # Create ELA image with suspicious regions
        ela_image = np.zeros((100, 100), dtype=np.uint8)
        # Add high-intensity region
        ela_image[25:75, 25:75] = 200
        
        regions = self.analyzer._detect_suspicious_regions(ela_image)
        
        if regions:  # May be None if no regions found
            assert isinstance(regions, list)
            for region in regions:
                assert "x" in region
                assert "y" in region
                assert "width" in region
                assert "height" in region
                assert "area" in region
                assert region["area"] > 0
    
    def test_detect_suspicious_regions_no_regions(self):
        """Test suspicious region detection with no suspicious regions."""
        # Create uniform ELA image
        ela_image = np.ones((50, 50), dtype=np.uint8) * 10
        
        regions = self.analyzer._detect_suspicious_regions(ela_image)
        
        # Should return None or empty list
        assert regions is None or len(regions) == 0
    
    def test_detect_suspicious_regions_small_regions(self):
        """Test suspicious region detection with small regions (should be filtered)."""
        ela_image = np.zeros((100, 100), dtype=np.uint8)
        # Add small high-intensity region (below min_region_size)
        ela_image[45:55, 45:55] = 200  # 10x10 = 100 pixels (at threshold)
        
        regions = self.analyzer._detect_suspicious_regions(ela_image, min_region_size=150)
        
        # Small regions should be filtered out
        assert regions is None or len(regions) == 0
    
    def test_get_ela_visualization(self):
        """Test ELA visualization generation."""
        ela_viz = self.analyzer.get_ela_visualization(self.test_image_rgb)
        
        assert ela_viz is not None
        assert isinstance(ela_viz, np.ndarray)
        assert ela_viz.dtype == np.uint8
        assert ela_viz.shape[:2] == self.test_image_rgb.shape[:2]
    
    def test_get_ela_visualization_invalid_image(self):
        """Test ELA visualization with invalid image."""
        invalid_image = np.array([])
        ela_viz = self.analyzer.get_ela_visualization(invalid_image)
        
        assert ela_viz is None
    
    def test_different_quality_settings(self):
        """Test ELA analysis with different quality settings."""
        high_quality_analyzer = ErrorLevelAnalyzer(quality=95)
        low_quality_analyzer = ErrorLevelAnalyzer(quality=50)
        
        result_high = high_quality_analyzer.analyze(self.test_image_rgb, "JPEG")
        result_low = low_quality_analyzer.analyze(self.test_image_rgb, "JPEG")
        
        assert result_high.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert result_low.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        
        # Different quality settings should produce different results
        assert result_high.additional_info["ela_quality"] != result_low.additional_info["ela_quality"]
    
    def test_different_scale_settings(self):
        """Test ELA analysis with different scale settings."""
        low_scale_analyzer = ErrorLevelAnalyzer(scale=5)
        high_scale_analyzer = ErrorLevelAnalyzer(scale=20)
        
        result_low = low_scale_analyzer.analyze(self.test_image_rgb, "JPEG")
        result_high = high_scale_analyzer.analyze(self.test_image_rgb, "JPEG")
        
        assert result_low.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        assert result_high.method == DetectionMethod.ERROR_LEVEL_ANALYSIS
        
        # Different scale settings should produce different results
        assert result_low.additional_info["ela_scale"] != result_high.additional_info["ela_scale"]