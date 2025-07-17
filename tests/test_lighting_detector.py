"""Tests for lighting analysis detector."""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock

from src.detection_engines.traditional.lighting_detector import LightingAnalyzer
from src.models import DetectionMethod, ValidationError


class TestLightingAnalyzer:
    """Test cases for LightingAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = LightingAnalyzer()
        
        # Create test images
        self.test_image_gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        self.test_image_color = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        
        # Create image with lighting inconsistencies
        self.tampered_image = self._create_tampered_image()
    
    def _create_tampered_image(self):
        """Create an image with simulated lighting inconsistencies."""
        # Start with a base image
        image = np.full((100, 100), 128, dtype=np.uint8)
        
        # Add a bright region (simulating different lighting)
        image[20:40, 20:40] = 200
        
        # Add a dark region (simulating shadow inconsistency)
        image[60:80, 60:80] = 50
        
        # Add gradient inconsistency
        for i in range(20):
            image[10:30, 70+i] = 128 + i * 3
        
        return image
    
    def test_initialization_default_params(self):
        """Test analyzer initialization with default parameters."""
        analyzer = LightingAnalyzer()
        assert analyzer.window_size == 16  # Default from mock settings
        assert analyzer.threshold == 0.15  # Default from mock settings
        assert analyzer.enable_shadow_analysis is True
        assert analyzer.enable_highlight_analysis is True
        assert analyzer.enable_gradient_analysis is True
    
    def test_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = LightingAnalyzer(
            window_size=32,
            threshold=0.2,
            enable_shadow_analysis=False,
            enable_highlight_analysis=False,
            enable_gradient_analysis=False
        )
        assert analyzer.window_size == 32
        assert analyzer.threshold == 0.2
        assert analyzer.enable_shadow_analysis is False
        assert analyzer.enable_highlight_analysis is False
        assert analyzer.enable_gradient_analysis is False
    
    def test_initialization_invalid_window_size(self):
        """Test initialization with invalid window size."""
        with pytest.raises(ValueError, match="Window size must be between 8-64"):
            LightingAnalyzer(window_size=4)
        
        with pytest.raises(ValueError, match="Window size must be between 8-64"):
            LightingAnalyzer(window_size=128)
    
    def test_initialization_invalid_threshold(self):
        """Test initialization with invalid threshold."""
        with pytest.raises(ValueError, match="Threshold must be between 0.0-1.0"):
            LightingAnalyzer(threshold=-0.1)
        
        with pytest.raises(ValueError, match="Threshold must be between 0.0-1.0"):
            LightingAnalyzer(threshold=1.5)
    
    def test_analyze_empty_image(self):
        """Test analysis with empty image."""
        empty_image = np.array([])
        
        result = self.analyzer.analyze(empty_image)
        
        # Should return error result instead of raising exception
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.detected_regions is None
        assert 'error' in result.additional_info
        assert result.additional_info['status'] == 'failed'
    
    def test_analyze_none_image(self):
        """Test analysis with None image."""
        result = self.analyzer.analyze(None)
        
        # Should return error result instead of raising exception
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.detected_regions is None
        assert 'error' in result.additional_info
        assert result.additional_info['status'] == 'failed'
    
    def test_analyze_grayscale_image(self):
        """Test analysis with grayscale image."""
        result = self.analyzer.analyze(self.test_image_gray)
        
        assert result.method == DetectionMethod.LIGHTING_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert 'analysis_results' in result.additional_info
        assert 'window_size' in result.additional_info
        assert 'threshold' in result.additional_info
    
    def test_analyze_color_image(self):
        """Test analysis with color image."""
        result = self.analyzer.analyze(self.test_image_color)
        
        assert result.method == DetectionMethod.LIGHTING_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert 'analysis_results' in result.additional_info
    
    def test_analyze_tampered_image(self):
        """Test analysis with tampered image."""
        result = self.analyzer.analyze(self.tampered_image)
        
        assert result.method == DetectionMethod.LIGHTING_ANALYSIS
        assert result.tampering_probability > 0.0  # Should detect some tampering
        assert result.processing_time > 0
        
        # Should have detected some suspicious regions
        if result.detected_regions:
            assert len(result.detected_regions) > 0
            for region in result.detected_regions:
                assert 'x' in region
                assert 'y' in region
                assert 'width' in region
                assert 'height' in region
                assert 'anomaly_type' in region
    
    def test_analyze_float_image(self):
        """Test analysis with float image (should be converted)."""
        float_image = self.test_image_gray.astype(np.float32) / 255.0
        result = self.analyzer.analyze(float_image)
        
        assert result.method == DetectionMethod.LIGHTING_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_analyze_with_disabled_analyses(self):
        """Test analysis with some analyses disabled."""
        analyzer = LightingAnalyzer(
            enable_shadow_analysis=False,
            enable_highlight_analysis=False,
            enable_gradient_analysis=True
        )
        
        result = analyzer.analyze(self.test_image_gray)
        
        assert result.method == DetectionMethod.LIGHTING_ANALYSIS
        assert 'enabled_analyses' in result.additional_info
        assert result.additional_info['enabled_analyses']['shadow'] is False
        assert result.additional_info['enabled_analyses']['highlight'] is False
        assert result.additional_info['enabled_analyses']['gradient'] is True
    
    def test_shadow_analysis(self):
        """Test shadow pattern analysis."""
        # Create image with shadow patterns
        shadow_image = np.full((100, 100), 150, dtype=np.uint8)
        shadow_image[30:70, 30:70] = 50  # Dark shadow region
        
        result = self.analyzer._analyze_shadow_patterns(shadow_image, cv2.cvtColor(shadow_image, cv2.COLOR_GRAY2RGB))
        
        assert 'score' in result
        assert 0.0 <= result['score'] <= 1.0
        assert 'regions' in result
        assert 'ratio_cv' in result
        assert 'avg_shadow_ratio' in result
    
    def test_highlight_analysis(self):
        """Test highlight pattern analysis."""
        # Create image with highlight patterns
        highlight_image = np.full((100, 100), 100, dtype=np.uint8)
        highlight_image[30:70, 30:70] = 240  # Bright highlight region
        
        result = self.analyzer._analyze_highlight_patterns(highlight_image, cv2.cvtColor(highlight_image, cv2.COLOR_GRAY2RGB))
        
        assert 'score' in result
        assert 0.0 <= result['score'] <= 1.0
        assert 'regions' in result
        assert 'ratio_cv' in result
        assert 'avg_highlight_ratio' in result
    
    def test_gradient_analysis(self):
        """Test lighting gradient analysis."""
        # Create image with gradient inconsistencies
        gradient_image = np.zeros((100, 100), dtype=np.uint8)
        for i in range(100):
            gradient_image[:, i] = i * 2  # Linear gradient
        
        # Add inconsistent region
        gradient_image[40:60, 40:60] = 200
        
        result = self.analyzer._analyze_lighting_gradients(gradient_image)
        
        assert 'score' in result
        assert 0.0 <= result['score'] <= 1.0
        assert 'regions' in result
        assert 'magnitude_cv' in result
        assert 'avg_magnitude' in result
    
    def test_local_lighting_analysis(self):
        """Test local lighting consistency analysis."""
        # Create image with local lighting inconsistencies
        local_image = np.full((100, 100), 128, dtype=np.uint8)
        local_image[20:40, 20:40] = 200  # Bright region
        local_image[60:80, 60:80] = 50   # Dark region
        
        result = self.analyzer._analyze_local_lighting(local_image)
        
        assert 'score' in result
        assert 0.0 <= result['score'] <= 1.0
        assert 'regions' in result
        assert 'intensity_cv' in result
        assert 'avg_intensity' in result
    
    def test_error_handling(self):
        """Test error handling in analysis."""
        with patch('cv2.cvtColor', side_effect=Exception("OpenCV error")):
            result = self.analyzer.analyze(self.test_image_gray)
            
            assert result.confidence == 0.0
            assert result.tampering_probability == 0.0
            assert result.detected_regions is None
            assert 'error' in result.additional_info
            assert result.additional_info['status'] == 'failed'
    
    def test_region_limit(self):
        """Test that detected regions are limited to reasonable number."""
        # Create image that would generate many regions
        noisy_image = np.random.randint(0, 256, (200, 200), dtype=np.uint8)
        
        result = self.analyzer.analyze(noisy_image)
        
        if result.detected_regions:
            assert len(result.detected_regions) <= 12  # Should be limited
    
    def test_analysis_results_structure(self):
        """Test that analysis results have expected structure."""
        result = self.analyzer.analyze(self.test_image_gray)
        
        analysis_results = result.additional_info['analysis_results']
        
        # Check that all enabled analyses are present
        if self.analyzer.enable_shadow_analysis:
            assert 'shadow' in analysis_results
        if self.analyzer.enable_highlight_analysis:
            assert 'highlight' in analysis_results
        if self.analyzer.enable_gradient_analysis:
            assert 'gradient' in analysis_results
        assert 'local_lighting' in analysis_results
        
        # Check structure of individual analysis results
        for analysis_name, analysis_result in analysis_results.items():
            assert 'score' in analysis_result
            assert isinstance(analysis_result['score'], (int, float))
            assert 0.0 <= analysis_result['score'] <= 1.0
    
    def test_consistent_results(self):
        """Test that analyzer produces consistent results for same image."""
        result1 = self.analyzer.analyze(self.test_image_gray)
        result2 = self.analyzer.analyze(self.test_image_gray)
        
        # Results should be identical for same input
        assert result1.confidence == result2.confidence
        assert result1.tampering_probability == result2.tampering_probability
        assert result1.method == result2.method
    
    def test_different_window_sizes(self):
        """Test analyzer with different window sizes."""
        analyzers = [
            LightingAnalyzer(window_size=8),
            LightingAnalyzer(window_size=16),
            LightingAnalyzer(window_size=32)
        ]
        
        results = []
        for analyzer in analyzers:
            result = analyzer.analyze(self.test_image_gray)
            results.append(result)
            assert result.method == DetectionMethod.LIGHTING_ANALYSIS
            assert 0.0 <= result.confidence <= 1.0
            assert 0.0 <= result.tampering_probability <= 1.0
        
        # Results might differ slightly due to different analysis windows
        # but should all be valid
        for result in results:
            assert result.processing_time > 0
            assert 'window_size' in result.additional_info


if __name__ == "__main__":
    pytest.main([__file__])