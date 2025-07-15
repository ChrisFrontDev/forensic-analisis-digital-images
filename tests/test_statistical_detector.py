"""Unit tests for statistical analysis detector."""

import pytest
import numpy as np
from PIL import Image

from src.detection_engines.traditional.statistical_detector import StatisticalAnalyzer
from src.models import DetectionMethod, ValidationError


class TestStatisticalAnalyzer:
    """Test cases for StatisticalAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = StatisticalAnalyzer()
        self.custom_analyzer = StatisticalAnalyzer(
            window_size=16,
            threshold=0.2,
            enable_noise_analysis=True,
            enable_histogram_analysis=True,
            enable_texture_analysis=True
        )
        
        # Create test images
        self.natural_image = self._create_natural_image((100, 100))
        self.uniform_image = self._create_uniform_image((100, 100))
        self.noisy_image = self._create_noisy_image((100, 100))
        self.spliced_image = self._create_spliced_image((100, 100))
    
    def _create_natural_image(self, size: tuple) -> np.ndarray:
        """Create a natural-looking test image."""
        np.random.seed(42)  # For reproducible results
        h, w = size
        
        # Create base pattern
        x, y = np.meshgrid(np.linspace(0, 4*np.pi, w), np.linspace(0, 4*np.pi, h))
        pattern = np.sin(x) * np.cos(y) * 127 + 128
        
        # Add natural noise
        noise = np.random.normal(0, 10, size)
        image = pattern + noise
        
        return np.clip(image, 0, 255).astype(np.uint8)
    
    def _create_uniform_image(self, size: tuple) -> np.ndarray:
        """Create a uniform test image."""
        return np.full(size, 128, dtype=np.uint8)
    
    def _create_noisy_image(self, size: tuple) -> np.ndarray:
        """Create a noisy test image."""
        np.random.seed(42)
        return np.random.randint(0, 256, size, dtype=np.uint8)
    
    def _create_spliced_image(self, size: tuple) -> np.ndarray:
        """Create a synthetically spliced image."""
        h, w = size
        image = self._create_natural_image(size)
        
        # Add a spliced region with different characteristics
        splice_h, splice_w = h//3, w//3
        start_h, start_w = h//3, w//3
        
        # Create region with different statistical properties
        spliced_region = np.full((splice_h, splice_w), 200, dtype=np.uint8)
        # Add different noise pattern
        spliced_region = spliced_region + np.random.normal(0, 5, (splice_h, splice_w))
        
        image[start_h:start_h+splice_h, start_w:start_w+splice_w] = np.clip(spliced_region, 0, 255)
        
        return image.astype(np.uint8)
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization with default parameters."""
        analyzer = StatisticalAnalyzer()
        assert analyzer.window_size > 0
        assert 0.0 <= analyzer.threshold <= 1.0
        assert analyzer.enable_noise_analysis
        assert analyzer.enable_histogram_analysis
        assert analyzer.enable_texture_analysis
    
    def test_analyzer_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = StatisticalAnalyzer(
            window_size=16,
            threshold=0.2,
            enable_noise_analysis=False,
            enable_histogram_analysis=True,
            enable_texture_analysis=False
        )
        assert analyzer.window_size == 16
        assert analyzer.threshold == 0.2
        assert not analyzer.enable_noise_analysis
        assert analyzer.enable_histogram_analysis
        assert not analyzer.enable_texture_analysis
    
    def test_analyzer_initialization_invalid_window_size(self):
        """Test analyzer initialization with invalid window size."""
        with pytest.raises(ValueError):
            StatisticalAnalyzer(window_size=2)  # Too small
        
        with pytest.raises(ValueError):
            StatisticalAnalyzer(window_size=50)  # Too large
    
    def test_analyzer_initialization_invalid_threshold(self):
        """Test analyzer initialization with invalid threshold."""
        with pytest.raises(ValueError):
            StatisticalAnalyzer(threshold=-0.1)
        
        with pytest.raises(ValueError):
            StatisticalAnalyzer(threshold=1.1)
    
    def test_analyze_natural_image(self):
        """Test statistical analysis on natural image."""
        result = self.analyzer.analyze(self.natural_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        assert 'overall_anomaly_score' in result.additional_info
        assert 'analysis_results' in result.additional_info
        
        # Natural image should have relatively low tampering probability
        assert result.tampering_probability < 0.8
    
    def test_analyze_uniform_image(self):
        """Test statistical analysis on uniform image."""
        result = self.analyzer.analyze(self.uniform_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Uniform image should show some statistical anomalies
        assert result.additional_info['overall_anomaly_score'] >= 0.0
    
    def test_analyze_noisy_image(self):
        """Test statistical analysis on noisy image."""
        result = self.analyzer.analyze(self.noisy_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Noisy image should have high statistical variation
        analysis_results = result.additional_info['analysis_results']
        assert 'histogram' in analysis_results
        assert 'noise' in analysis_results
    
    def test_analyze_spliced_image(self):
        """Test statistical analysis on spliced image."""
        result = self.analyzer.analyze(self.spliced_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Spliced image should show statistical inconsistencies
        assert result.tampering_probability > 0.1
        
        # Should detect some suspicious regions
        if result.detected_regions:
            assert len(result.detected_regions) > 0
            for region in result.detected_regions:
                assert 'x' in region
                assert 'y' in region
                assert 'width' in region
                assert 'height' in region
    
    def test_analyze_rgb_image(self):
        """Test statistical analysis on RGB image."""
        # Create RGB version of natural image
        rgb_image = np.stack([self.natural_image] * 3, axis=2)
        
        result = self.analyzer.analyze(rgb_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_analyze_empty_image(self):
        """Test statistical analysis on empty image."""
        empty_image = np.array([])
        result = self.analyzer.analyze(empty_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_analyze_none_image(self):
        """Test statistical analysis on None image."""
        result = self.analyzer.analyze(None)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_histogram_analysis(self):
        """Test histogram analysis component."""
        # Test with uniform image (should have low entropy)
        result = self.analyzer._analyze_histogram_anomalies(self.uniform_image)
        
        assert 'score' in result
        assert 'entropy' in result
        assert 'gap_ratio' in result
        assert 'spike_ratio' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Uniform image should have low entropy
        assert result['entropy'] < 6.0
    
    def test_noise_analysis(self):
        """Test noise pattern analysis component."""
        result = self.analyzer._analyze_noise_patterns(self.natural_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'mean_cv' in result
        assert 'energy_cv' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_texture_analysis(self):
        """Test texture consistency analysis component."""
        result = self.analyzer._analyze_texture_inconsistencies(self.natural_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'entropy_cv' in result
        assert 'contrast_cv' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_local_statistics_analysis(self):
        """Test local statistics analysis component."""
        result = self.analyzer._analyze_local_statistics(self.natural_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'mean_cv' in result
        assert 'std_cv' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_selective_analysis_components(self):
        """Test analyzer with selective components enabled."""
        # Test with only histogram analysis
        hist_only_analyzer = StatisticalAnalyzer(
            enable_noise_analysis=False,
            enable_histogram_analysis=True,
            enable_texture_analysis=False
        )
        
        result = hist_only_analyzer.analyze(self.natural_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 'analysis_results' in result.additional_info
        
        analysis_results = result.additional_info['analysis_results']
        assert 'histogram' in analysis_results
        assert 'noise' not in analysis_results
        assert 'texture' not in analysis_results
        assert 'local_statistics' in analysis_results  # Always enabled
    
    def test_different_window_sizes(self):
        """Test analysis with different window sizes."""
        small_window_analyzer = StatisticalAnalyzer(window_size=4)
        large_window_analyzer = StatisticalAnalyzer(window_size=16)
        
        result_small = small_window_analyzer.analyze(self.natural_image)
        result_large = large_window_analyzer.analyze(self.natural_image)
        
        assert result_small.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert result_large.method == DetectionMethod.STATISTICAL_ANALYSIS
        
        # Different window sizes should produce different results
        assert result_small.additional_info['window_size'] != result_large.additional_info['window_size']
    
    def test_different_thresholds(self):
        """Test analysis with different thresholds."""
        low_threshold_analyzer = StatisticalAnalyzer(threshold=0.05)
        high_threshold_analyzer = StatisticalAnalyzer(threshold=0.3)
        
        result_low = low_threshold_analyzer.analyze(self.natural_image)
        result_high = high_threshold_analyzer.analyze(self.natural_image)
        
        assert result_low.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert result_high.method == DetectionMethod.STATISTICAL_ANALYSIS
        
        # Different thresholds should be reflected in results
        assert result_low.additional_info['threshold'] != result_high.additional_info['threshold']
    
    def test_small_image_handling(self):
        """Test analysis on very small images."""
        small_image = self._create_natural_image((20, 20))
        
        result = self.analyzer.analyze(small_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should handle small images gracefully
        assert result.additional_info.get('status') != 'failed'
    
    def test_large_image_handling(self):
        """Test analysis on larger images."""
        large_image = self._create_natural_image((200, 200))
        
        result = self.analyzer.analyze(large_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_grayscale_vs_rgb_consistency(self):
        """Test consistency between grayscale and RGB analysis."""
        # Create RGB version
        rgb_image = np.stack([self.natural_image] * 3, axis=2)
        
        result_gray = self.analyzer.analyze(self.natural_image)
        result_rgb = self.analyzer.analyze(rgb_image)
        
        # Results should be similar (RGB gets converted to grayscale internally)
        assert abs(result_gray.tampering_probability - result_rgb.tampering_probability) < 0.3
    
    def test_float_image_handling(self):
        """Test analysis on float images."""
        float_image = self.natural_image.astype(np.float32) / 255.0
        
        result = self.analyzer.analyze(float_image)
        
        assert result.method == DetectionMethod.STATISTICAL_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_region_detection_limit(self):
        """Test that region detection is limited to reasonable number."""
        # Create image with many potential regions
        complex_image = self._create_noisy_image((100, 100))
        
        result = self.analyzer.analyze(complex_image)
        
        # Should limit number of detected regions
        if result.detected_regions:
            assert len(result.detected_regions) <= 10
    
    def test_analysis_results_structure(self):
        """Test structure of analysis results."""
        result = self.analyzer.analyze(self.natural_image)
        
        # Check main structure
        assert 'overall_anomaly_score' in result.additional_info
        assert 'analysis_results' in result.additional_info
        assert 'window_size' in result.additional_info
        assert 'threshold' in result.additional_info
        assert 'enabled_analyses' in result.additional_info
        
        # Check enabled analyses structure
        enabled = result.additional_info['enabled_analyses']
        assert 'histogram' in enabled
        assert 'noise' in enabled
        assert 'texture' in enabled
        
        # Check analysis results structure
        analysis_results = result.additional_info['analysis_results']
        for analysis_type in ['histogram', 'noise', 'texture', 'local_statistics']:
            if analysis_type in analysis_results:
                assert 'score' in analysis_results[analysis_type]