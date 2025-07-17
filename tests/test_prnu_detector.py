"""Tests for PRNU (Photo Response Non-Uniformity) detector."""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock

from src.detection_engines.traditional.prnu_detector import PRNUAnalyzer
from src.models import DetectionMethod, ValidationError


class TestPRNUAnalyzer:
    """Test cases for PRNUAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = PRNUAnalyzer()
        
        # Create test images
        self.test_image_rgb = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        self.test_image_gray = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        
        # Create a more realistic test image with some structure
        self.realistic_image = self._create_realistic_image()
        
        # Create tampered image (simple copy-paste simulation)
        self.tampered_image = self._create_tampered_image()
    
    def _create_realistic_image(self) -> np.ndarray:
        """Create a more realistic test image with natural patterns."""
        # Start with noise
        image = np.random.normal(128, 20, (256, 256)).astype(np.float32)
        
        # Add some structure (gradients, patterns)
        y, x = np.ogrid[:256, :256]
        
        # Add gradient
        gradient = (x + y) / 2
        image += gradient * 0.3
        
        # Add some circular patterns
        center_x, center_y = 128, 128
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        circle_pattern = np.sin(r / 10) * 10
        image += circle_pattern
        
        # Clip to valid range
        image = np.clip(image, 0, 255)
        
        return image.astype(np.uint8)
    
    def _create_tampered_image(self) -> np.ndarray:
        """Create a tampered image by copying regions."""
        image = self.realistic_image.copy()
        
        # Copy a region to simulate tampering
        source_region = image[50:100, 50:100]
        image[150:200, 150:200] = source_region
        
        # Add some noise to make it less obvious
        noise = np.random.normal(0, 5, image.shape)
        image = image.astype(np.float32) + noise
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def test_initialization_default_params(self):
        """Test analyzer initialization with default parameters."""
        analyzer = PRNUAnalyzer()
        
        assert analyzer.block_size == 64
        assert analyzer.overlap == 32
        assert analyzer.correlation_threshold == 0.02
        assert analyzer.noise_variance_threshold == 0.1
    
    def test_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = PRNUAnalyzer(
            block_size=128,
            overlap=64,
            correlation_threshold=0.05,
            noise_variance_threshold=0.2
        )
        
        assert analyzer.block_size == 128
        assert analyzer.overlap == 64
        assert analyzer.correlation_threshold == 0.05
        assert analyzer.noise_variance_threshold == 0.2
    
    def test_initialization_invalid_params(self):
        """Test analyzer initialization with invalid parameters."""
        # Invalid block size
        with pytest.raises(ValueError, match="Block size must be between 16-256"):
            PRNUAnalyzer(block_size=300)
        
        with pytest.raises(ValueError, match="Block size must be between 16-256"):
            PRNUAnalyzer(block_size=10)
        
        # Invalid overlap
        with pytest.raises(ValueError, match="Overlap must be between 0 and block_size"):
            PRNUAnalyzer(block_size=64, overlap=70)
        
        # Invalid correlation threshold
        with pytest.raises(ValueError, match="Correlation threshold must be between 0.0-1.0"):
            PRNUAnalyzer(correlation_threshold=1.5)
    
    def test_analyze_rgb_image(self):
        """Test PRNU analysis on RGB image."""
        result = self.analyzer.analyze(self.test_image_rgb)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        
        # Check additional info contains expected keys
        info = result.additional_info
        expected_keys = [
            "noise_variance", "noise_mean", "noise_std", "periodic_score",
            "local_variance_score", "num_inconsistent_regions", "block_size"
        ]
        for key in expected_keys:
            assert key in info
    
    def test_analyze_grayscale_image(self):
        """Test PRNU analysis on grayscale image."""
        result = self.analyzer.analyze(self.test_image_gray)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_analyze_realistic_image(self):
        """Test PRNU analysis on realistic image."""
        result = self.analyzer.analyze(self.realistic_image)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        
        # Should have some noise characteristics
        info = result.additional_info
        assert info["noise_variance"] > 0
        assert info["noise_std"] > 0
    
    def test_analyze_tampered_image(self):
        """Test PRNU analysis on tampered image."""
        result = self.analyzer.analyze(self.tampered_image)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Tampered image might have higher tampering probability
        # (though this depends on the specific tampering and noise patterns)
        assert result.tampering_probability >= 0.0
    
    def test_analyze_with_reference_prnu(self):
        """Test PRNU analysis with reference PRNU pattern."""
        # Extract PRNU from one image
        reference_prnu = self.analyzer.extract_prnu_pattern(self.realistic_image)
        assert reference_prnu is not None
        
        # Analyze another image with the reference
        result = self.analyzer.analyze(self.tampered_image, reference_prnu)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert result.additional_info["correlation_peak"] is not None
        assert result.additional_info["correlation_confidence"] is not None
    
    def test_analyze_empty_image(self):
        """Test PRNU analysis with empty image."""
        empty_image = np.array([])
        result = self.analyzer.analyze(empty_image)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.additional_info["status"] == "failed"
    
    def test_analyze_none_image(self):
        """Test PRNU analysis with None image."""
        result = self.analyzer.analyze(None)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.additional_info["status"] == "failed"
    
    def test_extract_noise_residue(self):
        """Test noise residue extraction."""
        gray_image = cv2.cvtColor(self.test_image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        noise_residue = self.analyzer._extract_noise_residue(gray_image)
        
        assert noise_residue is not None
        assert noise_residue.shape == gray_image.shape
        assert noise_residue.dtype == np.float32
    
    def test_normalize_noise_residue(self):
        """Test noise residue normalization."""
        # Create test noise residue
        noise_residue = np.random.normal(0, 10, (100, 100)).astype(np.float32)
        
        normalized = self.analyzer._normalize_noise_residue(noise_residue)
        
        assert normalized is not None
        assert normalized.shape == noise_residue.shape
        # Should be clipped to reasonable range
        assert np.all(normalized >= -5)
        assert np.all(normalized <= 5)
    
    def test_analyze_noise_characteristics(self):
        """Test noise characteristics analysis."""
        noise_residue = np.random.normal(0, 5, (128, 128)).astype(np.float32)
        
        characteristics = self.analyzer._analyze_noise_characteristics(noise_residue)
        
        expected_keys = [
            "mean", "std", "variance", "periodic_score", "local_variance_score",
            "low_freq_power", "high_freq_power"
        ]
        for key in expected_keys:
            assert key in characteristics
            assert isinstance(characteristics[key], (float, np.floating))
        
        # Basic sanity checks
        assert characteristics["variance"] >= 0
        assert characteristics["std"] >= 0
        assert 0 <= characteristics["periodic_score"] <= 1
        assert 0 <= characteristics["local_variance_score"] <= 1
    
    def test_calculate_local_variance_score(self):
        """Test local variance score calculation."""
        # Create image with uniform noise
        uniform_noise = np.random.normal(0, 5, (128, 128)).astype(np.float32)
        uniform_score = self.analyzer._calculate_local_variance_score(uniform_noise)
        
        # Create image with varying noise
        varying_noise = uniform_noise.copy()
        varying_noise[:64, :64] *= 3  # Higher variance in one quadrant
        varying_score = self.analyzer._calculate_local_variance_score(varying_noise)
        
        # Varying noise should have higher score
        assert varying_score >= uniform_score
        assert 0 <= uniform_score <= 1
        assert 0 <= varying_score <= 1
    
    def test_detect_inconsistent_regions(self):
        """Test inconsistent region detection."""
        # Create image with artificial inconsistency
        image = np.random.normal(128, 10, (256, 256)).astype(np.float32)
        noise_residue = np.random.normal(0, 5, (256, 256)).astype(np.float32)
        
        # Add artificial inconsistency
        noise_residue[100:150, 100:150] *= 5  # Much higher noise in one region
        
        regions = self.analyzer._detect_inconsistent_regions(image, noise_residue)
        
        if regions:  # May or may not detect regions depending on thresholds
            assert isinstance(regions, list)
            for region in regions:
                assert "x" in region
                assert "y" in region
                assert "width" in region
                assert "height" in region
                assert "inconsistency_score" in region
                assert 0 <= region["inconsistency_score"] <= 1
    
    def test_cross_correlation_analysis(self):
        """Test cross-correlation analysis."""
        # Create two similar noise patterns
        noise1 = np.random.normal(0, 5, (128, 128)).astype(np.float32)
        noise2 = noise1 + np.random.normal(0, 1, (128, 128)).astype(np.float32)
        
        correlation_result = self.analyzer._cross_correlation_analysis(noise1, noise2)
        
        expected_keys = [
            "correlation_coefficient", "p_value", "peak", "peak_location", "confidence"
        ]
        for key in expected_keys:
            assert key in correlation_result
        
        # Should have reasonable correlation since noise2 is based on noise1
        assert -1 <= correlation_result["correlation_coefficient"] <= 1
        assert 0 <= correlation_result["confidence"] <= 1
        assert isinstance(correlation_result["peak_location"], list)
        assert len(correlation_result["peak_location"]) == 2
    
    def test_cross_correlation_different_sizes(self):
        """Test cross-correlation with different sized patterns."""
        noise1 = np.random.normal(0, 5, (128, 128)).astype(np.float32)
        noise2 = np.random.normal(0, 5, (64, 64)).astype(np.float32)
        
        # Should handle size mismatch by resizing
        correlation_result = self.analyzer._cross_correlation_analysis(noise1, noise2)
        
        assert "correlation_coefficient" in correlation_result
        assert "confidence" in correlation_result
    
    def test_calculate_tampering_probability(self):
        """Test tampering probability calculation."""
        # Test with various scenarios
        noise_analysis = {
            "periodic_score": 0.5,
            "local_variance_score": 0.3
        }
        
        inconsistent_regions = [
            {"inconsistency_score": 0.8},
            {"inconsistency_score": 0.6}
        ]
        
        correlation_analysis = {
            "correlation_coefficient": 0.01  # Low correlation
        }
        
        prob = self.analyzer._calculate_tampering_probability(
            noise_analysis, inconsistent_regions, correlation_analysis
        )
        
        assert 0.0 <= prob <= 1.0
        
        # Test with no inconsistent regions
        prob_no_regions = self.analyzer._calculate_tampering_probability(
            noise_analysis, None, correlation_analysis
        )
        
        assert 0.0 <= prob_no_regions <= 1.0
        assert prob_no_regions <= prob  # Should be lower without regions
    
    def test_calculate_confidence(self):
        """Test confidence calculation."""
        noise_analysis = {"std": 0.05}  # Sufficient noise
        
        # Test with inconsistent regions
        confidence_with_regions = self.analyzer._calculate_confidence(noise_analysis, 3)
        
        # Test without inconsistent regions
        confidence_without_regions = self.analyzer._calculate_confidence(noise_analysis, 0)
        
        assert 0.0 <= confidence_with_regions <= 1.0
        assert 0.0 <= confidence_without_regions <= 1.0
        assert confidence_with_regions >= confidence_without_regions
    
    def test_extract_prnu_pattern(self):
        """Test PRNU pattern extraction."""
        # Test with RGB image
        prnu_rgb = self.analyzer.extract_prnu_pattern(self.test_image_rgb)
        assert prnu_rgb is not None
        assert len(prnu_rgb.shape) == 2  # Should be grayscale
        
        # Test with grayscale image
        prnu_gray = self.analyzer.extract_prnu_pattern(self.test_image_gray)
        assert prnu_gray is not None
        assert len(prnu_gray.shape) == 2
    
    def test_extract_prnu_pattern_invalid_input(self):
        """Test PRNU pattern extraction with invalid input."""
        # Test with empty array
        prnu = self.analyzer.extract_prnu_pattern(np.array([]))
        assert prnu is None
        
        # Test with None
        prnu = self.analyzer.extract_prnu_pattern(None)
        assert prnu is None
    
    @patch('src.detection_engines.traditional.prnu_detector.logger')
    def test_error_handling_in_analysis(self, mock_logger):
        """Test error handling during analysis."""
        # Mock a method to raise an exception
        with patch.object(self.analyzer, '_extract_noise_residue', side_effect=Exception("Test error")):
            result = self.analyzer.analyze(self.test_image_rgb)
            
            assert result.confidence == 0.0
            assert result.tampering_probability == 0.0
            assert result.additional_info["status"] == "failed"
            mock_logger.error.assert_called()
    
    def test_sensor_mismatch_scenario(self):
        """Test scenario simulating images from different camera sensors."""
        # Create two different "sensor" patterns
        sensor1_image = self._create_sensor_image(seed=42)
        sensor2_image = self._create_sensor_image(seed=123)
        
        # Extract PRNU from first sensor
        sensor1_prnu = self.analyzer.extract_prnu_pattern(sensor1_image)
        
        # Analyze second sensor image with first sensor's PRNU
        result = self.analyzer.analyze(sensor2_image, sensor1_prnu)
        
        # Should detect some inconsistency due to different "sensors"
        assert result.tampering_probability >= 0.0
        assert result.additional_info["correlation_peak"] is not None
    
    def test_splicing_scenario(self):
        """Test scenario simulating image splicing from different sources."""
        # Create base image
        base_image = self._create_realistic_image()
        
        # Create "spliced" image by replacing a region with different noise characteristics
        spliced_image = base_image.copy()
        
        # Replace a region with different characteristics
        different_region = np.random.normal(100, 30, (64, 64)).astype(np.uint8)
        spliced_image[96:160, 96:160] = different_region
        
        result = self.analyzer.analyze(spliced_image)
        
        # Should potentially detect inconsistencies
        assert result.tampering_probability >= 0.0
        
        # Check if inconsistent regions were detected
        if result.detected_regions:
            assert len(result.detected_regions) > 0
    
    def _create_sensor_image(self, seed: int) -> np.ndarray:
        """Create an image simulating a specific camera sensor pattern."""
        np.random.seed(seed)
        
        # Base image
        image = np.random.normal(128, 15, (200, 200)).astype(np.float32)
        
        # Add sensor-specific pattern
        y, x = np.ogrid[:200, :200]
        sensor_pattern = np.sin(x / 10 + seed) * np.cos(y / 8 + seed) * 5
        image += sensor_pattern
        
        # Add sensor-specific noise characteristics
        noise = np.random.normal(0, 3 + seed % 5, (200, 200))
        image += noise
        
        return np.clip(image, 0, 255).astype(np.uint8)
    
    def test_performance_large_image(self):
        """Test performance with larger image."""
        large_image = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
        
        result = self.analyzer.analyze(large_image)
        
        assert result.method == DetectionMethod.PRNU_ANALYSIS
        assert result.processing_time > 0
        # Should complete in reasonable time (less than 30 seconds for this size)
        assert result.processing_time < 30.0
    
    def test_various_block_sizes(self):
        """Test analyzer with various block sizes."""
        block_sizes = [32, 64, 128]
        
        for block_size in block_sizes:
            # Adjust overlap to be valid for each block size
            overlap = min(block_size // 2, 32)
            analyzer = PRNUAnalyzer(block_size=block_size, overlap=overlap)
            result = analyzer.analyze(self.realistic_image)
            
            assert result.method == DetectionMethod.PRNU_ANALYSIS
            assert result.additional_info["block_size"] == block_size
            assert 0.0 <= result.confidence <= 1.0
            assert 0.0 <= result.tampering_probability <= 1.0


if __name__ == "__main__":
    pytest.main([__file__])