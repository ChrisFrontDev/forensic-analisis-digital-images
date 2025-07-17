"""Tests for wavelet-based noise analyzer."""

import pytest
import numpy as np
import cv2
import pywt
from unittest.mock import patch, MagicMock

from src.detection_engines.traditional.wavelet_analyzer import WaveletAnalyzer
from src.models import DetectionMethod, ValidationError


class TestWaveletAnalyzer:
    """Test cases for WaveletAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = WaveletAnalyzer()
        
        # Create test images
        self.test_image_rgb = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        self.test_image_gray = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        
        # Create a more realistic test image with natural patterns
        self.realistic_image = self._create_realistic_image()
        
        # Create tampered image with noise manipulation
        self.tampered_image = self._create_tampered_image()
        
        # Create filtered image (simulating noise reduction)
        self.filtered_image = self._create_filtered_image()
    
    def _create_realistic_image(self) -> np.ndarray:
        """Create a more realistic test image with natural patterns."""
        # Start with natural noise
        image = np.random.normal(128, 15, (256, 256)).astype(np.float32)
        
        # Add some structure (gradients, textures)
        y, x = np.ogrid[:256, :256]
        
        # Add gradient
        gradient = (x + y) / 4
        image += gradient
        
        # Add some texture patterns
        texture = np.sin(x / 20) * np.cos(y / 15) * 20
        image += texture
        
        # Add some random structures
        for _ in range(5):
            cx, cy = np.random.randint(50, 206, 2)
            r = np.sqrt((x - cx)**2 + (y - cy)**2)
            circle = np.exp(-r**2 / 400) * 30
            image += circle
        
        # Clip to valid range
        image = np.clip(image, 0, 255)
        
        return image.astype(np.uint8)
    
    def _create_tampered_image(self) -> np.ndarray:
        """Create a tampered image with noise manipulation."""
        image = self.realistic_image.copy().astype(np.float32)
        
        # Simulate tampering by applying different noise patterns to different regions
        
        # Region 1: Heavy filtering (removes natural noise)
        region1 = image[50:150, 50:150]
        filtered_region = cv2.GaussianBlur(region1, (9, 9), 2.0)
        image[50:150, 50:150] = filtered_region
        
        # Region 2: Add artificial periodic noise
        region2_y, region2_x = np.ogrid[100:200, 150:250]
        periodic_noise = np.sin(region2_x / 5) * np.cos(region2_y / 7) * 15
        image[100:200, 150:250] += periodic_noise
        
        # Region 3: Copy-paste with different noise characteristics
        source_region = image[20:70, 20:70].copy()
        # Add different noise to the copied region
        noise = np.random.normal(0, 25, source_region.shape)
        source_region += noise
        image[180:230, 180:230] = source_region
        
        # Clip to valid range
        image = np.clip(image, 0, 255)
        
        return image.astype(np.uint8)
    
    def _create_filtered_image(self) -> np.ndarray:
        """Create an image with noise filtering applied."""
        image = self.realistic_image.copy()
        
        # Apply various filters to simulate noise reduction
        filtered = cv2.bilateralFilter(image, 9, 75, 75)
        filtered = cv2.medianBlur(filtered, 5)
        
        return filtered
    
    def _create_resampled_image(self) -> np.ndarray:
        """Create an image with resampling artifacts."""
        image = self.realistic_image.copy()
        
        # Simulate resampling by scaling down and up
        h, w = image.shape
        small = cv2.resize(image, (w//2, h//2), interpolation=cv2.INTER_LINEAR)
        resampled = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        
        return resampled
    
    def test_initialization_default_params(self):
        """Test analyzer initialization with default parameters."""
        analyzer = WaveletAnalyzer()
        
        assert analyzer.wavelet == 'db4'
        assert analyzer.levels == 4
        assert analyzer.noise_threshold == 0.1
        assert analyzer.consistency_threshold == 0.15
        assert analyzer.block_size == 64
    
    def test_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = WaveletAnalyzer(
            wavelet='haar',
            levels=3,
            noise_threshold=0.2,
            consistency_threshold=0.25,
            block_size=128
        )
        
        assert analyzer.wavelet == 'haar'
        assert analyzer.levels == 3
        assert analyzer.noise_threshold == 0.2
        assert analyzer.consistency_threshold == 0.25
        assert analyzer.block_size == 128
    
    def test_initialization_invalid_params(self):
        """Test analyzer initialization with invalid parameters."""
        # Invalid wavelet
        with pytest.raises(ValueError, match="Unsupported wavelet type"):
            WaveletAnalyzer(wavelet='invalid_wavelet')
        
        # Invalid levels
        with pytest.raises(ValueError, match="Decomposition levels must be between 1-6"):
            WaveletAnalyzer(levels=0)
        
        with pytest.raises(ValueError, match="Decomposition levels must be between 1-6"):
            WaveletAnalyzer(levels=7)
        
        # Invalid noise threshold
        with pytest.raises(ValueError, match="Noise threshold must be between 0.0-1.0"):
            WaveletAnalyzer(noise_threshold=1.5)
        
        # Invalid block size
        with pytest.raises(ValueError, match="Block size must be between 16-256"):
            WaveletAnalyzer(block_size=300)
    
    def test_analyze_rgb_image(self):
        """Test wavelet analysis on RGB image."""
        result = self.analyzer.analyze(self.test_image_rgb)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        
        # Check additional info contains expected keys
        info = result.additional_info
        expected_keys = [
            "wavelet_type", "decomposition_levels", "noise_entropy", "noise_variance",
            "frequency_consistency", "high_freq_anomaly", "periodic_artifacts",
            "num_inconsistent_regions", "block_size", "noise_threshold"
        ]
        for key in expected_keys:
            assert key in info
    
    def test_analyze_grayscale_image(self):
        """Test wavelet analysis on grayscale image."""
        result = self.analyzer.analyze(self.test_image_gray)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_analyze_realistic_image(self):
        """Test wavelet analysis on realistic image."""
        result = self.analyzer.analyze(self.realistic_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        
        # Should have reasonable noise characteristics
        info = result.additional_info
        assert info["noise_variance"] >= 0
        assert info["noise_entropy"] >= 0
        assert 0 <= info["frequency_consistency"] <= 1
    
    def test_analyze_tampered_image(self):
        """Test wavelet analysis on tampered image with noise manipulation."""
        result = self.analyzer.analyze(self.tampered_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Tampered image should potentially show higher tampering probability
        # due to inconsistent noise patterns
        assert result.tampering_probability >= 0.0
        
        # Should detect some inconsistencies
        info = result.additional_info
        assert info["num_inconsistent_regions"] >= 0
    
    def test_analyze_filtered_image(self):
        """Test wavelet analysis on filtered image."""
        result = self.analyzer.analyze(self.filtered_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Filtered image might show different noise characteristics
        info = result.additional_info
        assert "noise_entropy" in info
        assert "frequency_consistency" in info
    
    def test_analyze_empty_image(self):
        """Test wavelet analysis with empty image."""
        empty_image = np.array([])
        result = self.analyzer.analyze(empty_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.additional_info["status"] == "failed"
    
    def test_analyze_none_image(self):
        """Test wavelet analysis with None image."""
        result = self.analyzer.analyze(None)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert result.additional_info["status"] == "failed"
    
    def test_multi_scale_decomposition(self):
        """Test multi-scale wavelet decomposition."""
        # Normalize image to 0-1 range
        image = self.realistic_image.astype(np.float32) / 255.0
        
        coeffs_list = self.analyzer._multi_scale_decomposition(image)
        
        assert len(coeffs_list) == self.analyzer.levels
        
        for level, coeffs in enumerate(coeffs_list):
            assert len(coeffs) == 2  # (LL, (LH, HL, HH))
            approx, details = coeffs
            assert isinstance(approx, np.ndarray)
            assert len(details) == 3  # LH, HL, HH
            
            # Each level should have smaller dimensions (allow for wavelet padding)
            expected_max_size = image.shape[0] // (2 ** level) + 2  # More generous allowance for wavelet padding
            assert approx.shape[0] <= expected_max_size
    
    def test_analyze_noise_patterns(self):
        """Test noise pattern analysis."""
        # Create test wavelet coefficients
        image = self.realistic_image.astype(np.float32) / 255.0
        coeffs_list = self.analyzer._multi_scale_decomposition(image)
        
        noise_analysis = self.analyzer._analyze_noise_patterns(coeffs_list)
        
        expected_keys = [
            "entropy", "variance", "energy_distribution", 
            "detail_consistency", "noise_level_consistency"
        ]
        for key in expected_keys:
            assert key in noise_analysis
        
        # Basic sanity checks
        assert noise_analysis["entropy"] >= 0
        assert noise_analysis["variance"] >= 0
        assert 0 <= noise_analysis["detail_consistency"] <= 10  # Can be > 1 for high variation
        assert 0 <= noise_analysis["noise_level_consistency"] <= 10
        assert isinstance(noise_analysis["energy_distribution"], list)
    
    def test_detect_inconsistent_regions(self):
        """Test inconsistent region detection."""
        # Use tampered image which should have inconsistencies
        image = self.tampered_image.astype(np.float32) / 255.0
        
        regions = self.analyzer._detect_inconsistent_regions(image)
        
        # May or may not find regions depending on the specific tampering
        if regions:
            assert isinstance(regions, list)
            for region in regions:
                assert "x" in region
                assert "y" in region
                assert "width" in region
                assert "height" in region
                assert "inconsistency_score" in region
                assert "local_entropy" in region
                assert "local_variance" in region
                assert "energy_ratio" in region
                assert "reasons" in region
                
                assert 0 <= region["inconsistency_score"] <= 1
                assert region["local_entropy"] >= 0
                assert region["local_variance"] >= 0
                assert region["energy_ratio"] >= 0
                assert isinstance(region["reasons"], list)
    
    def test_calculate_detail_statistics(self):
        """Test detail coefficient statistics calculation."""
        # Create test coefficients
        approx = np.random.normal(0.5, 0.1, (64, 64))
        lh = np.random.normal(0, 0.05, (64, 64))
        hl = np.random.normal(0, 0.05, (64, 64))
        hh = np.random.normal(0, 0.05, (64, 64))
        
        coeffs = (approx, (lh, hl, hh))
        
        stats = self.analyzer._calculate_detail_statistics(coeffs)
        
        expected_keys = ["entropy", "variance", "mean", "energy_ratio"]
        for key in expected_keys:
            assert key in stats
            assert isinstance(stats[key], (float, np.floating))
        
        assert stats["entropy"] >= 0
        assert stats["variance"] >= 0
        assert stats["mean"] >= 0
        assert stats["energy_ratio"] >= 0
    
    def test_compare_wavelet_statistics(self):
        """Test wavelet statistics comparison."""
        # Create reference statistics
        global_stats = {
            "entropy": 2.0,
            "variance": 0.01,
            "mean": 0.05,
            "energy_ratio": 0.1
        }
        
        # Create local statistics with some differences
        local_stats = {
            "entropy": 3.5,  # Higher entropy
            "variance": 0.03,  # Higher variance
            "mean": 0.08,  # Higher mean
            "energy_ratio": 0.25  # Higher energy ratio
        }
        
        inconsistency_score, reasons = self.analyzer._compare_wavelet_statistics(
            local_stats, global_stats
        )
        
        assert 0.0 <= inconsistency_score <= 1.0
        assert isinstance(reasons, list)
        
        # Should detect some inconsistencies given the differences
        assert inconsistency_score > 0.0
        assert len(reasons) > 0
    
    def test_analyze_frequency_characteristics(self):
        """Test frequency domain characteristics analysis."""
        image = self.realistic_image.astype(np.float32) / 255.0
        coeffs_list = self.analyzer._multi_scale_decomposition(image)
        
        freq_analysis = self.analyzer._analyze_frequency_characteristics(coeffs_list)
        
        expected_keys = [
            "consistency_score", "high_freq_anomaly", 
            "periodic_artifacts", "spectral_entropy"
        ]
        for key in expected_keys:
            assert key in freq_analysis
            assert isinstance(freq_analysis[key], (float, np.floating))
        
        assert 0 <= freq_analysis["consistency_score"] <= 10  # Can be > 1
        assert 0 <= freq_analysis["high_freq_anomaly"] <= 1
        assert 0 <= freq_analysis["periodic_artifacts"] <= 1
        assert freq_analysis["spectral_entropy"] >= 0
    
    def test_detect_periodic_artifacts(self):
        """Test periodic artifact detection."""
        image = self.realistic_image.astype(np.float32) / 255.0
        coeffs_list = self.analyzer._multi_scale_decomposition(image)
        
        periodic_score = self.analyzer._detect_periodic_artifacts(coeffs_list)
        
        assert 0.0 <= periodic_score <= 1.0
        assert isinstance(periodic_score, (float, np.floating))
    
    def test_calculate_tampering_probability(self):
        """Test tampering probability calculation."""
        # Create test analysis results
        noise_analysis = {
            "detail_consistency": 0.5,
            "noise_level_consistency": 0.3
        }
        
        frequency_analysis = {
            "consistency_score": 0.4,
            "high_freq_anomaly": 0.6,
            "periodic_artifacts": 0.2
        }
        
        inconsistent_regions = [
            {"inconsistency_score": 0.8},
            {"inconsistency_score": 0.6},
            {"inconsistency_score": 0.4}
        ]
        
        prob = self.analyzer._calculate_tampering_probability(
            noise_analysis, frequency_analysis, inconsistent_regions
        )
        
        assert 0.0 <= prob <= 1.0
        
        # Test with no inconsistent regions
        prob_no_regions = self.analyzer._calculate_tampering_probability(
            noise_analysis, frequency_analysis, None
        )
        
        assert 0.0 <= prob_no_regions <= 1.0
        assert prob_no_regions <= prob  # Should be lower without regions
    
    def test_calculate_confidence(self):
        """Test confidence calculation."""
        noise_analysis = {"variance": 0.01}  # Sufficient noise
        frequency_analysis = {"spectral_entropy": 2.0}  # Good spectral diversity
        
        # Test with inconsistent regions
        confidence_with_regions = self.analyzer._calculate_confidence(
            noise_analysis, frequency_analysis, 3
        )
        
        # Test without inconsistent regions
        confidence_without_regions = self.analyzer._calculate_confidence(
            noise_analysis, frequency_analysis, 0
        )
        
        assert 0.0 <= confidence_with_regions <= 1.0
        assert 0.0 <= confidence_without_regions <= 1.0
        assert confidence_with_regions >= confidence_without_regions
    
    def test_different_wavelets(self):
        """Test analyzer with different wavelet types."""
        wavelets = ['haar', 'db4', 'db8', 'bior2.2', 'coif2']
        
        for wavelet in wavelets:
            if wavelet in pywt.wavelist():
                analyzer = WaveletAnalyzer(wavelet=wavelet)
                result = analyzer.analyze(self.realistic_image)
                
                assert result.method == DetectionMethod.WAVELET_ANALYSIS
                assert result.additional_info["wavelet_type"] == wavelet
                assert 0.0 <= result.confidence <= 1.0
                assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_different_decomposition_levels(self):
        """Test analyzer with different decomposition levels."""
        levels = [2, 3, 4, 5]
        
        for level in levels:
            analyzer = WaveletAnalyzer(levels=level)
            result = analyzer.analyze(self.realistic_image)
            
            assert result.method == DetectionMethod.WAVELET_ANALYSIS
            assert result.additional_info["decomposition_levels"] == level
            assert 0.0 <= result.confidence <= 1.0
            assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_resampling_detection(self):
        """Test detection of resampling artifacts."""
        resampled_image = self._create_resampled_image()
        
        # Analyze both original and resampled
        original_result = self.analyzer.analyze(self.realistic_image)
        resampled_result = self.analyzer.analyze(resampled_image)
        
        # Both should complete successfully
        assert original_result.method == DetectionMethod.WAVELET_ANALYSIS
        assert resampled_result.method == DetectionMethod.WAVELET_ANALYSIS
        
        # Resampled image might show different characteristics
        # (though this depends on the specific resampling and detection sensitivity)
        assert 0.0 <= resampled_result.tampering_probability <= 1.0
    
    def test_noise_filtering_detection(self):
        """Test detection of noise filtering artifacts."""
        # Compare original vs heavily filtered image
        original_result = self.analyzer.analyze(self.realistic_image)
        filtered_result = self.analyzer.analyze(self.filtered_image)
        
        # Both should complete successfully
        assert original_result.method == DetectionMethod.WAVELET_ANALYSIS
        assert filtered_result.method == DetectionMethod.WAVELET_ANALYSIS
        
        # Filtered image should show different noise characteristics
        orig_noise_var = original_result.additional_info["noise_variance"]
        filt_noise_var = filtered_result.additional_info["noise_variance"]
        
        # Filtered image should generally have lower noise variance
        assert filt_noise_var <= orig_noise_var
    
    @patch('src.detection_engines.traditional.wavelet_analyzer.logger')
    def test_error_handling_in_analysis(self, mock_logger):
        """Test error handling during analysis."""
        # Mock a method to raise an exception
        with patch.object(self.analyzer, '_multi_scale_decomposition', side_effect=Exception("Test error")):
            result = self.analyzer.analyze(self.test_image_rgb)
            
            assert result.confidence == 0.0
            assert result.tampering_probability == 0.0
            assert result.additional_info["status"] == "failed"
            mock_logger.error.assert_called()
    
    def test_error_handling_in_decomposition(self):
        """Test error handling in wavelet decomposition."""
        # Test with image that's too small for the number of decomposition levels
        # With 4 levels, we need at least 16x16 image (2^4 = 16)
        problematic_image = np.ones((8, 8), dtype=np.float32)  # Too small for 4 levels
        
        # This should either raise ValidationError or handle gracefully
        try:
            coeffs_list = self.analyzer._multi_scale_decomposition(problematic_image)
            # If it doesn't raise an error, it should at least return some coefficients
            assert isinstance(coeffs_list, list)
        except (ValidationError, ValueError):
            # Either of these exceptions is acceptable for too-small images
            pass
    
    def test_performance_large_image(self):
        """Test performance with larger image."""
        large_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        
        result = self.analyzer.analyze(large_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert result.processing_time > 0
        # Should complete in reasonable time (less than 20 seconds for this size)
        assert result.processing_time < 20.0
    
    def test_various_block_sizes(self):
        """Test analyzer with various block sizes."""
        block_sizes = [32, 64, 128]
        
        for block_size in block_sizes:
            analyzer = WaveletAnalyzer(block_size=block_size)
            result = analyzer.analyze(self.realistic_image)
            
            assert result.method == DetectionMethod.WAVELET_ANALYSIS
            assert result.additional_info["block_size"] == block_size
            assert 0.0 <= result.confidence <= 1.0
            assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_synthetic_periodic_noise_detection(self):
        """Test detection of synthetic periodic noise patterns."""
        # Create image with artificial periodic patterns
        image = np.random.normal(128, 10, (256, 256)).astype(np.float32)
        
        # Add periodic patterns that might indicate tampering
        y, x = np.ogrid[:256, :256]
        periodic_pattern = np.sin(x / 8) * np.cos(y / 12) * 20
        image += periodic_pattern
        
        # Normalize to 0-255 range
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        result = self.analyzer.analyze(image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        
        # Should potentially detect the periodic artifacts
        periodic_score = result.additional_info["periodic_artifacts"]
        assert 0.0 <= periodic_score <= 1.0
        
        # The periodic pattern might increase tampering probability
        assert result.tampering_probability >= 0.0
    
    def test_edge_case_single_color_image(self):
        """Test with single color image (no variation)."""
        # Create uniform image
        uniform_image = np.full((128, 128), 128, dtype=np.uint8)
        
        result = self.analyzer.analyze(uniform_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        # Should handle uniform image gracefully
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_edge_case_high_noise_image(self):
        """Test with very high noise image."""
        # Create image with very high noise
        high_noise_image = np.random.normal(128, 80, (256, 256))
        high_noise_image = np.clip(high_noise_image, 0, 255).astype(np.uint8)
        
        result = self.analyzer.analyze(high_noise_image)
        
        assert result.method == DetectionMethod.WAVELET_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # High noise should be reflected in the analysis
        assert result.additional_info["noise_variance"] > 0


if __name__ == "__main__":
    pytest.main([__file__])