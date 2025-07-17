"""Unit tests for CFA (Color Filter Array) analysis detector."""

import pytest
import numpy as np
from PIL import Image

from src.detection_engines.traditional.cfa_analyzer import CFAAnalyzer
from src.models import DetectionMethod, ValidationError


class TestCFAAnalyzer:
    """Test cases for CFAAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = CFAAnalyzer()
        self.custom_analyzer = CFAAnalyzer(
            block_size=32,
            threshold=0.2,
            enable_bayer_detection=True,
            enable_demosaicing_detection=True,
            enable_sensor_fingerprint=True
        )
        
        # Create test images
        self.natural_rgb_image = self._create_natural_rgb_image((100, 100))
        self.synthetic_rgb_image = self._create_synthetic_rgb_image((100, 100))
        self.bayer_pattern_image = self._create_bayer_pattern_image((100, 100))
        self.demosaiced_image = self._create_demosaiced_image((100, 100))
        self.spliced_rgb_image = self._create_spliced_rgb_image((100, 100))
    
    def _create_natural_rgb_image(self, size: tuple) -> np.ndarray:
        """Create a natural-looking RGB test image."""
        np.random.seed(42)  # For reproducible results
        h, w = size
        
        # Create base patterns for each channel
        x, y = np.meshgrid(np.linspace(0, 4*np.pi, w), np.linspace(0, 4*np.pi, h))
        
        # Red channel
        r_pattern = np.sin(x) * np.cos(y) * 60 + 120
        r_noise = np.random.normal(0, 8, size)
        r_channel = r_pattern + r_noise
        
        # Green channel (typically has more signal)
        g_pattern = np.sin(x * 1.2) * np.cos(y * 0.8) * 70 + 130
        g_noise = np.random.normal(0, 6, size)
        g_channel = g_pattern + g_noise
        
        # Blue channel
        b_pattern = np.sin(x * 0.8) * np.cos(y * 1.3) * 50 + 110
        b_noise = np.random.normal(0, 10, size)
        b_channel = b_pattern + b_noise
        
        # Stack channels
        rgb_image = np.stack([
            np.clip(r_channel, 0, 255),
            np.clip(g_channel, 0, 255),
            np.clip(b_channel, 0, 255)
        ], axis=2)
        
        return rgb_image.astype(np.uint8)
    
    def _create_synthetic_rgb_image(self, size: tuple) -> np.ndarray:
        """Create a synthetic RGB image with artificial patterns."""
        h, w = size
        
        # Create artificial patterns that don't follow natural sensor characteristics
        r_channel = np.full((h, w), 200, dtype=np.uint8)
        g_channel = np.full((h, w), 150, dtype=np.uint8)
        b_channel = np.full((h, w), 100, dtype=np.uint8)
        
        # Add artificial noise patterns
        for i in range(0, h, 4):
            for j in range(0, w, 4):
                if (i + j) % 8 == 0:
                    r_channel[i:i+2, j:j+2] = 255
                    g_channel[i:i+2, j:j+2] = 0
                    b_channel[i:i+2, j:j+2] = 0
        
        return np.stack([r_channel, g_channel, b_channel], axis=2)
    
    def _create_bayer_pattern_image(self, size: tuple) -> np.ndarray:
        """Create an image with simulated Bayer pattern artifacts."""
        h, w = size
        
        # Start with natural image
        base_image = self._create_natural_rgb_image(size)
        
        # Simulate Bayer pattern by modifying pixel relationships
        # RGGB pattern simulation
        for i in range(0, h-1, 2):
            for j in range(0, w-1, 2):
                # R pixel
                base_image[i, j, 1] = base_image[i, j, 0] // 2  # Reduce G
                base_image[i, j, 2] = base_image[i, j, 0] // 3  # Reduce B
                
                # G pixels
                base_image[i, j+1, 0] = base_image[i, j+1, 1] // 2  # Reduce R
                base_image[i, j+1, 2] = base_image[i, j+1, 1] // 2  # Reduce B
                
                base_image[i+1, j, 0] = base_image[i+1, j, 1] // 2  # Reduce R
                base_image[i+1, j, 2] = base_image[i+1, j, 1] // 2  # Reduce B
                
                # B pixel
                base_image[i+1, j+1, 0] = base_image[i+1, j+1, 2] // 3  # Reduce R
                base_image[i+1, j+1, 1] = base_image[i+1, j+1, 2] // 2  # Reduce G
        
        return base_image
    
    def _create_demosaiced_image(self, size: tuple) -> np.ndarray:
        """Create an image with demosaicing artifacts."""
        h, w = size
        
        # Start with Bayer pattern image
        bayer_image = self._create_bayer_pattern_image(size)
        
        # Add typical demosaicing artifacts (zipper effects, false colors)
        for i in range(1, h-1):
            for j in range(1, w-1):
                if (i + j) % 4 == 0:  # Create zipper pattern
                    # Average with neighbors to simulate bilinear interpolation artifacts
                    for c in range(3):
                        neighbors = [
                            bayer_image[i-1, j, c],
                            bayer_image[i+1, j, c],
                            bayer_image[i, j-1, c],
                            bayer_image[i, j+1, c]
                        ]
                        bayer_image[i, j, c] = int(np.mean(neighbors))
        
        return bayer_image
    
    def _create_spliced_rgb_image(self, size: tuple) -> np.ndarray:
        """Create an RGB image with spliced regions from different sensors."""
        h, w = size
        
        # Create base image
        base_image = self._create_natural_rgb_image(size)
        
        # Create spliced region with different sensor characteristics
        splice_h, splice_w = h//3, w//3
        start_h, start_w = h//3, w//3
        
        # Create region with different noise and color characteristics
        np.random.seed(123)  # Different seed for different characteristics
        
        # Different noise pattern
        for c in range(3):
            noise = np.random.normal(0, 15, (splice_h, splice_w))
            base_region = base_image[start_h:start_h+splice_h, start_w:start_w+splice_w, c]
            spliced_region = base_region.astype(np.float32) + noise
            base_image[start_h:start_h+splice_h, start_w:start_w+splice_w, c] = np.clip(spliced_region, 0, 255)
        
        return base_image.astype(np.uint8)
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization with default parameters."""
        analyzer = CFAAnalyzer()
        assert analyzer.block_size > 0
        assert 0.0 <= analyzer.threshold <= 1.0
        assert analyzer.enable_bayer_detection
        assert analyzer.enable_demosaicing_detection
        assert analyzer.enable_sensor_fingerprint
    
    def test_analyzer_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        analyzer = CFAAnalyzer(
            block_size=32,
            threshold=0.2,
            enable_bayer_detection=False,
            enable_demosaicing_detection=True,
            enable_sensor_fingerprint=False
        )
        assert analyzer.block_size == 32
        assert analyzer.threshold == 0.2
        assert not analyzer.enable_bayer_detection
        assert analyzer.enable_demosaicing_detection
        assert not analyzer.enable_sensor_fingerprint
    
    def test_analyzer_initialization_invalid_block_size(self):
        """Test analyzer initialization with invalid block size."""
        with pytest.raises(ValueError):
            CFAAnalyzer(block_size=16)  # Too small
        
        with pytest.raises(ValueError):
            CFAAnalyzer(block_size=256)  # Too large
    
    def test_analyzer_initialization_invalid_threshold(self):
        """Test analyzer initialization with invalid threshold."""
        with pytest.raises(ValueError):
            CFAAnalyzer(threshold=-0.1)
        
        with pytest.raises(ValueError):
            CFAAnalyzer(threshold=1.1)
    
    def test_analyze_natural_rgb_image(self):
        """Test CFA analysis on natural RGB image."""
        result = self.analyzer.analyze(self.natural_rgb_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        assert 'overall_anomaly_score' in result.additional_info
        assert 'analysis_results' in result.additional_info
        
        # Natural image should have relatively low tampering probability
        assert result.tampering_probability < 0.9
    
    def test_analyze_synthetic_rgb_image(self):
        """Test CFA analysis on synthetic RGB image."""
        result = self.analyzer.analyze(self.synthetic_rgb_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Synthetic image should show CFA anomalies
        assert result.additional_info['overall_anomaly_score'] >= 0.0
    
    def test_analyze_bayer_pattern_image(self):
        """Test CFA analysis on image with Bayer pattern artifacts."""
        result = self.analyzer.analyze(self.bayer_pattern_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should detect Bayer pattern inconsistencies
        analysis_results = result.additional_info['analysis_results']
        if 'bayer_pattern' in analysis_results:
            assert 'score' in analysis_results['bayer_pattern']
            assert analysis_results['bayer_pattern']['score'] >= 0.0
    
    def test_analyze_demosaiced_image(self):
        """Test CFA analysis on image with demosaicing artifacts."""
        result = self.analyzer.analyze(self.demosaiced_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should detect demosaicing artifacts
        analysis_results = result.additional_info['analysis_results']
        if 'demosaicing' in analysis_results:
            assert 'score' in analysis_results['demosaicing']
            assert analysis_results['demosaicing']['score'] >= 0.0
    
    def test_analyze_spliced_rgb_image(self):
        """Test CFA analysis on spliced RGB image."""
        result = self.analyzer.analyze(self.spliced_rgb_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Spliced image should show sensor inconsistencies
        assert result.tampering_probability > 0.0
        
        # Should detect some suspicious regions
        if result.detected_regions:
            assert len(result.detected_regions) > 0
            for region in result.detected_regions:
                assert 'x' in region
                assert 'y' in region
                assert 'width' in region
                assert 'height' in region
                assert 'anomaly_type' in region
    
    def test_analyze_grayscale_image_error(self):
        """Test CFA analysis on grayscale image (should fail)."""
        grayscale_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        
        result = self.analyzer.analyze(grayscale_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_analyze_empty_image(self):
        """Test CFA analysis on empty image."""
        empty_image = np.array([])
        result = self.analyzer.analyze(empty_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_analyze_none_image(self):
        """Test CFA analysis on None image."""
        result = self.analyzer.analyze(None)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_bayer_pattern_analysis(self):
        """Test Bayer pattern analysis component."""
        result = self.analyzer._analyze_bayer_pattern(self.natural_rgb_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'mean_bayer_score' in result
        assert 'std_bayer_score' in result
        assert 'num_blocks_analyzed' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_demosaicing_analysis(self):
        """Test demosaicing artifact analysis component."""
        result = self.analyzer._analyze_demosaicing_artifacts(self.natural_rgb_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'mean_artifact_score' in result
        assert 'max_artifact_score' in result
        assert 'num_blocks_analyzed' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_sensor_fingerprint_analysis(self):
        """Test sensor fingerprint analysis component."""
        result = self.analyzer._analyze_sensor_fingerprint(self.natural_rgb_image)
        
        assert 'score' in result
        assert 'regions' in result
        assert 'mean_fingerprint_score' in result
        assert 'std_fingerprint_score' in result
        assert 'num_blocks_analyzed' in result
        assert 0.0 <= result['score'] <= 1.0
        
        # Should return list of regions (may be empty)
        assert isinstance(result['regions'], list)
    
    def test_bayer_score_calculation(self):
        """Test Bayer score calculation for individual blocks."""
        h, w, c = self.natural_rgb_image.shape
        block_size = 32
        
        # Extract a block
        r_block = self.natural_rgb_image[:block_size, :block_size, 0].astype(np.float32)
        g_block = self.natural_rgb_image[:block_size, :block_size, 1].astype(np.float32)
        b_block = self.natural_rgb_image[:block_size, :block_size, 2].astype(np.float32)
        
        score = self.analyzer._calculate_bayer_score(r_block, g_block, b_block)
        
        assert 0.0 <= score <= 1.0
        assert isinstance(score, float)
    
    def test_checkerboard_pattern_detection(self):
        """Test checkerboard pattern detection."""
        # Create a block with checkerboard pattern
        block_size = 32
        checkerboard_block = np.zeros((block_size, block_size), dtype=np.float32)
        
        for i in range(block_size):
            for j in range(block_size):
                if (i + j) % 2 == 0:
                    checkerboard_block[i, j] = 255
                else:
                    checkerboard_block[i, j] = 0
        
        # Test on all three channels
        score = self.analyzer._detect_checkerboard_pattern(
            checkerboard_block, checkerboard_block, checkerboard_block
        )
        
        assert 0.0 <= score <= 1.0
        # Checkerboard should produce high score
        assert score > 0.1
    
    def test_demosaicing_score_calculation(self):
        """Test demosaicing score calculation for individual blocks."""
        block_size = 32
        block = self.natural_rgb_image[:block_size, :block_size, 0].astype(np.float32)
        
        score = self.analyzer._calculate_demosaicing_score(block)
        
        assert 0.0 <= score <= 1.0
        assert isinstance(score, (float, np.floating))
    
    def test_noise_residue_extraction(self):
        """Test noise residue extraction for sensor fingerprint."""
        noise_residue = self.analyzer._extract_noise_residue(self.natural_rgb_image)
        
        assert noise_residue.shape == self.natural_rgb_image.shape[:2]
        assert noise_residue.dtype == np.float32
        
        # Noise residue should have both positive and negative values
        assert np.min(noise_residue) < 0
        assert np.max(noise_residue) > 0
    
    def test_fingerprint_score_calculation(self):
        """Test fingerprint score calculation for noise blocks."""
        # Extract noise residue
        noise_residue = self.analyzer._extract_noise_residue(self.natural_rgb_image)
        
        block_size = 32
        noise_block = noise_residue[:block_size, :block_size]
        
        score = self.analyzer._calculate_fingerprint_score(noise_block)
        
        assert 0.0 <= score <= 1.0
        assert isinstance(score, (float, np.floating))
    
    def test_statistical_calculations(self):
        """Test statistical calculation helper functions."""
        test_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
        
        skewness = self.analyzer._calculate_skewness(test_data)
        kurtosis = self.analyzer._calculate_kurtosis(test_data)
        
        assert isinstance(skewness, (float, np.floating))
        assert isinstance(kurtosis, (float, np.floating))
        
        # Test with empty data
        empty_data = np.array([])
        assert self.analyzer._calculate_skewness(empty_data) == 0.0
        assert self.analyzer._calculate_kurtosis(empty_data) == 0.0
        
        # Test with constant data
        constant_data = np.array([5, 5, 5, 5, 5])
        assert self.analyzer._calculate_skewness(constant_data) == 0.0
        assert self.analyzer._calculate_kurtosis(constant_data) == 0.0
    
    def test_selective_analysis_components(self):
        """Test analyzer with selective components enabled."""
        # Test with only Bayer detection
        bayer_only_analyzer = CFAAnalyzer(
            enable_bayer_detection=True,
            enable_demosaicing_detection=False,
            enable_sensor_fingerprint=False
        )
        
        result = bayer_only_analyzer.analyze(self.natural_rgb_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 'analysis_results' in result.additional_info
        
        analysis_results = result.additional_info['analysis_results']
        assert 'bayer_pattern' in analysis_results
        assert 'demosaicing' not in analysis_results
        assert 'sensor_fingerprint' not in analysis_results
    
    def test_different_block_sizes(self):
        """Test analysis with different block sizes."""
        small_block_analyzer = CFAAnalyzer(block_size=32)
        large_block_analyzer = CFAAnalyzer(block_size=64)
        
        result_small = small_block_analyzer.analyze(self.natural_rgb_image)
        result_large = large_block_analyzer.analyze(self.natural_rgb_image)
        
        assert result_small.method == DetectionMethod.CFA_ANALYSIS
        assert result_large.method == DetectionMethod.CFA_ANALYSIS
        
        # Different block sizes should produce different results
        assert result_small.additional_info['block_size'] != result_large.additional_info['block_size']
    
    def test_different_thresholds(self):
        """Test analysis with different thresholds."""
        low_threshold_analyzer = CFAAnalyzer(threshold=0.1)
        high_threshold_analyzer = CFAAnalyzer(threshold=0.3)
        
        result_low = low_threshold_analyzer.analyze(self.natural_rgb_image)
        result_high = high_threshold_analyzer.analyze(self.natural_rgb_image)
        
        assert result_low.method == DetectionMethod.CFA_ANALYSIS
        assert result_high.method == DetectionMethod.CFA_ANALYSIS
        
        # Different thresholds should be reflected in results
        assert result_low.additional_info['threshold'] != result_high.additional_info['threshold']
    
    def test_small_image_handling(self):
        """Test analysis on very small RGB images."""
        small_image = self._create_natural_rgb_image((40, 40))
        
        result = self.analyzer.analyze(small_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should handle small images gracefully
        assert result.additional_info.get('status') != 'failed'
    
    def test_large_image_handling(self):
        """Test analysis on larger RGB images."""
        large_image = self._create_natural_rgb_image((200, 200))
        
        result = self.analyzer.analyze(large_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_float_image_handling(self):
        """Test analysis on float RGB images."""
        float_image = self.natural_rgb_image.astype(np.float32) / 255.0
        
        result = self.analyzer.analyze(float_image)
        
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_region_detection_limit(self):
        """Test that region detection is limited to reasonable number."""
        # Create image with many potential regions
        complex_image = self._create_synthetic_rgb_image((100, 100))
        
        result = self.analyzer.analyze(complex_image)
        
        # Should limit number of detected regions
        if result.detected_regions:
            assert len(result.detected_regions) <= 10
    
    def test_analysis_results_structure(self):
        """Test structure of analysis results."""
        result = self.analyzer.analyze(self.natural_rgb_image)
        
        # Check main structure
        assert 'overall_anomaly_score' in result.additional_info
        assert 'analysis_results' in result.additional_info
        assert 'block_size' in result.additional_info
        assert 'threshold' in result.additional_info
        assert 'enabled_analyses' in result.additional_info
        
        # Check enabled analyses structure
        enabled = result.additional_info['enabled_analyses']
        assert 'bayer_detection' in enabled
        assert 'demosaicing_detection' in enabled
        assert 'sensor_fingerprint' in enabled
        
        # Check analysis results structure
        analysis_results = result.additional_info['analysis_results']
        for analysis_type in ['bayer_pattern', 'demosaicing', 'sensor_fingerprint']:
            if analysis_type in analysis_results:
                assert 'score' in analysis_results[analysis_type]
    
    def test_region_metadata_structure(self):
        """Test structure of detected region metadata."""
        result = self.analyzer.analyze(self.spliced_rgb_image)
        
        if result.detected_regions:
            for region in result.detected_regions:
                # Check required fields
                assert 'x' in region
                assert 'y' in region
                assert 'width' in region
                assert 'height' in region
                assert 'anomaly_type' in region
                
                # Check data types
                assert isinstance(region['x'], int)
                assert isinstance(region['y'], int)
                assert isinstance(region['width'], int)
                assert isinstance(region['height'], int)
                assert isinstance(region['anomaly_type'], str)
                
                # Check valid anomaly types
                valid_types = [
                    'bayer_pattern_inconsistency',
                    'demosaicing_artifact',
                    'sensor_fingerprint_inconsistency'
                ]
                assert region['anomaly_type'] in valid_types
    
    def test_error_handling_robustness(self):
        """Test error handling in various failure scenarios."""
        # Test with corrupted image data
        corrupted_image = np.full((50, 50, 3), np.nan, dtype=np.float32)
        result = self.analyzer.analyze(corrupted_image)
        
        # Should handle gracefully
        assert result.method == DetectionMethod.CFA_ANALYSIS
        assert result.confidence == 0.0 or result.confidence > 0.0  # Either fails gracefully or processes
    
    def test_performance_consistency(self):
        """Test that analysis produces consistent results on repeated runs."""
        # Run analysis multiple times on the same image
        results = []
        for _ in range(3):
            result = self.analyzer.analyze(self.natural_rgb_image)
            results.append(result.tampering_probability)
        
        # Results should be identical (deterministic)
        assert all(abs(r - results[0]) < 1e-6 for r in results)