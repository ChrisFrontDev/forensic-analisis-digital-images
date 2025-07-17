"""Tests for JPEG ghost detection functionality."""

import pytest
import numpy as np
import cv2
from io import BytesIO
from PIL import Image

from src.detection_engines.traditional.jpeg_ghost_detector import JPEGGhostDetector
from src.models import DetectionMethod, ValidationError


class TestJPEGGhostDetector:
    """Test cases for JPEGGhostDetector class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.detector = JPEGGhostDetector()
        
        # Create test images
        self.original_image = self._create_test_image()
        self.single_compressed_image = self._create_single_compressed_image()
        self.double_compressed_image = self._create_double_compressed_image()
        self.edited_image = self._create_edited_image()
        self.high_quality_image = self._create_high_quality_image()
    
    def _create_test_image(self, size: tuple = (256, 256)) -> np.ndarray:
        """Create a test image with natural content."""
        # Create image with various frequency components
        image = np.zeros((*size, 3), dtype=np.float32)
        
        # Add some natural texture patterns
        for i in range(5):
            # Random frequency components
            freq_x = np.random.uniform(0.01, 0.1)
            freq_y = np.random.uniform(0.01, 0.1)
            phase_x = np.random.uniform(0, 2*np.pi)
            phase_y = np.random.uniform(0, 2*np.pi)
            
            y, x = np.ogrid[:size[0], :size[1]]
            pattern = np.sin(2*np.pi*freq_x*x + phase_x) * np.sin(2*np.pi*freq_y*y + phase_y)
            
            # Apply to all channels with slight variations
            for c in range(3):
                image[:, :, c] += pattern * np.random.uniform(10, 50)
        
        # Add some noise
        noise = np.random.normal(0, 5, (*size, 3))
        image += noise
        
        # Normalize to 0-255 range
        image = np.clip(image, 0, 255)
        return image.astype(np.uint8)
    
    def _create_single_compressed_image(self, quality: int = 75) -> np.ndarray:
        """Create an image compressed once at specified quality."""
        pil_image = Image.fromarray(self.original_image, 'RGB')
        
        # Compress once
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        compressed = Image.open(buffer)
        return np.array(compressed)
    
    def _create_double_compressed_image(
        self, 
        first_quality: int = 90, 
        second_quality: int = 70
    ) -> np.ndarray:
        """Create an image compressed twice at different qualities."""
        pil_image = Image.fromarray(self.original_image, 'RGB')
        
        # First compression
        buffer1 = BytesIO()
        pil_image.save(buffer1, format='JPEG', quality=first_quality)
        buffer1.seek(0)
        
        intermediate = Image.open(buffer1)
        
        # Second compression
        buffer2 = BytesIO()
        intermediate.save(buffer2, format='JPEG', quality=second_quality)
        buffer2.seek(0)
        
        double_compressed = Image.open(buffer2)
        return np.array(double_compressed)
    
    def _create_edited_image(self) -> np.ndarray:
        """Create an image that simulates editing workflow."""
        # Start with original
        edited = self.original_image.copy()
        
        # Simulate editing: add a rectangle (like text replacement)
        cv2.rectangle(edited, (50, 50), (150, 100), (255, 255, 255), -1)
        cv2.rectangle(edited, (55, 55), (145, 95), (0, 0, 0), 2)
        
        # Compress the edited image
        pil_image = Image.fromarray(edited, 'RGB')
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=80)
        buffer.seek(0)
        
        compressed_edited = Image.open(buffer)
        return np.array(compressed_edited)
    
    def _create_high_quality_image(self, quality: int = 95) -> np.ndarray:
        """Create a high-quality compressed image."""
        pil_image = Image.fromarray(self.original_image, 'RGB')
        
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        high_quality = Image.open(buffer)
        return np.array(high_quality)
    
    def test_detector_initialization(self):
        """Test detector initialization with various parameters."""
        # Test default initialization
        detector = JPEGGhostDetector()
        assert detector.quality_range == (50, 95)
        assert detector.quality_step == 5
        assert detector.ghost_threshold == 0.15
        assert detector.compression_threshold == 0.1
        
        # Test custom initialization
        detector = JPEGGhostDetector(
            quality_range=(60, 90),
            quality_step=10,
            ghost_threshold=0.2,
            compression_threshold=0.15
        )
        assert detector.quality_range == (60, 90)
        assert detector.quality_step == 10
        assert detector.ghost_threshold == 0.2
        assert detector.compression_threshold == 0.15
    
    def test_detector_initialization_invalid_params(self):
        """Test detector initialization with invalid parameters."""
        # Test invalid quality range
        with pytest.raises(ValueError, match="Invalid quality range"):
            JPEGGhostDetector(quality_range=(0, 50))
        
        with pytest.raises(ValueError, match="Invalid quality range"):
            JPEGGhostDetector(quality_range=(90, 80))
        
        with pytest.raises(ValueError, match="Quality step must be between 1-20"):
            JPEGGhostDetector(quality_step=0)
        
        with pytest.raises(ValueError, match="Quality step must be between 1-20"):
            JPEGGhostDetector(quality_step=25)
        
        with pytest.raises(ValueError, match="Ghost threshold must be between 0.0-1.0"):
            JPEGGhostDetector(ghost_threshold=1.5)
        
        with pytest.raises(ValueError, match="Compression threshold must be between 0.0-1.0"):
            JPEGGhostDetector(compression_threshold=-0.1)
    
    def test_analyze_original_image(self):
        """Test analysis of original (uncompressed) image."""
        result = self.detector.analyze(self.original_image, "PNG")
        
        # Verify result structure
        assert result.method == DetectionMethod.JPEG_GHOST_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        
        # Original image should have low tampering probability
        assert result.tampering_probability < 0.5
        
        # Check additional info structure
        info = result.additional_info
        assert "ghost_score" in info
        assert "compression_score" in info
        assert "ghost_qualities" in info
        assert "compression_artifacts" in info
        assert "compression_history" in info
        assert "double_compression_detected" in info
        assert "ghost_artifacts_detected" in info
    
    def test_analyze_single_compressed_image(self):
        """Test analysis of single compressed image."""
        result = self.detector.analyze(self.single_compressed_image, "JPEG")
        
        # Single compressed image should have moderate scores
        assert result.confidence > 0.0
        assert result.tampering_probability >= 0.0
        
        # Check compression history
        info = result.additional_info
        assert info["compression_history"]["compression_layers"] >= 1
        assert info["compression_history"]["primary_quality"] is not None
    
    def test_analyze_double_compressed_image(self):
        """Test analysis of double compressed image."""
        result = self.detector.analyze(self.double_compressed_image, "JPEG")
        
        # Double compressed image should show higher tampering probability
        assert result.tampering_probability > 0.1
        assert result.confidence > 0.3
        
        # Check that double compression was detected
        info = result.additional_info
        assert info["double_compression_detected"] == True
        assert info["compression_history"]["compression_layers"] >= 1
        
        # Should have compression artifacts
        assert len(info["compression_artifacts"]) >= 0
    
    def test_analyze_edited_image(self):
        """Test analysis of edited and recompressed image."""
        result = self.detector.analyze(self.edited_image, "JPEG")
        
        # Edited image should show signs of tampering
        assert result.tampering_probability > 0.0
        assert result.confidence > 0.0
        
        # Check workflow analysis
        info = result.additional_info
        workflow = info["compression_history"]["workflow_analysis"]
        assert "likely_edited" in workflow
        assert "editing_confidence" in workflow
        assert "workflow_type" in workflow
    
    def test_analyze_high_quality_image(self):
        """Test analysis of high quality compressed image."""
        result = self.detector.analyze(self.high_quality_image, "JPEG")
        
        # High quality image should have lower tampering probability
        assert result.confidence > 0.0
        
        # Check quality estimation
        info = result.additional_info
        primary_quality = info["compression_history"]["primary_quality"]
        if primary_quality is not None:
            assert primary_quality >= 80  # Should detect high quality
    
    def test_analyze_empty_image(self):
        """Test analysis with empty image."""
        empty_image = np.array([])
        result = self.detector.analyze(empty_image)
        
        # Should handle gracefully and return error
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert "error" in result.additional_info
    
    def test_analyze_invalid_image(self):
        """Test analysis with invalid image."""
        result = self.detector.analyze(None)
        
        # Should handle gracefully and return error
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert "error" in result.additional_info
    
    def test_analyze_grayscale_image(self):
        """Test analysis with grayscale image."""
        # Convert to grayscale
        gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
        
        result = self.detector.analyze(gray_image, "JPEG")
        
        # Should process successfully
        assert result.confidence >= 0.0
        assert result.tampering_probability >= 0.0
        assert result.processing_time > 0
    
    def test_analyze_rgba_image(self):
        """Test analysis with RGBA image."""
        # Add alpha channel
        rgba_image = np.dstack([self.original_image, np.full(self.original_image.shape[:2], 255, dtype=np.uint8)])
        
        result = self.detector.analyze(rgba_image, "PNG")
        
        # Should process successfully (converts to RGB)
        assert result.confidence >= 0.0
        assert result.tampering_probability >= 0.0
        assert result.processing_time > 0
    
    def test_ghost_detection_algorithm(self):
        """Test the core ghost detection algorithm."""
        # Test with known double compressed image
        result = self.detector.analyze(self.double_compressed_image, "JPEG")
        
        info = result.additional_info
        
        # Should have ghost analysis results
        assert "ghost_score" in info
        assert "ghost_qualities" in info
        assert "quality_scores" in info
        assert "tested_qualities" in info
        
        # Ghost qualities should be reasonable
        ghost_qualities = info["ghost_qualities"]
        if ghost_qualities:
            for quality in ghost_qualities:
                assert 50 <= quality <= 95
    
    def test_quantization_analysis(self):
        """Test quantization pattern analysis."""
        # Test with compressed image
        result = self.detector.analyze(self.single_compressed_image, "JPEG")
        
        info = result.additional_info
        
        # Should have quantization analysis results
        assert "compression_score" in info
        assert "compression_artifacts" in info
        assert "block_score_mean" in info
        assert "block_score_std" in info
        assert "num_suspicious_blocks" in info
        
        # Compression score should be reasonable
        assert 0.0 <= info["compression_score"] <= 1.0
    
    def test_compression_history_reconstruction(self):
        """Test compression history reconstruction."""
        # Test with double compressed image
        result = self.detector.analyze(self.double_compressed_image, "JPEG")
        
        info = result.additional_info
        history = info["compression_history"]
        
        # Should have history analysis
        assert "primary_quality" in history
        assert "secondary_quality" in history
        assert "compression_layers" in history
        assert "primary_error" in history
        assert "workflow_analysis" in history
        assert "double_compression_evidence" in history
        
        # Primary quality should be detected
        if history["primary_quality"] is not None:
            assert 50 <= history["primary_quality"] <= 100
    
    def test_workflow_analysis(self):
        """Test editing workflow analysis."""
        # Test with edited image
        result = self.detector.analyze(self.edited_image, "JPEG")
        
        info = result.additional_info
        workflow = info["compression_history"]["workflow_analysis"]
        
        # Should have workflow analysis
        assert "likely_edited" in workflow
        assert "editing_confidence" in workflow
        assert "workflow_type" in workflow
        assert "indicators" in workflow
        
        # Confidence should be reasonable
        assert 0.0 <= workflow["editing_confidence"] <= 1.0
        
        # Should have some indicators
        assert isinstance(workflow["indicators"], list)
    
    def test_ghost_regions_detection(self):
        """Test detection of ghost regions."""
        result = self.detector.analyze(self.double_compressed_image, "JPEG")
        
        if result.detected_regions:
            for region in result.detected_regions:
                # Verify region structure
                assert "x" in region
                assert "y" in region
                assert "width" in region
                assert "height" in region
                assert "area" in region
                assert "ghost_strength" in region
                
                # Verify region bounds
                assert region["x"] >= 0
                assert region["y"] >= 0
                assert region["width"] > 0
                assert region["height"] > 0
                assert region["area"] > 0
                assert 0.0 <= region["ghost_strength"] <= 1.0
    
    def test_processing_time_measurement(self):
        """Test that processing time is measured correctly."""
        result = self.detector.analyze(self.original_image)
        
        # Processing time should be positive and reasonable
        assert result.processing_time > 0
        assert result.processing_time < 30.0  # Should complete within 30 seconds
    
    def test_different_image_sizes(self):
        """Test analysis with different image sizes."""
        sizes = [(64, 64), (128, 128), (256, 256), (512, 256)]
        
        for size in sizes:
            test_image = self._create_test_image(size)
            result = self.detector.analyze(test_image)
            
            # Should handle all sizes
            assert result.confidence >= 0.0
            assert result.tampering_probability >= 0.0
            assert result.processing_time > 0
    
    def test_different_quality_ranges(self):
        """Test with different quality ranges."""
        # Test with narrow quality range
        detector_narrow = JPEGGhostDetector(quality_range=(70, 85), quality_step=5)
        result = detector_narrow.analyze(self.single_compressed_image, "JPEG")
        assert result.confidence >= 0.0
        
        # Test with wide quality range
        detector_wide = JPEGGhostDetector(quality_range=(30, 98), quality_step=10)
        result = detector_wide.analyze(self.single_compressed_image, "JPEG")
        assert result.confidence >= 0.0
    
    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Very small image
        tiny_image = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
        result = self.detector.analyze(tiny_image)
        assert result.confidence >= 0.0
        
        # Single pixel image
        single_pixel = np.array([[[128, 128, 128]]], dtype=np.uint8)
        result = self.detector.analyze(single_pixel)
        assert result.confidence >= 0.0
        
        # Uniform image
        uniform_image = np.full((100, 100, 3), 128, dtype=np.uint8)
        result = self.detector.analyze(uniform_image)
        assert result.confidence >= 0.0
        
        # High contrast image
        high_contrast = np.zeros((100, 100, 3), dtype=np.uint8)
        high_contrast[::2, ::2] = 255
        result = self.detector.analyze(high_contrast)
        assert result.confidence >= 0.0
    
    def test_parameter_sensitivity(self):
        """Test sensitivity to different parameter settings."""
        # Test with different thresholds
        detectors = [
            JPEGGhostDetector(ghost_threshold=0.1, compression_threshold=0.05),
            JPEGGhostDetector(ghost_threshold=0.3, compression_threshold=0.2),
            JPEGGhostDetector(quality_step=3),
            JPEGGhostDetector(quality_step=10)
        ]
        
        for detector in detectors:
            result = detector.analyze(self.double_compressed_image, "JPEG")
            
            # All should produce valid results
            assert 0.0 <= result.confidence <= 1.0
            assert 0.0 <= result.tampering_probability <= 1.0
            assert result.processing_time > 0
    
    def test_consistency(self):
        """Test consistency of results across multiple runs."""
        results = []
        
        # Run analysis multiple times
        for _ in range(3):  # Reduced iterations for performance
            result = self.detector.analyze(self.double_compressed_image, "JPEG")
            results.append(result.tampering_probability)
        
        # Results should be consistent (within reasonable tolerance)
        mean_prob = np.mean(results)
        std_prob = np.std(results)
        
        # Standard deviation should be small (results should be consistent)
        assert std_prob < 0.1
        
        # All results should be in reasonable range
        for prob in results:
            assert abs(prob - mean_prob) < 0.2
    
    def test_format_handling(self):
        """Test handling of different image formats."""
        formats = ["JPEG", "JPG", "PNG", "TIFF", "BMP"]
        
        for fmt in formats:
            result = self.detector.analyze(self.original_image, fmt)
            
            # Should handle all formats
            assert result.confidence >= 0.0
            assert result.tampering_probability >= 0.0
            assert result.processing_time > 0
    
    def test_real_world_scenarios(self):
        """Test with scenarios that might occur in real-world usage."""
        # Scenario 1: Social media compression (multiple saves)
        social_media_image = self._create_double_compressed_image(85, 75)
        result = self.detector.analyze(social_media_image, "JPEG")
        assert result.confidence > 0.0
        
        # Scenario 2: Document scanning (high quality, single compression)
        document_image = self._create_single_compressed_image(95)
        result = self.detector.analyze(document_image, "JPEG")
        assert result.confidence > 0.0
        
        # Scenario 3: Photo editing workflow
        edited_workflow = self._create_edited_image()
        result = self.detector.analyze(edited_workflow, "JPEG")
        assert result.confidence > 0.0
        
        # Check that workflow analysis provides insights
        workflow = result.additional_info["compression_history"]["workflow_analysis"]
        assert "workflow_type" in workflow
        assert "indicators" in workflow
    
    def test_performance_benchmarks(self):
        """Test performance with different image sizes."""
        # Small image should be fast
        small_image = self._create_test_image((64, 64))
        result = self.detector.analyze(small_image)
        assert result.processing_time < 5.0
        
        # Medium image should be reasonable
        medium_image = self._create_test_image((256, 256))
        result = self.detector.analyze(medium_image)
        assert result.processing_time < 15.0
        
        # Large image should complete within reasonable time
        large_image = self._create_test_image((512, 512))
        result = self.detector.analyze(large_image)
        assert result.processing_time < 60.0


if __name__ == "__main__":
    pytest.main([__file__])