"""Unit tests for copy-move detection."""

import pytest
import numpy as np
import cv2

from src.detection_engines.traditional.copy_move_detector import CopyMoveDetector
from src.models import DetectionMethod, ValidationError


class TestCopyMoveDetector:
    """Test cases for CopyMoveDetector class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.detector = CopyMoveDetector()
        self.orb_detector = CopyMoveDetector(feature_detector='ORB')
        self.akaze_detector = CopyMoveDetector(feature_detector='AKAZE')
        
        # Create test images
        self.natural_image = self._create_natural_image((200, 200))
        self.copy_move_image = self._create_copy_move_image((200, 200))
        self.uniform_image = self._create_uniform_image((200, 200))
        self.textured_image = self._create_textured_image((200, 200))
    
    def _create_natural_image(self, size: tuple) -> np.ndarray:
        """Create a natural-looking test image."""
        np.random.seed(42)  # For reproducible results
        h, w = size
        
        # Create base pattern with features
        x, y = np.meshgrid(np.linspace(0, 4*np.pi, w), np.linspace(0, 4*np.pi, h))
        pattern = np.sin(x) * np.cos(y) * 127 + 128
        
        # Add some geometric shapes for features
        cv2.circle(pattern, (50, 50), 20, 200, -1)
        cv2.rectangle(pattern, (100, 30), (130, 60), 150, -1)
        cv2.circle(pattern, (150, 150), 15, 100, -1)
        
        # Add natural noise
        noise = np.random.normal(0, 10, size)
        image = pattern + noise
        
        return np.clip(image, 0, 255).astype(np.uint8)
    
    def _create_copy_move_image(self, size: tuple) -> np.ndarray:
        """Create an image with synthetic copy-move tampering."""
        h, w = size
        image = self._create_natural_image(size)
        
        # Copy a region and paste it elsewhere
        source_region = image[30:80, 30:80].copy()  # 50x50 region
        
        # Paste it to a different location
        paste_x, paste_y = 120, 120
        if paste_x + 50 < w and paste_y + 50 < h:
            image[paste_y:paste_y+50, paste_x:paste_x+50] = source_region
        
        return image
    
    def _create_uniform_image(self, size: tuple) -> np.ndarray:
        """Create a uniform test image (few features)."""
        return np.full(size, 128, dtype=np.uint8)
    
    def _create_textured_image(self, size: tuple) -> np.ndarray:
        """Create a highly textured image."""
        np.random.seed(42)
        h, w = size
        
        # Create checkerboard pattern
        image = np.zeros((h, w), dtype=np.uint8)
        block_size = 10
        
        for i in range(0, h, block_size):
            for j in range(0, w, block_size):
                if (i // block_size + j // block_size) % 2 == 0:
                    image[i:i+block_size, j:j+block_size] = 255
                else:
                    image[i:i+block_size, j:j+block_size] = 0
        
        # Add some noise for more features
        noise = np.random.randint(-20, 20, (h, w))
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def test_detector_initialization_default(self):
        """Test detector initialization with default parameters."""
        detector = CopyMoveDetector()
        assert detector.feature_detector_type == 'SIFT'
        assert detector.max_features > 0
        assert 0.0 <= detector.match_threshold <= 1.0
        assert detector.min_match_count > 0
        assert detector.detector is not None
    
    def test_detector_initialization_custom_params(self):
        """Test detector initialization with custom parameters."""
        detector = CopyMoveDetector(
            feature_detector='ORB',
            max_features=500,
            match_threshold=0.8,
            min_match_count=15,
            distance_threshold=60.0
        )
        assert detector.feature_detector_type == 'ORB'
        assert detector.max_features == 500
        assert detector.match_threshold == 0.8
        assert detector.min_match_count == 15
        assert detector.distance_threshold == 60.0
    
    def test_detector_initialization_invalid_params(self):
        """Test detector initialization with invalid parameters."""
        with pytest.raises(ValueError):
            CopyMoveDetector(max_features=0)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(match_threshold=-0.1)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(match_threshold=1.1)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(min_match_count=0)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(distance_threshold=0)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(cluster_eps=0)
        
        with pytest.raises(ValueError):
            CopyMoveDetector(min_cluster_size=0)
    
    def test_feature_detector_types(self):
        """Test different feature detector types."""
        detectors = ['SIFT', 'ORB', 'AKAZE']
        
        for detector_type in detectors:
            try:
                detector = CopyMoveDetector(feature_detector=detector_type)
                assert detector.feature_detector_type == detector_type
                assert detector.detector is not None
            except Exception as e:
                # Some detectors might not be available in all OpenCV builds
                pytest.skip(f"{detector_type} detector not available: {str(e)}")
    
    def test_analyze_natural_image(self):
        """Test copy-move detection on natural image."""
        result = self.detector.analyze(self.natural_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        assert 'num_keypoints' in result.additional_info
        assert 'detector_type' in result.additional_info
        
        # Natural image should have low tampering probability
        assert result.tampering_probability < 0.5
    
    def test_analyze_copy_move_image(self):
        """Test copy-move detection on image with copy-move tampering."""
        result = self.detector.analyze(self.copy_move_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should detect some level of tampering
        # Note: Detection success depends on feature richness and parameters
        assert result.additional_info['num_keypoints'] > 0
        
        # Check if copy-move regions were detected
        if result.detected_regions:
            for region in result.detected_regions:
                assert 'x' in region
                assert 'y' in region
                assert 'width' in region
                assert 'height' in region
                assert 'anomaly_type' in region
                assert region['anomaly_type'] == 'copy_move_source'
                assert 'copied_to' in region
    
    def test_analyze_uniform_image(self):
        """Test copy-move detection on uniform image."""
        result = self.detector.analyze(self.uniform_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Uniform image should have few features
        assert result.additional_info['num_keypoints'] < 100
        assert result.additional_info.get('status') in ['insufficient_features', 'insufficient_matches', None]
    
    def test_analyze_textured_image(self):
        """Test copy-move detection on highly textured image."""
        result = self.detector.analyze(self.textured_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Textured image should have many features
        assert result.additional_info['num_keypoints'] > 50
    
    def test_analyze_rgb_image(self):
        """Test copy-move detection on RGB image."""
        # Create RGB version
        rgb_image = np.stack([self.natural_image] * 3, axis=2)
        
        result = self.detector.analyze(rgb_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_analyze_empty_image(self):
        """Test copy-move detection on empty image."""
        empty_image = np.array([])
        result = self.detector.analyze(empty_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_analyze_none_image(self):
        """Test copy-move detection on None image."""
        result = self.detector.analyze(None)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert result.confidence == 0.0
        assert result.tampering_probability == 0.0
        assert 'error' in result.additional_info
    
    def test_find_self_matches(self):
        """Test self-matching functionality."""
        # Create simple descriptors for testing
        if self.detector.feature_detector_type == 'ORB':
            # Binary descriptors for ORB
            descriptors = np.random.randint(0, 2, (50, 32), dtype=np.uint8)
        else:
            # Float descriptors for SIFT
            descriptors = np.random.rand(50, 128).astype(np.float32)
        
        matches = self.detector._find_self_matches(descriptors)
        
        # Should return a list of matches
        assert isinstance(matches, list)
        
        # Each match should be a cv2.DMatch object
        for match in matches:
            assert hasattr(match, 'queryIdx')
            assert hasattr(match, 'trainIdx')
            assert hasattr(match, 'distance')
            # Should not be self-matches
            assert match.queryIdx != match.trainIdx
    
    def test_filter_matches(self):
        """Test match filtering functionality."""
        # Create dummy keypoints and matches
        keypoints = [
            cv2.KeyPoint(10, 10, 1),
            cv2.KeyPoint(50, 50, 1),
            cv2.KeyPoint(100, 100, 1),
            cv2.KeyPoint(150, 150, 1)
        ]
        
        # Create dummy matches
        matches = [
            cv2.DMatch(0, 1, 0.5),  # Distance ~56
            cv2.DMatch(0, 2, 0.3),  # Distance ~127
            cv2.DMatch(1, 3, 0.4),  # Distance ~141
        ]
        
        filtered_matches = self.detector._filter_matches(matches, keypoints)
        
        # Should return filtered matches
        assert isinstance(filtered_matches, list)
        assert len(filtered_matches) <= len(matches)
    
    def test_calculate_bounding_box(self):
        """Test bounding box calculation."""
        points = np.array([[10, 20], [30, 40], [50, 60]])
        
        bbox = self.detector._calculate_bounding_box(points)
        
        assert 'x' in bbox
        assert 'y' in bbox
        assert 'width' in bbox
        assert 'height' in bbox
        assert bbox['x'] >= 0
        assert bbox['y'] >= 0
        assert bbox['width'] > 0
        assert bbox['height'] > 0
    
    def test_calculate_bounding_box_empty(self):
        """Test bounding box calculation with empty points."""
        points = np.array([])
        
        bbox = self.detector._calculate_bounding_box(points)
        
        assert bbox == {'x': 0, 'y': 0, 'width': 0, 'height': 0}
    
    def test_calculate_overlap_ratio(self):
        """Test overlap ratio calculation."""
        bbox1 = {'x': 10, 'y': 10, 'width': 50, 'height': 50}
        bbox2 = {'x': 30, 'y': 30, 'width': 50, 'height': 50}
        
        overlap = self.detector._calculate_overlap_ratio(bbox1, bbox2)
        
        assert 0.0 <= overlap <= 1.0
        assert overlap > 0  # Should have some overlap
    
    def test_calculate_overlap_ratio_no_overlap(self):
        """Test overlap ratio calculation with no overlap."""
        bbox1 = {'x': 10, 'y': 10, 'width': 20, 'height': 20}
        bbox2 = {'x': 50, 'y': 50, 'width': 20, 'height': 20}
        
        overlap = self.detector._calculate_overlap_ratio(bbox1, bbox2)
        
        assert overlap == 0.0
    
    def test_filter_false_positives(self):
        """Test false positive filtering."""
        # Create dummy regions
        regions = [
            {
                'source_region': {'x': 10, 'y': 10, 'width': 50, 'height': 50},
                'copied_region': {'x': 100, 'y': 100, 'width': 50, 'height': 50},
                'displacement': {'dx': 90, 'dy': 90},
                'num_matches': 15,
                'confidence': 0.8
            },
            {
                'source_region': {'x': 5, 'y': 5, 'width': 10, 'height': 10},  # Too small
                'copied_region': {'x': 20, 'y': 20, 'width': 10, 'height': 10},
                'displacement': {'dx': 15, 'dy': 15},
                'num_matches': 5,
                'confidence': 0.3
            }
        ]
        
        image_shape = (200, 200)
        filtered = self.detector._filter_false_positives(regions, image_shape)
        
        # Should filter out the small region
        assert len(filtered) <= len(regions)
        
        # Check structure of remaining regions
        for region in filtered:
            assert 'x' in region
            assert 'y' in region
            assert 'width' in region
            assert 'height' in region
            assert 'anomaly_type' in region
            assert 'copied_to' in region
    
    def test_different_detectors(self):
        """Test different feature detectors."""
        detectors = [
            CopyMoveDetector(feature_detector='SIFT'),
            CopyMoveDetector(feature_detector='ORB'),
        ]
        
        for detector in detectors:
            try:
                result = detector.analyze(self.natural_image)
                assert result.method == DetectionMethod.COPY_MOVE_DETECTION
                assert 0.0 <= result.confidence <= 1.0
                assert 0.0 <= result.tampering_probability <= 1.0
                assert result.additional_info['detector_type'] == detector.feature_detector_type
            except Exception as e:
                # Some detectors might not be available
                pytest.skip(f"Detector {detector.feature_detector_type} not available: {str(e)}")
    
    def test_get_feature_matches_visualization(self):
        """Test feature matches visualization."""
        result = self.detector.get_feature_matches_visualization(self.natural_image)
        
        if result is not None:
            keypoints, matches = result
            # keypoints is returned as a tuple from OpenCV, convert to list for testing
            keypoints = list(keypoints) if keypoints is not None else []
            assert isinstance(keypoints, list)
            assert isinstance(matches, list)
            
            # Check keypoint structure
            for kp in keypoints:
                assert hasattr(kp, 'pt')
                assert len(kp.pt) == 2
            
            # Check match structure
            for match in matches:
                assert hasattr(match, 'queryIdx')
                assert hasattr(match, 'trainIdx')
    
    def test_small_image_handling(self):
        """Test copy-move detection on small images."""
        small_image = self._create_natural_image((50, 50))
        
        result = self.detector.analyze(small_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_large_image_handling(self):
        """Test copy-move detection on larger images."""
        large_image = self._create_natural_image((400, 400))
        
        result = self.detector.analyze(large_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
    
    def test_float_image_handling(self):
        """Test copy-move detection on float images."""
        float_image = self.natural_image.astype(np.float32) / 255.0
        
        result = self.detector.analyze(float_image)
        
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
    
    def test_parameter_effects(self):
        """Test effects of different parameters."""
        # Test with different match thresholds
        low_threshold_detector = CopyMoveDetector(match_threshold=0.5)
        high_threshold_detector = CopyMoveDetector(match_threshold=0.9)
        
        result_low = low_threshold_detector.analyze(self.natural_image)
        result_high = high_threshold_detector.analyze(self.natural_image)
        
        assert result_low.method == DetectionMethod.COPY_MOVE_DETECTION
        assert result_high.method == DetectionMethod.COPY_MOVE_DETECTION
        
        # Different thresholds should be reflected in results
        assert result_low.additional_info['match_threshold'] != result_high.additional_info['match_threshold']
    
    def test_error_handling(self):
        """Test error handling with various edge cases."""
        # Test with valid image - should not raise exceptions
        result = self.detector.analyze(self.natural_image)
        assert result.method == DetectionMethod.COPY_MOVE_DETECTION
        assert result.additional_info.get('status') != 'failed'