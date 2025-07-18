"""Tests for feature extraction orchestrator."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
import tempfile
import os
from PIL import Image
from io import BytesIO

from src.processing.feature_extractor import (
    FeatureExtractor, 
    FeatureExtractionConfig, 
    FeatureExtractionError
)
from src.models.image import (
    ImageData, 
    ImageMetadata, 
    ImageFormat, 
    DetectionScore, 
    DetectionMethod
)


class TestFeatureExtractionConfig:
    """Test cases for FeatureExtractionConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = FeatureExtractionConfig()
        
        assert config.enabled_engines == [
            'ela', 'metadata', 'statistical', 'copy_move', 'prnu',
            'wavelet', 'resampling', 'jpeg_ghost', 'lighting', 'cfa'
        ]
        assert config.max_workers == 4
        assert config.timeout_per_engine == 30.0
        assert config.normalize_features is True
        assert config.include_timing_info is True
        assert config.fail_on_engine_error is False
        assert config.min_successful_engines == 1
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            max_workers=2,
            timeout_per_engine=15.0,
            normalize_features=False,
            include_timing_info=False,
            fail_on_engine_error=True,
            min_successful_engines=2
        )
        
        assert config.enabled_engines == ['ela', 'metadata']
        assert config.max_workers == 2
        assert config.timeout_per_engine == 15.0
        assert config.normalize_features is False
        assert config.include_timing_info is False
        assert config.fail_on_engine_error is True
        assert config.min_successful_engines == 2


class TestFeatureExtractor:
    """Test cases for FeatureExtractor class."""
    
    @pytest.fixture
    def sample_image_data(self):
        """Create sample image data for testing."""
        metadata = ImageMetadata(
            filename="test.jpg",
            file_size=1000,
            format=ImageFormat.JPEG,
            width=100,
            height=100,
            channels=3
        )
        
        image_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        return ImageData(
            metadata=metadata,
            image_array=image_array,
            image_hash="test_hash",
            processing_timestamp=datetime.now()
        )
    
    @pytest.fixture
    def mock_detection_score(self):
        """Create mock detection score."""
        return DetectionScore(
            method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
            confidence=0.8,
            tampering_probability=0.6,
            detected_regions=None,
            processing_time=0.1,
            additional_info={
                'test_metric': 0.5,
                'test_flag': True,
                'test_count': 10
            }
        )
    
    def test_init_default_config(self):
        """Test initialization with default configuration."""
        extractor = FeatureExtractor()
        
        assert extractor.config is not None
        assert len(extractor.engines) > 0
        assert 'ela' in extractor.engines
        assert 'metadata' in extractor.engines
    
    def test_init_custom_config(self):
        """Test initialization with custom configuration."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            max_workers=2
        )
        extractor = FeatureExtractor(config)
        
        assert extractor.config.max_workers == 2
        assert len(extractor.engines) == 2
        assert 'ela' in extractor.engines
        assert 'metadata' in extractor.engines
        assert 'statistical' not in extractor.engines
    
    @patch('src.processing.feature_extractor.ErrorLevelAnalyzer')
    @patch('src.processing.feature_extractor.MetadataAnalyzer')
    def test_engine_initialization(self, mock_metadata, mock_ela):
        """Test that engines are properly initialized."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata'])
        extractor = FeatureExtractor(config)
        
        mock_ela.assert_called_once()
        mock_metadata.assert_called_once()
        assert len(extractor.engines) == 2
    
    def test_get_supported_engines(self):
        """Test getting list of supported engines."""
        extractor = FeatureExtractor()
        supported = extractor.get_supported_engines()
        
        expected_engines = [
            'ela', 'metadata', 'statistical', 'copy_move', 'prnu',
            'wavelet', 'resampling', 'jpeg_ghost', 'lighting', 'cfa'
        ]
        
        assert supported == expected_engines
    
    def test_is_engine_available(self):
        """Test checking engine availability."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata'])
        extractor = FeatureExtractor(config)
        
        assert extractor.is_engine_available('ela') is True
        assert extractor.is_engine_available('metadata') is True
        assert extractor.is_engine_available('statistical') is False
        assert extractor.is_engine_available('nonexistent') is False
    
    def test_get_engine_info(self):
        """Test getting engine information."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata'])
        extractor = FeatureExtractor(config)
        
        info = extractor.get_engine_info()
        
        assert isinstance(info, dict)
        assert 'ela' in info
        assert 'metadata' in info
        assert info['ela']['available'] is True
        assert 'class' in info['ela']
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_features_sequential(self, mock_run_engine, sample_image_data, mock_detection_score):
        """Test sequential feature extraction."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            max_workers=1  # Force sequential processing
        )
        extractor = FeatureExtractor(config)
        
        # Mock engine results
        mock_run_engine.return_value = mock_detection_score
        
        results = extractor.extract_features(sample_image_data)
        
        assert isinstance(results, dict)
        assert len(results) == 2
        assert 'ela' in results
        assert 'metadata' in results
        assert results['ela'] == mock_detection_score
        assert results['metadata'] == mock_detection_score
        
        # Verify engine was called for each enabled engine
        assert mock_run_engine.call_count == 2
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_features_parallel(self, mock_run_engine, sample_image_data, mock_detection_score):
        """Test parallel feature extraction."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            max_workers=2  # Enable parallel processing
        )
        extractor = FeatureExtractor(config)
        
        # Mock engine results
        mock_run_engine.return_value = mock_detection_score
        
        results = extractor.extract_features(sample_image_data)
        
        assert isinstance(results, dict)
        assert len(results) == 2
        assert 'ela' in results
        assert 'metadata' in results
        
        # Verify engine was called for each enabled engine
        assert mock_run_engine.call_count == 2
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_features_with_failures(self, mock_run_engine, sample_image_data):
        """Test feature extraction with some engine failures."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            fail_on_engine_error=False,
            min_successful_engines=1
        )
        extractor = FeatureExtractor(config)
        
        # Mock one success and one failure
        def side_effect(engine_name, image_data):
            if engine_name == 'ela':
                return DetectionScore(
                    method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                    confidence=0.8,
                    tampering_probability=0.6,
                    detected_regions=None,
                    processing_time=0.1
                )
            else:
                raise Exception("Engine failed")
        
        mock_run_engine.side_effect = side_effect
        
        results = extractor.extract_features(sample_image_data)
        
        assert isinstance(results, dict)
        assert len(results) == 2
        assert results['ela'] is not None
        assert results['metadata'] is None
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_features_insufficient_success(self, mock_run_engine, sample_image_data):
        """Test feature extraction with insufficient successful engines."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            fail_on_engine_error=False,
            min_successful_engines=2  # Require both engines to succeed
        )
        extractor = FeatureExtractor(config)
        
        # Mock all engines to fail
        mock_run_engine.return_value = None
        
        with pytest.raises(FeatureExtractionError) as exc_info:
            extractor.extract_features(sample_image_data)
        
        assert exc_info.value.error_code == "insufficient_successful_engines"
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_features_fail_on_error(self, mock_run_engine, sample_image_data):
        """Test feature extraction with fail_on_engine_error=True."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            fail_on_engine_error=True
        )
        extractor = FeatureExtractor(config)
        
        # Mock engine to raise exception
        mock_run_engine.side_effect = Exception("Engine failed")
        
        with pytest.raises(FeatureExtractionError) as exc_info:
            extractor.extract_features(sample_image_data)
        
        assert exc_info.value.error_code == "engine_execution_failed"
    
    def test_extract_features_no_valid_engines(self, sample_image_data):
        """Test feature extraction with no valid engines."""
        config = FeatureExtractionConfig(enabled_engines=[])
        extractor = FeatureExtractor(config)
        
        with pytest.raises(FeatureExtractionError) as exc_info:
            extractor.extract_features(sample_image_data)
        
        assert exc_info.value.error_code == "no_valid_engines"
    
    def test_extract_features_selected_engines(self, sample_image_data):
        """Test feature extraction with selected engines."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata', 'statistical'])
        extractor = FeatureExtractor(config)
        
        with patch.object(extractor, '_run_single_engine') as mock_run:
            mock_run.return_value = DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.6,
                detected_regions=None,
                processing_time=0.1
            )
            
            # Only use specific engines
            results = extractor.extract_features(sample_image_data, selected_engines=['ela'])
            
            assert len(results) == 1
            assert 'ela' in results
            assert 'metadata' not in results
            assert 'statistical' not in results
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_normalize_features(self, mock_run_engine, sample_image_data):
        """Test feature normalization."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            normalize_features=True
        )
        extractor = FeatureExtractor(config)
        
        # Mock different confidence scores
        def side_effect(engine_name, image_data):
            if engine_name == 'ela':
                return DetectionScore(
                    method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                    confidence=0.9,
                    tampering_probability=0.8,
                    detected_regions=None,
                    processing_time=0.1
                )
            else:
                return DetectionScore(
                    method=DetectionMethod.METADATA_ANALYSIS,
                    confidence=0.3,
                    tampering_probability=0.2,
                    detected_regions=None,
                    processing_time=0.1
                )
        
        mock_run_engine.side_effect = side_effect
        
        results = extractor.extract_features(sample_image_data)
        
        # Check that normalization was applied
        for score in results.values():
            if score and score.additional_info:
                assert 'original_confidence' in score.additional_info
                assert 'normalized' in score.additional_info
                assert score.additional_info['normalized'] is True
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_feature_vector(self, mock_run_engine, sample_image_data, mock_detection_score):
        """Test feature vector extraction."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata'])
        extractor = FeatureExtractor(config)
        
        mock_run_engine.return_value = mock_detection_score
        
        feature_vector, feature_names = extractor.extract_feature_vector(sample_image_data)
        
        assert isinstance(feature_vector, np.ndarray)
        assert isinstance(feature_names, list)
        assert len(feature_vector) == len(feature_names)
        assert feature_vector.dtype == np.float32
        
        # Check that basic features are included
        assert any('confidence' in name for name in feature_names)
        assert any('tampering_prob' in name for name in feature_names)
        assert any('processing_time' in name for name in feature_names)
    
    def test_run_single_engine_metadata(self, sample_image_data):
        """Test running metadata engine specifically."""
        config = FeatureExtractionConfig(enabled_engines=['metadata'])
        extractor = FeatureExtractor(config)
        
        with patch.object(extractor.engines['metadata'], 'analyze') as mock_analyze:
            mock_analyze.return_value = DetectionScore(
                method=DetectionMethod.METADATA_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.6,
                detected_regions=None,
                processing_time=0.1
            )
            
            result = extractor._run_single_engine('metadata', sample_image_data)
            
            assert result is not None
            mock_analyze.assert_called_once_with(sample_image_data.metadata)
    
    def test_run_single_engine_image_based(self, sample_image_data):
        """Test running image-based engines."""
        config = FeatureExtractionConfig(enabled_engines=['ela'])
        extractor = FeatureExtractor(config)
        
        with patch.object(extractor.engines['ela'], 'analyze') as mock_analyze:
            mock_analyze.return_value = DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.6,
                detected_regions=None,
                processing_time=0.1
            )
            
            result = extractor._run_single_engine('ela', sample_image_data)
            
            assert result is not None
            mock_analyze.assert_called_once_with(sample_image_data.image_array, 'JPEG')
    
    def test_run_single_engine_no_image_array(self, sample_image_data):
        """Test running engine with no image array."""
        config = FeatureExtractionConfig(enabled_engines=['ela'])
        extractor = FeatureExtractor(config)
        
        # Remove image array
        sample_image_data.image_array = None
        
        result = extractor._run_single_engine('ela', sample_image_data)
        
        assert result is None
    
    def test_run_single_engine_unknown_engine(self, sample_image_data):
        """Test running unknown engine."""
        config = FeatureExtractionConfig(enabled_engines=['ela'])
        extractor = FeatureExtractor(config)
        
        result = extractor._run_single_engine('unknown_engine', sample_image_data)
        
        assert result is None
    
    def test_validate_engines(self):
        """Test engine validation."""
        config = FeatureExtractionConfig(enabled_engines=['ela', 'metadata'])
        extractor = FeatureExtractor(config)
        
        with patch.object(extractor.engines['ela'], 'analyze') as mock_ela_analyze:
            mock_ela_analyze.return_value = DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.6,
                detected_regions=None,
                processing_time=0.1
            )
            
            validation_results = extractor.validate_engines()
            
            assert isinstance(validation_results, dict)
            assert 'ela' in validation_results
            assert 'metadata' in validation_results
            assert validation_results['ela'] is True
            assert validation_results['metadata'] is True  # Metadata is skipped in validation
    
    def test_feature_extraction_error(self):
        """Test FeatureExtractionError creation."""
        error = FeatureExtractionError("Test message", "test_code")
        
        assert str(error) == "Test message"
        assert error.message == "Test message"
        assert error.error_code == "test_code"
    
    def test_feature_extraction_error_default_code(self):
        """Test FeatureExtractionError with default error code."""
        error = FeatureExtractionError("Test message")
        
        assert error.error_code == "feature_extraction_error"
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_include_timing_info(self, mock_run_engine, sample_image_data, mock_detection_score):
        """Test including timing information."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela'],
            include_timing_info=True
        )
        extractor = FeatureExtractor(config)
        
        mock_run_engine.return_value = mock_detection_score
        
        results = extractor.extract_features(sample_image_data)
        
        assert 'ela' in results
        score = results['ela']
        assert score.additional_info is not None
        assert 'total_extraction_time' in score.additional_info
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_feature_vector_with_regions(self, mock_run_engine, sample_image_data):
        """Test feature vector extraction with detected regions."""
        config = FeatureExtractionConfig(enabled_engines=['ela'])
        extractor = FeatureExtractor(config)
        
        # Mock score with detected regions
        mock_score = DetectionScore(
            method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
            confidence=0.8,
            tampering_probability=0.6,
            detected_regions=[
                {'x': 10, 'y': 20, 'width': 30, 'height': 40},
                {'x': 50, 'y': 60, 'width': 70, 'height': 80}
            ],
            processing_time=0.1,
            additional_info={'test_metric': 0.5}
        )
        
        mock_run_engine.return_value = mock_score
        
        feature_vector, feature_names = extractor.extract_feature_vector(sample_image_data)
        
        # Check that region count is included
        assert any('region_count' in name for name in feature_names)
        region_count_idx = next(i for i, name in enumerate(feature_names) if 'region_count' in name)
        assert feature_vector[region_count_idx] == 2.0  # Two regions
    
    @patch('src.processing.feature_extractor.FeatureExtractor._run_single_engine')
    def test_extract_feature_vector_with_failed_engines(self, mock_run_engine, sample_image_data):
        """Test feature vector extraction with some failed engines."""
        config = FeatureExtractionConfig(
            enabled_engines=['ela', 'metadata'],
            fail_on_engine_error=False,
            min_successful_engines=1
        )
        extractor = FeatureExtractor(config)
        
        # Mock one success and one failure
        def side_effect(engine_name, image_data):
            if engine_name == 'ela':
                return DetectionScore(
                    method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                    confidence=0.8,
                    tampering_probability=0.6,
                    detected_regions=None,
                    processing_time=0.1
                )
            else:
                return None
        
        mock_run_engine.side_effect = side_effect
        
        feature_vector, feature_names = extractor.extract_feature_vector(sample_image_data)
        
        # Check that default values are used for failed engines
        assert isinstance(feature_vector, np.ndarray)
        assert len(feature_vector) == len(feature_names)
        
        # Find metadata features (should be 0.0 for failed engine)
        metadata_indices = [i for i, name in enumerate(feature_names) if 'metadata' in name]
        for idx in metadata_indices:
            assert feature_vector[idx] == 0.0


if __name__ == "__main__":
    pytest.main([__file__])