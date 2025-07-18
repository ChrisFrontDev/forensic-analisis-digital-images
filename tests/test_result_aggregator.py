"""Tests for result aggregation system."""

import pytest
from unittest.mock import Mock
from datetime import datetime

from src.processing.result_aggregator import (
    ResultAggregator,
    AggregationConfig,
    AggregationMethod,
    ResultAggregationError
)
from src.models.image import (
    DetectionScore,
    DetectionResult,
    DetectionMethod,
    TamperingType
)


class TestAggregationConfig:
    """Test cases for AggregationConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = AggregationConfig()
        
        assert config.method == AggregationMethod.ENSEMBLE
        assert config.engine_weights is None
        assert config.min_confidence_threshold == 0.1
        assert config.high_confidence_threshold == 0.8
        assert config.tampering_threshold == 0.5
        assert config.conservative_threshold == 0.3
        assert config.aggressive_threshold == 0.7
        assert config.resolve_conflicts is True
        assert config.conflict_resolution_method == "highest_confidence"
        assert config.min_engines_required == 1
        assert config.require_high_confidence_agreement is False
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = AggregationConfig(
            method=AggregationMethod.WEIGHTED_AVERAGE,
            engine_weights={'ela': 0.5, 'metadata': 0.5},
            min_confidence_threshold=0.2,
            high_confidence_threshold=0.9,
            tampering_threshold=0.6,
            conservative_threshold=0.2,
            aggressive_threshold=0.8,
            resolve_conflicts=False,
            conflict_resolution_method="majority",
            min_engines_required=2,
            require_high_confidence_agreement=True
        )
        
        assert config.method == AggregationMethod.WEIGHTED_AVERAGE
        assert config.engine_weights == {'ela': 0.5, 'metadata': 0.5}
        assert config.min_confidence_threshold == 0.2
        assert config.high_confidence_threshold == 0.9
        assert config.tampering_threshold == 0.6
        assert config.conservative_threshold == 0.2
        assert config.aggressive_threshold == 0.8
        assert config.resolve_conflicts is False
        assert config.conflict_resolution_method == "majority"
        assert config.min_engines_required == 2
        assert config.require_high_confidence_agreement is True
    
    def test_invalid_thresholds(self):
        """Test validation of threshold values."""
        with pytest.raises(ValueError):
            AggregationConfig(min_confidence_threshold=-0.1)
        
        with pytest.raises(ValueError):
            AggregationConfig(min_confidence_threshold=1.1)
        
        with pytest.raises(ValueError):
            AggregationConfig(high_confidence_threshold=-0.1)
        
        with pytest.raises(ValueError):
            AggregationConfig(tampering_threshold=1.5)


class TestResultAggregator:
    """Test cases for ResultAggregator class."""
    
    @pytest.fixture
    def sample_detection_scores(self):
        """Create sample detection scores for testing."""
        return {
            'ela': DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.7,
                detected_regions=None,
                processing_time=0.1,
                additional_info={'test_metric': 0.5}
            ),
            'metadata': DetectionScore(
                method=DetectionMethod.METADATA_ANALYSIS,
                confidence=0.6,
                tampering_probability=0.4,
                detected_regions=None,
                processing_time=0.05,
                additional_info={'anomaly_count': 2}
            ),
            'statistical': DetectionScore(
                method=DetectionMethod.STATISTICAL_ANALYSIS,
                confidence=0.9,
                tampering_probability=0.8,
                detected_regions=[
                    {'x': 10, 'y': 20, 'width': 30, 'height': 40}
                ],
                processing_time=0.2,
                additional_info={'variance_score': 0.3}
            )
        }
    
    @pytest.fixture
    def low_confidence_scores(self):
        """Create low confidence detection scores."""
        return {
            'ela': DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.05,  # Below default threshold
                tampering_probability=0.3,
                detected_regions=None,
                processing_time=0.1
            ),
            'metadata': DetectionScore(
                method=DetectionMethod.METADATA_ANALYSIS,
                confidence=0.08,  # Below default threshold
                tampering_probability=0.2,
                detected_regions=None,
                processing_time=0.05
            )
        }
    
    def test_init_default_config(self):
        """Test initialization with default configuration."""
        aggregator = ResultAggregator()
        
        assert aggregator.config is not None
        assert aggregator.config.method == AggregationMethod.ENSEMBLE
        assert aggregator.config.engine_weights is not None
        assert len(aggregator.config.engine_weights) > 0
    
    def test_init_custom_config(self):
        """Test initialization with custom configuration."""
        config = AggregationConfig(
            method=AggregationMethod.WEIGHTED_AVERAGE,
            engine_weights={'ela': 0.6, 'metadata': 0.4}
        )
        aggregator = ResultAggregator(config)
        
        assert aggregator.config.method == AggregationMethod.WEIGHTED_AVERAGE
        assert aggregator.config.engine_weights == {'ela': 0.6, 'metadata': 0.4}
    
    def test_get_default_engine_weights(self):
        """Test default engine weights."""
        aggregator = ResultAggregator()
        weights = aggregator._get_default_engine_weights()
        
        assert isinstance(weights, dict)
        assert 'ela' in weights
        assert 'metadata' in weights
        assert 'statistical' in weights
        assert 'copy_move' in weights
        
        # Check that weights sum to approximately 1.0
        total_weight = sum(weights.values())
        assert abs(total_weight - 1.0) < 0.01
    
    def test_aggregate_results_success(self, sample_detection_scores):
        """Test successful result aggregation."""
        aggregator = ResultAggregator()
        
        result = aggregator.aggregate_results(
            sample_detection_scores,
            image_id="test_image_123",
            model_version="v1.0"
        )
        
        assert isinstance(result, DetectionResult)
        assert result.image_id == "test_image_123"
        assert result.model_version == "v1.0"
        assert isinstance(result.is_tampered, bool)
        assert 0.0 <= result.overall_confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert isinstance(result.tampering_type, TamperingType)
        assert len(result.method_scores) == 3  # All three engines
        assert result.processing_time > 0
        assert result.confidence_breakdown is not None
    
    def test_aggregate_results_insufficient_engines(self, low_confidence_scores):
        """Test aggregation with insufficient valid engines."""
        config = AggregationConfig(min_engines_required=3)
        aggregator = ResultAggregator(config)
        
        with pytest.raises(ResultAggregationError) as exc_info:
            aggregator.aggregate_results(low_confidence_scores, "test_image")
        
        assert exc_info.value.error_code == "insufficient_results"
    
    def test_filter_valid_scores(self, sample_detection_scores):
        """Test filtering of valid detection scores."""
        aggregator = ResultAggregator()
        
        # Add some invalid scores
        test_scores = sample_detection_scores.copy()
        test_scores['failed_engine'] = None
        test_scores['low_confidence'] = DetectionScore(
            method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
            confidence=0.05,  # Below threshold
            tampering_probability=0.3,
            detected_regions=None,
            processing_time=0.1
        )
        test_scores['invalid_prob'] = DetectionScore(
            method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
            confidence=0.8,
            tampering_probability=1.5,  # Invalid probability
            detected_regions=None,
            processing_time=0.1
        )
        
        valid_scores = aggregator._filter_valid_scores(test_scores)
        
        assert len(valid_scores) == 3  # Only the original valid scores
        assert 'failed_engine' not in valid_scores
        assert 'low_confidence' not in valid_scores
        assert 'invalid_prob' not in valid_scores
    
    def test_weighted_average_aggregation(self, sample_detection_scores):
        """Test weighted average aggregation method."""
        config = AggregationConfig(
            method=AggregationMethod.WEIGHTED_AVERAGE,
            engine_weights={'ela': 0.5, 'metadata': 0.3, 'statistical': 0.2}
        )
        aggregator = ResultAggregator(config)
        
        confidence, tampering_prob = aggregator._weighted_average_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should be weighted average of input values
        expected_conf = (0.8 * 0.5 + 0.6 * 0.3 + 0.9 * 0.2)
        expected_prob = (0.7 * 0.5 + 0.4 * 0.3 + 0.8 * 0.2)
        
        assert abs(confidence - expected_conf) < 0.01
        assert abs(tampering_prob - expected_prob) < 0.01
    
    def test_majority_vote_aggregation(self, sample_detection_scores):
        """Test majority vote aggregation method."""
        aggregator = ResultAggregator()
        
        confidence, tampering_prob = aggregator._majority_vote_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should be average confidence and vote-based probability
        expected_conf = (0.8 + 0.6 + 0.9) / 3
        # 2 out of 3 engines vote tampered (0.7 > 0.5, 0.4 < 0.5, 0.8 > 0.5)
        expected_prob = 2 / 3
        
        assert abs(confidence - expected_conf) < 0.01
        assert abs(tampering_prob - expected_prob) < 0.01
    
    def test_confidence_weighted_aggregation(self, sample_detection_scores):
        """Test confidence-weighted aggregation method."""
        aggregator = ResultAggregator()
        
        confidence, tampering_prob = aggregator._confidence_weighted_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should be average confidence and confidence-weighted probability
        expected_conf = (0.8 + 0.6 + 0.9) / 3
        total_conf = 0.8 + 0.6 + 0.9
        expected_prob = (0.7 * 0.8 + 0.4 * 0.6 + 0.8 * 0.9) / total_conf
        
        assert abs(confidence - expected_conf) < 0.01
        assert abs(tampering_prob - expected_prob) < 0.01
    
    def test_ensemble_aggregation(self, sample_detection_scores):
        """Test ensemble aggregation method."""
        aggregator = ResultAggregator()
        
        confidence, tampering_prob = aggregator._ensemble_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should be combination of different methods
        # Exact values depend on the combination weights
    
    def test_conservative_aggregation(self, sample_detection_scores):
        """Test conservative aggregation method."""
        config = AggregationConfig(method=AggregationMethod.CONSERVATIVE)
        aggregator = ResultAggregator(config)
        
        confidence, tampering_prob = aggregator._conservative_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should boost tampering probability
        base_conf, base_prob = aggregator._confidence_weighted_aggregation(sample_detection_scores)
        expected_prob = min(1.0, base_prob * 1.2)
        
        assert abs(confidence - base_conf) < 0.01
        assert abs(tampering_prob - expected_prob) < 0.01
    
    def test_aggressive_aggregation(self, sample_detection_scores):
        """Test aggressive aggregation method."""
        config = AggregationConfig(method=AggregationMethod.AGGRESSIVE)
        aggregator = ResultAggregator(config)
        
        confidence, tampering_prob = aggregator._aggressive_aggregation(sample_detection_scores)
        
        assert 0.0 <= confidence <= 1.0
        assert 0.0 <= tampering_prob <= 1.0
        
        # Should reduce tampering probability
        base_conf, base_prob = aggregator._confidence_weighted_aggregation(sample_detection_scores)
        expected_prob = max(0.0, base_prob * 0.8)
        
        assert abs(confidence - base_conf) < 0.01
        assert abs(tampering_prob - expected_prob) < 0.01
    
    def test_unknown_aggregation_method(self, sample_detection_scores):
        """Test handling of unknown aggregation method."""
        config = AggregationConfig()
        config.method = "unknown_method"  # Invalid method
        aggregator = ResultAggregator(config)
        
        with pytest.raises(ResultAggregationError) as exc_info:
            aggregator._calculate_aggregated_scores(sample_detection_scores)
        
        assert exc_info.value.error_code == "unknown_method"
    
    def test_determine_tampering_decision_basic(self, sample_detection_scores):
        """Test basic tampering decision logic."""
        aggregator = ResultAggregator()
        
        # High tampering probability should result in tampered=True
        is_tampered = aggregator._determine_tampering_decision(0.8, 0.9, sample_detection_scores)
        assert is_tampered is True
        
        # Low tampering probability should result in tampered=False
        is_tampered = aggregator._determine_tampering_decision(0.2, 0.9, sample_detection_scores)
        assert is_tampered is False
    
    def test_determine_tampering_decision_conservative(self, sample_detection_scores):
        """Test tampering decision with conservative threshold."""
        config = AggregationConfig(method=AggregationMethod.CONSERVATIVE)
        aggregator = ResultAggregator(config)
        
        # Should use lower threshold (0.3)
        is_tampered = aggregator._determine_tampering_decision(0.35, 0.9, sample_detection_scores)
        assert is_tampered is True
    
    def test_determine_tampering_decision_aggressive(self, sample_detection_scores):
        """Test tampering decision with aggressive threshold."""
        config = AggregationConfig(method=AggregationMethod.AGGRESSIVE)
        aggregator = ResultAggregator(config)
        
        # Should use higher threshold (0.7)
        is_tampered = aggregator._determine_tampering_decision(0.65, 0.9, sample_detection_scores)
        assert is_tampered is False
    
    def test_resolve_conflicts_highest_confidence(self, sample_detection_scores):
        """Test conflict resolution using highest confidence."""
        config = AggregationConfig(conflict_resolution_method="highest_confidence")
        aggregator = ResultAggregator(config)
        
        # Statistical engine has highest confidence (0.9) and tampering_prob > 0.5
        result = aggregator._resolve_conflicts(sample_detection_scores, False, 0.5)
        assert result is True  # Should follow highest confidence engine
    
    def test_resolve_conflicts_conservative(self, sample_detection_scores):
        """Test conservative conflict resolution."""
        config = AggregationConfig(conflict_resolution_method="conservative")
        aggregator = ResultAggregator(config)
        
        # Conservative approach should flag as tampered when in doubt
        result = aggregator._resolve_conflicts(sample_detection_scores, False, 0.5)
        assert result is True
    
    def test_classify_tampering_type_not_tampered(self, sample_detection_scores):
        """Test tampering type classification for non-tampered image."""
        aggregator = ResultAggregator()
        
        tampering_type = aggregator._classify_tampering_type(sample_detection_scores, False)
        assert tampering_type == TamperingType.NONE
    
    def test_classify_tampering_type_tampered(self, sample_detection_scores):
        """Test tampering type classification for tampered image."""
        aggregator = ResultAggregator()
        
        tampering_type = aggregator._classify_tampering_type(sample_detection_scores, True)
        
        # Should classify based on strongest engine (statistical with 0.8 prob)
        # Statistical maps to UNKNOWN in the current implementation
        assert tampering_type in [TamperingType.UNKNOWN, TamperingType.COMPRESSION]
    
    def test_aggregate_detected_regions(self, sample_detection_scores):
        """Test aggregation of detected regions."""
        aggregator = ResultAggregator()
        
        regions = aggregator._aggregate_detected_regions(sample_detection_scores)
        
        assert regions is not None
        assert len(regions) == 1  # Only statistical engine has regions
        assert regions[0]['source_engine'] == 'statistical'
        assert regions[0]['confidence'] == 0.9
        assert 'x' in regions[0]
        assert 'y' in regions[0]
        assert 'width' in regions[0]
        assert 'height' in regions[0]
    
    def test_aggregate_detected_regions_none(self):
        """Test region aggregation when no regions are detected."""
        aggregator = ResultAggregator()
        
        scores = {
            'ela': DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.7,
                detected_regions=None,
                processing_time=0.1
            )
        }
        
        regions = aggregator._aggregate_detected_regions(scores)
        assert regions is None
    
    def test_create_confidence_breakdown(self, sample_detection_scores):
        """Test creation of confidence breakdown."""
        aggregator = ResultAggregator()
        
        breakdown = aggregator._create_confidence_breakdown(sample_detection_scores)
        
        assert isinstance(breakdown, dict)
        assert 'ela_confidence' in breakdown
        assert 'ela_tampering_prob' in breakdown
        assert 'metadata_confidence' in breakdown
        assert 'metadata_tampering_prob' in breakdown
        assert 'statistical_confidence' in breakdown
        assert 'statistical_tampering_prob' in breakdown
        assert 'num_engines' in breakdown
        assert 'aggregation_method' in breakdown
        
        assert breakdown['ela_confidence'] == 0.8
        assert breakdown['ela_tampering_prob'] == 0.7
        assert breakdown['num_engines'] == 3
    
    def test_get_engine_contributions(self, sample_detection_scores):
        """Test getting engine contributions."""
        aggregator = ResultAggregator()
        
        # Add a failed engine
        test_scores = sample_detection_scores.copy()
        test_scores['failed_engine'] = None
        
        contributions = aggregator.get_engine_contributions(test_scores)
        
        assert isinstance(contributions, dict)
        assert len(contributions) == 4  # 3 successful + 1 failed
        
        # Check successful engine
        assert contributions['ela']['status'] == 'success'
        assert contributions['ela']['confidence'] == 0.8
        assert contributions['ela']['tampering_probability'] == 0.7
        assert 'weight' in contributions['ela']
        assert 'contribution' in contributions['ela']
        
        # Check failed engine
        assert contributions['failed_engine']['status'] == 'failed'
        assert contributions['failed_engine']['confidence'] == 0.0
        assert contributions['failed_engine']['tampering_probability'] == 0.0
        assert contributions['failed_engine']['contribution'] == 0.0
    
    def test_analyze_agreement_sufficient_engines(self, sample_detection_scores):
        """Test agreement analysis with sufficient engines."""
        aggregator = ResultAggregator()
        
        agreement = aggregator.analyze_agreement(sample_detection_scores)
        
        assert agreement['agreement_possible'] is True
        assert agreement['num_engines'] == 3
        assert 'confidence_std' in agreement
        assert 'tampering_prob_std' in agreement
        assert 'decision_agreement' in agreement
        assert 'high_agreement' in agreement
        assert 'engines_agree_tampered' in agreement
        assert 'engines_agree_not_tampered' in agreement
        
        # Check that binary decisions are calculated correctly
        # ela: 0.7 > 0.5 = True, metadata: 0.4 < 0.5 = False, statistical: 0.8 > 0.5 = True
        assert agreement['engines_agree_tampered'] == 2
        assert agreement['engines_agree_not_tampered'] == 1
    
    def test_analyze_agreement_insufficient_engines(self):
        """Test agreement analysis with insufficient engines."""
        aggregator = ResultAggregator()
        
        single_score = {
            'ela': DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.8,
                tampering_probability=0.7,
                detected_regions=None,
                processing_time=0.1
            )
        }
        
        agreement = aggregator.analyze_agreement(single_score)
        
        assert agreement['agreement_possible'] is False
        assert 'reason' in agreement
    
    def test_result_aggregation_error(self):
        """Test ResultAggregationError creation."""
        error = ResultAggregationError("Test message", "test_code")
        
        assert str(error) == "Test message"
        assert error.message == "Test message"
        assert error.error_code == "test_code"
    
    def test_result_aggregation_error_default_code(self):
        """Test ResultAggregationError with default error code."""
        error = ResultAggregationError("Test message")
        
        assert error.error_code == "aggregation_error"
    
    def test_aggregate_results_with_regions(self):
        """Test aggregation with multiple engines having detected regions."""
        scores = {
            'copy_move': DetectionScore(
                method=DetectionMethod.COPY_MOVE_DETECTION,
                confidence=0.9,
                tampering_probability=0.8,
                detected_regions=[
                    {'x': 10, 'y': 20, 'width': 30, 'height': 40},
                    {'x': 50, 'y': 60, 'width': 70, 'height': 80}
                ],
                processing_time=0.2
            ),
            'statistical': DetectionScore(
                method=DetectionMethod.STATISTICAL_ANALYSIS,
                confidence=0.7,
                tampering_probability=0.6,
                detected_regions=[
                    {'x': 100, 'y': 110, 'width': 120, 'height': 130}
                ],
                processing_time=0.15
            )
        }
        
        aggregator = ResultAggregator()
        result = aggregator.aggregate_results(scores, "test_image")
        
        assert result.detected_regions is not None
        assert len(result.detected_regions) == 3  # Total regions from both engines
        
        # Should be sorted by confidence (copy_move first with 0.9)
        assert result.detected_regions[0]['source_engine'] == 'copy_move'
        assert result.detected_regions[0]['confidence'] == 0.9


if __name__ == "__main__":
    pytest.main([__file__])