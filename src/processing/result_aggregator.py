"""Result aggregation system for tampering detection."""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import statistics

import numpy as np

from ..models.image import DetectionScore, DetectionResult, DetectionMethod, TamperingType

logger = logging.getLogger(__name__)


class AggregationMethod(str, Enum):
    """Methods for aggregating detection results."""
    WEIGHTED_AVERAGE = "weighted_average"
    MAJORITY_VOTE = "majority_vote"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    ENSEMBLE = "ensemble"
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"


@dataclass
class AggregationConfig:
    """Configuration for result aggregation."""
    
    # Aggregation method
    method: AggregationMethod = AggregationMethod.ENSEMBLE
    
    # Engine weights (if None, equal weights are used)
    engine_weights: Optional[Dict[str, float]] = None
    
    # Confidence thresholds
    min_confidence_threshold: float = 0.1
    high_confidence_threshold: float = 0.8
    
    # Tampering decision thresholds
    tampering_threshold: float = 0.5
    conservative_threshold: float = 0.3  # Lower threshold for conservative approach
    aggressive_threshold: float = 0.7    # Higher threshold for aggressive approach
    
    # Conflict resolution
    resolve_conflicts: bool = True
    conflict_resolution_method: str = "highest_confidence"  # "highest_confidence", "majority", "conservative"
    
    # Quality control
    min_engines_required: int = 1
    require_high_confidence_agreement: bool = False
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0.0 <= self.min_confidence_threshold <= 1.0:
            raise ValueError("min_confidence_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.high_confidence_threshold <= 1.0:
            raise ValueError("high_confidence_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.tampering_threshold <= 1.0:
            raise ValueError("tampering_threshold must be between 0.0 and 1.0")


class ResultAggregationError(Exception):
    """Custom result aggregation error."""
    
    def __init__(self, message: str, error_code: str = "aggregation_error"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class ResultAggregator:
    """
    Aggregates detection results from multiple engines into final decisions.
    
    This class combines outputs from different detection engines, handles conflicts,
    calculates confidence scores, and determines tampering types.
    """
    
    def __init__(self, config: AggregationConfig = None):
        """
        Initialize result aggregator.
        
        Args:
            config: Aggregation configuration
        """
        self.config = config or AggregationConfig()
        
        # Default engine weights if not specified
        if self.config.engine_weights is None:
            self.config.engine_weights = self._get_default_engine_weights()
    
    def _get_default_engine_weights(self) -> Dict[str, float]:
        """Get default weights for different detection engines."""
        return {
            'ela': 0.15,           # Error Level Analysis - good for JPEG tampering
            'metadata': 0.10,      # Metadata analysis - useful but can be easily faked
            'statistical': 0.12,   # Statistical analysis - reliable for certain types
            'copy_move': 0.18,     # Copy-move detection - very specific and reliable
            'prnu': 0.15,          # PRNU analysis - camera fingerprinting
            'wavelet': 0.10,       # Wavelet analysis - frequency domain analysis
            'resampling': 0.08,    # Resampling detection - specific technique
            'jpeg_ghost': 0.07,    # JPEG ghost detection - compression artifacts
            'lighting': 0.03,      # Lighting analysis - environmental consistency
            'cfa': 0.02           # CFA analysis - sensor pattern analysis
        }
    
    def aggregate_results(
        self,
        detection_scores: Dict[str, DetectionScore],
        image_id: str,
        model_version: Optional[str] = None
    ) -> DetectionResult:
        """
        Aggregate detection results from multiple engines.
        
        Args:
            detection_scores: Dictionary mapping engine names to detection scores
            image_id: Unique identifier for the image
            model_version: Optional model version string
            
        Returns:
            Aggregated detection result
            
        Raises:
            ResultAggregationError: If aggregation fails
        """
        start_time = time.time()
        
        try:
            logger.info(f"Aggregating results from {len(detection_scores)} engines")
            
            # Filter out None results and low-confidence results
            valid_scores = self._filter_valid_scores(detection_scores)
            
            if len(valid_scores) < self.config.min_engines_required:
                raise ResultAggregationError(
                    f"Insufficient valid detection results: {len(valid_scores)} < {self.config.min_engines_required}",
                    "insufficient_results"
                )
            
            # Calculate aggregated confidence and tampering probability
            overall_confidence, tampering_probability = self._calculate_aggregated_scores(valid_scores)
            
            # Determine if image is tampered
            is_tampered = self._determine_tampering_decision(
                tampering_probability, overall_confidence, valid_scores
            )
            
            # Classify tampering type
            tampering_type = self._classify_tampering_type(valid_scores, is_tampered)
            
            # Aggregate detected regions
            detected_regions = self._aggregate_detected_regions(valid_scores)
            
            # Create confidence breakdown
            confidence_breakdown = self._create_confidence_breakdown(valid_scores)
            
            # Calculate total processing time
            total_processing_time = sum(
                score.processing_time for score in valid_scores.values()
            ) + (time.time() - start_time)
            
            # Create final result
            result = DetectionResult(
                image_id=image_id,
                is_tampered=bool(is_tampered),  # Ensure native Python bool
                overall_confidence=float(overall_confidence),  # Ensure native Python float
                tampering_type=tampering_type,
                tampering_probability=float(tampering_probability),  # Ensure native Python float
                method_scores=list(valid_scores.values()),
                processing_time=float(total_processing_time),  # Ensure native Python float
                model_version=model_version,
                detected_regions=detected_regions,
                confidence_breakdown=confidence_breakdown
            )
            
            logger.info(f"Aggregation completed: tampered={is_tampered}, confidence={overall_confidence:.3f}")
            return result
            
        except ResultAggregationError:
            raise
        except Exception as e:
            logger.error(f"Result aggregation failed: {str(e)}")
            raise ResultAggregationError(
                f"Aggregation failed: {str(e)}",
                "aggregation_failed"
            )
    
    def _filter_valid_scores(
        self,
        detection_scores: Dict[str, DetectionScore]
    ) -> Dict[str, DetectionScore]:
        """Filter out invalid or low-confidence detection scores."""
        valid_scores = {}
        
        for engine_name, score in detection_scores.items():
            if score is None:
                logger.debug(f"Skipping {engine_name}: None result")
                continue
            
            if score.confidence < self.config.min_confidence_threshold:
                logger.debug(f"Skipping {engine_name}: low confidence {score.confidence:.3f}")
                continue
            
            # Check for invalid probability values
            if not (0.0 <= score.tampering_probability <= 1.0):
                logger.warning(f"Invalid tampering probability for {engine_name}: {score.tampering_probability}")
                continue
            
            valid_scores[engine_name] = score
        
        logger.info(f"Filtered to {len(valid_scores)} valid scores from {len(detection_scores)} total")
        return valid_scores
    
    def _calculate_aggregated_scores(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Calculate overall confidence and tampering probability."""
        if self.config.method == AggregationMethod.WEIGHTED_AVERAGE:
            return self._weighted_average_aggregation(valid_scores)
        elif self.config.method == AggregationMethod.MAJORITY_VOTE:
            return self._majority_vote_aggregation(valid_scores)
        elif self.config.method == AggregationMethod.CONFIDENCE_WEIGHTED:
            return self._confidence_weighted_aggregation(valid_scores)
        elif self.config.method == AggregationMethod.ENSEMBLE:
            return self._ensemble_aggregation(valid_scores)
        elif self.config.method == AggregationMethod.CONSERVATIVE:
            return self._conservative_aggregation(valid_scores)
        elif self.config.method == AggregationMethod.AGGRESSIVE:
            return self._aggressive_aggregation(valid_scores)
        else:
            raise ResultAggregationError(
                f"Unknown aggregation method: {self.config.method}",
                "unknown_method"
            )
    
    def _weighted_average_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Aggregate using weighted average of engine outputs."""
        total_weight = 0.0
        weighted_confidence = 0.0
        weighted_tampering_prob = 0.0
        
        for engine_name, score in valid_scores.items():
            weight = self.config.engine_weights.get(engine_name, 1.0)
            total_weight += weight
            weighted_confidence += score.confidence * weight
            weighted_tampering_prob += score.tampering_probability * weight
        
        if total_weight == 0:
            return 0.5, 0.5
        
        overall_confidence = weighted_confidence / total_weight
        tampering_probability = weighted_tampering_prob / total_weight
        
        return overall_confidence, tampering_probability
    
    def _majority_vote_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Aggregate using majority vote with confidence weighting."""
        tampered_votes = []
        confidence_scores = []
        
        for score in valid_scores.values():
            is_tampered_vote = score.tampering_probability > self.config.tampering_threshold
            tampered_votes.append(is_tampered_vote)
            confidence_scores.append(score.confidence)
        
        # Calculate majority decision
        tampered_count = sum(tampered_votes)
        total_votes = len(tampered_votes)
        
        # Tampering probability based on vote ratio
        tampering_probability = tampered_count / total_votes
        
        # Overall confidence is average of individual confidences
        overall_confidence = statistics.mean(confidence_scores)
        
        return overall_confidence, tampering_probability
    
    def _confidence_weighted_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Aggregate using confidence-weighted combination."""
        total_confidence = 0.0
        weighted_tampering_prob = 0.0
        
        for score in valid_scores.values():
            total_confidence += score.confidence
            weighted_tampering_prob += score.tampering_probability * score.confidence
        
        if total_confidence == 0:
            return 0.5, 0.5
        
        overall_confidence = total_confidence / len(valid_scores)
        tampering_probability = weighted_tampering_prob / total_confidence
        
        return overall_confidence, tampering_probability
    
    def _ensemble_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Aggregate using ensemble method combining multiple approaches."""
        # Get results from different methods
        weighted_conf, weighted_prob = self._weighted_average_aggregation(valid_scores)
        majority_conf, majority_prob = self._majority_vote_aggregation(valid_scores)
        confidence_conf, confidence_prob = self._confidence_weighted_aggregation(valid_scores)
        
        # Combine using weighted average
        overall_confidence = (
            0.4 * weighted_conf +
            0.3 * majority_conf +
            0.3 * confidence_conf
        )
        
        tampering_probability = (
            0.4 * weighted_prob +
            0.3 * majority_prob +
            0.3 * confidence_prob
        )
        
        return overall_confidence, tampering_probability
    
    def _conservative_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Conservative aggregation - lower threshold for tampering detection."""
        # Use confidence-weighted but with bias toward detecting tampering
        overall_confidence, tampering_probability = self._confidence_weighted_aggregation(valid_scores)
        
        # Boost tampering probability for conservative approach
        tampering_probability = min(1.0, tampering_probability * 1.2)
        
        return overall_confidence, tampering_probability
    
    def _aggressive_aggregation(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Tuple[float, float]:
        """Aggressive aggregation - higher threshold for tampering detection."""
        # Use confidence-weighted but with bias against false positives
        overall_confidence, tampering_probability = self._confidence_weighted_aggregation(valid_scores)
        
        # Reduce tampering probability for aggressive approach
        tampering_probability = max(0.0, tampering_probability * 0.8)
        
        return overall_confidence, tampering_probability    

    def _determine_tampering_decision(
        self,
        tampering_probability: float,
        overall_confidence: float,
        valid_scores: Dict[str, DetectionScore]
    ) -> bool:
        """Determine final tampering decision based on probability and confidence."""
        # Get appropriate threshold based on method
        if self.config.method == AggregationMethod.CONSERVATIVE:
            threshold = self.config.conservative_threshold
        elif self.config.method == AggregationMethod.AGGRESSIVE:
            threshold = self.config.aggressive_threshold
        else:
            threshold = self.config.tampering_threshold
        
        # Basic threshold check
        is_tampered = tampering_probability > threshold
        
        # Additional checks for high-confidence agreement requirement
        if self.config.require_high_confidence_agreement:
            high_conf_engines = [
                score for score in valid_scores.values()
                if score.confidence > self.config.high_confidence_threshold
            ]
            
            if len(high_conf_engines) >= 2:
                high_conf_tampering = [
                    score.tampering_probability > threshold
                    for score in high_conf_engines
                ]
                
                # Require majority agreement among high-confidence engines
                if sum(high_conf_tampering) < len(high_conf_tampering) / 2:
                    is_tampered = False
        
        # Conflict resolution
        if self.config.resolve_conflicts:
            is_tampered = self._resolve_conflicts(valid_scores, is_tampered, threshold)
        
        # Ensure we return a native Python bool, not numpy.bool
        return bool(is_tampered)
    
    def _resolve_conflicts(
        self,
        valid_scores: Dict[str, DetectionScore],
        initial_decision: bool,
        threshold: float
    ) -> bool:
        """Resolve conflicts between different engine decisions."""
        # Count engines voting for each decision
        tampered_votes = sum(
            1 for score in valid_scores.values()
            if score.tampering_probability > threshold
        )
        not_tampered_votes = len(valid_scores) - tampered_votes
        
        # If there's a clear majority, use it
        if abs(tampered_votes - not_tampered_votes) > 1:
            return tampered_votes > not_tampered_votes
        
        # Handle tie or close vote based on resolution method
        if self.config.conflict_resolution_method == "highest_confidence":
            # Use decision from highest confidence engine
            highest_conf_engine = max(
                valid_scores.values(),
                key=lambda x: x.confidence
            )
            return highest_conf_engine.tampering_probability > threshold
        
        elif self.config.conflict_resolution_method == "majority":
            # Stick with majority vote (already calculated)
            return tampered_votes > not_tampered_votes
        
        elif self.config.conflict_resolution_method == "conservative":
            # When in doubt, flag as tampered (conservative approach)
            return True
        
        else:
            # Default to initial decision
            return initial_decision
    
    def _classify_tampering_type(
        self,
        valid_scores: Dict[str, DetectionScore],
        is_tampered: bool
    ) -> TamperingType:
        """Classify the type of tampering based on engine results."""
        if not is_tampered:
            return TamperingType.NONE
        
        # Analyze which engines detected tampering and their strengths
        tampering_indicators = {}
        
        for engine_name, score in valid_scores.items():
            if score.tampering_probability > self.config.tampering_threshold:
                tampering_indicators[engine_name] = score.tampering_probability
        
        if not tampering_indicators:
            return TamperingType.UNKNOWN
        
        # Determine tampering type based on strongest indicators
        strongest_engine = max(tampering_indicators.keys(), 
                             key=lambda x: tampering_indicators[x])
        
        # Map engines to tampering types
        engine_to_type = {
            'copy_move': TamperingType.COPY_MOVE,
            'splicing': TamperingType.SPLICING,
            'resampling': TamperingType.RESAMPLING,
            'jpeg_ghost': TamperingType.COMPRESSION,
            'metadata': TamperingType.METADATA_MANIPULATION,
            'ela': TamperingType.COMPRESSION,  # ELA often detects compression artifacts
            'statistical': TamperingType.UNKNOWN,  # Statistical can detect various types
            'prnu': TamperingType.SPLICING,  # PRNU often indicates splicing
            'wavelet': TamperingType.UNKNOWN,  # Wavelet can detect various types
            'lighting': TamperingType.SPLICING,  # Lighting inconsistencies suggest splicing
            'cfa': TamperingType.RESAMPLING  # CFA patterns affected by resampling
        }
        
        return engine_to_type.get(strongest_engine, TamperingType.UNKNOWN)
    
    def _aggregate_detected_regions(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Optional[List[Dict[str, int]]]:
        """Aggregate detected regions from all engines."""
        all_regions = []
        
        for engine_name, score in valid_scores.items():
            if score.detected_regions:
                for region in score.detected_regions:
                    # Create region with only integer values as expected by DetectionResult
                    region_with_ints = {}
                    for key, value in region.items():
                        if key in ['x', 'y', 'width', 'height', 'area']:
                            region_with_ints[key] = int(value)
                    
                    # Add additional metadata as integers where possible
                    if 'confidence' in region:
                        region_with_ints['confidence_int'] = int(region['confidence'] * 100)
                    
                    all_regions.append(region_with_ints)
        
        if not all_regions:
            return None
        
        # Sort by confidence if available (highest first)
        all_regions.sort(key=lambda x: x.get('confidence_int', 0), reverse=True)
        
        # Limit to top 20 regions to avoid overwhelming output
        return all_regions[:20]
    
    def _create_confidence_breakdown(
        self,
        valid_scores: Dict[str, DetectionScore]
    ) -> Dict[str, float]:
        """Create confidence breakdown by engine."""
        breakdown = {}
        
        for engine_name, score in valid_scores.items():
            breakdown[f"{engine_name}_confidence"] = score.confidence
            breakdown[f"{engine_name}_tampering_prob"] = score.tampering_probability
        
        # Add aggregation metadata as floats
        breakdown['num_engines'] = float(len(valid_scores))
        breakdown['aggregation_method_code'] = float(hash(self.config.method.value) % 1000)  # Convert to numeric
        
        return breakdown
    
    def get_engine_contributions(
        self,
        detection_scores: Dict[str, DetectionScore]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get detailed information about each engine's contribution.
        
        Args:
            detection_scores: Dictionary mapping engine names to detection scores
            
        Returns:
            Dictionary with detailed engine contribution information
        """
        contributions = {}
        
        for engine_name, score in detection_scores.items():
            if score is None:
                contributions[engine_name] = {
                    'status': 'failed',
                    'confidence': 0.0,
                    'tampering_probability': 0.0,
                    'weight': self.config.engine_weights.get(engine_name, 1.0),
                    'contribution': 0.0
                }
                continue
            
            weight = self.config.engine_weights.get(engine_name, 1.0)
            contribution = score.confidence * weight
            
            contributions[engine_name] = {
                'status': 'success',
                'confidence': score.confidence,
                'tampering_probability': score.tampering_probability,
                'weight': weight,
                'contribution': contribution,
                'processing_time': score.processing_time,
                'detected_regions_count': len(score.detected_regions) if score.detected_regions else 0,
                'method': score.method.value if hasattr(score.method, 'value') else str(score.method)
            }
        
        return contributions
    
    def analyze_agreement(
        self,
        detection_scores: Dict[str, DetectionScore]
    ) -> Dict[str, Any]:
        """
        Analyze agreement between different detection engines.
        
        Args:
            detection_scores: Dictionary mapping engine names to detection scores
            
        Returns:
            Dictionary with agreement analysis
        """
        valid_scores = self._filter_valid_scores(detection_scores)
        
        if len(valid_scores) < 2:
            return {
                'agreement_possible': False,
                'reason': 'Insufficient valid engines for agreement analysis'
            }
        
        # Calculate pairwise agreements
        confidences = [score.confidence for score in valid_scores.values()]
        tampering_probs = [score.tampering_probability for score in valid_scores.values()]
        
        # Standard deviations as measures of disagreement
        confidence_std = statistics.stdev(confidences) if len(confidences) > 1 else 0.0
        tampering_prob_std = statistics.stdev(tampering_probs) if len(tampering_probs) > 1 else 0.0
        
        # Binary decisions for agreement calculation
        binary_decisions = [
            prob > self.config.tampering_threshold
            for prob in tampering_probs
        ]
        
        agreement_ratio = sum(binary_decisions) / len(binary_decisions)
        # Agreement is high if most engines agree (close to 0 or 1)
        decision_agreement = min(agreement_ratio, 1 - agreement_ratio)
        
        return {
            'agreement_possible': True,
            'num_engines': len(valid_scores),
            'confidence_std': confidence_std,
            'tampering_prob_std': tampering_prob_std,
            'decision_agreement': decision_agreement,
            'high_agreement': decision_agreement < 0.2,  # Less than 20% disagreement
            'engines_agree_tampered': sum(binary_decisions),
            'engines_agree_not_tampered': len(binary_decisions) - sum(binary_decisions)
        }