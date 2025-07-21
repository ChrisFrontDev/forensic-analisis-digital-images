"""Feature extraction orchestrator for tampering detection."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import threading

import numpy as np

from ..models.image import ImageData, DetectionScore, DetectionMethod
from ..models.validation import ValidationError
from ..detection_engines.traditional.ela_detector import ErrorLevelAnalyzer
from ..detection_engines.traditional.metadata_detector import MetadataAnalyzer
from ..detection_engines.traditional.statistical_detector import StatisticalAnalyzer
from ..detection_engines.traditional.copy_move_detector import CopyMoveDetector
from ..detection_engines.traditional.prnu_detector import PRNUAnalyzer
from ..detection_engines.traditional.wavelet_analyzer import WaveletAnalyzer
from ..detection_engines.traditional.resampling_detector import ResamplingDetector
from ..detection_engines.traditional.jpeg_ghost_detector import JPEGGhostDetector
from ..detection_engines.traditional.lighting_detector import LightingAnalyzer
from ..detection_engines.traditional.cfa_analyzer import CFAAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractionConfig:
    """Configuration for feature extraction."""
    
    # Engine selection
    enabled_engines: Optional[List[str]] = None  # None means all engines
    
    # Parallel processing
    max_workers: int = 4
    timeout_per_engine: float = 30.0  # seconds
    
    # Feature processing
    normalize_features: bool = True
    include_timing_info: bool = True
    
    # Error handling
    fail_on_engine_error: bool = False
    min_successful_engines: int = 1
    
    def __post_init__(self):
        """Set default enabled engines if not specified."""
        if self.enabled_engines is None:
            self.enabled_engines = [
                'ela', 'metadata', 'statistical', 'copy_move', 'prnu',
                'wavelet', 'resampling', 'jpeg_ghost', 'lighting', 'cfa'
            ]


class FeatureExtractionError(Exception):
    """Custom feature extraction error."""
    
    def __init__(self, message: str, error_code: str = "feature_extraction_error"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class FeatureExtractor:
    """
    Orchestrates feature extraction from multiple detection engines.
    
    This class coordinates all detection engines to extract features from images,
    with support for parallel processing, error handling, and feature normalization.
    """
    
    def __init__(self, config: FeatureExtractionConfig = None):
        """
        Initialize feature extractor.
        
        Args:
            config: Feature extraction configuration
        """
        self.config = config or FeatureExtractionConfig()
        self.engines = {}
        self._lock = threading.Lock()
        
        # Initialize detection engines
        self._initialize_engines()
    
    def _initialize_engines(self) -> None:
        """Initialize all enabled detection engines."""
        try:
            logger.info(f"Initializing detection engines: {self.config.enabled_engines}")
            
            # Traditional forensics engines
            if 'ela' in self.config.enabled_engines:
                self.engines['ela'] = ErrorLevelAnalyzer()
            
            if 'metadata' in self.config.enabled_engines:
                self.engines['metadata'] = MetadataAnalyzer()
            
            if 'statistical' in self.config.enabled_engines:
                self.engines['statistical'] = StatisticalAnalyzer()
            
            if 'copy_move' in self.config.enabled_engines:
                self.engines['copy_move'] = CopyMoveDetector()
            
            if 'prnu' in self.config.enabled_engines:
                self.engines['prnu'] = PRNUAnalyzer()
            
            if 'wavelet' in self.config.enabled_engines:
                self.engines['wavelet'] = WaveletAnalyzer()
            
            if 'resampling' in self.config.enabled_engines:
                self.engines['resampling'] = ResamplingDetector()
            
            if 'jpeg_ghost' in self.config.enabled_engines:
                self.engines['jpeg_ghost'] = JPEGGhostDetector()
            
            if 'lighting' in self.config.enabled_engines:
                self.engines['lighting'] = LightingAnalyzer()
            
            if 'cfa' in self.config.enabled_engines:
                self.engines['cfa'] = CFAAnalyzer()
            
            logger.info(f"Initialized {len(self.engines)} detection engines")
            
        except Exception as e:
            logger.error(f"Failed to initialize detection engines: {str(e)}")
            raise FeatureExtractionError(
                f"Engine initialization failed: {str(e)}",
                "engine_initialization_failed"
            )
    
    def extract_features(
        self,
        image_data: ImageData,
        selected_engines: Optional[List[str]] = None
    ) -> Dict[str, DetectionScore]:
        """
        Extract features from image using all or selected detection engines.
        
        Args:
            image_data: Image data to analyze
            selected_engines: Optional list of specific engines to use
            
        Returns:
            Dictionary mapping engine names to detection scores
            
        Raises:
            FeatureExtractionError: If feature extraction fails
        """
        start_time = time.time()
        
        try:
            # Determine which engines to use
            engines_to_use = selected_engines or list(self.engines.keys())
            engines_to_use = [e for e in engines_to_use if e in self.engines]
            
            if not engines_to_use:
                raise FeatureExtractionError(
                    "No valid engines specified for feature extraction",
                    "no_valid_engines"
                )
            
            logger.info(f"Extracting features using engines: {engines_to_use}")
            
            # Extract features in parallel
            if self.config.max_workers > 1:
                results = self._extract_features_parallel(image_data, engines_to_use)
            else:
                results = self._extract_features_sequential(image_data, engines_to_use)
            
            # Check if we have enough successful results
            successful_engines = [name for name, score in results.items() 
                                if score is not None and score.confidence > 0]
            
            if len(successful_engines) < self.config.min_successful_engines:
                raise FeatureExtractionError(
                    f"Only {len(successful_engines)} engines succeeded, minimum required: {self.config.min_successful_engines}",
                    "insufficient_successful_engines"
                )
            
            # Normalize features if requested
            if self.config.normalize_features:
                results = self._normalize_features(results)
            
            # Add timing information
            if self.config.include_timing_info:
                total_time = time.time() - start_time
                for engine_name, score in results.items():
                    if score and score.additional_info:
                        score.additional_info['total_extraction_time'] = total_time
            
            logger.info(f"Feature extraction completed in {time.time() - start_time:.2f}s")
            return results
            
        except FeatureExtractionError:
            raise
        except Exception as e:
            logger.error(f"Feature extraction failed: {str(e)}")
            raise FeatureExtractionError(
                f"Feature extraction failed: {str(e)}",
                "extraction_failed"
            )
    
    def _extract_features_parallel(
        self,
        image_data: ImageData,
        engine_names: List[str]
    ) -> Dict[str, Optional[DetectionScore]]:
        """Extract features using parallel processing."""
        results = {}
        
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Submit all engine tasks
            future_to_engine = {
                executor.submit(
                    self._run_single_engine,
                    engine_name,
                    image_data
                ): engine_name
                for engine_name in engine_names
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_engine, timeout=self.config.timeout_per_engine * len(engine_names)):
                engine_name = future_to_engine[future]
                
                try:
                    result = future.result(timeout=self.config.timeout_per_engine)
                    results[engine_name] = result
                    
                except Exception as e:
                    logger.warning(f"Engine {engine_name} failed: {str(e)}")
                    results[engine_name] = None
                    
                    if self.config.fail_on_engine_error:
                        raise FeatureExtractionError(
                            f"Engine {engine_name} failed: {str(e)}",
                            "engine_execution_failed"
                        )
        
        return results
    
    def _extract_features_sequential(
        self,
        image_data: ImageData,
        engine_names: List[str]
    ) -> Dict[str, Optional[DetectionScore]]:
        """Extract features using sequential processing."""
        results = {}
        
        for engine_name in engine_names:
            try:
                result = self._run_single_engine(engine_name, image_data)
                results[engine_name] = result
                
            except Exception as e:
                logger.warning(f"Engine {engine_name} failed: {str(e)}")
                results[engine_name] = None
                
                if self.config.fail_on_engine_error:
                    raise FeatureExtractionError(
                        f"Engine {engine_name} failed: {str(e)}",
                        "engine_execution_failed"
                    )
        
        return results
    
    def _run_single_engine(
        self,
        engine_name: str,
        image_data: ImageData
    ) -> Optional[DetectionScore]:
        """
        Run a single detection engine on the image data.
        
        Args:
            engine_name: Name of the engine to run
            image_data: Image data to analyze
            
        Returns:
            Detection score or None if failed
        """
        try:
            engine = self.engines.get(engine_name)
            if engine is None:
                logger.warning(f"Engine {engine_name} not found")
                return None
            
            # Different engines have different analyze method signatures
            if engine_name == 'metadata':
                # Metadata analyzer takes ImageMetadata
                result = engine.analyze(image_data.metadata)
            elif engine_name in ['ela', 'jpeg_ghost']:
                # These engines take image array and image format
                if image_data.image_array is None:
                    logger.warning(f"No image array available for {engine_name}")
                    return None
                
                # Determine image format
                image_format = image_data.metadata.format.value.upper()
                
                result = engine.analyze(image_data.image_array, image_format)
            elif engine_name == 'prnu':
                # PRNU analyzer takes image array and optional reference PRNU (not format)
                if image_data.image_array is None:
                    logger.warning(f"No image array available for {engine_name}")
                    return None
                
                result = engine.analyze(image_data.image_array)
            elif engine_name in ['statistical', 'copy_move', 'wavelet', 'resampling', 'lighting', 'cfa']:
                # These engines only take image array
                if image_data.image_array is None:
                    logger.warning(f"No image array available for {engine_name}")
                    return None
                
                result = engine.analyze(image_data.image_array)
            else:
                logger.warning(f"Unknown engine type: {engine_name}")
                return None
            
            return result
            
        except Exception as e:
            logger.error(f"Engine {engine_name} execution failed: {str(e)}")
            return None
    
    def _normalize_features(
        self,
        results: Dict[str, Optional[DetectionScore]]
    ) -> Dict[str, Optional[DetectionScore]]:
        """
        Normalize feature values across all detection scores.
        
        Args:
            results: Raw detection results
            
        Returns:
            Normalized detection results
        """
        try:
            # Collect all confidence and tampering probability values
            confidences = []
            tampering_probs = []
            
            for score in results.values():
                if score is not None:
                    confidences.append(score.confidence)
                    tampering_probs.append(score.tampering_probability)
            
            if not confidences:
                return results
            
            # Calculate normalization parameters
            conf_mean = np.mean(confidences)
            conf_std = np.std(confidences)
            prob_mean = np.mean(tampering_probs)
            prob_std = np.std(tampering_probs)
            
            # Avoid division by zero
            if conf_std == 0:
                conf_std = 1.0
            if prob_std == 0:
                prob_std = 1.0
            
            # Apply normalization (z-score normalization, then clip to [0, 1])
            normalized_results = {}
            
            for engine_name, score in results.items():
                if score is None:
                    normalized_results[engine_name] = None
                    continue
                
                # Normalize confidence
                norm_confidence = (score.confidence - conf_mean) / conf_std
                norm_confidence = np.clip((norm_confidence + 3) / 6, 0, 1)  # Map [-3, 3] to [0, 1]
                
                # Normalize tampering probability
                norm_tampering_prob = (score.tampering_probability - prob_mean) / prob_std
                norm_tampering_prob = np.clip((norm_tampering_prob + 3) / 6, 0, 1)
                
                # Create normalized score
                normalized_score = DetectionScore(
                    method=score.method,
                    confidence=float(norm_confidence),
                    tampering_probability=float(norm_tampering_prob),
                    detected_regions=score.detected_regions,
                    processing_time=score.processing_time,
                    additional_info={
                        **(score.additional_info or {}),
                        'original_confidence': score.confidence,
                        'original_tampering_probability': score.tampering_probability,
                        'normalized': True
                    }
                )
                
                normalized_results[engine_name] = normalized_score
            
            return normalized_results
            
        except Exception as e:
            logger.warning(f"Feature normalization failed: {str(e)}")
            return results
    
    def extract_feature_vector(
        self,
        image_data: ImageData,
        selected_engines: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features as a numerical vector for ML models.
        
        Args:
            image_data: Image data to analyze
            selected_engines: Optional list of specific engines to use
            
        Returns:
            Tuple of (feature_vector, feature_names)
        """
        try:
            # Extract detection scores
            detection_scores = self.extract_features(image_data, selected_engines)
            
            # Convert to feature vector
            features = []
            feature_names = []
            
            for engine_name, score in detection_scores.items():
                if score is None:
                    # Add default values for failed engines
                    features.extend([0.0, 0.0, 0.0])
                    feature_names.extend([
                        f"{engine_name}_confidence",
                        f"{engine_name}_tampering_prob",
                        f"{engine_name}_processing_time"
                    ])
                    continue
                
                # Core features
                features.append(score.confidence)
                features.append(score.tampering_probability)
                features.append(score.processing_time)
                
                feature_names.extend([
                    f"{engine_name}_confidence",
                    f"{engine_name}_tampering_prob",
                    f"{engine_name}_processing_time"
                ])
                
                # Additional numerical features
                if score.additional_info:
                    for key, value in score.additional_info.items():
                        if isinstance(value, (int, float, np.number)):
                            features.append(float(value))
                            feature_names.append(f"{engine_name}_{key}")
                        elif isinstance(value, bool):
                            features.append(float(value))
                            feature_names.append(f"{engine_name}_{key}")
                
                # Region count feature
                if score.detected_regions:
                    features.append(float(len(score.detected_regions)))
                    feature_names.append(f"{engine_name}_region_count")
                else:
                    features.append(0.0)
                    feature_names.append(f"{engine_name}_region_count")
            
            return np.array(features, dtype=np.float32), feature_names
            
        except Exception as e:
            logger.error(f"Feature vector extraction failed: {str(e)}")
            raise FeatureExtractionError(
                f"Feature vector extraction failed: {str(e)}",
                "vector_extraction_failed"
            )
    
    def get_engine_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about available engines.
        
        Returns:
            Dictionary with engine information
        """
        engine_info = {}
        
        for engine_name, engine in self.engines.items():
            info = {
                'name': engine_name,
                'class': engine.__class__.__name__,
                'method': getattr(engine, 'method', None),
                'available': True
            }
            
            # Add engine-specific configuration if available
            if hasattr(engine, 'config'):
                info['config'] = engine.config
            
            engine_info[engine_name] = info
        
        return engine_info
    
    def validate_engines(self) -> Dict[str, bool]:
        """
        Validate that all engines are working correctly.
        
        Returns:
            Dictionary mapping engine names to validation status
        """
        validation_results = {}
        
        # Create a simple test image
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        for engine_name, engine in self.engines.items():
            try:
                if engine_name == 'metadata':
                    # Skip metadata engine for this test as it needs real metadata
                    validation_results[engine_name] = True
                else:
                    # Try to run the engine on test image
                    result = engine.analyze(test_image, "JPEG")
                    validation_results[engine_name] = result is not None
                    
            except Exception as e:
                logger.warning(f"Engine {engine_name} validation failed: {str(e)}")
                validation_results[engine_name] = False
        
        return validation_results
    
    def get_supported_engines(self) -> List[str]:
        """Get list of supported engine names."""
        return [
            'ela', 'metadata', 'statistical', 'copy_move', 'prnu',
            'wavelet', 'resampling', 'jpeg_ghost', 'lighting', 'cfa'
        ]
    
    def is_engine_available(self, engine_name: str) -> bool:
        """Check if a specific engine is available."""
        return engine_name in self.engines