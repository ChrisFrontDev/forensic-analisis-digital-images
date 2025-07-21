"""Lighting analysis detector for image tampering detection."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

from ...models import DetectionScore, DetectionMethod, ValidationError

# Import settings with fallback for testing
try:
    from ...config.settings import settings
except ImportError:
    # Fallback settings for testing
    class MockSettings:
        class forensics:
            lighting_window_size = 16
            lighting_threshold = 0.15
    settings = MockSettings()

logger = logging.getLogger(__name__)


class LightingAnalyzer:
    """Lighting analysis detector for inconsistent illumination patterns."""
    
    def __init__(
        self,
        window_size: int = None,
        threshold: float = None,
        enable_shadow_analysis: bool = True,
        enable_highlight_analysis: bool = True,
        enable_gradient_analysis: bool = True
    ):
        """
        Initialize lighting analyzer.
        
        Args:
            window_size: Size of analysis window for local lighting analysis
            threshold: Threshold for lighting inconsistency detection
            enable_shadow_analysis: Enable shadow pattern analysis
            enable_highlight_analysis: Enable highlight pattern analysis
            enable_gradient_analysis: Enable lighting gradient analysis
        """
        self.window_size = window_size or settings.forensics.lighting_window_size
        self.threshold = threshold or settings.forensics.lighting_threshold
        self.enable_shadow_analysis = enable_shadow_analysis
        self.enable_highlight_analysis = enable_highlight_analysis
        self.enable_gradient_analysis = enable_gradient_analysis
        
        # Validate parameters
        if not 8 <= self.window_size <= 64:
            raise ValueError(f"Window size must be between 8-64, got {self.window_size}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0-1.0, got {self.threshold}")
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform lighting analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with lighting analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # Convert to appropriate format for analysis
            if len(image_array.shape) == 3:
                # Keep color for lighting analysis but also create grayscale
                color_image = image_array.copy()
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
                color_image = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
            
            # Ensure proper data type
            if gray_image.dtype != np.uint8:
                gray_image = (gray_image * 255).astype(np.uint8)
            if color_image.dtype != np.uint8:
                color_image = (color_image * 255).astype(np.uint8)
            
            # Initialize analysis results
            anomaly_scores = []
            analysis_results = {}
            suspicious_regions = []
            
            # Perform different lighting analyses
            if self.enable_shadow_analysis:
                shadow_result = self._analyze_shadow_patterns(gray_image, color_image)
                anomaly_scores.append(shadow_result['score'])
                analysis_results['shadow'] = shadow_result
                if shadow_result.get('regions'):
                    suspicious_regions.extend(shadow_result['regions'])
            
            if self.enable_highlight_analysis:
                highlight_result = self._analyze_highlight_patterns(gray_image, color_image)
                anomaly_scores.append(highlight_result['score'])
                analysis_results['highlight'] = highlight_result
                if highlight_result.get('regions'):
                    suspicious_regions.extend(highlight_result['regions'])
            
            if self.enable_gradient_analysis:
                gradient_result = self._analyze_lighting_gradients(gray_image)
                anomaly_scores.append(gradient_result['score'])
                analysis_results['gradient'] = gradient_result
                if gradient_result.get('regions'):
                    suspicious_regions.extend(gradient_result['regions'])
            
            # Local lighting consistency analysis
            local_result = self._analyze_local_lighting(gray_image)
            anomaly_scores.append(local_result['score'])
            analysis_results['local_lighting'] = local_result
            if local_result.get('regions'):
                suspicious_regions.extend(local_result['regions'])
            
            # Calculate overall scores
            overall_anomaly_score = np.mean(anomaly_scores) if anomaly_scores else 0.0
            tampering_probability = max(0.0, min(overall_anomaly_score, 1.0))
            confidence = max(0.0, min(0.3 + len(suspicious_regions) * 0.08, 1.0))
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.LIGHTING_ANALYSIS,
                confidence=float(confidence),
                tampering_probability=float(tampering_probability),
                detected_regions=suspicious_regions[:12] if suspicious_regions else None,
                processing_time=float(processing_time),
                additional_info={
                    'overall_anomaly_score': float(overall_anomaly_score),
                    'analysis_results': analysis_results,
                    'window_size': self.window_size,
                    'threshold': self.threshold,
                    'num_suspicious_regions': len(suspicious_regions),
                    'enabled_analyses': {
                        'shadow': self.enable_shadow_analysis,
                        'highlight': self.enable_highlight_analysis,
                        'gradient': self.enable_gradient_analysis
                    }
                }
            )
            
        except Exception as e:
            logger.error(f"Lighting analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.LIGHTING_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=float(processing_time),
                additional_info={
                    'error': str(e),
                    'status': 'failed'
                }
            )  
  
    def _analyze_shadow_patterns(self, gray_image: np.ndarray, color_image: np.ndarray) -> Dict[str, Any]:
        """Analyze shadow patterns for inconsistencies."""
        try:
            # Create shadow mask using multiple approaches
            h, w = gray_image.shape
            
            # Method 1: Simple threshold-based shadow detection
            shadow_threshold = np.percentile(gray_image, 25)  # Bottom 25% as potential shadows
            shadow_mask_simple = gray_image < shadow_threshold
            
            # Method 2: HSV-based shadow detection
            hsv_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2HSV)
            h_channel, s_channel, v_channel = cv2.split(hsv_image)
            
            # Shadows typically have low value and moderate saturation
            shadow_mask_hsv = (v_channel < np.percentile(v_channel, 30)) & (s_channel > 20)
            
            # Combine shadow masks
            shadow_mask = shadow_mask_simple | shadow_mask_hsv
            
            # Analyze shadow regions
            shadow_regions = []
            block_size = self.window_size
            shadow_stats = []
            
            for y in range(0, h - block_size, block_size // 2):
                for x in range(0, w - block_size, block_size // 2):
                    block_shadow = shadow_mask[y:y+block_size, x:x+block_size]
                    block_gray = gray_image[y:y+block_size, x:x+block_size]
                    
                    # Calculate shadow statistics for this block
                    shadow_ratio = np.sum(block_shadow) / (block_size * block_size)
                    shadow_intensity = np.mean(block_gray[block_shadow]) if np.any(block_shadow) else 0
                    non_shadow_intensity = np.mean(block_gray[~block_shadow]) if np.any(~block_shadow) else 255
                    
                    # Calculate shadow contrast
                    shadow_contrast = non_shadow_intensity - shadow_intensity if shadow_intensity > 0 else 0
                    
                    shadow_stats.append({
                        'x': x, 'y': y,
                        'shadow_ratio': shadow_ratio,
                        'shadow_intensity': shadow_intensity,
                        'shadow_contrast': shadow_contrast
                    })
            
            if not shadow_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze shadow consistency
            shadow_ratios = [stat['shadow_ratio'] for stat in shadow_stats]
            shadow_contrasts = [stat['shadow_contrast'] for stat in shadow_stats if stat['shadow_contrast'] > 0]
            
            # Calculate coefficient of variation for shadow properties
            ratio_cv = np.std(shadow_ratios) / (np.mean(shadow_ratios) + 1e-10)
            contrast_cv = np.std(shadow_contrasts) / (np.mean(shadow_contrasts) + 1e-10) if shadow_contrasts else 0
            
            # Detect outlier regions
            ratio_threshold = np.mean(shadow_ratios) + 2 * np.std(shadow_ratios)
            contrast_threshold = np.mean(shadow_contrasts) + 2 * np.std(shadow_contrasts) if shadow_contrasts else 0
            
            for stat in shadow_stats:
                if (stat['shadow_ratio'] > ratio_threshold or 
                    (stat['shadow_contrast'] > contrast_threshold and contrast_threshold > 0)):
                    shadow_regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'shadow_inconsistency',
                        'shadow_ratio': float(stat['shadow_ratio']),
                        'shadow_contrast': float(stat['shadow_contrast'])
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High coefficient of variation indicates inconsistent shadows
            if ratio_cv > 0.6:
                anomaly_score += (ratio_cv - 0.6) * 0.4
            if contrast_cv > 0.5:
                anomaly_score += (contrast_cv - 0.5) * 0.3
            
            # Number of outlier regions
            if len(shadow_regions) > 0:
                anomaly_score += min(len(shadow_regions) / 12, 0.4)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': shadow_regions,
                'ratio_cv': ratio_cv,
                'contrast_cv': contrast_cv,
                'num_outliers': len(shadow_regions),
                'avg_shadow_ratio': np.mean(shadow_ratios)
            }
            
        except Exception as e:
            logger.error(f"Shadow analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _analyze_highlight_patterns(self, gray_image: np.ndarray, color_image: np.ndarray) -> Dict[str, Any]:
        """Analyze highlight patterns for inconsistencies."""
        try:
            h, w = gray_image.shape
            
            # Create highlight mask using multiple approaches
            # Method 1: Simple threshold-based highlight detection
            highlight_threshold = np.percentile(gray_image, 85)  # Top 15% as potential highlights
            highlight_mask_simple = gray_image > highlight_threshold
            
            # Method 2: HSV-based highlight detection
            hsv_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2HSV)
            h_channel, s_channel, v_channel = cv2.split(hsv_image)
            
            # Highlights typically have high value and low saturation
            highlight_mask_hsv = (v_channel > np.percentile(v_channel, 80)) & (s_channel < 50)
            
            # Combine highlight masks
            highlight_mask = highlight_mask_simple | highlight_mask_hsv
            
            # Analyze highlight regions
            highlight_regions = []
            block_size = self.window_size
            highlight_stats = []
            
            for y in range(0, h - block_size, block_size // 2):
                for x in range(0, w - block_size, block_size // 2):
                    block_highlight = highlight_mask[y:y+block_size, x:x+block_size]
                    block_gray = gray_image[y:y+block_size, x:x+block_size]
                    
                    # Calculate highlight statistics for this block
                    highlight_ratio = np.sum(block_highlight) / (block_size * block_size)
                    highlight_intensity = np.mean(block_gray[block_highlight]) if np.any(block_highlight) else 0
                    non_highlight_intensity = np.mean(block_gray[~block_highlight]) if np.any(~block_highlight) else 0
                    
                    # Calculate highlight contrast
                    highlight_contrast = highlight_intensity - non_highlight_intensity if highlight_intensity > 0 else 0
                    
                    highlight_stats.append({
                        'x': x, 'y': y,
                        'highlight_ratio': highlight_ratio,
                        'highlight_intensity': highlight_intensity,
                        'highlight_contrast': highlight_contrast
                    })
            
            if not highlight_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze highlight consistency
            highlight_ratios = [stat['highlight_ratio'] for stat in highlight_stats]
            highlight_contrasts = [stat['highlight_contrast'] for stat in highlight_stats if stat['highlight_contrast'] > 0]
            
            # Calculate coefficient of variation for highlight properties
            ratio_cv = np.std(highlight_ratios) / (np.mean(highlight_ratios) + 1e-10)
            contrast_cv = np.std(highlight_contrasts) / (np.mean(highlight_contrasts) + 1e-10) if highlight_contrasts else 0
            
            # Detect outlier regions
            ratio_threshold = np.mean(highlight_ratios) + 2 * np.std(highlight_ratios)
            contrast_threshold = np.mean(highlight_contrasts) + 2 * np.std(highlight_contrasts) if highlight_contrasts else 0
            
            for stat in highlight_stats:
                if (stat['highlight_ratio'] > ratio_threshold or 
                    (stat['highlight_contrast'] > contrast_threshold and contrast_threshold > 0)):
                    highlight_regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'highlight_inconsistency',
                        'highlight_ratio': float(stat['highlight_ratio']),
                        'highlight_contrast': float(stat['highlight_contrast'])
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High coefficient of variation indicates inconsistent highlights
            if ratio_cv > 0.7:
                anomaly_score += (ratio_cv - 0.7) * 0.3
            if contrast_cv > 0.6:
                anomaly_score += (contrast_cv - 0.6) * 0.3
            
            # Number of outlier regions
            if len(highlight_regions) > 0:
                anomaly_score += min(len(highlight_regions) / 10, 0.4)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': highlight_regions,
                'ratio_cv': ratio_cv,
                'contrast_cv': contrast_cv,
                'num_outliers': len(highlight_regions),
                'avg_highlight_ratio': np.mean(highlight_ratios)
            }
            
        except Exception as e:
            logger.error(f"Highlight analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _analyze_lighting_gradients(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze lighting gradients for inconsistencies."""
        try:
            # Calculate gradients using Sobel operators
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            
            # Calculate gradient magnitude and direction
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            gradient_direction = np.arctan2(grad_y, grad_x)
            
            # Analyze local gradient patterns
            h, w = image.shape
            block_size = self.window_size * 2
            gradient_stats = []
            regions = []
            
            for y in range(0, h - block_size, block_size // 2):
                for x in range(0, w - block_size, block_size // 2):
                    block_mag = gradient_magnitude[y:y+block_size, x:x+block_size]
                    block_dir = gradient_direction[y:y+block_size, x:x+block_size]
                    
                    # Calculate gradient statistics
                    avg_magnitude = np.mean(block_mag)
                    std_magnitude = np.std(block_mag)
                    
                    # Calculate dominant gradient direction
                    # Convert to unit vectors and average
                    cos_dirs = np.cos(block_dir)
                    sin_dirs = np.sin(block_dir)
                    avg_cos = np.mean(cos_dirs)
                    avg_sin = np.mean(sin_dirs)
                    dominant_direction = np.arctan2(avg_sin, avg_cos)
                    
                    # Calculate direction consistency (how aligned gradients are)
                    direction_consistency = np.sqrt(avg_cos**2 + avg_sin**2)
                    
                    gradient_stats.append({
                        'x': x, 'y': y,
                        'avg_magnitude': avg_magnitude,
                        'std_magnitude': std_magnitude,
                        'dominant_direction': dominant_direction,
                        'direction_consistency': direction_consistency
                    })
            
            if not gradient_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze gradient consistency across the image
            magnitudes = [stat['avg_magnitude'] for stat in gradient_stats]
            consistencies = [stat['direction_consistency'] for stat in gradient_stats]
            
            # Calculate coefficient of variation
            magnitude_cv = np.std(magnitudes) / (np.mean(magnitudes) + 1e-10)
            consistency_cv = np.std(consistencies) / (np.mean(consistencies) + 1e-10)
            
            # Detect outlier regions
            magnitude_threshold = np.mean(magnitudes) + 2 * np.std(magnitudes)
            consistency_threshold = np.mean(consistencies) - 2 * np.std(consistencies)
            
            for stat in gradient_stats:
                if (stat['avg_magnitude'] > magnitude_threshold or 
                    stat['direction_consistency'] < consistency_threshold):
                    regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'gradient_inconsistency',
                        'avg_magnitude': float(stat['avg_magnitude']),
                        'direction_consistency': float(stat['direction_consistency'])
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High variation in gradients indicates inconsistent lighting
            if magnitude_cv > 0.8:
                anomaly_score += (magnitude_cv - 0.8) * 0.4
            if consistency_cv > 0.5:
                anomaly_score += (consistency_cv - 0.5) * 0.3
            
            # Number of outlier regions
            if len(regions) > 0:
                anomaly_score += min(len(regions) / 15, 0.4)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': regions,
                'magnitude_cv': magnitude_cv,
                'consistency_cv': consistency_cv,
                'num_outliers': len(regions),
                'avg_magnitude': np.mean(magnitudes),
                'avg_consistency': np.mean(consistencies)
            }
            
        except Exception as e:
            logger.error(f"Gradient analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _analyze_local_lighting(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze local lighting consistency."""
        try:
            h, w = image.shape
            block_size = self.window_size
            lighting_stats = []
            regions = []
            
            # Calculate local lighting statistics
            for y in range(0, h - block_size, block_size // 2):
                for x in range(0, w - block_size, block_size // 2):
                    block = image[y:y+block_size, x:x+block_size].astype(np.float32)
                    
                    # Calculate various lighting measures
                    mean_intensity = np.mean(block)
                    std_intensity = np.std(block)
                    
                    # Calculate local contrast using different methods
                    # Method 1: RMS contrast
                    rms_contrast = np.sqrt(np.mean((block - mean_intensity) ** 2))
                    
                    # Method 2: Michelson contrast (for periodic patterns)
                    max_intensity = np.max(block)
                    min_intensity = np.min(block)
                    michelson_contrast = (max_intensity - min_intensity) / (max_intensity + min_intensity + 1e-10)
                    
                    # Method 3: Weber contrast (for spot patterns)
                    weber_contrast = std_intensity / (mean_intensity + 1e-10)
                    
                    # Calculate local entropy (measure of information content)
                    hist, _ = np.histogram(block, bins=32, range=(0, 256))
                    hist_normalized = hist / (np.sum(hist) + 1e-10)
                    local_entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
                    
                    lighting_stats.append({
                        'x': x, 'y': y,
                        'mean_intensity': mean_intensity,
                        'std_intensity': std_intensity,
                        'rms_contrast': rms_contrast,
                        'michelson_contrast': michelson_contrast,
                        'weber_contrast': weber_contrast,
                        'local_entropy': local_entropy
                    })
            
            if not lighting_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze lighting consistency
            mean_intensities = [stat['mean_intensity'] for stat in lighting_stats]
            rms_contrasts = [stat['rms_contrast'] for stat in lighting_stats]
            entropies = [stat['local_entropy'] for stat in lighting_stats]
            
            # Calculate coefficient of variation for lighting properties
            intensity_cv = np.std(mean_intensities) / (np.mean(mean_intensities) + 1e-10)
            contrast_cv = np.std(rms_contrasts) / (np.mean(rms_contrasts) + 1e-10)
            entropy_cv = np.std(entropies) / (np.mean(entropies) + 1e-10)
            
            # Detect outlier regions
            intensity_mean = np.mean(mean_intensities)
            intensity_std = np.std(mean_intensities)
            contrast_mean = np.mean(rms_contrasts)
            contrast_std = np.std(rms_contrasts)
            
            for stat in lighting_stats:
                is_outlier = False
                outlier_reasons = []
                
                # Check for intensity outliers
                if abs(stat['mean_intensity'] - intensity_mean) > 2 * intensity_std:
                    is_outlier = True
                    outlier_reasons.append('intensity_outlier')
                
                # Check for contrast outliers
                if abs(stat['rms_contrast'] - contrast_mean) > 2 * contrast_std:
                    is_outlier = True
                    outlier_reasons.append('contrast_outlier')
                
                # Check for extreme Weber contrast
                if stat['weber_contrast'] > 2.0:  # Very high relative variation
                    is_outlier = True
                    outlier_reasons.append('weber_outlier')
                
                if is_outlier:
                    regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'lighting_outlier',
                        'outlier_reasons': outlier_reasons,
                        'mean_intensity': float(stat['mean_intensity']),
                        'rms_contrast': float(stat['rms_contrast']),
                        'weber_contrast': float(stat['weber_contrast'])
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High variation in lighting properties indicates tampering
            if intensity_cv > 0.4:
                anomaly_score += (intensity_cv - 0.4) * 0.4
            if contrast_cv > 0.6:
                anomaly_score += (contrast_cv - 0.6) * 0.3
            if entropy_cv > 0.3:
                anomaly_score += (entropy_cv - 0.3) * 0.2
            
            # Number of outlier regions
            if len(regions) > 0:
                anomaly_score += min(len(regions) / 20, 0.3)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': regions,
                'intensity_cv': intensity_cv,
                'contrast_cv': contrast_cv,
                'entropy_cv': entropy_cv,
                'num_outliers': len(regions),
                'avg_intensity': np.mean(mean_intensities),
                'avg_contrast': np.mean(rms_contrasts)
            }
            
        except Exception as e:
            logger.error(f"Local lighting analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}