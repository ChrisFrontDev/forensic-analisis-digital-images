"""Statistical analysis detector for image tampering detection."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans

from ...models import DetectionScore, DetectionMethod, ValidationError

# Import settings with fallback for testing
try:
    from ...config.settings import settings
except ImportError:
    # Fallback settings for testing
    class MockSettings:
        class forensics:
            statistical_window_size = 8
            statistical_threshold = 0.1
    settings = MockSettings()

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """Statistical analysis detector for pixel-level tampering detection."""
    
    def __init__(
        self,
        window_size: int = None,
        threshold: float = None,
        enable_noise_analysis: bool = True,
        enable_histogram_analysis: bool = True,
        enable_texture_analysis: bool = True
    ):
        """
        Initialize statistical analyzer.
        
        Args:
            window_size: Size of analysis window for local statistics
            threshold: Threshold for anomaly detection
            enable_noise_analysis: Enable noise pattern analysis
            enable_histogram_analysis: Enable histogram analysis
            enable_texture_analysis: Enable texture analysis
        """
        self.window_size = window_size or settings.forensics.statistical_window_size
        self.threshold = threshold or settings.forensics.statistical_threshold
        self.enable_noise_analysis = enable_noise_analysis
        self.enable_histogram_analysis = enable_histogram_analysis
        self.enable_texture_analysis = enable_texture_analysis
        
        # Validate parameters
        if not 4 <= self.window_size <= 32:
            raise ValueError(f"Window size must be between 4-32, got {self.window_size}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0-1.0, got {self.threshold}")
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform statistical analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with statistical analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # Convert to grayscale for analysis
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
            
            # Ensure proper data type
            if gray_image.dtype != np.uint8:
                gray_image = (gray_image * 255).astype(np.uint8)
            
            # Initialize analysis results
            anomaly_scores = []
            analysis_results = {}
            suspicious_regions = []
            
            # Perform different statistical analyses
            if self.enable_histogram_analysis:
                hist_result = self._analyze_histogram_anomalies(gray_image)
                anomaly_scores.append(hist_result['score'])
                analysis_results['histogram'] = hist_result
            
            if self.enable_noise_analysis:
                noise_result = self._analyze_noise_patterns(gray_image)
                anomaly_scores.append(noise_result['score'])
                analysis_results['noise'] = noise_result
                if noise_result.get('regions'):
                    suspicious_regions.extend(noise_result['regions'])
            
            if self.enable_texture_analysis:
                texture_result = self._analyze_texture_inconsistencies(gray_image)
                anomaly_scores.append(texture_result['score'])
                analysis_results['texture'] = texture_result
                if texture_result.get('regions'):
                    suspicious_regions.extend(texture_result['regions'])
            
            # Local statistical analysis
            local_result = self._analyze_local_statistics(gray_image)
            anomaly_scores.append(local_result['score'])
            analysis_results['local_statistics'] = local_result
            if local_result.get('regions'):
                suspicious_regions.extend(local_result['regions'])
            
            # Calculate overall scores
            overall_anomaly_score = np.mean(anomaly_scores) if anomaly_scores else 0.0
            tampering_probability = max(0.0, min(overall_anomaly_score, 1.0))
            confidence = max(0.0, min(0.4 + len(suspicious_regions) * 0.1, 1.0))
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.STATISTICAL_ANALYSIS,
                confidence=float(confidence),
                tampering_probability=float(tampering_probability),
                detected_regions=suspicious_regions[:10] if suspicious_regions else None,  # Limit to top 10
                processing_time=float(processing_time),
                additional_info={
                    'overall_anomaly_score': float(overall_anomaly_score),
                    'analysis_results': analysis_results,
                    'window_size': self.window_size,
                    'threshold': self.threshold,
                    'num_suspicious_regions': len(suspicious_regions),
                    'enabled_analyses': {
                        'histogram': self.enable_histogram_analysis,
                        'noise': self.enable_noise_analysis,
                        'texture': self.enable_texture_analysis
                    }
                }
            )
            
        except Exception as e:
            logger.error(f"Statistical analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.STATISTICAL_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    'error': str(e),
                    'status': 'failed'
                }
            )
    
    def _analyze_histogram_anomalies(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze histogram for statistical anomalies."""
        try:
            # Calculate histogram
            hist, bins = np.histogram(image, bins=256, range=(0, 256))
            hist_normalized = hist / np.sum(hist)
            
            # Calculate histogram statistics
            entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
            
            # Detect histogram gaps (sign of manipulation)
            gaps = np.where(hist == 0)[0]
            gap_ratio = len(gaps) / 256
            
            # Detect histogram spikes (unusual peaks)
            hist_smooth = cv2.GaussianBlur(hist.astype(np.float32), (5, 1), 1.0).flatten()
            spikes = np.where(hist > hist_smooth * 2)[0]
            spike_ratio = len(spikes) / 256
            
            # Calculate histogram uniformity
            expected_uniform = np.full(256, 1/256)
            kl_divergence = stats.entropy(hist_normalized + 1e-10, expected_uniform + 1e-10)
            
            # Detect bimodal distribution (might indicate splicing)
            hist_peaks, _ = cv2.findContours(
                (hist > np.mean(hist) * 1.5).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            num_peaks = len(hist_peaks)
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # Low entropy might indicate artificial regions
            if entropy < 6.0:  # Natural images typically have entropy > 6
                anomaly_score += (6.0 - entropy) / 6.0 * 0.3
            
            # High gap ratio indicates manipulation
            if gap_ratio > 0.1:
                anomaly_score += gap_ratio * 0.4
            
            # High spike ratio indicates manipulation
            if spike_ratio > 0.05:
                anomaly_score += spike_ratio * 10 * 0.3
            
            # Unusual number of peaks
            if num_peaks > 3:
                anomaly_score += (num_peaks - 3) / 10 * 0.2
            
            return {
                'score': min(anomaly_score, 1.0),
                'entropy': entropy,
                'gap_ratio': gap_ratio,
                'spike_ratio': spike_ratio,
                'num_peaks': num_peaks,
                'kl_divergence': kl_divergence
            }
            
        except Exception as e:
            logger.error(f"Histogram analysis failed: {str(e)}")
            return {'score': 0.0, 'error': str(e)}
    
    def _analyze_noise_patterns(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze noise patterns for inconsistencies."""
        try:
            # Apply noise extraction filter (high-pass filter)
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            noise_image = cv2.filter2D(image.astype(np.float32), -1, kernel)
            noise_image = np.abs(noise_image)
            
            # Calculate local noise statistics
            h, w = image.shape
            block_size = self.window_size * 2
            noise_stats = []
            regions = []
            
            for y in range(0, h - block_size, block_size // 2):
                for x in range(0, w - block_size, block_size // 2):
                    block = noise_image[y:y+block_size, x:x+block_size]
                    
                    # Calculate noise statistics for this block
                    noise_mean = np.mean(block)
                    noise_std = np.std(block)
                    noise_energy = np.sum(block ** 2) / block.size
                    
                    noise_stats.append({
                        'x': x, 'y': y,
                        'mean': noise_mean,
                        'std': noise_std,
                        'energy': noise_energy
                    })
            
            if not noise_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze noise consistency
            means = [stat['mean'] for stat in noise_stats]
            stds = [stat['std'] for stat in noise_stats]
            energies = [stat['energy'] for stat in noise_stats]
            
            # Calculate coefficient of variation for noise statistics
            mean_cv = np.std(means) / (np.mean(means) + 1e-10)
            std_cv = np.std(stds) / (np.mean(stds) + 1e-10)
            energy_cv = np.std(energies) / (np.mean(energies) + 1e-10)
            
            # Detect outlier regions
            mean_threshold = np.mean(means) + 2 * np.std(means)
            energy_threshold = np.mean(energies) + 2 * np.std(energies)
            
            for stat in noise_stats:
                if (stat['mean'] > mean_threshold or 
                    stat['energy'] > energy_threshold):
                    regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'noise_inconsistency',
                        'noise_mean': float(stat['mean']),
                        'noise_energy': float(stat['energy'])
                    })
            
            # Calculate anomaly score based on noise inconsistency
            anomaly_score = 0.0
            
            # High coefficient of variation indicates inconsistent noise
            if mean_cv > 0.5:
                anomaly_score += (mean_cv - 0.5) * 0.4
            if energy_cv > 0.6:
                anomaly_score += (energy_cv - 0.6) * 0.4
            
            # Number of outlier regions
            if len(regions) > 0:
                anomaly_score += min(len(regions) / 10, 0.3)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': regions,
                'mean_cv': mean_cv,
                'std_cv': std_cv,
                'energy_cv': energy_cv,
                'num_outliers': len(regions)
            }
            
        except Exception as e:
            logger.error(f"Noise analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _analyze_texture_inconsistencies(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze texture patterns for inconsistencies with optimized performance."""
        try:
            h, w = image.shape
            block_size = self.window_size * 3
            
            # Adaptive sampling for large images
            step_size = block_size // 2  # Default overlap
            if h * w > 500 * 500:  # For large images
                step_size = block_size  # No overlap
            if h * w > 1000 * 1000:  # For very large images
                step_size = block_size * 2  # Sample sparsely
            
            # Pre-compute gradients for the entire image (more efficient)
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            texture_stats = []
            regions = []
            
            # Skip expensive LBP calculation for very large images
            if h * w > 800 * 800:
                # Use simplified texture analysis for large images
                for y in range(0, h - block_size, int(step_size)):
                    for x in range(0, w - block_size, int(step_size)):
                        block = image[y:y+block_size, x:x+block_size]
                        
                        # Calculate texture statistics using faster methods
                        hist, _ = np.histogram(block, bins=16, range=(0, 256))  # Reduced bins
                        hist_normalized = hist / (np.sum(hist) + 1e-10)
                        
                        # Texture entropy
                        texture_entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
                        
                        # Texture uniformity
                        texture_uniformity = np.sum(hist_normalized ** 2)
                        
                        # Texture contrast (pre-computed)
                        texture_contrast = np.mean(gradient_magnitude[y:y+block_size, x:x+block_size])
                        
                        texture_stats.append({
                            'x': x, 'y': y,
                            'entropy': texture_entropy,
                            'uniformity': texture_uniformity,
                            'contrast': texture_contrast
                        })
            else:
                # Calculate simplified LBP for smaller images
                def calculate_fast_lbp(img):
                    """Calculate simplified LBP using vectorized operations."""
                    h, w = img.shape
                    lbp = np.zeros_like(img, dtype=np.uint8)
                    
                    # Use simple 3x3 neighborhood (faster)
                    for dy in [-1, 0, 1]:
                        for dx in [-1, 0, 1]:
                            if dy == 0 and dx == 0:
                                continue
                            
                            # Shift image and compare
                            shifted = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
                            lbp += (shifted >= img).astype(np.uint8)
                    
                    return lbp
                
                # Calculate simplified LBP
                lbp_image = calculate_fast_lbp(image)
                
                for y in range(0, h - block_size, int(step_size)):
                    for x in range(0, w - block_size, int(step_size)):
                        block = lbp_image[y:y+block_size, x:x+block_size]
                        
                        # Calculate texture statistics
                        hist, _ = np.histogram(block, bins=16, range=(0, 256))  # Reduced bins
                        hist_normalized = hist / (np.sum(hist) + 1e-10)
                        
                        # Texture entropy
                        texture_entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
                        
                        # Texture uniformity
                        texture_uniformity = np.sum(hist_normalized ** 2)
                        
                        # Texture contrast (pre-computed)
                        texture_contrast = np.mean(gradient_magnitude[y:y+block_size, x:x+block_size])
                        
                        texture_stats.append({
                            'x': x, 'y': y,
                            'entropy': texture_entropy,
                            'uniformity': texture_uniformity,
                            'contrast': texture_contrast
                        })
            
            if not texture_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze texture consistency
            entropies = [stat['entropy'] for stat in texture_stats]
            uniformities = [stat['uniformity'] for stat in texture_stats]
            contrasts = [stat['contrast'] for stat in texture_stats]
            
            # Calculate coefficient of variation
            entropy_cv = np.std(entropies) / (np.mean(entropies) + 1e-10)
            uniformity_cv = np.std(uniformities) / (np.mean(uniformities) + 1e-10)
            contrast_cv = np.std(contrasts) / (np.mean(contrasts) + 1e-10)
            
            # Detect outlier regions
            entropy_threshold = np.mean(entropies) + 2 * np.std(entropies)
            contrast_threshold = np.mean(contrasts) + 2 * np.std(contrasts)
            
            for stat in texture_stats:
                if (abs(stat['entropy'] - np.mean(entropies)) > np.std(entropies) * 2 or
                    abs(stat['contrast'] - np.mean(contrasts)) > np.std(contrasts) * 2):
                    regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'texture_inconsistency',
                        'texture_entropy': float(stat['entropy']),
                        'texture_contrast': float(stat['contrast'])
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High coefficient of variation indicates inconsistent texture
            if entropy_cv > 0.3:
                anomaly_score += (entropy_cv - 0.3) * 0.5
            if contrast_cv > 0.4:
                anomaly_score += (contrast_cv - 0.4) * 0.4
            
            # Number of outlier regions
            if len(regions) > 0:
                anomaly_score += min(len(regions) / 8, 0.3)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': regions,
                'entropy_cv': entropy_cv,
                'uniformity_cv': uniformity_cv,
                'contrast_cv': contrast_cv,
                'num_outliers': len(regions)
            }
            
        except Exception as e:
            logger.error(f"Texture analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _analyze_local_statistics(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze local statistical properties with optimized performance."""
        try:
            h, w = image.shape
            block_size = self.window_size
            
            # Adaptive sampling for large images
            step_size = block_size // 2  # Default overlap
            if h * w > 500 * 500:  # For large images
                step_size = block_size  # No overlap
            if h * w > 1000 * 1000:  # For very large images
                step_size = block_size * 2  # Sample sparsely
            
            local_stats = []
            regions = []
            
            # Pre-convert image to float32 to avoid repeated conversions
            image_float = image.astype(np.float32)
            
            # Calculate local statistics for each block
            for y in range(0, h - block_size, step_size):
                for x in range(0, w - block_size, step_size):
                    block = image_float[y:y+block_size, x:x+block_size]
                    
                    # Calculate basic statistical measures efficiently
                    block_flat = block.ravel()  # Faster than flatten()
                    mean_val = np.mean(block_flat)
                    variance = np.var(block_flat)
                    std_val = np.sqrt(variance)  # Avoid duplicate calculation
                    
                    # Calculate skewness and kurtosis with precision handling
                    if std_val < 1e-10:  # Very low variance threshold
                        # For nearly uniform blocks, set moments to neutral values
                        skewness = 0.0
                        kurtosis = 0.0
                    else:
                        # Use warning suppression for known precision issues
                        with np.errstate(all='ignore'):
                            try:
                                skewness = stats.skew(block_flat)
                                kurtosis = stats.kurtosis(block_flat)
                                
                                # Handle NaN or infinite values
                                if not np.isfinite(skewness):
                                    skewness = 0.0
                                if not np.isfinite(kurtosis):
                                    kurtosis = 0.0
                                    
                            except (RuntimeWarning, FloatingPointError):
                                # Fallback for precision issues
                                skewness = 0.0
                                kurtosis = 0.0
                    
                    local_stats.append({
                        'x': x, 'y': y,
                        'mean': float(mean_val),
                        'std': float(std_val),
                        'variance': float(variance),
                        'skewness': float(skewness),
                        'kurtosis': float(kurtosis)
                    })
            
            if not local_stats:
                return {'score': 0.0, 'regions': []}
            
            # Analyze statistical consistency
            means = [stat['mean'] for stat in local_stats]
            stds = [stat['std'] for stat in local_stats]
            variances = [stat['variance'] for stat in local_stats]
            skewnesses = [stat['skewness'] for stat in local_stats if not np.isnan(stat['skewness'])]
            kurtoses = [stat['kurtosis'] for stat in local_stats if not np.isnan(stat['kurtosis'])]
            
            # Calculate global statistics
            mean_of_means = np.mean(means)
            std_of_stds = np.std(stds)
            
            # Detect outlier regions based on statistical properties
            mean_threshold = mean_of_means + 2 * np.std(means)
            std_threshold = np.mean(stds) + 2 * std_of_stds
            
            for stat in local_stats:
                is_outlier = False
                outlier_reasons = []
                
                # Check for statistical outliers
                if abs(stat['mean'] - mean_of_means) > 2 * np.std(means):
                    is_outlier = True
                    outlier_reasons.append('mean_outlier')
                
                if stat['std'] > std_threshold:
                    is_outlier = True
                    outlier_reasons.append('std_outlier')
                
                # Check for extreme skewness or kurtosis
                if not np.isnan(stat['skewness']) and abs(stat['skewness']) > 2:
                    is_outlier = True
                    outlier_reasons.append('skewness_outlier')
                
                if not np.isnan(stat['kurtosis']) and abs(stat['kurtosis']) > 5:
                    is_outlier = True
                    outlier_reasons.append('kurtosis_outlier')
                
                if is_outlier:
                    regions.append({
                        'x': int(stat['x']),
                        'y': int(stat['y']),
                        'width': block_size,
                        'height': block_size,
                        'anomaly_type': 'statistical_outlier',
                        'outlier_reasons': outlier_reasons,
                        'local_mean': float(stat['mean']),
                        'local_std': float(stat['std']),
                        'local_skewness': float(stat['skewness']) if not np.isnan(stat['skewness']) else None,
                        'local_kurtosis': float(stat['kurtosis']) if not np.isnan(stat['kurtosis']) else None
                    })
            
            # Calculate anomaly score
            anomaly_score = 0.0
            
            # High variation in local statistics indicates tampering
            mean_cv = np.std(means) / (np.mean(means) + 1e-10)
            std_cv = np.std(stds) / (np.mean(stds) + 1e-10)
            
            if mean_cv > 0.3:
                anomaly_score += (mean_cv - 0.3) * 0.4
            if std_cv > 0.4:
                anomaly_score += (std_cv - 0.4) * 0.4
            
            # Number of outlier regions
            if len(regions) > 0:
                anomaly_score += min(len(regions) / 15, 0.4)
            
            return {
                'score': min(anomaly_score, 1.0),
                'regions': regions,
                'mean_cv': mean_cv,
                'std_cv': std_cv,
                'num_outliers': len(regions),
                'global_mean': mean_of_means,
                'global_std_variation': std_of_stds
            }
            
        except Exception as e:
            logger.error(f"Local statistics analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}