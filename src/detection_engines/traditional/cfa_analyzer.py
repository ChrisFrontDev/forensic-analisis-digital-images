"""CFA (Color Filter Array) analysis detector for sensor pattern analysis."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from scipy import ndimage, signal
from scipy.fft import fft2, ifft2, fftshift

from ...models import DetectionScore, DetectionMethod, ValidationError

# Import settings with fallback for testing
try:
    from ...config.settings import settings
except ImportError:
    # Fallback settings for testing
    class MockSettings:
        class forensics:
            cfa_block_size = 64
            cfa_threshold = 0.15
    settings = MockSettings()

logger = logging.getLogger(__name__)


class CFAAnalyzer:
    """CFA (Color Filter Array) analysis detector for sensor pattern analysis."""
    
    def __init__(
        self,
        block_size: int = None,
        threshold: float = None,
        enable_bayer_detection: bool = True,
        enable_demosaicing_detection: bool = True,
        enable_sensor_fingerprint: bool = True
    ):
        """
        Initialize CFA analyzer.
        
        Args:
            block_size: Size of analysis blocks for CFA pattern detection
            threshold: Threshold for anomaly detection
            enable_bayer_detection: Enable Bayer pattern detection
            enable_demosaicing_detection: Enable demosaicing artifact detection
            enable_sensor_fingerprint: Enable sensor fingerprint analysis
        """
        self.block_size = block_size or settings.forensics.cfa_block_size
        self.threshold = threshold or settings.forensics.cfa_threshold
        self.enable_bayer_detection = enable_bayer_detection
        self.enable_demosaicing_detection = enable_demosaicing_detection
        self.enable_sensor_fingerprint = enable_sensor_fingerprint
        
        # Validate parameters
        if not 32 <= self.block_size <= 128:
            raise ValueError(f"Block size must be between 32-128, got {self.block_size}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0-1.0, got {self.threshold}")
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform CFA analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with CFA analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # Ensure we have a color image
            if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                raise ValidationError("CFA analysis requires RGB color image", "invalid_format")
            
            # Ensure proper data type
            if image_array.dtype != np.uint8:
                image_array = (image_array * 255).astype(np.uint8)
            
            # Initialize analysis results
            anomaly_scores = []
            analysis_results = {}
            suspicious_regions = []
            
            # Perform different CFA analyses
            if self.enable_bayer_detection:
                bayer_result = self._analyze_bayer_pattern(image_array)
                anomaly_scores.append(bayer_result['score'])
                analysis_results['bayer_pattern'] = bayer_result
                if bayer_result.get('regions'):
                    suspicious_regions.extend(bayer_result['regions'])
            
            if self.enable_demosaicing_detection:
                demosaic_result = self._analyze_demosaicing_artifacts(image_array)
                anomaly_scores.append(demosaic_result['score'])
                analysis_results['demosaicing'] = demosaic_result
                if demosaic_result.get('regions'):
                    suspicious_regions.extend(demosaic_result['regions'])
            
            if self.enable_sensor_fingerprint:
                sensor_result = self._analyze_sensor_fingerprint(image_array)
                anomaly_scores.append(sensor_result['score'])
                analysis_results['sensor_fingerprint'] = sensor_result
                if sensor_result.get('regions'):
                    suspicious_regions.extend(sensor_result['regions'])
            
            # Calculate overall scores
            overall_anomaly_score = np.mean(anomaly_scores) if anomaly_scores else 0.0
            tampering_probability = max(0.0, min(overall_anomaly_score, 1.0))
            confidence = max(0.0, min(0.3 + len(suspicious_regions) * 0.1, 1.0))
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.CFA_ANALYSIS,
                confidence=float(confidence),
                tampering_probability=float(tampering_probability),
                detected_regions=suspicious_regions[:10] if suspicious_regions else None,
                processing_time=float(processing_time),
                additional_info={
                    'overall_anomaly_score': float(overall_anomaly_score),
                    'analysis_results': analysis_results,
                    'block_size': self.block_size,
                    'threshold': self.threshold,
                    'num_suspicious_regions': len(suspicious_regions),
                    'enabled_analyses': {
                        'bayer_detection': self.enable_bayer_detection,
                        'demosaicing_detection': self.enable_demosaicing_detection,
                        'sensor_fingerprint': self.enable_sensor_fingerprint
                    }
                }
            )
            
        except Exception as e:
            logger.error(f"CFA analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.CFA_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    'error': str(e),
                    'status': 'failed'
                }
            )
    
    def _analyze_bayer_pattern(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze Bayer pattern consistency across the image."""
        try:
            h, w, c = image.shape
            regions = []
            
            # Convert to float for analysis
            image_float = image.astype(np.float32)
            
            # Extract color channels
            r_channel = image_float[:, :, 0]
            g_channel = image_float[:, :, 1]
            b_channel = image_float[:, :, 2]
            
            # Analyze Bayer pattern by examining pixel relationships
            # In a Bayer pattern: RGGB, GRBG, BGGR, or GBRG
            bayer_scores = []
            
            # Check for typical Bayer pattern correlations
            for y in range(0, h - self.block_size, self.block_size // 2):
                for x in range(0, w - self.block_size, self.block_size // 2):
                    # Extract block
                    r_block = r_channel[y:y+self.block_size, x:x+self.block_size]
                    g_block = g_channel[y:y+self.block_size, x:x+self.block_size]
                    b_block = b_channel[y:y+self.block_size, x:x+self.block_size]
                    
                    # Calculate Bayer pattern score for this block
                    bayer_score = self._calculate_bayer_score(r_block, g_block, b_block)
                    bayer_scores.append({
                        'x': x, 'y': y,
                        'score': bayer_score
                    })
                    
                    # If score indicates anomaly, mark as suspicious region
                    if bayer_score > self.threshold * 2:
                        regions.append({
                            'x': int(x),
                            'y': int(y),
                            'width': self.block_size,
                            'height': self.block_size,
                            'anomaly_type': 'bayer_pattern_inconsistency',
                            'bayer_score': float(bayer_score)
                        })
            
            # Calculate overall Bayer pattern consistency
            if bayer_scores:
                scores = [bs['score'] for bs in bayer_scores]
                mean_score = np.mean(scores)
                std_score = np.std(scores)
                
                # High standard deviation indicates inconsistent Bayer patterns
                anomaly_score = min(std_score / 0.5, 1.0)  # Normalize by expected std
                
                # Also consider mean score
                if mean_score > 0.3:
                    anomaly_score += (mean_score - 0.3) * 0.5
                
                anomaly_score = min(anomaly_score, 1.0)
            else:
                anomaly_score = 0.0
                mean_score = 0.0
                std_score = 0.0
            
            return {
                'score': anomaly_score,
                'regions': regions,
                'mean_bayer_score': mean_score,
                'std_bayer_score': std_score,
                'num_blocks_analyzed': len(bayer_scores),
                'num_anomalous_blocks': len(regions)
            }
            
        except Exception as e:
            logger.error(f"Bayer pattern analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _calculate_bayer_score(self, r_block: np.ndarray, g_block: np.ndarray, b_block: np.ndarray) -> float:
        """Calculate Bayer pattern consistency score for a block."""
        try:
            # In a natural Bayer pattern, there should be specific correlations
            # between neighboring pixels of the same color
            
            # Calculate inter-channel correlations
            r_flat = r_block.flatten()
            g_flat = g_block.flatten()
            b_flat = b_block.flatten()
            
            # Calculate correlation coefficients
            rg_corr = np.corrcoef(r_flat, g_flat)[0, 1] if len(r_flat) > 1 else 0
            rb_corr = np.corrcoef(r_flat, b_flat)[0, 1] if len(r_flat) > 1 else 0
            gb_corr = np.corrcoef(g_flat, b_flat)[0, 1] if len(r_flat) > 1 else 0
            
            # Handle NaN correlations
            rg_corr = 0 if np.isnan(rg_corr) else rg_corr
            rb_corr = 0 if np.isnan(rb_corr) else rb_corr
            gb_corr = 0 if np.isnan(gb_corr) else gb_corr
            
            # Calculate expected vs actual correlation patterns
            # In natural images, correlations should be moderate (0.3-0.8)
            expected_corr_range = (0.3, 0.8)
            
            score = 0.0
            
            # Check if correlations are outside expected range
            for corr in [rg_corr, rb_corr, gb_corr]:
                if corr < expected_corr_range[0] or corr > expected_corr_range[1]:
                    if corr < expected_corr_range[0]:
                        score += (expected_corr_range[0] - corr) * 0.5
                    else:
                        score += (corr - expected_corr_range[1]) * 0.3
            
            # Check for checkerboard patterns (sign of demosaicing issues)
            checkerboard_score = self._detect_checkerboard_pattern(r_block, g_block, b_block)
            score += checkerboard_score * 0.4
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.error(f"Bayer score calculation failed: {str(e)}")
            return 0.0
    
    def _detect_checkerboard_pattern(self, r_block: np.ndarray, g_block: np.ndarray, b_block: np.ndarray) -> float:
        """Detect checkerboard patterns that indicate demosaicing artifacts."""
        try:
            # Create checkerboard kernel
            kernel = np.array([[-1, 1], [1, -1]], dtype=np.float32)
            
            # Apply to each channel
            r_response = cv2.filter2D(r_block, -1, kernel)
            g_response = cv2.filter2D(g_block, -1, kernel)
            b_response = cv2.filter2D(b_block, -1, kernel)
            
            # Calculate energy of checkerboard response
            r_energy = np.mean(r_response ** 2)
            g_energy = np.mean(g_response ** 2)
            b_energy = np.mean(b_response ** 2)
            
            # High energy indicates strong checkerboard pattern
            total_energy = (r_energy + g_energy + b_energy) / 3
            
            # Normalize by typical values
            normalized_energy = total_energy / 1000.0  # Typical range adjustment
            
            return min(normalized_energy, 1.0)
            
        except Exception as e:
            logger.error(f"Checkerboard detection failed: {str(e)}")
            return 0.0
    
    def _analyze_demosaicing_artifacts(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze demosaicing artifacts that indicate synthetic regions."""
        try:
            h, w, c = image.shape
            regions = []
            
            # Convert to YUV color space for better artifact detection
            yuv_image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            y_channel = yuv_image[:, :, 0].astype(np.float32)
            
            # Detect demosaicing artifacts using frequency domain analysis
            artifact_scores = []
            
            for y in range(0, h - self.block_size, self.block_size // 2):
                for x in range(0, w - self.block_size, self.block_size // 2):
                    # Extract block
                    block = y_channel[y:y+self.block_size, x:x+self.block_size]
                    
                    # Calculate demosaicing artifact score
                    artifact_score = self._calculate_demosaicing_score(block)
                    artifact_scores.append({
                        'x': x, 'y': y,
                        'score': artifact_score
                    })
                    
                    # If score indicates strong artifacts, mark as suspicious
                    if artifact_score > self.threshold * 1.5:
                        regions.append({
                            'x': int(x),
                            'y': int(y),
                            'width': self.block_size,
                            'height': self.block_size,
                            'anomaly_type': 'demosaicing_artifact',
                            'artifact_score': float(artifact_score)
                        })
            
            # Calculate overall demosaicing artifact score
            if artifact_scores:
                scores = [as_['score'] for as_ in artifact_scores]
                mean_score = np.mean(scores)
                max_score = np.max(scores)
                
                # Combine mean and max for overall score
                anomaly_score = (mean_score * 0.6 + max_score * 0.4)
                anomaly_score = min(anomaly_score, 1.0)
            else:
                anomaly_score = 0.0
                mean_score = 0.0
                max_score = 0.0
            
            return {
                'score': anomaly_score,
                'regions': regions,
                'mean_artifact_score': mean_score,
                'max_artifact_score': max_score,
                'num_blocks_analyzed': len(artifact_scores),
                'num_artifact_regions': len(regions)
            }
            
        except Exception as e:
            logger.error(f"Demosaicing artifact analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _calculate_demosaicing_score(self, block: np.ndarray) -> float:
        """Calculate demosaicing artifact score for a block."""
        try:
            # Apply FFT to detect periodic artifacts
            fft_block = fft2(block)
            fft_magnitude = np.abs(fftshift(fft_block))
            
            # Look for specific frequency patterns that indicate demosaicing
            h, w = block.shape
            center_y, center_x = h // 2, w // 2
            
            # Create frequency grid
            y_freq = np.arange(-center_y, h - center_y)
            x_freq = np.arange(-center_x, w - center_x)
            X_freq, Y_freq = np.meshgrid(x_freq, y_freq)
            
            # Calculate radial frequency
            freq_radius = np.sqrt(X_freq**2 + Y_freq**2)
            
            # Look for peaks at specific frequencies (demosaicing artifacts)
            # Typically appear at Nyquist frequency and its harmonics
            nyquist_freq = min(h, w) / 4
            
            # Create masks for different frequency bands
            low_freq_mask = freq_radius < nyquist_freq / 2
            mid_freq_mask = (freq_radius >= nyquist_freq / 2) & (freq_radius < nyquist_freq)
            high_freq_mask = freq_radius >= nyquist_freq
            
            # Calculate energy in different frequency bands
            low_energy = np.mean(fft_magnitude[low_freq_mask])
            mid_energy = np.mean(fft_magnitude[mid_freq_mask])
            high_energy = np.mean(fft_magnitude[high_freq_mask])
            
            # Demosaicing artifacts typically show up as high frequency peaks
            # Calculate ratio of high to low frequency energy
            if low_energy > 0:
                hf_ratio = high_energy / low_energy
                mf_ratio = mid_energy / low_energy
            else:
                hf_ratio = 0
                mf_ratio = 0
            
            # Look for specific demosaicing patterns
            # Check for cross-pattern artifacts (common in bilinear demosaicing)
            cross_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
            cross_response = cv2.filter2D(block, -1, cross_kernel)
            cross_energy = np.mean(cross_response ** 2)
            
            # Combine different artifact indicators
            artifact_score = 0.0
            
            # High frequency ratio indicates artifacts
            if hf_ratio > 0.1:
                artifact_score += (hf_ratio - 0.1) * 2
            
            # Mid frequency peaks
            if mf_ratio > 0.2:
                artifact_score += (mf_ratio - 0.2) * 1.5
            
            # Cross pattern energy
            normalized_cross_energy = cross_energy / 10000.0  # Normalize
            artifact_score += normalized_cross_energy * 0.5
            
            return min(artifact_score, 1.0)
            
        except Exception as e:
            logger.error(f"Demosaicing score calculation failed: {str(e)}")
            return 0.0
    
    def _analyze_sensor_fingerprint(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze sensor fingerprint patterns for consistency."""
        try:
            h, w, c = image.shape
            regions = []
            
            # Extract noise residue for sensor fingerprint analysis
            # Use Wiener filter to extract sensor noise
            noise_residue = self._extract_noise_residue(image)
            
            # Analyze noise patterns in blocks
            fingerprint_scores = []
            
            for y in range(0, h - self.block_size, self.block_size // 2):
                for x in range(0, w - self.block_size, self.block_size // 2):
                    # Extract noise block
                    noise_block = noise_residue[y:y+self.block_size, x:x+self.block_size]
                    
                    # Calculate sensor fingerprint consistency score
                    fingerprint_score = self._calculate_fingerprint_score(noise_block)
                    fingerprint_scores.append({
                        'x': x, 'y': y,
                        'score': fingerprint_score
                    })
                    
                    # If score indicates inconsistent fingerprint, mark as suspicious
                    if fingerprint_score > self.threshold * 1.2:
                        regions.append({
                            'x': int(x),
                            'y': int(y),
                            'width': self.block_size,
                            'height': self.block_size,
                            'anomaly_type': 'sensor_fingerprint_inconsistency',
                            'fingerprint_score': float(fingerprint_score)
                        })
            
            # Calculate overall sensor fingerprint consistency
            if fingerprint_scores:
                scores = [fs['score'] for fs in fingerprint_scores]
                mean_score = np.mean(scores)
                std_score = np.std(scores)
                
                # High standard deviation indicates inconsistent sensor patterns
                anomaly_score = min(std_score / 0.3, 1.0)
                
                # Also consider mean score
                if mean_score > 0.4:
                    anomaly_score += (mean_score - 0.4) * 0.6
                
                anomaly_score = min(anomaly_score, 1.0)
            else:
                anomaly_score = 0.0
                mean_score = 0.0
                std_score = 0.0
            
            return {
                'score': anomaly_score,
                'regions': regions,
                'mean_fingerprint_score': mean_score,
                'std_fingerprint_score': std_score,
                'num_blocks_analyzed': len(fingerprint_scores),
                'num_inconsistent_regions': len(regions)
            }
            
        except Exception as e:
            logger.error(f"Sensor fingerprint analysis failed: {str(e)}")
            return {'score': 0.0, 'regions': [], 'error': str(e)}
    
    def _extract_noise_residue(self, image: np.ndarray) -> np.ndarray:
        """Extract noise residue for sensor fingerprint analysis."""
        try:
            # Convert to grayscale for noise extraction
            if len(image.shape) == 3:
                gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image.copy()
            
            gray_image = gray_image.astype(np.float32)
            
            # Apply denoising filter to estimate the image without noise
            # Use bilateral filter to preserve edges while removing noise
            denoised = cv2.bilateralFilter(gray_image, 9, 75, 75)
            
            # Calculate noise residue
            noise_residue = gray_image - denoised
            
            return noise_residue
            
        except Exception as e:
            logger.error(f"Noise residue extraction failed: {str(e)}")
            return np.zeros_like(image[:, :, 0] if len(image.shape) == 3 else image)
    
    def _calculate_fingerprint_score(self, noise_block: np.ndarray) -> float:
        """Calculate sensor fingerprint consistency score for a noise block."""
        try:
            # Calculate statistical properties of the noise
            noise_mean = np.mean(noise_block)
            noise_std = np.std(noise_block)
            noise_skewness = self._calculate_skewness(noise_block.flatten())
            noise_kurtosis = self._calculate_kurtosis(noise_block.flatten())
            
            # Calculate autocorrelation to detect periodic patterns
            autocorr = signal.correlate2d(noise_block, noise_block, mode='same')
            autocorr_center = autocorr[autocorr.shape[0]//2, autocorr.shape[1]//2]
            
            # Normalize autocorrelation
            if autocorr_center > 0:
                autocorr_normalized = autocorr / autocorr_center
            else:
                autocorr_normalized = autocorr
            
            # Look for periodic patterns in autocorrelation
            # Sensor noise should be relatively random
            autocorr_std = np.std(autocorr_normalized)
            
            # Calculate fingerprint score based on noise characteristics
            fingerprint_score = 0.0
            
            # Unusual noise statistics indicate potential tampering
            if abs(noise_mean) > 5:  # Noise should be zero-mean
                fingerprint_score += abs(noise_mean) / 50.0
            
            if noise_std < 2 or noise_std > 20:  # Typical noise std range
                if noise_std < 2:
                    fingerprint_score += (2 - noise_std) / 2.0
                else:
                    fingerprint_score += (noise_std - 20) / 20.0
            
            # Extreme skewness or kurtosis indicates non-natural noise
            if abs(noise_skewness) > 2:
                fingerprint_score += (abs(noise_skewness) - 2) / 5.0
            
            if abs(noise_kurtosis) > 5:
                fingerprint_score += (abs(noise_kurtosis) - 5) / 10.0
            
            # High autocorrelation std indicates periodic patterns
            if autocorr_std > 0.1:
                fingerprint_score += (autocorr_std - 0.1) * 2
            
            return min(fingerprint_score, 1.0)
            
        except Exception as e:
            logger.error(f"Fingerprint score calculation failed: {str(e)}")
            return 0.0
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data."""
        try:
            if len(data) < 3:
                return 0.0
            
            mean = np.mean(data)
            std = np.std(data)
            
            if std == 0:
                return 0.0
            
            skewness = np.mean(((data - mean) / std) ** 3)
            return skewness
            
        except Exception:
            return 0.0
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data."""
        try:
            if len(data) < 4:
                return 0.0
            
            mean = np.mean(data)
            std = np.std(data)
            
            if std == 0:
                return 0.0
            
            kurtosis = np.mean(((data - mean) / std) ** 4) - 3  # Excess kurtosis
            return kurtosis
            
        except Exception:
            return 0.0