"""PRNU (Photo Response Non-Uniformity) analyzer for camera sensor fingerprint detection."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from scipy import ndimage, signal
from scipy.fft import fft2, ifft2, fftshift
from scipy.stats import pearsonr

from ...models import DetectionScore, DetectionMethod, ValidationError

logger = logging.getLogger(__name__)


class PRNUAnalyzer:
    """PRNU analyzer for camera sensor fingerprint extraction and analysis."""
    
    def __init__(
        self,
        block_size: int = 64,
        overlap: int = 32,
        correlation_threshold: float = 0.02,
        noise_variance_threshold: float = 0.1
    ):
        """
        Initialize PRNU analyzer.
        
        Args:
            block_size: Size of blocks for local analysis
            overlap: Overlap between blocks
            correlation_threshold: Threshold for cross-correlation detection
            noise_variance_threshold: Threshold for noise variance analysis
        """
        self.block_size = block_size
        self.overlap = overlap
        self.correlation_threshold = correlation_threshold
        self.noise_variance_threshold = noise_variance_threshold
        
        # Validate parameters
        if not 16 <= block_size <= 256:
            raise ValueError(f"Block size must be between 16-256, got {block_size}")
        if not 0 <= overlap < block_size:
            raise ValueError(f"Overlap must be between 0 and block_size, got {overlap}")
        if not 0.0 <= correlation_threshold <= 1.0:
            raise ValueError(f"Correlation threshold must be between 0.0-1.0, got {correlation_threshold}")
    
    def analyze(
        self,
        image_array: np.ndarray,
        reference_prnu: Optional[np.ndarray] = None
    ) -> DetectionScore:
        """
        Perform PRNU analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            reference_prnu: Optional reference PRNU pattern for comparison
            
        Returns:
            DetectionScore with PRNU analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # Convert to grayscale if needed
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
            
            # Ensure float32 for processing
            gray_image = gray_image.astype(np.float32)
            
            # Extract noise residue (PRNU pattern)
            noise_residue = self._extract_noise_residue(gray_image)
            
            # Analyze noise characteristics
            noise_analysis = self._analyze_noise_characteristics(noise_residue)
            
            # Detect inconsistent regions
            inconsistent_regions = self._detect_inconsistent_regions(
                gray_image, noise_residue
            )
            
            # Perform cross-correlation analysis if reference PRNU is provided
            correlation_analysis = None
            if reference_prnu is not None:
                correlation_analysis = self._cross_correlation_analysis(
                    noise_residue, reference_prnu
                )
            
            # Calculate tampering probability based on analysis
            tampering_probability = self._calculate_tampering_probability(
                noise_analysis, inconsistent_regions, correlation_analysis
            )
            
            # Calculate confidence based on analysis quality
            confidence = self._calculate_confidence(
                noise_analysis, len(inconsistent_regions) if inconsistent_regions else 0
            )
            
            processing_time = max(0.0, time.time() - start_time)
            
            return DetectionScore(
                method=DetectionMethod.PRNU_ANALYSIS,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=inconsistent_regions,
                processing_time=processing_time,
                additional_info={
                    "noise_variance": noise_analysis["variance"],
                    "noise_mean": noise_analysis["mean"],
                    "noise_std": noise_analysis["std"],
                    "periodic_score": noise_analysis["periodic_score"],
                    "local_variance_score": noise_analysis["local_variance_score"],
                    "num_inconsistent_regions": len(inconsistent_regions) if inconsistent_regions else 0,
                    "correlation_peak": correlation_analysis["peak"] if correlation_analysis else None,
                    "correlation_confidence": correlation_analysis["confidence"] if correlation_analysis else None,
                    "block_size": self.block_size,
                    "correlation_threshold": self.correlation_threshold
                }
            )
            
        except Exception as e:
            logger.error(f"PRNU analysis failed: {str(e)}")
            processing_time = max(0.0, time.time() - start_time)
            
            return DetectionScore(
                method=DetectionMethod.PRNU_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    "error": str(e),
                    "status": "failed"
                }
            )
    
    def _extract_noise_residue(self, image: np.ndarray) -> np.ndarray:
        """
        Extract noise residue from image using denoising filter.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Noise residue pattern
        """
        try:
            # Apply denoising filter to estimate the image content
            # Using a combination of Gaussian and median filtering
            denoised = cv2.GaussianBlur(image, (5, 5), 1.0)
            denoised = cv2.medianBlur(denoised.astype(np.uint8), 3).astype(np.float32)
            
            # Calculate noise residue
            noise_residue = image - denoised
            
            # Normalize to reduce illumination effects
            noise_residue = self._normalize_noise_residue(noise_residue)
            
            return noise_residue.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Failed to extract noise residue: {str(e)}")
            raise ValidationError(f"Noise residue extraction failed: {str(e)}", "noise_extraction_failed")
    
    def _normalize_noise_residue(self, noise_residue: np.ndarray) -> np.ndarray:
        """
        Normalize noise residue to reduce illumination effects.
        
        Args:
            noise_residue: Raw noise residue
            
        Returns:
            Normalized noise residue
        """
        try:
            # Apply Wiener filter-like normalization
            # Estimate local variance
            kernel = np.ones((5, 5)) / 25
            local_mean = signal.convolve2d(noise_residue, kernel, mode='same', boundary='symm')
            local_variance = signal.convolve2d(
                (noise_residue - local_mean) ** 2, kernel, mode='same', boundary='symm'
            )
            
            # Avoid division by zero
            local_variance = np.maximum(local_variance, 1e-6)
            
            # Normalize
            normalized = noise_residue / np.sqrt(local_variance)
            
            # Clip extreme values
            normalized = np.clip(normalized, -5, 5)
            
            return normalized
            
        except Exception as e:
            logger.warning(f"Normalization failed, using raw residue: {str(e)}")
            return noise_residue
    
    def _analyze_noise_characteristics(self, noise_residue: np.ndarray) -> Dict[str, float]:
        """
        Analyze characteristics of the noise residue.
        
        Args:
            noise_residue: Noise residue pattern
            
        Returns:
            Dictionary with noise characteristics
        """
        try:
            # Basic statistics
            noise_mean = float(np.mean(noise_residue))
            noise_std = float(np.std(noise_residue))
            noise_variance = float(np.var(noise_residue))
            
            # Analyze periodicity in frequency domain
            fft_noise = fft2(noise_residue)
            power_spectrum = np.abs(fft_noise) ** 2
            
            # Calculate periodic score (higher values indicate more periodic patterns)
            # which might suggest tampering or synthetic content
            power_spectrum_shifted = fftshift(power_spectrum)
            center_y, center_x = np.array(power_spectrum_shifted.shape) // 2
            
            # Create radial profile
            y, x = np.ogrid[:power_spectrum_shifted.shape[0], :power_spectrum_shifted.shape[1]]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            
            # Calculate power in different frequency bands
            low_freq_mask = r < min(power_spectrum_shifted.shape) * 0.1
            high_freq_mask = r > min(power_spectrum_shifted.shape) * 0.3
            
            low_freq_power = np.mean(power_spectrum_shifted[low_freq_mask])
            high_freq_power = np.mean(power_spectrum_shifted[high_freq_mask])
            
            # Periodic score based on frequency distribution
            periodic_score = float(low_freq_power / (high_freq_power + 1e-10))
            periodic_score = min(periodic_score / 100.0, 1.0)  # Normalize
            
            # Analyze local variance consistency
            local_variance_score = self._calculate_local_variance_score(noise_residue)
            
            return {
                "mean": noise_mean,
                "std": noise_std,
                "variance": noise_variance,
                "periodic_score": periodic_score,
                "local_variance_score": local_variance_score,
                "low_freq_power": float(low_freq_power),
                "high_freq_power": float(high_freq_power)
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze noise characteristics: {str(e)}")
            return {
                "mean": 0.0,
                "std": 0.0,
                "variance": 0.0,
                "periodic_score": 0.0,
                "local_variance_score": 0.0,
                "low_freq_power": 0.0,
                "high_freq_power": 0.0
            }
    
    def _calculate_local_variance_score(self, noise_residue: np.ndarray) -> float:
        """
        Calculate local variance consistency score.
        
        Args:
            noise_residue: Noise residue pattern
            
        Returns:
            Local variance score (higher = more inconsistent)
        """
        try:
            # Divide image into blocks and calculate variance for each
            h, w = noise_residue.shape
            block_variances = []
            
            for y in range(0, h - self.block_size + 1, self.block_size - self.overlap):
                for x in range(0, w - self.block_size + 1, self.block_size - self.overlap):
                    block = noise_residue[y:y+self.block_size, x:x+self.block_size]
                    block_var = np.var(block)
                    block_variances.append(block_var)
            
            if not block_variances:
                return 0.0
            
            # Calculate coefficient of variation of block variances
            # Higher values indicate more inconsistent noise patterns
            mean_var = np.mean(block_variances)
            std_var = np.std(block_variances)
            
            if mean_var > 0:
                cv = std_var / mean_var
                return min(cv, 1.0)  # Normalize to 0-1
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"Failed to calculate local variance score: {str(e)}")
            return 0.0
    
    def _detect_inconsistent_regions(
        self,
        image: np.ndarray,
        noise_residue: np.ndarray
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Detect regions with inconsistent PRNU patterns.
        
        Args:
            image: Original grayscale image
            noise_residue: Noise residue pattern
            
        Returns:
            List of inconsistent regions with metadata
        """
        try:
            h, w = noise_residue.shape
            inconsistent_regions = []
            
            # Calculate reference noise variance for the entire image
            global_noise_var = np.var(noise_residue)
            
            # Analyze blocks for local inconsistencies
            for y in range(0, h - self.block_size + 1, self.block_size - self.overlap):
                for x in range(0, w - self.block_size + 1, self.block_size - self.overlap):
                    block_noise = noise_residue[y:y+self.block_size, x:x+self.block_size]
                    block_image = image[y:y+self.block_size, x:x+self.block_size]
                    
                    # Calculate local noise characteristics
                    local_noise_var = np.var(block_noise)
                    local_noise_mean = np.mean(block_noise)
                    
                    # Check for significant deviation from global pattern
                    var_ratio = local_noise_var / (global_noise_var + 1e-10)
                    
                    # Check for unusual noise patterns
                    is_inconsistent = False
                    inconsistency_score = 0.0
                    reasons = []
                    
                    # Variance-based detection
                    if var_ratio > 2.0 or var_ratio < 0.5:
                        is_inconsistent = True
                        inconsistency_score += abs(1.0 - var_ratio) * 0.5
                        reasons.append(f"variance_anomaly_{var_ratio:.2f}")
                    
                    # Mean-based detection (should be close to zero for natural noise)
                    if abs(local_noise_mean) > self.noise_variance_threshold:
                        is_inconsistent = True
                        inconsistency_score += abs(local_noise_mean) * 2.0
                        reasons.append(f"mean_anomaly_{local_noise_mean:.3f}")
                    
                    # Frequency domain analysis for this block
                    block_fft = fft2(block_noise)
                    block_power = np.abs(block_fft) ** 2
                    
                    # Check for periodic patterns (might indicate synthetic content)
                    power_std = np.std(block_power)
                    power_mean = np.mean(block_power)
                    if power_mean > 0:
                        power_cv = power_std / power_mean
                        if power_cv > 2.0:  # High variation might indicate tampering
                            is_inconsistent = True
                            inconsistency_score += (power_cv - 2.0) * 0.2
                            reasons.append(f"frequency_anomaly_{power_cv:.2f}")
                    
                    if is_inconsistent and inconsistency_score > 0.1:
                        inconsistent_regions.append({
                            "x": int(x),
                            "y": int(y),
                            "width": int(self.block_size),
                            "height": int(self.block_size),
                            "inconsistency_score": float(min(inconsistency_score, 1.0)),
                            "variance_ratio": float(var_ratio),
                            "noise_mean": float(local_noise_mean),
                            "noise_variance": float(local_noise_var),
                            "reasons": reasons
                        })
            
            # Sort by inconsistency score (highest first)
            inconsistent_regions.sort(key=lambda r: r["inconsistency_score"], reverse=True)
            
            # Limit to top 20 regions to avoid overwhelming output
            return inconsistent_regions[:20] if inconsistent_regions else None
            
        except Exception as e:
            logger.error(f"Failed to detect inconsistent regions: {str(e)}")
            return None
    
    def _cross_correlation_analysis(
        self,
        noise_residue: np.ndarray,
        reference_prnu: np.ndarray
    ) -> Dict[str, float]:
        """
        Perform cross-correlation analysis with reference PRNU.
        
        Args:
            noise_residue: Extracted noise residue
            reference_prnu: Reference PRNU pattern
            
        Returns:
            Cross-correlation analysis results
        """
        try:
            # Resize reference to match current image if needed
            if reference_prnu.shape != noise_residue.shape:
                reference_prnu = cv2.resize(
                    reference_prnu,
                    (noise_residue.shape[1], noise_residue.shape[0]),
                    interpolation=cv2.INTER_LINEAR
                )
            
            # Calculate normalized cross-correlation
            correlation_coeff, p_value = pearsonr(
                noise_residue.flatten(),
                reference_prnu.flatten()
            )
            
            # Calculate peak cross-correlation using FFT
            fft_noise = fft2(noise_residue)
            fft_ref = fft2(reference_prnu)
            
            # Cross-correlation in frequency domain
            cross_corr = ifft2(fft_noise * np.conj(fft_ref))
            cross_corr = np.abs(cross_corr)
            
            # Find peak correlation
            peak_correlation = float(np.max(cross_corr))
            peak_location = np.unravel_index(np.argmax(cross_corr), cross_corr.shape)
            
            # Normalize peak correlation
            peak_normalized = peak_correlation / (np.sqrt(np.sum(noise_residue**2) * np.sum(reference_prnu**2)) + 1e-10)
            
            # Calculate confidence based on correlation strength
            confidence = min(abs(correlation_coeff) * 2.0, 1.0)
            
            return {
                "correlation_coefficient": float(correlation_coeff),
                "p_value": float(p_value) if not np.isnan(p_value) else 1.0,
                "peak": float(peak_normalized),
                "peak_location": [int(peak_location[0]), int(peak_location[1])],
                "confidence": confidence
            }
            
        except Exception as e:
            logger.error(f"Cross-correlation analysis failed: {str(e)}")
            return {
                "correlation_coefficient": 0.0,
                "p_value": 1.0,
                "peak": 0.0,
                "peak_location": [0, 0],
                "confidence": 0.0
            }
    
    def _calculate_tampering_probability(
        self,
        noise_analysis: Dict[str, float],
        inconsistent_regions: Optional[List[Dict[str, Any]]],
        correlation_analysis: Optional[Dict[str, float]]
    ) -> float:
        """
        Calculate overall tampering probability based on all analyses.
        
        Args:
            noise_analysis: Noise characteristics analysis
            inconsistent_regions: List of inconsistent regions
            correlation_analysis: Cross-correlation analysis results
            
        Returns:
            Tampering probability (0.0 to 1.0)
        """
        try:
            tampering_score = 0.0
            
            # Score based on noise characteristics
            periodic_score = noise_analysis.get("periodic_score", 0.0)
            local_variance_score = noise_analysis.get("local_variance_score", 0.0)
            
            # Higher periodic score suggests more artificial patterns
            tampering_score += periodic_score * 0.3
            
            # Higher local variance inconsistency suggests tampering
            tampering_score += local_variance_score * 0.4
            
            # Score based on inconsistent regions
            if inconsistent_regions:
                region_score = min(len(inconsistent_regions) / 10.0, 1.0)  # Normalize
                avg_inconsistency = np.mean([r["inconsistency_score"] for r in inconsistent_regions])
                tampering_score += region_score * avg_inconsistency * 0.4
            
            # Score based on correlation analysis (if available)
            if correlation_analysis:
                # Low correlation with reference suggests different camera/tampering
                corr_coeff = abs(correlation_analysis.get("correlation_coefficient", 0.0))
                if corr_coeff < self.correlation_threshold:
                    tampering_score += (self.correlation_threshold - corr_coeff) * 2.0
            
            # Ensure result is in valid range
            return min(tampering_score, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate tampering probability: {str(e)}")
            return 0.0
    
    def _calculate_confidence(
        self,
        noise_analysis: Dict[str, float],
        num_inconsistent_regions: int
    ) -> float:
        """
        Calculate confidence in the analysis results.
        
        Args:
            noise_analysis: Noise characteristics analysis
            num_inconsistent_regions: Number of inconsistent regions found
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        try:
            confidence = 0.3  # Base confidence
            
            # Higher confidence if we have clear noise patterns
            noise_std = noise_analysis.get("std", 0.0)
            if noise_std > 0.01:  # Sufficient noise for analysis
                confidence += 0.3
            
            # Higher confidence if we found specific inconsistencies
            if num_inconsistent_regions > 0:
                confidence += min(num_inconsistent_regions / 5.0, 0.4)
            
            return min(confidence, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate confidence: {str(e)}")
            return 0.3
    
    def extract_prnu_pattern(self, image_array: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract PRNU pattern from image for use as reference.
        
        Args:
            image_array: Input image array
            
        Returns:
            Extracted PRNU pattern or None if failed
        """
        try:
            # Convert to grayscale if needed
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
            
            gray_image = gray_image.astype(np.float32)
            
            # Extract and return noise residue as PRNU pattern
            return self._extract_noise_residue(gray_image)
            
        except Exception as e:
            logger.error(f"Failed to extract PRNU pattern: {str(e)}")
            return None