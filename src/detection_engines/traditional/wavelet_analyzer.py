"""Wavelet-based noise analyzer for frequency domain tampering detection."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import pywt
from scipy import ndimage, signal
from scipy.fft import fft2, ifft2, fftshift
from scipy.stats import entropy

from ...models import DetectionScore, DetectionMethod, ValidationError

logger = logging.getLogger(__name__)


class WaveletAnalyzer:
    """Wavelet-based analyzer for frequency domain noise analysis and tampering detection."""
    
    def __init__(
        self,
        wavelet: str = 'db4',
        levels: int = 4,
        noise_threshold: float = 0.1,
        consistency_threshold: float = 0.15,
        block_size: int = 64
    ):
        """
        Initialize wavelet analyzer.
        
        Args:
            wavelet: Wavelet type for decomposition (e.g., 'db4', 'haar', 'bior2.2')
            levels: Number of decomposition levels
            noise_threshold: Threshold for noise inconsistency detection
            consistency_threshold: Threshold for frequency band consistency
            block_size: Size of blocks for local analysis
        """
        self.wavelet = wavelet
        self.levels = levels
        self.noise_threshold = noise_threshold
        self.consistency_threshold = consistency_threshold
        self.block_size = block_size
        
        # Validate parameters
        if wavelet not in pywt.wavelist():
            raise ValueError(f"Unsupported wavelet type: {wavelet}")
        if not 1 <= levels <= 6:
            raise ValueError(f"Decomposition levels must be between 1-6, got {levels}")
        if not 0.0 <= noise_threshold <= 1.0:
            raise ValueError(f"Noise threshold must be between 0.0-1.0, got {noise_threshold}")
        if not 16 <= block_size <= 256:
            raise ValueError(f"Block size must be between 16-256, got {block_size}")
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform wavelet-based noise analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with wavelet analysis results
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
            gray_image = gray_image.astype(np.float32) / 255.0
            
            # Perform multi-scale wavelet decomposition
            wavelet_coeffs = self._multi_scale_decomposition(gray_image)
            
            # Analyze noise patterns across frequency bands
            noise_analysis = self._analyze_noise_patterns(wavelet_coeffs)
            
            # Detect inconsistent regions using local wavelet analysis
            inconsistent_regions = self._detect_inconsistent_regions(gray_image)
            
            # Analyze frequency domain characteristics
            frequency_analysis = self._analyze_frequency_characteristics(wavelet_coeffs)
            
            # Calculate tampering probability based on all analyses
            tampering_probability = self._calculate_tampering_probability(
                noise_analysis, frequency_analysis, inconsistent_regions
            )
            
            # Calculate confidence based on analysis quality
            confidence = self._calculate_confidence(
                noise_analysis, frequency_analysis, len(inconsistent_regions) if inconsistent_regions else 0
            )
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.WAVELET_ANALYSIS,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=inconsistent_regions,
                processing_time=processing_time,
                additional_info={
                    "wavelet_type": self.wavelet,
                    "decomposition_levels": self.levels,
                    "noise_entropy": noise_analysis["entropy"],
                    "noise_variance": noise_analysis["variance"],
                    "frequency_consistency": frequency_analysis["consistency_score"],
                    "high_freq_anomaly": frequency_analysis["high_freq_anomaly"],
                    "periodic_artifacts": frequency_analysis["periodic_artifacts"],
                    "num_inconsistent_regions": len(inconsistent_regions) if inconsistent_regions else 0,
                    "block_size": self.block_size,
                    "noise_threshold": self.noise_threshold
                }
            )
            
        except Exception as e:
            logger.error(f"Wavelet analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.WAVELET_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    "error": str(e),
                    "status": "failed"
                }
            )
    
    def _multi_scale_decomposition(self, image: np.ndarray) -> List[Tuple[np.ndarray, ...]]:
        """
        Perform multi-scale wavelet decomposition.
        
        Args:
            image: Input grayscale image (normalized to 0-1)
            
        Returns:
            List of wavelet coefficients for each decomposition level
        """
        try:
            coeffs_list = []
            current_image = image.copy()
            
            for level in range(self.levels):
                # Perform 2D wavelet decomposition
                coeffs = pywt.dwt2(current_image, self.wavelet)
                coeffs_list.append(coeffs)
                
                # Use approximation coefficients for next level
                current_image = coeffs[0]  # LL (approximation) coefficients
            
            return coeffs_list
            
        except Exception as e:
            logger.error(f"Failed to perform wavelet decomposition: {str(e)}")
            raise ValidationError(f"Wavelet decomposition failed: {str(e)}", "decomposition_failed")
    
    def _analyze_noise_patterns(self, wavelet_coeffs: List[Tuple[np.ndarray, ...]]) -> Dict[str, float]:
        """
        Analyze noise patterns across different frequency bands.
        
        Args:
            wavelet_coeffs: List of wavelet coefficients from decomposition
            
        Returns:
            Dictionary with noise pattern analysis results
        """
        try:
            noise_metrics = {
                "entropy": 0.0,
                "variance": 0.0,
                "energy_distribution": [],
                "detail_consistency": 0.0,
                "noise_level_consistency": 0.0
            }
            
            total_entropy = 0.0
            total_variance = 0.0
            energy_ratios = []
            detail_variances = []
            
            for level, coeffs in enumerate(wavelet_coeffs):
                # coeffs = (LL, (LH, HL, HH)) for each level
                approx, (lh, hl, hh) = coeffs
                
                # Analyze detail coefficients (high frequency components)
                detail_coeffs = [lh, hl, hh]
                
                for i, detail in enumerate(detail_coeffs):
                    # Calculate entropy (measure of randomness/noise)
                    # Higher entropy in detail coefficients might indicate tampering
                    hist, _ = np.histogram(detail.flatten(), bins=50, density=True)
                    hist = hist[hist > 0]  # Remove zero bins
                    if len(hist) > 0:
                        coeff_entropy = entropy(hist)
                        total_entropy += coeff_entropy
                    
                    # Calculate variance
                    coeff_variance = np.var(detail)
                    total_variance += coeff_variance
                    detail_variances.append(coeff_variance)
                    
                    # Calculate energy ratio between approximation and detail
                    approx_energy = np.sum(approx ** 2)
                    detail_energy = np.sum(detail ** 2)
                    if approx_energy > 0:
                        energy_ratio = detail_energy / approx_energy
                        energy_ratios.append(energy_ratio)
            
            # Normalize metrics
            noise_metrics["entropy"] = total_entropy / (self.levels * 3)  # 3 detail coefficients per level
            noise_metrics["variance"] = total_variance / (self.levels * 3)
            noise_metrics["energy_distribution"] = energy_ratios
            
            # Calculate consistency across detail coefficients
            if len(detail_variances) > 1:
                variance_std = np.std(detail_variances)
                variance_mean = np.mean(detail_variances)
                if variance_mean > 0:
                    noise_metrics["detail_consistency"] = variance_std / variance_mean
                else:
                    noise_metrics["detail_consistency"] = 0.0
            
            # Calculate noise level consistency across frequency bands
            if len(energy_ratios) > 1:
                energy_std = np.std(energy_ratios)
                energy_mean = np.mean(energy_ratios)
                if energy_mean > 0:
                    noise_metrics["noise_level_consistency"] = energy_std / energy_mean
                else:
                    noise_metrics["noise_level_consistency"] = 0.0
            
            return noise_metrics
            
        except Exception as e:
            logger.error(f"Failed to analyze noise patterns: {str(e)}")
            return {
                "entropy": 0.0,
                "variance": 0.0,
                "energy_distribution": [],
                "detail_consistency": 0.0,
                "noise_level_consistency": 0.0
            }
    
    def _detect_inconsistent_regions(self, image: np.ndarray) -> Optional[List[Dict[str, Any]]]:
        """
        Detect regions with inconsistent wavelet noise patterns using local analysis.
        
        Args:
            image: Input grayscale image (normalized to 0-1)
            
        Returns:
            List of inconsistent regions with metadata
        """
        try:
            h, w = image.shape
            inconsistent_regions = []
            
            # Calculate global wavelet statistics for reference
            global_coeffs = pywt.dwt2(image, self.wavelet)
            global_detail_stats = self._calculate_detail_statistics(global_coeffs)
            
            # Analyze blocks for local inconsistencies
            for y in range(0, h - self.block_size + 1, self.block_size // 2):
                for x in range(0, w - self.block_size + 1, self.block_size // 2):
                    block = image[y:y+self.block_size, x:x+self.block_size]
                    
                    # Skip blocks that are too small
                    if block.shape[0] < self.block_size or block.shape[1] < self.block_size:
                        continue
                    
                    # Perform local wavelet decomposition
                    try:
                        local_coeffs = pywt.dwt2(block, self.wavelet)
                        local_detail_stats = self._calculate_detail_statistics(local_coeffs)
                        
                        # Compare local statistics with global reference
                        inconsistency_score, reasons = self._compare_wavelet_statistics(
                            local_detail_stats, global_detail_stats
                        )
                        
                        if inconsistency_score > self.consistency_threshold:
                            inconsistent_regions.append({
                                "x": int(x),
                                "y": int(y),
                                "width": int(self.block_size),
                                "height": int(self.block_size),
                                "inconsistency_score": float(min(inconsistency_score, 1.0)),
                                "local_entropy": float(local_detail_stats["entropy"]),
                                "local_variance": float(local_detail_stats["variance"]),
                                "energy_ratio": float(local_detail_stats["energy_ratio"]),
                                "reasons": reasons
                            })
                    
                    except Exception as e:
                        logger.debug(f"Failed to analyze block at ({x}, {y}): {str(e)}")
                        continue
            
            # Sort by inconsistency score (highest first)
            inconsistent_regions.sort(key=lambda r: r["inconsistency_score"], reverse=True)
            
            # Limit to top 15 regions to avoid overwhelming output
            return inconsistent_regions[:15] if inconsistent_regions else None
            
        except Exception as e:
            logger.error(f"Failed to detect inconsistent regions: {str(e)}")
            return None
    
    def _calculate_detail_statistics(self, coeffs: Tuple[np.ndarray, ...]) -> Dict[str, float]:
        """
        Calculate statistics for detail coefficients.
        
        Args:
            coeffs: Wavelet coefficients (LL, (LH, HL, HH))
            
        Returns:
            Dictionary with detail coefficient statistics
        """
        try:
            approx, (lh, hl, hh) = coeffs
            
            # Combine all detail coefficients
            all_details = np.concatenate([lh.flatten(), hl.flatten(), hh.flatten()])
            
            # Calculate statistics
            detail_entropy = 0.0
            hist, _ = np.histogram(all_details, bins=30, density=True)
            hist = hist[hist > 0]
            if len(hist) > 0:
                detail_entropy = entropy(hist)
            
            detail_variance = np.var(all_details)
            detail_mean = np.mean(np.abs(all_details))
            
            # Calculate energy ratio
            approx_energy = np.sum(approx ** 2)
            detail_energy = np.sum(all_details ** 2)
            energy_ratio = detail_energy / (approx_energy + 1e-10)
            
            return {
                "entropy": detail_entropy,
                "variance": detail_variance,
                "mean": detail_mean,
                "energy_ratio": energy_ratio
            }
            
        except Exception as e:
            logger.error(f"Failed to calculate detail statistics: {str(e)}")
            return {
                "entropy": 0.0,
                "variance": 0.0,
                "mean": 0.0,
                "energy_ratio": 0.0
            }
    
    def _compare_wavelet_statistics(
        self,
        local_stats: Dict[str, float],
        global_stats: Dict[str, float]
    ) -> Tuple[float, List[str]]:
        """
        Compare local wavelet statistics with global reference.
        
        Args:
            local_stats: Local block statistics
            global_stats: Global image statistics
            
        Returns:
            Tuple of (inconsistency_score, reasons)
        """
        try:
            inconsistency_score = 0.0
            reasons = []
            
            # Compare entropy (randomness)
            entropy_ratio = local_stats["entropy"] / (global_stats["entropy"] + 1e-10)
            if entropy_ratio > 1.5 or entropy_ratio < 0.5:
                inconsistency_score += abs(1.0 - entropy_ratio) * 0.3
                reasons.append(f"entropy_anomaly_{entropy_ratio:.2f}")
            
            # Compare variance (noise level)
            variance_ratio = local_stats["variance"] / (global_stats["variance"] + 1e-10)
            if variance_ratio > 2.0 or variance_ratio < 0.3:
                inconsistency_score += abs(1.0 - variance_ratio) * 0.4
                reasons.append(f"variance_anomaly_{variance_ratio:.2f}")
            
            # Compare energy ratio (frequency distribution)
            energy_diff = abs(local_stats["energy_ratio"] - global_stats["energy_ratio"])
            if energy_diff > 0.1:
                inconsistency_score += energy_diff * 2.0
                reasons.append(f"energy_anomaly_{energy_diff:.3f}")
            
            # Compare mean absolute value
            mean_ratio = local_stats["mean"] / (global_stats["mean"] + 1e-10)
            if mean_ratio > 1.8 or mean_ratio < 0.4:
                inconsistency_score += abs(1.0 - mean_ratio) * 0.3
                reasons.append(f"mean_anomaly_{mean_ratio:.2f}")
            
            return min(inconsistency_score, 1.0), reasons
            
        except Exception as e:
            logger.error(f"Failed to compare wavelet statistics: {str(e)}")
            return 0.0, []
    
    def _analyze_frequency_characteristics(self, wavelet_coeffs: List[Tuple[np.ndarray, ...]]) -> Dict[str, float]:
        """
        Analyze frequency domain characteristics from wavelet decomposition.
        
        Args:
            wavelet_coeffs: List of wavelet coefficients from decomposition
            
        Returns:
            Dictionary with frequency analysis results
        """
        try:
            frequency_metrics = {
                "consistency_score": 0.0,
                "high_freq_anomaly": 0.0,
                "periodic_artifacts": 0.0,
                "spectral_entropy": 0.0
            }
            
            # Analyze consistency across frequency bands
            band_energies = []
            spectral_entropies = []
            
            for level, coeffs in enumerate(wavelet_coeffs):
                approx, (lh, hl, hh) = coeffs
                
                # Calculate energy in each frequency band
                lh_energy = np.sum(lh ** 2)
                hl_energy = np.sum(hl ** 2)
                hh_energy = np.sum(hh ** 2)
                
                band_energies.extend([lh_energy, hl_energy, hh_energy])
                
                # Calculate spectral entropy for each detail coefficient
                for detail in [lh, hl, hh]:
                    # Convert to frequency domain for spectral analysis
                    fft_detail = fft2(detail)
                    power_spectrum = np.abs(fft_detail) ** 2
                    
                    # Calculate spectral entropy
                    power_spectrum_flat = power_spectrum.flatten()
                    power_spectrum_flat = power_spectrum_flat[power_spectrum_flat > 0]
                    if len(power_spectrum_flat) > 0:
                        power_spectrum_norm = power_spectrum_flat / np.sum(power_spectrum_flat)
                        spectral_entropy = entropy(power_spectrum_norm)
                        spectral_entropies.append(spectral_entropy)
            
            # Calculate consistency score
            if len(band_energies) > 1:
                energy_std = np.std(band_energies)
                energy_mean = np.mean(band_energies)
                if energy_mean > 0:
                    consistency_cv = energy_std / energy_mean
                    frequency_metrics["consistency_score"] = min(consistency_cv, 1.0)
            
            # Analyze high frequency anomalies
            if len(wavelet_coeffs) > 0:
                # Focus on highest frequency components (first level)
                first_level = wavelet_coeffs[0]
                _, (lh, hl, hh) = first_level
                
                # Calculate high frequency energy ratio
                total_energy = np.sum(lh ** 2) + np.sum(hl ** 2) + np.sum(hh ** 2)
                image_energy = np.sum(first_level[0] ** 2)  # Approximation energy
                
                if image_energy > 0:
                    hf_ratio = total_energy / image_energy
                    # Normalize and detect anomalies
                    frequency_metrics["high_freq_anomaly"] = min(hf_ratio / 0.1, 1.0)
            
            # Detect periodic artifacts
            frequency_metrics["periodic_artifacts"] = self._detect_periodic_artifacts(wavelet_coeffs)
            
            # Average spectral entropy
            if spectral_entropies:
                frequency_metrics["spectral_entropy"] = np.mean(spectral_entropies)
            
            return frequency_metrics
            
        except Exception as e:
            logger.error(f"Failed to analyze frequency characteristics: {str(e)}")
            return {
                "consistency_score": 0.0,
                "high_freq_anomaly": 0.0,
                "periodic_artifacts": 0.0,
                "spectral_entropy": 0.0
            }
    
    def _detect_periodic_artifacts(self, wavelet_coeffs: List[Tuple[np.ndarray, ...]]) -> float:
        """
        Detect periodic artifacts that might indicate resampling or synthetic content.
        
        Args:
            wavelet_coeffs: List of wavelet coefficients from decomposition
            
        Returns:
            Periodic artifacts score (0.0 to 1.0)
        """
        try:
            periodic_scores = []
            
            for level, coeffs in enumerate(wavelet_coeffs):
                _, (lh, hl, hh) = coeffs
                
                for detail in [lh, hl, hh]:
                    # Apply FFT to detect periodic patterns
                    fft_detail = fft2(detail)
                    power_spectrum = np.abs(fft_detail) ** 2
                    
                    # Shift zero frequency to center
                    power_spectrum_shifted = fftshift(power_spectrum)
                    
                    # Calculate radial profile to detect periodic peaks
                    center_y, center_x = np.array(power_spectrum_shifted.shape) // 2
                    y, x = np.ogrid[:power_spectrum_shifted.shape[0], :power_spectrum_shifted.shape[1]]
                    r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    
                    # Create radial bins
                    max_radius = min(center_x, center_y)
                    radial_bins = np.linspace(0, max_radius, 20)
                    radial_profile = []
                    
                    for i in range(len(radial_bins) - 1):
                        mask = (r >= radial_bins[i]) & (r < radial_bins[i + 1])
                        if np.any(mask):
                            radial_profile.append(np.mean(power_spectrum_shifted[mask]))
                    
                    if len(radial_profile) > 3:
                        # Look for periodic peaks in radial profile
                        radial_profile = np.array(radial_profile)
                        
                        # Calculate autocorrelation to detect periodicity
                        autocorr = np.correlate(radial_profile, radial_profile, mode='full')
                        autocorr = autocorr[len(autocorr)//2:]
                        
                        # Normalize autocorrelation
                        if autocorr[0] > 0:
                            autocorr = autocorr / autocorr[0]
                            
                            # Find peaks in autocorrelation (excluding the first peak at lag 0)
                            if len(autocorr) > 3:
                                peaks = []
                                for i in range(2, len(autocorr) - 1):
                                    if autocorr[i] > autocorr[i-1] and autocorr[i] > autocorr[i+1]:
                                        peaks.append(autocorr[i])
                                
                                if peaks:
                                    max_peak = max(peaks)
                                    periodic_scores.append(max_peak)
            
            # Return average periodic score
            if periodic_scores:
                return min(np.mean(periodic_scores), 1.0)
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"Failed to detect periodic artifacts: {str(e)}")
            return 0.0
    
    def _calculate_tampering_probability(
        self,
        noise_analysis: Dict[str, float],
        frequency_analysis: Dict[str, float],
        inconsistent_regions: Optional[List[Dict[str, Any]]]
    ) -> float:
        """
        Calculate overall tampering probability based on all wavelet analyses.
        
        Args:
            noise_analysis: Noise pattern analysis results
            frequency_analysis: Frequency domain analysis results
            inconsistent_regions: List of inconsistent regions
            
        Returns:
            Tampering probability (0.0 to 1.0)
        """
        try:
            tampering_score = 0.0
            
            # Score based on noise pattern inconsistencies
            detail_consistency = noise_analysis.get("detail_consistency", 0.0)
            noise_level_consistency = noise_analysis.get("noise_level_consistency", 0.0)
            
            # Higher inconsistency suggests tampering
            tampering_score += detail_consistency * 0.25
            tampering_score += noise_level_consistency * 0.25
            
            # Score based on frequency domain anomalies
            freq_consistency = frequency_analysis.get("consistency_score", 0.0)
            high_freq_anomaly = frequency_analysis.get("high_freq_anomaly", 0.0)
            periodic_artifacts = frequency_analysis.get("periodic_artifacts", 0.0)
            
            tampering_score += freq_consistency * 0.2
            tampering_score += high_freq_anomaly * 0.15
            tampering_score += periodic_artifacts * 0.1
            
            # Score based on inconsistent regions
            if inconsistent_regions:
                region_score = min(len(inconsistent_regions) / 8.0, 1.0)  # Normalize
                avg_inconsistency = np.mean([r["inconsistency_score"] for r in inconsistent_regions])
                tampering_score += region_score * avg_inconsistency * 0.3
            
            # Ensure result is in valid range
            return min(tampering_score, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate tampering probability: {str(e)}")
            return 0.0
    
    def _calculate_confidence(
        self,
        noise_analysis: Dict[str, float],
        frequency_analysis: Dict[str, float],
        num_inconsistent_regions: int
    ) -> float:
        """
        Calculate confidence in the wavelet analysis results.
        
        Args:
            noise_analysis: Noise pattern analysis results
            frequency_analysis: Frequency domain analysis results
            num_inconsistent_regions: Number of inconsistent regions found
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        try:
            confidence = 0.4  # Base confidence
            
            # Higher confidence if we have sufficient noise for analysis
            noise_variance = noise_analysis.get("variance", 0.0)
            if noise_variance > 0.001:  # Sufficient noise for reliable analysis
                confidence += 0.2
            
            # Higher confidence if frequency analysis is reliable
            spectral_entropy = frequency_analysis.get("spectral_entropy", 0.0)
            if spectral_entropy > 1.0:  # Good spectral diversity
                confidence += 0.2
            
            # Higher confidence if we found specific inconsistencies
            if num_inconsistent_regions > 0:
                confidence += min(num_inconsistent_regions / 6.0, 0.2)
            
            return min(confidence, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate confidence: {str(e)}")
            return 0.4