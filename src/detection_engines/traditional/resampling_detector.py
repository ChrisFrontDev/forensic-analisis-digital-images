"""Resampling detection using FFT and Radon transform analysis."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from scipy import ndimage
from scipy.fft import fft2, fftshift, fftfreq
from scipy.stats import entropy
from skimage.transform import radon

from ...models import DetectionScore, DetectionMethod, ValidationError

logger = logging.getLogger(__name__)


class ResamplingDetector:
    """Resampling detector using FFT and Radon transform analysis."""
    
    def __init__(
        self,
        fft_threshold: float = 0.1,
        radon_threshold: float = 0.15,
        periodic_threshold: float = 0.2,
        min_peak_distance: int = 10
    ):
        """
        Initialize resampling detector.
        
        Args:
            fft_threshold: Threshold for FFT-based periodic pattern detection
            radon_threshold: Threshold for Radon transform detection
            periodic_threshold: Threshold for periodic artifact detection
            min_peak_distance: Minimum distance between peaks in frequency analysis
        """
        self.fft_threshold = fft_threshold
        self.radon_threshold = radon_threshold
        self.periodic_threshold = periodic_threshold
        self.min_peak_distance = min_peak_distance
        
        # Validate parameters
        if not 0.0 <= fft_threshold <= 1.0:
            raise ValueError(f"FFT threshold must be between 0.0-1.0, got {fft_threshold}")
        if not 0.0 <= radon_threshold <= 1.0:
            raise ValueError(f"Radon threshold must be between 0.0-1.0, got {radon_threshold}")
        if not 0.0 <= periodic_threshold <= 1.0:
            raise ValueError(f"Periodic threshold must be between 0.0-1.0, got {periodic_threshold}")
        if min_peak_distance < 1:
            raise ValueError(f"Min peak distance must be >= 1, got {min_peak_distance}")
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform resampling detection analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with resampling analysis results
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
            
            # Perform FFT-based periodic pattern detection
            fft_analysis = self._fft_periodic_detection(gray_image)
            
            # Perform Radon transform analysis for rotation/scaling artifacts
            radon_analysis = self._radon_transform_analysis(gray_image)
            
            # Detect resampling artifacts in frequency domain
            frequency_analysis = self._frequency_domain_analysis(gray_image)
            
            # Detect interpolation artifacts
            interpolation_analysis = self._interpolation_artifact_detection(gray_image)
            
            # Calculate tampering probability
            tampering_probability = self._calculate_tampering_probability(
                fft_analysis, radon_analysis, frequency_analysis, interpolation_analysis
            )
            
            # Calculate confidence
            confidence = self._calculate_confidence(
                fft_analysis, radon_analysis, frequency_analysis
            )
            
            # Identify suspicious regions
            detected_regions = self._identify_resampling_regions(
                gray_image, fft_analysis, radon_analysis
            )
            
            processing_time = max(0.0, time.time() - start_time)
            
            return DetectionScore(
                method=DetectionMethod.RESAMPLING_DETECTION,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=detected_regions,
                processing_time=processing_time,
                additional_info={
                    "fft_periodic_score": fft_analysis["periodic_score"],
                    "fft_peak_count": fft_analysis["peak_count"],
                    "fft_dominant_frequencies": fft_analysis["dominant_frequencies"],
                    "radon_rotation_score": radon_analysis["rotation_score"],
                    "radon_scaling_score": radon_analysis["scaling_score"],
                    "radon_detected_angles": radon_analysis["detected_angles"],
                    "frequency_entropy": frequency_analysis["entropy"],
                    "frequency_regularity": frequency_analysis["regularity_score"],
                    "interpolation_score": interpolation_analysis["interpolation_score"],
                    "interpolation_patterns": interpolation_analysis["detected_patterns"],
                    "thresholds": {
                        "fft_threshold": self.fft_threshold,
                        "radon_threshold": self.radon_threshold,
                        "periodic_threshold": self.periodic_threshold
                    }
                }
            )
            
        except Exception as e:
            logger.error(f"Resampling detection failed: {str(e)}")
            processing_time = max(0.0, time.time() - start_time)
            
            return DetectionScore(
                method=DetectionMethod.RESAMPLING_DETECTION,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    "error": str(e),
                    "status": "failed"
                }
            )
    
    def _fft_periodic_detection(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect periodic patterns using FFT analysis.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Dictionary with FFT analysis results
        """
        try:
            # Apply FFT to the image
            fft_image = fft2(image)
            fft_magnitude = np.abs(fft_image)
            fft_shifted = fftshift(fft_magnitude)
            
            # Convert to log scale for better visualization
            fft_log = np.log(fft_shifted + 1)
            
            # Calculate power spectrum
            power_spectrum = fft_magnitude ** 2
            power_spectrum_shifted = fftshift(power_spectrum)
            
            # Find peaks in frequency domain
            peaks = self._find_frequency_peaks(power_spectrum_shifted)
            
            # Calculate periodic score based on peak distribution
            periodic_score = self._calculate_periodic_score(power_spectrum_shifted, peaks)
            
            # Identify dominant frequencies
            dominant_frequencies = self._identify_dominant_frequencies(
                power_spectrum_shifted, peaks
            )
            
            # Detect regular grid patterns (common in resampling)
            grid_score = self._detect_grid_patterns(fft_log)
            
            return {
                "periodic_score": periodic_score,
                "peak_count": len(peaks),
                "dominant_frequencies": dominant_frequencies,
                "grid_score": grid_score,
                "fft_magnitude": fft_magnitude,
                "power_spectrum": power_spectrum
            }
            
        except Exception as e:
            logger.error(f"FFT periodic detection failed: {str(e)}")
            return {
                "periodic_score": 0.0,
                "peak_count": 0,
                "dominant_frequencies": [],
                "grid_score": 0.0,
                "fft_magnitude": None,
                "power_spectrum": None
            }
    
    def _radon_transform_analysis(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Perform Radon transform analysis for rotation and scaling artifacts.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Dictionary with Radon transform analysis results
        """
        try:
            # Validate image dimensions for Radon transform
            if image.shape[0] < 10 or image.shape[1] < 10:
                logger.warning(f"Image too small for Radon analysis: {image.shape}")
                return {
                    "rotation_score": 0.0,
                    "scaling_score": 0.0,
                    "detected_angles": [],
                    "radon_score": 0.0,
                    "radon_transform": None
                }
            
            # Apply Radon transform for multiple angles
            angles = np.arange(0, 180, 1)  # 1-degree steps
            radon_transform = radon(image, theta=angles, circle=True)
            
            # Validate radon transform dimensions
            if radon_transform.shape[1] != len(angles):
                logger.warning(f"Radon transform dimension mismatch: {radon_transform.shape} vs {len(angles)} angles")
                # Adjust angles to match radon transform
                angles = angles[:radon_transform.shape[1]]
            
            # Analyze the Radon transform for periodic patterns
            rotation_score = self._analyze_radon_rotation(radon_transform, angles)
            scaling_score = self._analyze_radon_scaling(radon_transform)
            
            # Detect specific rotation angles
            detected_angles = self._detect_rotation_angles(radon_transform, angles)
            
            # Calculate overall Radon-based resampling score
            radon_score = max(rotation_score, scaling_score)
            
            return {
                "rotation_score": rotation_score,
                "scaling_score": scaling_score,
                "detected_angles": detected_angles,
                "radon_score": radon_score,
                "radon_transform": radon_transform
            }
            
        except Exception as e:
            logger.error(f"Radon transform analysis failed: {str(e)}")
            return {
                "rotation_score": 0.0,
                "scaling_score": 0.0,
                "detected_angles": [],
                "radon_score": 0.0,
                "radon_transform": None
            }
    
    def _frequency_domain_analysis(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze frequency domain characteristics for resampling artifacts.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Dictionary with frequency domain analysis results
        """
        try:
            # Calculate 2D FFT
            fft_image = fft2(image)
            power_spectrum = np.abs(fft_image) ** 2
            
            # Calculate frequency entropy
            # Lower entropy might indicate artificial patterns
            power_normalized = power_spectrum / np.sum(power_spectrum)
            freq_entropy = entropy(power_normalized.flatten())
            
            # Analyze frequency regularity
            regularity_score = self._calculate_frequency_regularity(power_spectrum)
            
            # Detect aliasing artifacts
            aliasing_score = self._detect_aliasing_artifacts(power_spectrum)
            
            # Analyze high-frequency content
            high_freq_score = self._analyze_high_frequency_content(power_spectrum)
            
            return {
                "entropy": freq_entropy,
                "regularity_score": regularity_score,
                "aliasing_score": aliasing_score,
                "high_freq_score": high_freq_score
            }
            
        except Exception as e:
            logger.error(f"Frequency domain analysis failed: {str(e)}")
            return {
                "entropy": 0.0,
                "regularity_score": 0.0,
                "aliasing_score": 0.0,
                "high_freq_score": 0.0
            }
    
    def _interpolation_artifact_detection(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect interpolation artifacts from resampling operations.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Dictionary with interpolation artifact analysis
        """
        try:
            # Calculate second derivatives to detect interpolation smoothing
            laplacian = cv2.Laplacian(image.astype(np.uint8), cv2.CV_64F).astype(np.float32)
            
            # Analyze local variance patterns
            variance_map = self._calculate_local_variance(image)
            
            # Detect linear interpolation patterns
            linear_patterns = self._detect_linear_interpolation(image)
            
            # Calculate interpolation score
            interpolation_score = self._calculate_interpolation_score(
                laplacian, variance_map, linear_patterns
            )
            
            return {
                "interpolation_score": interpolation_score,
                "detected_patterns": linear_patterns,
                "variance_consistency": np.std(variance_map),
                "laplacian_energy": np.mean(np.abs(laplacian))
            }
            
        except Exception as e:
            logger.error(f"Interpolation artifact detection failed: {str(e)}")
            return {
                "interpolation_score": 0.0,
                "detected_patterns": [],
                "variance_consistency": 0.0,
                "laplacian_energy": 0.0
            }
    
    def _find_frequency_peaks(self, power_spectrum: np.ndarray) -> List[Tuple[int, int]]:
        """Find peaks in the frequency domain."""
        try:
            # Threshold for peak detection
            threshold = np.mean(power_spectrum) + 2 * np.std(power_spectrum)
            
            # Find local maxima
            peaks = []
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            for y in range(self.min_peak_distance, h - self.min_peak_distance):
                for x in range(self.min_peak_distance, w - self.min_peak_distance):
                    if power_spectrum[y, x] > threshold:
                        # Check if it's a local maximum
                        local_region = power_spectrum[
                            y-self.min_peak_distance:y+self.min_peak_distance+1,
                            x-self.min_peak_distance:x+self.min_peak_distance+1
                        ]
                        if power_spectrum[y, x] == np.max(local_region):
                            # Skip DC component (center)
                            if abs(y - center_y) > 5 or abs(x - center_x) > 5:
                                peaks.append((y, x))
            
            return peaks
            
        except Exception as e:
            logger.error(f"Peak finding failed: {str(e)}")
            return []
    
    def _calculate_periodic_score(
        self, 
        power_spectrum: np.ndarray, 
        peaks: List[Tuple[int, int]]
    ) -> float:
        """Calculate periodic pattern score based on peak distribution."""
        try:
            if not peaks:
                return 0.0
            
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Calculate distances from center for all peaks
            distances = []
            for y, x in peaks:
                dist = np.sqrt((y - center_y)**2 + (x - center_x)**2)
                distances.append(dist)
            
            if len(distances) < 2:
                return 0.0
            
            # Look for regular spacing in distances (indicates periodic patterns)
            distances = sorted(distances)
            spacings = [distances[i+1] - distances[i] for i in range(len(distances)-1)]
            
            # Calculate coefficient of variation for spacings
            if len(spacings) > 0:
                mean_spacing = np.mean(spacings)
                std_spacing = np.std(spacings)
                if mean_spacing > 0:
                    cv = std_spacing / mean_spacing
                    # Lower CV indicates more regular spacing (more periodic)
                    periodic_score = max(0.0, 1.0 - cv)
                    return min(periodic_score, 1.0)
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Periodic score calculation failed: {str(e)}")
            return 0.0
    
    def _identify_dominant_frequencies(
        self, 
        power_spectrum: np.ndarray, 
        peaks: List[Tuple[int, int]]
    ) -> List[Dict[str, float]]:
        """Identify dominant frequencies from peaks."""
        try:
            if not peaks:
                return []
            
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Calculate frequency information for each peak
            dominant_freqs = []
            for y, x in peaks:
                # Calculate frequency coordinates
                freq_y = (y - center_y) / h
                freq_x = (x - center_x) / w
                
                # Calculate magnitude and phase
                magnitude = float(power_spectrum[y, x])
                frequency = np.sqrt(freq_y**2 + freq_x**2)
                angle = np.arctan2(freq_y, freq_x) * 180 / np.pi
                
                dominant_freqs.append({
                    "frequency": frequency,
                    "magnitude": magnitude,
                    "angle": angle,
                    "position": [int(y), int(x)]
                })
            
            # Sort by magnitude (strongest first)
            dominant_freqs.sort(key=lambda x: x["magnitude"], reverse=True)
            
            # Return top 10 frequencies
            return dominant_freqs[:10]
            
        except Exception as e:
            logger.error(f"Dominant frequency identification failed: {str(e)}")
            return []
    
    def _detect_grid_patterns(self, fft_log: np.ndarray) -> float:
        """Detect regular grid patterns in FFT that indicate resampling."""
        try:
            # Look for regular patterns in the FFT
            # Grid patterns appear as regular spacing in frequency domain
            
            # Calculate autocorrelation of the FFT magnitude
            fft_normalized = (fft_log - np.mean(fft_log)) / np.std(fft_log)
            
            # Use smaller region around center for efficiency
            h, w = fft_normalized.shape
            center_h, center_w = h // 2, w // 2
            region_size = min(64, min(h, w) // 4)
            
            region = fft_normalized[
                center_h-region_size:center_h+region_size,
                center_w-region_size:center_w+region_size
            ]
            
            # Calculate 2D autocorrelation
            autocorr = np.real(fft2(np.abs(fft2(region))**2))
            autocorr = fftshift(autocorr)
            
            # Look for peaks in autocorrelation (indicates regularity)
            autocorr_normalized = autocorr / np.max(autocorr)
            
            # Count significant peaks (excluding center)
            threshold = 0.3
            center_ac = autocorr_normalized.shape[0] // 2
            peak_count = 0
            
            for i in range(autocorr_normalized.shape[0]):
                for j in range(autocorr_normalized.shape[1]):
                    if (abs(i - center_ac) > 3 or abs(j - center_ac) > 3):
                        if autocorr_normalized[i, j] > threshold:
                            peak_count += 1
            
            # Normalize peak count to score
            grid_score = min(peak_count / 20.0, 1.0)
            return grid_score
            
        except Exception as e:
            logger.error(f"Grid pattern detection failed: {str(e)}")
            return 0.0
    
    def _custom_radon_transform(self, image: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """
        Custom Radon transform implementation using available libraries.
        
        Args:
            image: Input grayscale image
            angles: Array of angles in degrees
            
        Returns:
            Radon transform array
        """
        try:
            h, w = image.shape
            diagonal = int(np.ceil(np.sqrt(h**2 + w**2)))
            
            # Initialize output array
            radon_image = np.zeros((len(angles), diagonal))
            
            # Center coordinates
            center_x, center_y = w // 2, h // 2
            
            for i, angle in enumerate(angles):
                # Convert angle to radians
                theta = np.deg2rad(angle)
                cos_theta = np.cos(theta)
                sin_theta = np.sin(theta)
                
                # For each position along the projection line
                for j in range(diagonal):
                    # Calculate the position along the projection line
                    t = j - diagonal // 2
                    
                    # Initialize sum for this projection
                    projection_sum = 0.0
                    count = 0
                    
                    # Sample points perpendicular to the projection line
                    for s in range(-min(h, w) // 2, min(h, w) // 2):
                        # Calculate pixel coordinates
                        x = center_x + t * cos_theta - s * sin_theta
                        y = center_y + t * sin_theta + s * cos_theta
                        
                        # Check if coordinates are within image bounds
                        if 0 <= x < w and 0 <= y < h:
                            # Use bilinear interpolation
                            x_floor, y_floor = int(x), int(y)
                            x_ceil, y_ceil = min(x_floor + 1, w - 1), min(y_floor + 1, h - 1)
                            
                            # Interpolation weights
                            wx = x - x_floor
                            wy = y - y_floor
                            
                            # Bilinear interpolation
                            val = (image[y_floor, x_floor] * (1 - wx) * (1 - wy) +
                                   image[y_floor, x_ceil] * wx * (1 - wy) +
                                   image[y_ceil, x_floor] * (1 - wx) * wy +
                                   image[y_ceil, x_ceil] * wx * wy)
                            
                            projection_sum += val
                            count += 1
                    
                    # Store the average value for this projection
                    if count > 0:
                        radon_image[i, j] = projection_sum / count
            
            return radon_image
            
        except Exception as e:
            logger.error(f"Custom Radon transform failed: {str(e)}")
            # Return a simple fallback
            return np.zeros((len(angles), min(image.shape)))

    def _analyze_radon_rotation(
        self, 
        radon_transform: np.ndarray, 
        angles: np.ndarray
    ) -> float:
        """Analyze Radon transform for rotation artifacts."""
        try:
            # Look for periodic patterns in the Radon transform
            # Rotation artifacts appear as regular patterns across angles
            
            # Calculate variance across angles for each projection
            angle_variance = np.var(radon_transform, axis=1)
            
            # Look for peaks in angle variance (indicates rotation artifacts)
            variance_mean = np.mean(angle_variance)
            variance_std = np.std(angle_variance)
            
            if variance_std > 0:
                # Normalize variance and look for outliers
                normalized_variance = (angle_variance - variance_mean) / variance_std
                rotation_score = np.mean(normalized_variance[normalized_variance > 2])
                return min(max(rotation_score / 5.0, 0.0), 1.0)
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Radon rotation analysis failed: {str(e)}")
            return 0.0
    
    def _analyze_radon_scaling(self, radon_transform: np.ndarray) -> float:
        """Analyze Radon transform for scaling artifacts."""
        try:
            # Scaling artifacts appear as changes in projection width
            # Calculate the "width" of each projection
            
            projection_widths = []
            for i in range(radon_transform.shape[0]):
                projection = radon_transform[i, :]
                # Calculate effective width using second moment
                x = np.arange(len(projection))
                total = np.sum(projection)
                if total > 0:
                    mean_x = np.sum(x * projection) / total
                    width = np.sqrt(np.sum((x - mean_x)**2 * projection) / total)
                    projection_widths.append(width)
            
            if len(projection_widths) > 1:
                # Look for systematic variations in width
                width_variation = np.std(projection_widths) / np.mean(projection_widths)
                scaling_score = min(width_variation * 2.0, 1.0)
                return scaling_score
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Radon scaling analysis failed: {str(e)}")
            return 0.0
    
    def _detect_rotation_angles(
        self, 
        radon_transform: np.ndarray, 
        angles: np.ndarray
    ) -> List[float]:
        """Detect specific rotation angles from Radon transform."""
        try:
            # Calculate energy for each angle
            angle_energies = np.sum(radon_transform**2, axis=1)
            
            # Ensure dimensions match to prevent index errors
            min_length = min(len(angle_energies), len(angles))
            angle_energies = angle_energies[:min_length]
            angles_subset = angles[:min_length]
            
            # Find peaks in angle energies
            mean_energy = np.mean(angle_energies)
            std_energy = np.std(angle_energies)
            threshold = mean_energy + 1.5 * std_energy
            
            detected_angles = []
            for i, energy in enumerate(angle_energies):
                if energy > threshold and i < len(angles_subset):
                    detected_angles.append(float(angles_subset[i]))
            
            return detected_angles
            
        except Exception as e:
            logger.error(f"Rotation angle detection failed: {str(e)}")
            return []
    
    def _calculate_frequency_regularity(self, power_spectrum: np.ndarray) -> float:
        """Calculate frequency domain regularity score."""
        try:
            # Analyze the distribution of power across frequencies
            # More regular distributions might indicate resampling
            
            # Calculate radial power distribution
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Create radial coordinate system
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            
            # Calculate radial profile
            max_radius = min(center_x, center_y)
            radial_profile = []
            
            for radius in range(1, max_radius, 2):
                mask = (r >= radius) & (r < radius + 2)
                if np.any(mask):
                    radial_power = np.mean(power_spectrum[mask])
                    radial_profile.append(radial_power)
            
            if len(radial_profile) > 2:
                # Calculate regularity as inverse of coefficient of variation
                profile_array = np.array(radial_profile)
                mean_power = np.mean(profile_array)
                std_power = np.std(profile_array)
                
                if mean_power > 0:
                    cv = std_power / mean_power
                    regularity = max(0.0, 1.0 - cv / 2.0)  # Normalize
                    return min(regularity, 1.0)
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Frequency regularity calculation failed: {str(e)}")
            return 0.0
    
    def _detect_aliasing_artifacts(self, power_spectrum: np.ndarray) -> float:
        """Detect aliasing artifacts in frequency domain."""
        try:
            # Aliasing appears as high-frequency content that shouldn't be there
            # Look for unexpected high-frequency components
            
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Define high-frequency region (outer 25% of spectrum)
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_radius = min(center_x, center_y)
            
            high_freq_mask = r > max_radius * 0.75
            low_freq_mask = r < max_radius * 0.25
            
            if np.any(high_freq_mask) and np.any(low_freq_mask):
                high_freq_power = np.mean(power_spectrum[high_freq_mask])
                low_freq_power = np.mean(power_spectrum[low_freq_mask])
                
                # Calculate ratio - higher ratio might indicate aliasing
                if low_freq_power > 0:
                    ratio = high_freq_power / low_freq_power
                    aliasing_score = min(ratio * 0.1, 1.0)  # Scale appropriately
                    return aliasing_score
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Aliasing detection failed: {str(e)}")
            return 0.0
    
    def _analyze_high_frequency_content(self, power_spectrum: np.ndarray) -> float:
        """Analyze high-frequency content for resampling artifacts."""
        try:
            # Resampling often affects high-frequency content
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Create frequency masks
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_radius = min(center_x, center_y)
            
            # Define frequency bands
            low_mask = r < max_radius * 0.3
            mid_mask = (r >= max_radius * 0.3) & (r < max_radius * 0.7)
            high_mask = r >= max_radius * 0.7
            
            # Calculate power in each band
            low_power = np.mean(power_spectrum[low_mask]) if np.any(low_mask) else 0
            mid_power = np.mean(power_spectrum[mid_mask]) if np.any(mid_mask) else 0
            high_power = np.mean(power_spectrum[high_mask]) if np.any(high_mask) else 0
            
            # Calculate high-frequency score
            total_power = low_power + mid_power + high_power
            if total_power > 0:
                high_freq_ratio = high_power / total_power
                # Unusual high-frequency content might indicate resampling
                if high_freq_ratio > 0.1:  # Threshold for unusual high-freq content
                    return min((high_freq_ratio - 0.1) * 5.0, 1.0)
            
            return 0.0
            
        except Exception as e:
            logger.error(f"High-frequency analysis failed: {str(e)}")
            return 0.0
    
    def _calculate_local_variance(self, image: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Calculate local variance map."""
        try:
            # Ensure image is in the right format for OpenCV
            if image.dtype != np.float32:
                image = image.astype(np.float32)
            
            # Calculate local variance using sliding window
            kernel = np.ones((window_size, window_size), dtype=np.float32) / (window_size * window_size)
            
            # Local mean
            local_mean = cv2.filter2D(image, cv2.CV_32F, kernel)
            
            # Local variance - ensure both operands are float32
            image_squared = (image**2).astype(np.float32)
            local_variance = cv2.filter2D(image_squared, cv2.CV_32F, kernel) - local_mean**2
            
            return local_variance.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Local variance calculation failed: {str(e)}")
            return np.zeros_like(image, dtype=np.float32)
    
    def _detect_linear_interpolation(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect linear interpolation patterns."""
        try:
            patterns = []
            
            # Look for linear patterns in both horizontal and vertical directions
            # Linear interpolation creates predictable pixel relationships
            
            h, w = image.shape
            
            # Horizontal patterns
            for y in range(1, h-1):
                for x in range(2, w-2):
                    # Check for linear relationship: p[x] = (p[x-1] + p[x+1]) / 2
                    expected = (image[y, x-1] + image[y, x+1]) / 2
                    actual = image[y, x]
                    error = abs(actual - expected)
                    
                    if error < 1.0:  # Very close to linear interpolation
                        patterns.append({
                            "type": "horizontal_linear",
                            "position": [int(y), int(x)],
                            "error": float(error)
                        })
            
            # Vertical patterns
            for y in range(2, h-2):
                for x in range(1, w-1):
                    expected = (image[y-1, x] + image[y+1, x]) / 2
                    actual = image[y, x]
                    error = abs(actual - expected)
                    
                    if error < 1.0:
                        patterns.append({
                            "type": "vertical_linear",
                            "position": [int(y), int(x)],
                            "error": float(error)
                        })
            
            # Limit number of patterns to avoid overwhelming output
            return patterns[:100]
            
        except Exception as e:
            logger.error(f"Linear interpolation detection failed: {str(e)}")
            return []
    
    def _calculate_interpolation_score(
        self,
        laplacian: np.ndarray,
        variance_map: np.ndarray,
        linear_patterns: List[Dict[str, Any]]
    ) -> float:
        """Calculate overall interpolation score."""
        try:
            score = 0.0
            
            # Score based on Laplacian energy (lower = more smoothed)
            laplacian_energy = np.mean(np.abs(laplacian))
            if laplacian_energy < 10.0:  # Threshold for smoothed images
                score += (10.0 - laplacian_energy) / 10.0 * 0.3
            
            # Score based on variance consistency
            variance_std = np.std(variance_map)
            variance_mean = np.mean(variance_map)
            if variance_mean > 0:
                variance_cv = variance_std / variance_mean
                if variance_cv < 0.5:  # Very consistent variance might indicate interpolation
                    score += (0.5 - variance_cv) * 0.4
            
            # Score based on linear patterns
            if linear_patterns:
                pattern_density = len(linear_patterns) / (laplacian.shape[0] * laplacian.shape[1])
                score += min(pattern_density * 1000, 0.3)  # Scale appropriately
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.error(f"Interpolation score calculation failed: {str(e)}")
            return 0.0
    
    def _calculate_tampering_probability(
        self,
        fft_analysis: Dict[str, Any],
        radon_analysis: Dict[str, Any],
        frequency_analysis: Dict[str, Any],
        interpolation_analysis: Dict[str, Any]
    ) -> float:
        """Calculate overall tampering probability."""
        try:
            tampering_score = 0.0
            
            # FFT-based score
            fft_score = fft_analysis.get("periodic_score", 0.0)
            grid_score = fft_analysis.get("grid_score", 0.0)
            tampering_score += (fft_score * 0.25 + grid_score * 0.15)
            
            # Radon transform score
            radon_score = radon_analysis.get("radon_score", 0.0)
            tampering_score += radon_score * 0.25
            
            # Frequency domain score
            regularity_score = frequency_analysis.get("regularity_score", 0.0)
            aliasing_score = frequency_analysis.get("aliasing_score", 0.0)
            tampering_score += (regularity_score * 0.15 + aliasing_score * 0.1)
            
            # Interpolation score
            interpolation_score = interpolation_analysis.get("interpolation_score", 0.0)
            tampering_score += interpolation_score * 0.1
            
            return min(tampering_score, 1.0)
            
        except Exception as e:
            logger.error(f"Tampering probability calculation failed: {str(e)}")
            return 0.0
    
    def _calculate_confidence(
        self,
        fft_analysis: Dict[str, Any],
        radon_analysis: Dict[str, Any],
        frequency_analysis: Dict[str, Any]
    ) -> float:
        """Calculate confidence in the analysis."""
        try:
            confidence = 0.4  # Base confidence
            
            # Higher confidence if we have clear FFT patterns
            if fft_analysis.get("peak_count", 0) > 0:
                confidence += 0.2
            
            # Higher confidence if Radon analysis found patterns
            if radon_analysis.get("detected_angles"):
                confidence += 0.2
            
            # Higher confidence if frequency analysis is conclusive
            entropy = frequency_analysis.get("entropy", 0.0)
            if entropy > 0:
                confidence += 0.2
            
            return min(confidence, 1.0)
            
        except Exception as e:
            logger.error(f"Confidence calculation failed: {str(e)}")
            return 0.4
    
    def _identify_resampling_regions(
        self,
        image: np.ndarray,
        fft_analysis: Dict[str, Any],
        radon_analysis: Dict[str, Any]
    ) -> Optional[List[Dict[str, Any]]]:
        """Identify regions likely affected by resampling."""
        try:
            regions = []
            h, w = image.shape
            
            # Use block-based analysis to identify suspicious regions
            block_size = 64
            overlap = 32
            
            for y in range(0, h - block_size + 1, block_size - overlap):
                for x in range(0, w - block_size + 1, block_size - overlap):
                    block = image[y:y+block_size, x:x+block_size]
                    
                    # Analyze this block for resampling artifacts
                    block_fft = fft2(block)
                    block_power = np.abs(block_fft) ** 2
                    
                    # Calculate local periodic score
                    block_peaks = self._find_frequency_peaks(fftshift(block_power))
                    local_periodic_score = self._calculate_periodic_score(
                        fftshift(block_power), block_peaks
                    )
                    
                    # Check for interpolation artifacts
                    block_laplacian = cv2.Laplacian(block.astype(np.uint8), cv2.CV_64F).astype(np.float32)
                    local_smoothness = np.mean(np.abs(block_laplacian))
                    
                    # Combine scores
                    region_score = local_periodic_score * 0.7 + (1.0 - min(local_smoothness / 10.0, 1.0)) * 0.3
                    
                    if region_score > self.periodic_threshold:
                        regions.append({
                            "x": int(x),
                            "y": int(y),
                            "width": int(block_size),
                            "height": int(block_size),
                            "resampling_score": float(region_score),
                            "periodic_score": float(local_periodic_score),
                            "smoothness_score": float(1.0 - min(local_smoothness / 10.0, 1.0)),
                            "peak_count": len(block_peaks)
                        })
            
            # Sort by resampling score
            regions.sort(key=lambda r: r["resampling_score"], reverse=True)
            
            # Return top 10 regions
            return regions[:10] if regions else None
            
        except Exception as e:
            logger.error(f"Region identification failed: {str(e)}")
            return None